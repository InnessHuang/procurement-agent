import json
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from langchain_core.language_models.fake_chat_models import FakeMessagesListChatModel
from langchain_core.messages import AIMessage
from streamlit.testing.v1 import AppTest

from main import analyze_project, ask_agent, get_context_tools
from tools.checker import check_hard_requirements
from tools.cost import calculate_cost, fee_detail
from tools.extractor import extract_suppliers, parse_extracted
from tools.quotes import csv_quotes

ROOT = Path(__file__).resolve().parents[1]
DEMO_CSV = (ROOT / "data/demo_quotes.csv").read_text(encoding="utf-8")
RAW_QUOTE = "模拟报价甲：办公笔记本电脑，人民币，50 台，每台 5200 元，运费面议。"
EXTRACTED = {
    "supplier": "模拟报价甲", "material": "办公笔记本电脑", "currency": "CNY", "quantity": 50,
    "unit_price": 5200, "shipping": "面议",
    "evidence": {"supplier": "模拟报价甲", "material": "办公笔记本电脑", "currency": "人民币",
                 "quantity": "50 台", "unit_price": "每台 5200 元", "shipping": "运费面议"},
}


def fixture():
    project = json.loads((ROOT / "data/demo_project.json").read_text(encoding="utf-8"))
    return [record["quote"] for record in csv_quotes(DEMO_CSV)], project


class ToolCallingModel(FakeMessagesListChatModel):
    def bind_tools(self, tools, **kwargs):
        return self


class ProcurementTests(unittest.TestCase):
    def test_demo_end_to_end(self):
        quotes, project = fixture()
        data = analyze_project(quotes, project)
        self.assertEqual([item["status"] for item in data["checks"]],
                         ["rejected", "qualified", "qualified", "qualified", "rejected"])
        self.assertEqual([item["total_cost"] for item in data["costs"]], [230000, 261200, 290000, None, 240000])
        self.assertEqual(data["costs"][1]["unit_cost"], 5224)
        self.assertEqual(data["costs"][1]["cost_rank"], 3)
        self.assertEqual(data["costs"][1]["difference_from_lowest"], 31200)
        self.assertEqual(data["costs"][1]["budget_delta"], -58800)
        self.assertEqual(data["costs"][3]["known_subtotal"], 245000)
        self.assertEqual(data["evaluation"]["recommended_supplier"], "模拟供应商B")
        self.assertEqual([item["score"] for item in data["evaluation"]["eligible_suppliers"]], [94.25, 89.86])
        self.assertEqual([r["field"] for r in data["risks"][3]["hidden_cost_risks"]],
                         ["运输费", "服务费", "其他费用", "付款条件"])

    def test_costs_distinguish_explicit_zero_from_unknown_and_currency(self):
        self.assertEqual([fee_detail(value)["state"] for value in
                          (None, "含税另计1000元", "已包含", "免费", "0", "不适用")],
                         ["missing", "unclear", "included", "free", "quoted", "not_applicable"])
        quote, _ = fixture()
        self.assertIsNone(calculate_cost(quote[0], "USD")["total_cost"])
        self.assertIsNone(calculate_cost({**quote[0], "unit_price": None})["equipment"])

    def test_installation_training_and_date_have_three_states(self):
        rules = {"rules": [{"field": "installation_provided", "op": "=", "value": True},
                           {"field": "training_sessions", "op": ">=", "value": 1},
                           {"field": "delivery_date", "op": "<=", "value": "2027-01-15"}]}
        results = check_hard_requirements.invoke({"requirements": rules, "suppliers": [
            {"installation": "已包含", "training_sessions": 1, "delivery_date": "2027-01-14"},
            {"installation_provided": False, "training_sessions": 0, "delivery_date": "2027-01-16"},
            {"installation": "待定", "training_sessions": None},
        ]})
        self.assertEqual([item["status"] for item in results], ["qualified", "rejected", "uncertain"])
        self.assertEqual(len(results[1]["hard_fails"]), 3)
        self.assertEqual(len(results[2]["uncertain"]), 3)

    def test_reweighting_and_requirement_changes_recompute_recommendation(self):
        quotes, project = fixture()
        project["weights"] = {key: 100 if key == "terms" else 0 for key in project["weights"]}
        self.assertEqual(analyze_project(quotes, project)["evaluation"]["recommended_supplier"], "模拟供应商C")
        project["rules"].append({"field": "total_cost", "op": "<=", "value": 275000})
        data = analyze_project(quotes, project)
        self.assertEqual(data["evaluation"]["recommended_supplier"], "模拟供应商B")
        self.assertEqual(data["checks"][3]["status"], "uncertain")

    def test_csv_validation_and_source(self):
        record = csv_quotes(DEMO_CSV, "quote.csv")[0]
        self.assertEqual(record["source"], "quote.csv · 第 2 行")
        self.assertIn("模拟供应商A", record["raw"])
        self.assertEqual(record["original"], DEMO_CSV)
        self.assertEqual(record["quote"]["evidence"]["unit_price"], "4600")
        for bad in ("supplier,unit_price\nA,-5", "supplier,unknown\nA,1", "supplier,quantity\nA",
                    "supplier,technical\nA,42", "supplier,delivery_date\nA,2027-02-31", 'supplier\n"unclosed'):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                csv_quotes(bad)

    def test_model_response_schema_and_evidence(self):
        model = Mock()
        model.invoke.return_value = AIMessage(content=json.dumps([EXTRACTED], ensure_ascii=False))
        with patch("tools.extractor.make_model", return_value=model):
            quotes = extract_suppliers.invoke({"text": RAW_QUOTE})
        self.assertEqual(quotes[0]["shipping"], "面议")
        self.assertIsNone(quotes[0]["service_fee"])
        for bad in ("garbage", "{}", "[]", json.dumps([{**EXTRACTED, "quantity": -1}]),
                    json.dumps([{**EXTRACTED, "evidence": {"supplier": "不在原文"}}])):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                parse_extracted(bad, RAW_QUOTE)

    def test_agent_runs_real_deterministic_comparison_tool(self):
        quotes, project = fixture()
        comparison = next(t for t in get_context_tools(quotes, project) if t.name == "compare_project_quotes")
        result = comparison.invoke({"first": 2, "second": 3})
        self.assertEqual(result["first_minus_second"]["total_cost"], -28800)
        self.assertEqual(result["first_minus_second"]["shipping"], 1200)
        self.assertIsNone(comparison.invoke({"first": 4, "second": 2})["first_minus_second"]["total_cost"])
        model = ToolCallingModel(responses=[
            AIMessage(content="", tool_calls=[{"name": comparison.name, "args": {"first": 2, "second": 3}, "id": "compare"}]),
            AIMessage(content="B 的完整 TCO 比 C 低 28,800 元。"),
        ])
        reply, used = ask_agent(quotes, project, [{"role": "user", "content": "比较B和C的TCO"}], model)
        self.assertEqual(used, [comparison.name])
        self.assertIn("28,800", reply)
        with self.assertRaisesRegex(ValueError, "没有调用"):
            ask_agent(quotes, project, [{"role": "user", "content": "比较B和C的TCO"}],
                      ToolCallingModel(responses=[AIMessage(content="没有数据")]))

    def test_streamlit_manual_workflow_and_edit_audit(self):
        app = AppTest.from_file(str(ROOT / "app.py")).run()
        self.button(app, "创建采购项目").click().run()
        self.widget(app.text_input, "项目名称").set_value("面试演示新项目")
        self.widget(app.text_input, "物料名称").set_value("办公笔记本电脑")
        self.widget(app.number_input, "最晚交付周期（工作日，可空）").set_value(15)
        self.button(app, "保存采购需求").click().run()
        self.assertEqual(app.session_state.project["name"], "面试演示新项目")
        app.radio[0].set_value("报价导入与确认").run()
        app.get("file_uploader")[0].upload("demo_quotes.csv", DEMO_CSV.encode(), "text/csv").run()
        self.button(app, "导入 CSV").click().run()
        self.assertEqual(len(app.session_state.records), 5)
        self.assertFalse(any(record["confirmed"] for record in app.session_state.records))
        self.widget(app.text_input, "单价").set_value("4650")
        self.button(app, "保存并确认报价").click().run()
        self.assertIn("修订依据", app.error[0].value)
        self.widget(app.text_input, "人工修订依据（字段发生变化时必填）").set_value("供应商补发书面说明")
        self.button(app, "保存并确认报价").click().run()
        self.assertTrue(app.session_state.records[0]["confirmed"])
        self.assertEqual(app.session_state.records[0]["quote"]["unit_price"], 4650)
        self.assertEqual(app.session_state.records[0]["quote"]["evidence"]["unit_price"], "4600")
        self.assertEqual(app.session_state.records[0]["edits"]["unit_price"][0]["previous"], 4600)
        self.button(app, "确认全部当前报价").click().run()
        self.assertTrue(all(record["confirmed"] for record in app.session_state.records))
        app.radio[0].set_value("成本与评价").run()
        self.assertFalse(app.exception)
        self.assertGreaterEqual(len(app.dataframe), 2)

    def test_streamlit_simulation_and_text_import(self):
        app = AppTest.from_file(str(ROOT / "app.py")).run()
        self.button(app, "载入模拟案例").click().run()
        metrics = {item.label: item.value for item in app.metric}
        self.assertEqual(metrics["合格供应商"], "3")
        self.assertEqual(metrics["淘汰供应商"], "2")
        app.radio[0].set_value("成本与评价").run()
        self.assertIn("模拟供应商B", app.success[0].value)
        self.assertIn("261,200.00", app.success[0].value)
        app.radio[0].set_value("报价导入与确认").run()
        self.widget(app.text_area, "报价原文").set_value(RAW_QUOTE)
        model = Mock()
        model.invoke.return_value = AIMessage(content=json.dumps([EXTRACTED], ensure_ascii=False))
        with patch("tools.extractor.make_model", return_value=model):
            self.button(app, "提取报价").click().run()
        self.assertFalse(app.exception)
        self.assertEqual(app.session_state.records[-1]["raw"], RAW_QUOTE)
        self.assertFalse(app.session_state.records[-1]["confirmed"])

    def test_streamlit_ai_shows_reply_and_called_tool(self):
        app = AppTest.from_file(str(ROOT / "app.py")).run()
        self.button(app, "载入模拟案例").click().run()
        app.radio[0].set_value("AI 决策助手").run()
        model = ToolCallingModel(responses=[
            AIMessage(content="", tool_calls=[{"name": "project_evaluation", "args": {}, "id": "evaluate"}]),
            AIMessage(content="根据本项目评分，推荐模拟供应商B。"),
        ])
        with patch("main.make_model", return_value=model):
            app.chat_input[0].set_value("为什么推荐B？").run()
        self.assertFalse(app.exception)
        self.assertEqual(app.session_state.messages[-1]["tools"], ["project_evaluation"])
        self.assertTrue(any("调用工具 · project_evaluation" == item.value for item in app.caption))

    @staticmethod
    def widget(items, label):
        return next(item for item in items if item.label == label)

    def button(self, app, label):
        return self.widget(app.button, label)


if __name__ == "__main__":
    unittest.main()
