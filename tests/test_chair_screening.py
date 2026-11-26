import unittest
from pathlib import Path

from streamlit.testing.v1 import AppTest

from main import analyze_project
from tools.checker import check_hard_requirements
from tools.quotes import csv_quotes
from tools.requirement_imports import confirm_requirement, merge_facts, read_requirement, requirement_file
from tools.requirements_model import build_screening_rules

ROOT = Path(__file__).resolve().parents[1]
SOURCE = """项目名称：办公椅规则验收
物料名称：人体工学办公椅
采购数量：30把
币种：CNY
预算金额：22000元
技术规格：网布靠背、可调腰托、承重>=120kg
- 交付周期 <=15个工作日
保修期限：>=3年
付款方式偏好：验收后付款
"""
HARD = dict.fromkeys(("backrest", "lumbar", "load_kg", "delivery_days", "warranty_years"), "硬性要求")


def draft():
    file = requirement_file("office-chair-requirement.txt", SOURCE.encode())
    read_requirement(file, "eng")
    facts = merge_facts([file])
    typed = {field: str(next(iter(options))) for field, options in facts.items()}
    return file, facts, typed


class ChairScreeningTests(unittest.TestCase):
    def test_candidates_and_evidence_generate_rules_only_after_confirmation(self):
        file, facts, typed = draft()
        preview = confirm_requirement([file], facts, typed, {}, {}, [], "")
        self.assertEqual(len(preview["rules"]), 2)
        project = confirm_requirement([file], facts, typed, {}, HARD, [], "")
        expected = {
            ("material", "=", "人体工学办公椅"), ("quantity", "=", 30),
            ("technical.backrest", "=", "网布"), ("technical.lumbar", "=", "可调"),
            ("technical.load_kg", ">=", 120), ("delivery_days", "<=", 15), ("warranty_years", ">=", 3),
        }
        self.assertEqual({(r["field"], r["op"], r["value"]) for r in project["rules"]}, expected)
        self.assertEqual(facts["load_kg"][120][0]["original"], "承重>=120kg")
        self.assertEqual(facts["delivery_days"][15][0]["location"], "第 7 行")
        manual = [dict(field=field, op=op, value=str(value)) for field, op, value in expected
                  if field not in {"material", "quantity"}]
        self.assertEqual({tuple(r.values()) for r in build_screening_rules(project, {}, manual)}, expected)

    def test_hard_text_without_mapping_and_missing_units_are_flagged(self):
        file, facts, typed = draft()
        with self.assertRaisesRegex(ValueError, "尚不能直接生成硬性规则"):
            confirm_requirement([file], facts, typed, {}, {"technical_requirements": "硬性要求"}, [], "")
        upload = requirement_file("empty-unit.txt", "承重：120\n交付周期：15天".encode())
        read_requirement(upload, "eng")
        self.assertNotIn("load_kg", merge_facts([upload]))
        self.assertNotIn("delivery_days", merge_facts([upload]))
        self.assertTrue(upload["issues"])
        with self.assertRaisesRegex(ValueError, "最低承重"):
            build_screening_rules({"material": "办公椅", "quantity": 30}, {"load_kg": "硬性要求"}, [])

    def test_supplied_specs_only_and_unchanged_fixture_cost_gate(self):
        file, facts, typed = draft()
        project = confirm_requirement([file], facts, typed, {}, {**HARD, "payment_preference": "商务偏好"}, [], "")
        # The reported A–D specifications are test inputs. Their original prices were not supplied.
        specs = [
            ("A", " 网布 ", "可调", "130 kg", 12, 3),
            ("B", "网布", "可调", 125, 18, 2),
            ("C", "皮质", "固定", 125, 10, 3),
            ("D", "mesh", "adjustable", 120, 8, 3),
        ]
        quotes = [{"supplier": name, "material": project["material"], "quantity": 30,
                   "technical": {"backrest": back, "lumbar": lumbar, "load_kg": load},
                   "delivery_days": days, "warranty_years": years}
                  for name, back, lumbar, load, days, years in specs]
        checks = check_hard_requirements.invoke({"suppliers": quotes, "requirements": project})
        self.assertEqual([c["status"] for c in checks], ["qualified", "rejected", "rejected", "qualified"])
        self.assertEqual([d["field"] for d in checks[1]["details"] if d["passed"] is False],
                         ["delivery_days", "warranty_years"])
        self.assertEqual([d["field"] for d in checks[2]["details"] if d["passed"] is False],
                         ["technical.backrest", "technical.lumbar"])
        quotes[0]["technical"]["load_kg"] = "130 lb"
        quotes[0]["technical"].pop("backrest")
        self.assertEqual(check_hard_requirements.invoke({"suppliers": quotes[:1], "requirements": project})[0]["status"],
                         "uncertain")
        records = csv_quotes((ROOT / "data/01_office_chairs.csv").read_text(encoding="utf-8"))
        result = analyze_project([r["quote"] for r in records], project)
        self.assertEqual(result["evaluation"]["recommended_supplier"], "办公椅乙")
        rows = result["evaluation"]["evaluations"]
        self.assertEqual([row["score"] for row in rows], [None, 94.67, None, None])
        self.assertTrue(rows[3]["qualified"])
        self.assertIsNone(result["costs"][3]["total_cost"])
        self.assertNotIn("rank", rows[3])

    def test_import_preview_and_project_switch_preserve_rules(self):
        app = AppTest.from_file(str(ROOT / "app.py")).run()
        next(r for r in app.radio if r.label == "导航").set_value("采购需求").run()
        app.get("file_uploader")[0].upload("chair.txt", SOURCE.encode()).run()
        next(b for b in app.button if b.label == "读取采购需求文件").click().run()
        for widget in app.selectbox:
            if widget.key and widget.key.startswith("requirement_category_") and widget.key.endswith(tuple(HARD)):
                widget.set_value("硬性要求")
        [b for b in app.button if b.label == "预览硬性规则"][-1].click().run()
        self.assertIsNone(app.session_state.project)
        self.assertTrue(any("technical.backrest" in frame.value.to_string() for frame in app.dataframe))
        next(c for c in app.checkbox if c.label == "我已核对原件、冲突和规则分类").set_value(True)
        next(b for b in app.button if b.label == "确认并创建采购项目").click().run()
        self.assertFalse(app.exception)
        project = app.session_state.project
        self.assertEqual(len(project["rules"]), 7)
        next(b for b in app.button if b.label == "开始新建采购项目").click().run()
        picker = next(w for w in app.selectbox if w.label == "当前采购项目")
        picker.set_value(project["project_id"]).run()
        self.assertFalse(app.exception)
        self.assertEqual(app.session_state.project["rules"], project["rules"])
