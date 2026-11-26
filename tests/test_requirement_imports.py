import json
import os
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from langchain_core.messages import AIMessage
from streamlit.testing.v1 import AppTest

from main import analyze_project
from test_imports import image_bytes, native_pdf, workbook_bytes
from tools.imports import store_attempt
from tools.requirement_imports import (
    confirm_requirement, extract_with_ai, grouped_files, merge_facts, read_requirement, requirement_file,
)
from tools.requirements_model import ProcurementRequirement, project_for_analysis

ROOT = Path(__file__).resolve().parents[1]
MAIN = ("项目名称：研发设备采购\n物料名称：办公笔记本电脑\n采购数量：30台\n计量单位：台\n币种：人民币\n"
        "最晚交付周期（工作日）：15个工作日\n付款方式偏好：验收后付款\n质量权重：25%")
ATTACHMENT = "采购数量：50台\n核心技术参数：16GB 内存\n质量标准：到货抽检\n"
SECOND = "项目名称：办公用品采购\n物料名称：A4纸\n采购数量：100\n币种：CNY\n"


def parsed(name, data):
    upload = requirement_file(name, data.encode() if isinstance(data, str) else data)
    read_requirement(upload, "eng")
    return upload


def form_data(files, overrides=None):
    facts = merge_facts(files)
    values = {field: str(next(iter(options))) for field, options in facts.items() if len(options) == 1}
    values.update(overrides or {})
    return facts, values


class RequirementTests(unittest.TestCase):
    def test_txt_chinese_missing_fields_source_and_normalization(self):
        upload = parsed("需求.txt", MAIN)
        facts = merge_facts([upload])
        self.assertEqual(list(facts["quantity"]), [30])
        self.assertEqual(list(facts["currency"]), ["CNY"])
        self.assertNotIn("budget", facts)
        self.assertEqual(facts["quantity"][30][0]["original"], "30台")
        self.assertEqual(facts["quantity"][30][0]["location"], "第 3 行")
        self.assertEqual(upload["data"], MAIN.encode())

    def test_csv_headers_and_multiline_location(self):
        upload = parsed("需求.csv", '说明\n项目名称,物料名称,采购数量,币种\n"研发\n设备",笔记本,30,CNY\n')
        facts = merge_facts([upload])
        self.assertEqual(list(facts["quantity"]), [30])
        self.assertEqual(facts["quantity"][30][0]["location"], "第 3 行")
        self.assertEqual(list(facts["currency"]), ["CNY"])
        self.assertEqual(list(facts["name"]), ["研发\n设备"])

    def test_excel_requirement_fields_multiple_sheets_and_rows(self):
        upload = parsed("需求.xlsx", workbook_bytes({
            "需求书": [("项目名称", "研发设备采购"), ("采购数量", 30), ("币种", "人民币")],
            "交付": [("最晚交付周期（工作日）", "交付地点"), (15, "仓库")],
        }))
        facts = merge_facts([upload])
        self.assertEqual(list(facts["quantity"]), [30])
        self.assertEqual(facts["quantity"][30][0]["location"], "需求书 · 第 2 行")
        self.assertEqual(facts["delivery_days"][15][0]["location"], "交付 · 第 2 行")

    def test_native_pdf_requirement_preserves_page(self):
        previous = b"Vendor B warranty is 3 years"
        source = native_pdf().replace(previous, b"Quantity: 30 pcs".ljust(len(previous)))
        upload = parsed("需求.pdf", source)
        source_fact = merge_facts([upload])["quantity"][30][0]
        self.assertEqual(source_fact["location"], "第 2 页")
        self.assertFalse(source_fact["ocr"])

    def test_scanned_pdf_and_image_use_ocr_with_location(self):
        for filename, fmt in (("扫描需求.pdf", "PDF"), ("需求.png", "PNG"), ("需求.jpeg", "JPEG")):
            with self.subTest(filename=filename), patch("tools.imports.ocr_image", return_value="采购数量：30台"):
                upload = parsed(filename, image_bytes(fmt=fmt))
                fact = merge_facts([upload])["quantity"][30][0]
                self.assertTrue(fact["ocr"])
                self.assertEqual(fact["location"], "第 1 页 · OCR")

    def test_failed_or_empty_files_keep_original(self):
        for name, payload in (("broken.pdf", b"bad pdf"), ("empty.txt", b" "), ("bad.csv", b'"bad')):
            upload = requirement_file(name, payload)
            store_attempt(upload, lambda: read_requirement(upload, "eng"), "成功")
            self.assertEqual(upload["status"], "解析失败")
            self.assertEqual(upload["data"], payload)
        scanned = requirement_file("empty-scan.pdf", image_bytes(fmt="PDF"))
        with patch("tools.imports.ocr_image", side_effect=ValueError("缺少语言包")):
            store_attempt(scanned, lambda: read_requirement(scanned, "chi_sim"), "成功")
        self.assertIn("第 1 页：缺少语言包", scanned["error"])

    def test_ai_evidence_is_bound_and_unstated_numeric_value_is_ignored(self):
        upload = parsed("自由文本.txt", "计划采购 30 台笔记本。\n要求 15 个工作日内交付。")
        model = Mock()
        model.invoke.return_value = AIMessage(content=json.dumps([
            {"field": "quantity", "value": 300, "evidence": "计划采购 30 台笔记本。", "segment": 1},
            {"field": "delivery_days", "value": 15, "evidence": "15 个工作日", "segment": 2,
             "category": "硬性要求"},
        ], ensure_ascii=False))
        with patch("tools.requirement_imports.make_model", return_value=model):
            facts, issues = extract_with_ai(upload)
            self.assertEqual(len(facts), 1)
            self.assertEqual(facts[0]["category"], "硬性要求")
            self.assertEqual(facts[0]["location"], "第 2 行")
            self.assertTrue(issues)
            model.invoke.return_value = AIMessage(content='[{"field":"quantity","value":30,"evidence":"不存在","segment":1}]')
            with self.assertRaisesRegex(ValueError, "无法在指定原文片段定位"):
                extract_with_ai(upload)
        self.assertIn("30 台", upload["segments"][0].text)

    def test_merge_conflict_requires_user_choice_and_basis(self):
        files = [parsed("main.txt", MAIN), parsed("attachment.txt", ATTACHMENT)]
        self.assertEqual(len(grouped_files(files, True)), 1)
        self.assertEqual([len(group) for group in grouped_files(files, False)], [1, 1])
        facts, fields = form_data(files)
        self.assertEqual(set(facts["quantity"]), {30, 50})
        with self.assertRaisesRegex(ValueError, "采购数量.*冲突"):
            confirm_requirement(files, facts, fields, {}, {}, [], "")
        with self.assertRaisesRegex(ValueError, "人工修订依据"):
            confirm_requirement(files, facts, fields, {"quantity": 50}, {}, [], "")
        project = confirm_requirement(files, facts, fields, {"quantity": 50}, {}, [], "采购部门确认")
        confirmed = ProcurementRequirement.model_validate(project)
        self.assertEqual(confirmed.quantity, 50)
        self.assertEqual(confirmed.technical_requirements, "16GB 内存")
        self.assertEqual(confirmed.corrections["quantity"]["previous"], [30, 50])
        self.assertEqual(len(confirmed.source_text), 2)

    def test_confirmed_classification_separates_reference_and_hard_rule(self):
        files = [parsed("main.txt", MAIN)]
        facts, fields = form_data(files)
        reference = confirm_requirement(files, facts, fields, {}, {"delivery_days": "参考信息",
                                                                   "payment_preference": "参考信息"}, [], "")
        self.assertEqual([rule["field"] for rule in reference["rules"]], ["material", "quantity"])
        self.assertEqual(reference["delivery_days"], 15)
        self.assertIsNone(project_for_analysis(reference)["payment_preference"])
        hard = confirm_requirement(files, facts, fields, {}, {"delivery_days": "硬性要求",
                                                              "payment_preference": "商务偏好"}, [], "")
        self.assertEqual(hard["rules"][-1], {"field": "delivery_days", "op": "<=", "value": 15})
        self.assertEqual(hard["weights"]["quality"], 25)
        self.assertIsNone(hard["budget"])
        self.assertEqual(project_for_analysis(hard)["payment_preference"], "验收后付款")
        supplier = {"supplier": "甲", "material": "办公笔记本电脑", "quantity": 30, "delivery_days": 20}
        self.assertEqual(analyze_project([supplier], project_for_analysis(hard))["checks"][0]["status"], "rejected")

    def test_chair_quantity_unit_keeps_conflicts_inside_one_file(self):
        source = (
            "项目名称：办公椅采购\n物料名称：人体工学办公椅\n币种：CNY\n"
            "采购数量：30把\n采购数量：50把\n"
        )
        files = [parsed("办公椅需求.txt", source)]
        facts, fields = form_data(files)
        self.assertEqual(set(facts["quantity"]), {30, 50})
        self.assertEqual(facts["quantity"][30][0]["original"], "30把")
        self.assertEqual(facts["quantity"][50][0]["location"], "第 5 行")
        with self.assertRaisesRegex(ValueError, "采购数量.*冲突"):
            confirm_requirement(files, facts, fields, {}, {}, [], "")
        project = confirm_requirement(files, facts, fields, {"quantity": 30}, {}, [], "需求部门确认")
        self.assertEqual(project["quantity"], 30)
        self.assertEqual(project["corrections"]["quantity"]["previous"], [30, 50])

    def test_formal_required_fields_and_manual_saves_use_same_model(self):
        files = [parsed("partial.txt", "采购数量：30台")]
        facts, fields = form_data(files)
        with self.assertRaisesRegex(ValueError, "项目名称"):
            confirm_requirement(files, facts, fields, {}, {}, [], "")
        app = AppTest.from_file(str(ROOT / "app.py")).run()
        navigate(app, "采购需求")
        app.text_input[0].set_value("手动项目")
        app.text_input[1].set_value("办公用品")
        button(app, "保存采购需求").click().run()
        self.assertFalse(app.exception)
        self.assertEqual(ProcurementRequirement.model_validate(app.session_state.project).name, "手动项目")

    def test_browser_widget_states_keep_separate_projects_and_quotations(self):
        app = AppTest.from_file(str(ROOT / "app.py")).run()
        navigate(app, "采购需求")
        app.get("file_uploader")[0].upload("main.txt", MAIN.encode()).upload("second.txt", SECOND.encode()).run()
        button(app, "读取采购需求文件").click().run()
        self.assertFalse(app.exception)
        self.assertIsNone(app.session_state.project)
        radio = next(item for item in app.radio if item.label == "文件与项目关系")
        radio.set_value("每份文件分别建立项目").run()
        confirm(app)
        first = app.session_state.project["project_id"]
        navigate(app, "报价导入与确认")
        app.get("file_uploader")[0].upload("quote.csv", b"supplier,quantity\nVendor A,30\n").run()
        button(app, "导入 CSV").click().run()
        self.assertEqual(app.session_state.records[0]["project_id"], first)
        navigate(app, "采购需求")
        drafts = next(item for item in app.selectbox if item.label == "待确认项目草稿")
        second_source = next(key for key, upload in app.session_state.requirement_files.items()
                             if upload["name"] == "second.txt")
        drafts.set_value((second_source,)).run()
        confirm(app)
        second = app.session_state.project["project_id"]
        self.assertNotEqual(first, second)
        self.assertEqual(app.session_state.project["name"], "办公用品采购")
        self.assertEqual(app.session_state.records, [])
        next(item for item in app.selectbox if item.label == "当前采购项目").set_value(first).run()
        self.assertFalse(app.exception)
        self.assertEqual(app.session_state.project["project_id"], first)
        self.assertEqual(app.session_state.records[0]["project_id"], first)

    def test_pending_draft_does_not_create_project_on_unresolved_conflict(self):
        app = AppTest.from_file(str(ROOT / "app.py")).run()
        navigate(app, "采购需求")
        app.get("file_uploader")[0].upload("main.txt", MAIN.encode()).upload("appendix.txt", ATTACHMENT.encode()).run()
        button(app, "读取采购需求文件").click().run()
        confirm(app)
        self.assertTrue(any("冲突" in item.value for item in app.error))
        self.assertIsNone(app.session_state.project)
        next(item for item in app.selectbox if item.label == "采购数量 · 冲突来源").select_index(1)
        next(item for item in app.text_input if item.label == "人工修订依据").set_value("需求部门确认 50 台")
        confirm(app)
        self.assertFalse(app.exception)
        self.assertEqual(app.session_state.project["quantity"], 50)

    def test_manual_projects_rebind_picker_and_keep_their_own_quotes(self):
        app = AppTest.from_file(str(ROOT / "app.py")).run()
        navigate(app, "采购需求")
        ids = []
        for name, quantity in [("办公椅", 30), ("显示器", 40)]:
            for label, value in [("项目名称", name), ("物料名称", name)]:
                next(item for item in app.text_input if item.label == label).set_value(value)
            next(item for item in app.number_input if item.label == "采购数量").set_value(quantity)
            revision = app.session_state.revision
            button(app, "保存采购需求").click().run()
            self.assertGreater(app.session_state.revision, revision)
            identifier = app.session_state.project["project_id"]
            ids.append(identifier)
            navigate(app, "报价导入与确认")
            quote = f"supplier,material,quantity\n{name}乙,{name},{quantity}\n".encode()
            app.get("file_uploader")[0].upload("quote.csv", quote, "text/csv").run()
            button(app, "导入 CSV").click().run()
            button(app, "确认全部当前报价").click().run()
            navigate(app, "成本与评价")
            self.assertFalse(app.exception)
            self.assertEqual(app.session_state.project["project_id"], identifier)
            self.assertEqual([record["project_id"] for record in app.session_state.records], [identifier])
            if name == "办公椅":
                button(app, "开始新建采购项目").click().run()
                self.assertIsNone(app.session_state.project)
        picker = next(item for item in app.selectbox if item.label == "当前采购项目")
        picker.set_value(ids[0]).run()
        self.assertFalse(app.exception)
        self.assertEqual(app.session_state.project["project_id"], ids[0])
        self.assertEqual([record["quote"]["supplier"] for record in app.session_state.records], ["办公椅乙"])


def navigate(app, page):
    next(item for item in app.radio if item.label == "导航").set_value(page).run()


def button(app, label):
    return next(item for item in app.button if item.label == label)


def confirm(app):
    next(item for item in app.checkbox if item.label == "我已核对原件、冲突和规则分类").set_value(True)
    button(app, "确认并创建采购项目").click().run()


@unittest.skipUnless(os.getenv("PROCUREMENT_REAL_OCR") == "1", "optional real Tesseract integration")
class RequirementRealOCRTests(unittest.TestCase):
    def test_real_chinese_requirement_png_and_scanned_pdf(self):
        font = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
        for extension, fmt in (("png", "PNG"), ("pdf", "PDF")):
            with self.subTest(extension=extension):
                data = image_bytes("项目名称：设备采购\n采购数量：30台\n币种：人民币", fmt, font)
                upload = requirement_file(f"需求.{extension}", data)
                read_requirement(upload, "chi_sim+eng")
                self.assertEqual(list(merge_facts([upload])["quantity"]), [30])
                self.assertTrue(upload["segments"][0].ocr)
