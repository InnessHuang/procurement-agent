import csv
import io
import json
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from langchain_core.messages import AIMessage
from streamlit.testing.v1 import AppTest

from main import analyze_project
from test_imports import image_bytes, workbook_bytes
from tools.checker import check_hard_requirements
from tools.quotes import csv_quotes
from tools.requirement_imports import (
    confirm_requirement, draft_rules, extract_with_ai, merge_facts, read_requirement, requirement_file,
    rule_candidates, suggested_categories,
)

ROOT = Path(__file__).resolve().parents[1]
CHINESE = """项目名称：人体工学办公椅自动识别验收
物料名称：人体工学办公椅
采购数量：30把
计量单位：把
币种：CNY
预算金额：22,000元
硬性要求：透气网布椅背；可调节腰托；承重不低于120kg
交付时间不超过15个工作日。
提供至少36个月质保。
"""
EXPECTED = {
    ("material", "=", "人体工学办公椅"), ("quantity", "=", 30),
    ("technical.backrest", "=", "网布"), ("technical.lumbar", "=", "可调"),
    ("technical.load_kg", ">=", 120), ("delivery_days", "<=", 15), ("warranty_years", ">=", 3),
}
ENGLISH_ROWS = [
    ("name", "Chair test"), ("material", "Ergonomic office chair"), ("quantity", "30"), ("currency", "CNY"),
    ("hard_constraints", "Breathable mesh backrest; adjustable lumbar support; load capacity at least 120 kg"),
    ("delivery_days", "no more than 15 business days"), ("warranty_years", "minimum 36 months"),
]


def parsed(name, content):
    upload = requirement_file(name, content if isinstance(content, bytes) else content.encode())
    read_requirement(upload, "eng")
    return upload


def rules_for(upload):
    facts = merge_facts([upload])
    return facts, draft_rules(facts, suggested_categories(facts))


def triplets(rules):
    return {(rule["field"], rule["op"], rule["value"]) for rule in rules}


def native_pdf(lines):
    stream = b"BT /F1 14 Tf 30 700 Td 22 TL " + b" T* ".join(
        b"(" + line.encode("ascii") + b") Tj" for line in lines) + b" ET"
    objects = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 620 790] /Resources << /Font << /F1 4 0 R >> >> /Contents 5 0 R >>",
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
        f"<< /Length {len(stream)} >>\nstream\n".encode() + stream + b"\nendstream",
    ]
    output = io.BytesIO()
    output.write(b"%PDF-1.4\n")
    offsets = []
    for index, obj in enumerate(objects, 1):
        offsets.append(output.tell())
        output.write(f"{index} 0 obj\n".encode() + obj + b"\nendobj\n")
    start = output.tell()
    output.write(b"xref\n0 6\n0000000000 65535 f \n")
    for offset in offsets:
        output.write(f"{offset:010} 00000 n \n".encode())
    output.write(f"trailer\n<< /Size 6 /Root 1 0 R >>\nstartxref\n{start}\n%%EOF\n".encode())
    return output.getvalue()


class AutomaticRulesTests(unittest.TestCase):
    def test_chinese_hard_rules_evidence_and_confirmation(self):
        upload = parsed("需求.txt", CHINESE)
        facts, rules = rules_for(upload)
        self.assertEqual(triplets(rules), EXPECTED)
        self.assertEqual(list(facts["budget"]), [22000])
        self.assertEqual(list(facts["unit"]), ["把"])
        self.assertFalse(upload["rule_review"])
        rows = {item["field"]: item for item in rule_candidates(facts, rules)}
        for field, source in {
            "material": "人体工学办公椅", "quantity": "30把",
            "technical.backrest": "透气网布椅背", "technical.lumbar": "可调节腰托",
            "technical.load_kg": "承重不低于120kg", "delivery_days": "交付时间不超过15个工作日",
            "warranty_years": "提供至少36个月质保",
        }.items():
            self.assertEqual(rows[field]["source_text"], source)
            self.assertEqual(rows[field]["category"], "硬性要求")
            self.assertTrue(rows[field]["evidence"][0]["location"].startswith("第 "))
        self.assertIn("硬性要求", rows["technical.backrest"]["evidence"][0]["classification_source"])
        typed = {field: str(next(iter(values))) for field, values in facts.items()}
        formal = confirm_requirement([upload], facts, typed, {}, suggested_categories(facts), [], "")
        self.assertEqual(triplets(formal["rules"]), EXPECTED)

    def test_multilingual_synonyms_semantics_and_units(self):
        for phrase, field, value, category in [
            ("网布靠背", "backrest", "网布", "待确认"),
            ("硬性要求：固定腰托", "lumbar", "固定", "硬性要求"),
            ("最大承重120公斤", "load_kg", 120, "待确认"),
            ("Backrest must be breathable mesh", "backrest", "网布", "硬性要求"),
            ("Lumbar support shall be adjustable", "lumbar", "可调", "硬性要求"),
            ("Load capacity must be at least 120 kg", "load_kg", 120, "硬性要求"),
            ("最晚15个工作日内交付。", "delivery_days", 15, "硬性要求"),
            ("Delivery within 15 business days.", "delivery_days", 15, "硬性要求"),
            ("保修不少于3年。", "warranty_years", 3, "硬性要求"),
            ("Warranty period: minimum 3 years.", "warranty_years", 3, "硬性要求"),
            ("Warranty period: at least 18 months.", "warranty_years", 1.5, "硬性要求"),
            ("优先考虑透气网布椅背", "backrest", "网布", "商务偏好"),
            ("Adjustable lumbar support preferred", "lumbar", "可调", "商务偏好"),
            ("建议交付时间不超过15个工作日", "delivery_days", 15, "商务偏好"),
        ]:
            with self.subTest(phrase=phrase):
                facts = merge_facts([parsed("需求.txt", phrase)])
                self.assertEqual(list(facts[field]), [value])
                self.assertEqual(facts[field][value][0]["category"], category)

    def test_standalone_hard_and_preference_sections_cover_labeled_specs(self):
        upload = parsed("需求.txt", "硬性要求：\n靠背：网布\n腰托：可调节\n承重：120公斤\n"
                      "普通偏好：\n保修期限：至少3年")
        facts = merge_facts([upload])
        self.assertEqual(suggested_categories(facts), {
            "backrest": "硬性要求", "lumbar": "硬性要求", "load_kg": "硬性要求",
            "warranty_years": "商务偏好",
        })
        self.assertIn("第 1 行", facts["backrest"]["网布"][0]["classification_source"])

    def test_uncertain_calendar_days_and_unsupported_hard_requirements_block(self):
        for phrase, key, blocking in [
            ("交期上限为15天", "delivery_days", True),
            ("交付不得超过15个自然日", "delivery_days", True),
            ("交付时间约15个工作日", "delivery_days", False),
            ("硬性要求：面料必须阻燃", None, True),
            ("硬性要求：表层涂层：耐腐蚀", "technical.表层涂层", True),
            ("技术规格：表层涂层：耐腐蚀", "technical.表层涂层", False),
        ]:
            with self.subTest(phrase=phrase):
                upload = parsed("需求.txt", "项目名称：办公椅\n物料名称：人体工学办公椅\n采购数量：30\n币种：CNY\n"+phrase)
                facts, rules = rules_for(upload)
                self.assertEqual(len(rules), 2)
                self.assertTrue(any(item["field"] == key and item["blocking"] == blocking for item in upload["rule_review"]))
                if blocking:
                    typed = {field: str(next(iter(values))) for field, values in facts.items()}
                    with self.assertRaisesRegex(ValueError, "未转化的硬性要求"):
                        confirm_requirement([upload], facts, typed, {}, suggested_categories(facts), [], "")

    def test_controlled_model_preserves_preference_and_normalizes_months(self):
        source = ("建议交付时间不超过15个工作日\n提供至少36个月质保\n"
                  "面料须防水：防水织物")
        upload = parsed("需求.txt", source)
        model = Mock()
        model.invoke.return_value = AIMessage(content=json.dumps([
            {"field": "delivery_days", "value": 15, "evidence": "15个工作日", "segment": 1,
             "category": "硬性要求"},
            {"field": "warranty_years", "value": 3, "evidence": "36个月", "segment": 2,
             "category": "硬性要求"},
            {"field": "technical.fabric", "value": "防水织物", "evidence": "防水织物", "segment": 3},
        ], ensure_ascii=False))
        with patch("tools.requirement_imports.make_model", return_value=model):
            facts, issues = extract_with_ai(upload)
        self.assertFalse(issues)
        self.assertEqual([(item["field"], item["value"], item["category"]) for item in facts],
                         [("delivery_days", 15, "商务偏好"), ("warranty_years", 3, "硬性要求")])
        self.assertTrue(any(item["field"] == "technical.fabric" for item in upload["rule_review"]))

    def test_identical_rules_in_text_excel_csv_pdf_and_controlled_ocr(self):
        lines = [f"{field}: {value}" for field, value in ENGLISH_ROWS]
        source = "\n".join(lines)
        stream = io.StringIO()
        csv.writer(stream).writerows(ENGLISH_ROWS)
        expected = triplets(rules_for(parsed("request.txt", source))[1])
        self.assertEqual(len(expected), 7)
        for name, data in [
            ("request.csv", stream.getvalue()),
            ("request.xlsx", workbook_bytes({"需求": ENGLISH_ROWS})),
            ("request.pdf", native_pdf(lines)),
            ("scanned.pdf", image_bytes(fmt="PDF")),
            ("request.png", image_bytes()),
        ]:
            with self.subTest(name=name), patch("tools.imports.ocr_image", return_value=source) as ocr:
                upload = parsed(name, data)
                self.assertEqual(triplets(rules_for(upload)[1]), expected)
                self.assertEqual(ocr.called, name in {"scanned.pdf", "request.png"})

    def test_rules_feed_checker_and_keep_unknown_technical_out_of_ranking(self):
        _, rules = rules_for(parsed("需求.txt", CHINESE))
        project = {"currency": "CNY", "rules": rules, "payment_preference": "验收后付款"}
        cases = [
            ("A", "网布", "可调", 130, 12, 3), ("B", "网布", "可调", 125, 18, 2),
            ("C", "皮质", "固定", 125, 10, 3), ("D", "网布", "可调", 120, 8, 3),
        ]
        quotes = [{"supplier": name, "material": "人体工学办公椅", "quantity": 30,
                   "technical": {"backrest": backrest, "lumbar": lumbar, "load_kg": load},
                   "delivery_days": days, "warranty_years": years}
                  for name, backrest, lumbar, load, days, years in cases]
        result = check_hard_requirements.invoke({"suppliers": quotes, "requirements": project})
        self.assertEqual([item["status"] for item in result], ["qualified", "rejected", "rejected", "qualified"])
        quotes[3]["technical"].pop("load_kg")
        self.assertEqual(check_hard_requirements.invoke({"suppliers": quotes, "requirements": project})[3]["status"],
                         "uncertain")
        packed = csv_quotes((ROOT / "data/01_office_chairs.csv").read_text(encoding="utf-8"))
        analysis = analyze_project([item["quote"] for item in packed], project)
        self.assertEqual(analysis["evaluation"]["recommended_supplier"], "办公椅乙")
        row = analysis["evaluation"]["evaluations"][3]
        self.assertTrue(row["qualified"])
        self.assertIsNone(row["score"])

    def test_upload_alone_displays_seven_rules_and_only_confirmation_saves(self):
        app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=20).run()
        next(radio for radio in app.radio if radio.label == "导航").set_value("采购需求").run()
        app.get("file_uploader")[0].upload("需求.txt", CHINESE.encode()).run()
        self.assertFalse(app.exception)
        self.assertIsNone(app.session_state.project)
        preview = next(frame.value for frame in app.dataframe if "目标值" in frame.value.columns)
        self.assertEqual(len(preview), 7)
        self.assertIn("technical.backrest", preview["字段"].tolist())
        next(item for item in app.checkbox if item.label == "我已核对原件、冲突和规则分类").set_value(True)
        next(button for button in app.button if button.label == "确认并创建采购项目").click().run()
        self.assertFalse(app.exception)
        self.assertEqual(triplets(app.session_state.project["rules"]), EXPECTED)
