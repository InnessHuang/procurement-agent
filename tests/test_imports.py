"""Synthetic file fixtures. Mocked model/OCR results never stand in for a live API call."""
import csv
import io
import json
import os
import shutil
import subprocess
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from langchain_core.messages import AIMessage
from openpyxl import Workbook
from PIL import Image, ImageDraw, ImageFont
from streamlit.testing.v1 import AppTest

from main import analyze_project
from tools.imports import (
    Page, document_records, excel_records, field_coverage, file_entry, import_csv, read_document,
    read_excel, read_image, read_pdf, store_attempt, suggest_mapping, validate_file,
)
from tools.quotes import Quote

ROOT = Path(__file__).resolve().parents[1]


def workbook_bytes(sheets):
    workbook = Workbook()
    workbook.remove(workbook.active)
    for name, rows in sheets.items():
        sheet = workbook.create_sheet(name)
        for row in rows:
            sheet.append(row)
    output = io.BytesIO()
    workbook.save(output)
    workbook.close()
    return output.getvalue()


def native_pdf():
    # Two standard PDF pages. The first contains a ruled 2-column table.
    first = (b"0.8 w 40 700 m 300 700 l 300 640 l 40 640 l h 40 670 m 300 670 l "
             b"170 700 m 170 640 l S BT /F1 16 Tf 50 680 Td (Supplier) Tj "
             b"130 0 Td (Unit Price) Tj ET BT /F1 16 Tf 50 650 Td (Vendor A) Tj "
             b"130 0 Td (5200) Tj ET")
    second = b"BT /F1 16 Tf 50 700 Td (Vendor B warranty is 3 years) Tj ET"
    objects = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R 4 0 R] /Count 2 >>",
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 420 780] /Resources << /Font << /F1 5 0 R >> >> /Contents 6 0 R >>",
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 420 780] /Resources << /Font << /F1 5 0 R >> >> /Contents 7 0 R >>",
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
    ]
    for data in (first, second):
        objects.append(f"<< /Length {len(data)} >>\nstream\n".encode() + data + b"\nendstream")
    pdf = io.BytesIO()
    pdf.write(b"%PDF-1.4\n")
    offsets = [0]
    for index, data in enumerate(objects, 1):
        offsets.append(pdf.tell())
        pdf.write(f"{index} 0 obj\n".encode() + data + b"\nendobj\n")
    start = pdf.tell()
    pdf.write(f"xref\n0 {len(offsets)}\n0000000000 65535 f \n".encode())
    for offset in offsets[1:]:
        pdf.write(f"{offset:010} 00000 n \n".encode())
    pdf.write(f"trailer\n<< /Root 1 0 R /Size {len(offsets)} >>\nstartxref\n{start}\n%%EOF\n".encode())
    return pdf.getvalue()


def image_bytes(text=None, fmt="PNG", font_path=None):
    image = Image.new("RGB", (1180, 460), "white")
    if text:
        font = ImageFont.truetype(font_path or "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 52)
        ImageDraw.Draw(image).multiline_text((38, 35), text, fill="black", font=font, spacing=19)
    output = io.BytesIO()
    image.save(output, format=fmt)
    return output.getvalue()


class FileImportTests(unittest.TestCase):
    def test_single_excel_sheet_and_mapping_with_unknown_cell(self):
        data = workbook_bytes({"采购报价": [("报价说明",), ("厂商", "自定义物料列", "含税单价", "运费", "供应备注"),
                                             ("供应商甲", "笔记本", "5,200元", "另计", "联系销售"),
                                             ("供应商乙", "笔记本", "面议", None, "发邮件")]})
        upload = file_entry("quote.xlsx", data)
        sheet, = read_excel(upload)
        self.assertEqual(sheet.header_row, 2)
        mapping = suggest_mapping(sheet.rows[1])
        self.assertIsNone(mapping[1])
        mapping[1] = "material"
        records = excel_records(upload, sheet, 2, mapping)
        first, second = records
        self.assertEqual(first["quote"]["unit_price"], 5200)
        self.assertEqual(first["quote"]["shipping"], "另计")
        self.assertEqual(first["quote"]["material"], "笔记本")
        self.assertEqual(first["unmapped"], {"E · 供应备注": "联系销售"})
        self.assertEqual(first["field_locations"]["unit_price"], "采购报价!C3")
        self.assertEqual(second["quote"]["evidence"]["unit_price"], "面议")
        self.assertIsNone(second["quote"]["unit_price"])
        self.assertIsNone(second["quote"]["shipping"])
        self.assertIn("unit_price", second["field_issues"])
        self.assertEqual(upload["data"], data)
        self.assertEqual(Quote.model_validate(first["quote"]).supplier, "供应商甲")
        self.assertGreater(field_coverage(records)[1], 0)

    def test_multiple_excel_sheets_selected_independently(self):
        data = workbook_bytes({"办公品": [("供应商", "单价"), ("供应商甲", 3)],
                                "设备": [("vendor", "unit price"), ("供应商乙", 20)],
                                "空表": []})
        upload = file_entry("sheets.xlsx", data)
        sheets = read_excel(upload)
        self.assertEqual([sheet.name for sheet in sheets], ["办公品", "设备", "空表"])
        for index, name in enumerate(("供应商甲", "供应商乙")):
            sheet = sheets[index]
            record, = excel_records(upload, sheet, 1, suggest_mapping(sheet.rows[0]))
            self.assertEqual(record["quote"]["supplier"], name)
            self.assertEqual(record["sheet"], sheet.name)
            self.assertEqual(record["row"], 2)
        with self.assertRaisesRegex(ValueError, "有效表头"):
            excel_records(upload, sheets[2], 1, {})

    def test_excel_invalid_headers_duplicate_fields_and_missing_supplier(self):
        data = workbook_bytes({"Sheet": [("供应商", "vendor", "单价"), (None, None, 5200)]})
        upload = file_entry("invalid.xlsx", data)
        sheet, = read_excel(upload)
        for mapping, message in (({}, "供应商表头"), ({0: "supplier", 1: "supplier"}, "重复映射"),
                                 ({0: "supplier", 2: "unit_price"}, "第 2 行缺少供应商名称")):
            with self.subTest(mapping=mapping), self.assertRaisesRegex(ValueError, message):
                excel_records(upload, sheet, 1, mapping)

    def test_original_pdf_text_and_table_on_multiple_pages(self):
        upload = file_entry("native.pdf", native_pdf())
        first, second = read_pdf(upload, "eng")
        self.assertEqual((first.number, second.number), (1, 2))
        self.assertIn("Vendor A", first.text)
        self.assertIn("Vendor B", second.text)
        self.assertEqual(first.tables[0], [["Supplier", "Unit Price"], ["Vendor A", "5200"]])
        self.assertFalse(first.ocr or second.ocr)

    def test_scanned_pdf_renders_and_uses_ocr_with_page_number(self):
        upload = file_entry("scanned.pdf", image_bytes(fmt="PDF"))
        with patch("tools.imports.ocr_image", return_value="供应商：模拟甲") as ocr:
            page, = read_pdf(upload, "chi_sim")
        self.assertTrue(page.ocr)
        self.assertEqual(page.number, 1)
        self.assertEqual(page.text, "供应商：模拟甲")
        self.assertEqual(ocr.call_args.args[1], "chi_sim")

    def test_ocr_error_is_reported_for_each_pdf_page(self):
        upload = file_entry("scanned.pdf", image_bytes(fmt="PDF"))
        with patch("tools.imports.ocr_image", side_effect=ValueError("没有文字")):
            read_document(upload, "eng")
        self.assertEqual(upload["status"], "有页面解析失败")
        self.assertIn("第 1 页：没有文字", upload["error"])
        with self.assertRaises(ValueError):
            document_records(upload)

    def test_png_and_jpeg_ocr_with_original_bytes(self):
        for extension, fmt in (("png", "PNG"), ("jpg", "JPEG"), ("jpeg", "JPEG")):
            data = image_bytes(fmt=fmt)
            upload = file_entry(f"photo.{extension}", data)
            with self.subTest(extension=extension), patch("tools.imports.ocr_image", return_value="供应商：模拟乙"):
                page, = read_image(upload, "chi_sim+eng")
                self.assertTrue(page.ocr)
                self.assertEqual(page.text, "供应商：模拟乙")
                self.assertEqual(upload["data"], data)

    def test_original_file_survives_validation_ocr_and_model_failure(self):
        for filename, data in (("bad.xlsx", b"not excel"), ("empty.pdf", b""), ("bad.pdf", b"not pdf"),
                               ("bad.jpg", image_bytes()), ("bad.png", b"not image"), ("bad.csv", b"invalid")):
            upload = file_entry(filename, data)
            if upload["format"] == "Excel":
                operation = lambda: read_excel(upload)
            elif upload["format"] == "CSV":
                operation = lambda: import_csv(upload)
            else:
                operation = lambda: read_document(upload, "eng")
            with self.subTest(filename=filename):
                self.assertIsNone(store_attempt(upload, operation, "成功"))
                self.assertEqual(upload["status"], "解析失败")
                self.assertTrue(upload["error"])
                self.assertEqual(upload["data"], data)
        upload = file_entry("ok.pdf", native_pdf())
        read_document(upload, "eng")
        model = Mock()
        model.invoke.return_value = AIMessage(content="not JSON")
        with patch("tools.extractor.make_model", return_value=model):
            self.assertIsNone(store_attempt(upload, lambda: document_records(upload), "成功"))
        self.assertIn("JSON", upload["error"])
        self.assertEqual(upload["data"], native_pdf())
        self.assertEqual(len(upload["pages"]), 2)
        with patch("tools.imports.MAX_FILE_BYTES", 2), self.assertRaisesRegex(ValueError, "上限"):
            validate_file(upload)

    def test_missing_ocr_executable_and_language_are_reported(self):
        data = image_bytes()
        for expected, options in (
            ("找不到 Tesseract", {"which": None}),
            ("缺少语言包：chi_sim", {"which": "/usr/bin/tesseract"}),
        ):
            upload = file_entry("image.png", data)
            languages = subprocess.CompletedProcess([], 0, stdout="eng\n", stderr="")
            with patch("tools.imports.shutil.which", return_value=options["which"]), patch(
                "tools.imports.subprocess.run", return_value=languages
            ):
                self.assertIsNone(store_attempt(upload, lambda: read_document(upload, "chi_sim"), "成功"))
            self.assertIn(expected, upload["error"])
            self.assertEqual(upload["data"], data)

    def test_multisupplier_document_uses_existing_quote_schema_and_evidence(self):
        upload = file_entry("quote.pdf", native_pdf())
        upload["pages"] = [Page(1, text="模拟甲，单价 5200", ocr=True),
                           Page(2, text="模拟乙，运费面议")]
        model = Mock()
        model.invoke.return_value = AIMessage(content=json.dumps([
            {"supplier": "模拟甲", "unit_price": 5200, "evidence": {"supplier": "模拟甲", "unit_price": "单价 5200"}},
            {"supplier": "模拟乙", "shipping": "面议", "evidence": {"supplier": "模拟乙", "shipping": "运费面议"}},
        ], ensure_ascii=False))
        with patch("tools.extractor.make_model", return_value=model):
            records = document_records(upload)
        self.assertEqual([Quote.model_validate(record["quote"]).supplier for record in records], ["模拟甲", "模拟乙"])
        self.assertIsNone(records[0]["quote"]["shipping"])
        self.assertTrue(records[0]["ocr"])
        self.assertEqual(records[0]["pages"], [1])
        self.assertEqual(records[1]["field_locations"]["shipping"], "页 2")

    def test_cost_and_evaluation_unchanged_for_demo_converted_to_excel(self):
        with (ROOT / "data/demo_quotes.csv").open(encoding="utf-8") as source:
            rows = list(csv.reader(source))
        upload = file_entry("demo.xlsx", workbook_bytes({"采购": rows}))
        sheet, = read_excel(upload)
        records = excel_records(upload, sheet, 1, suggest_mapping(sheet.rows[0]))
        project = json.loads((ROOT / "data/demo_project.json").read_text(encoding="utf-8"))
        result = analyze_project([record["quote"] for record in records], project)
        self.assertEqual([item["status"] for item in result["checks"]],
                         ["rejected", "qualified", "qualified", "qualified", "rejected"])
        self.assertEqual(result["costs"][1]["total_cost"], 261200)
        self.assertIsNone(result["costs"][3]["total_cost"])
        self.assertEqual(result["evaluation"]["recommended_supplier"], "模拟供应商B")
        self.assertEqual(result["evaluation"]["eligible_suppliers"][0]["score"], 94.25)

    def test_ui_preserves_failed_upload_and_imports_two_excel_files_unconfirmed(self):
        app = AppTest.from_file(str(ROOT / "app.py")).run()
        app.radio[0].set_value("报价导入与确认").run()
        uploader = next(item for item in app.get("file_uploader") if item.label == "选择报价 Excel")
        data = workbook_bytes({"Sheet": [("供应商", "单价"), ("供应商甲", 52)]})
        uploader.upload("bad.xlsx", b"broken").upload("quote.xlsx", data).run()
        next(button for button in app.button if button.label == "读取 Excel").click().run()
        self.assertFalse(app.exception)
        self.assertEqual(len(app.session_state.import_files), 2)
        self.assertIn(b"broken", [file["data"] for file in app.session_state.import_files.values()])
        next(button for button in app.button if button.label == "按映射导入工作表").click().run()
        self.assertFalse(app.exception)
        self.assertEqual(len(app.session_state.records), 1)
        self.assertFalse(app.session_state.records[0]["confirmed"])


@unittest.skipUnless(os.getenv("PROCUREMENT_REAL_OCR") == "1", "optional real Tesseract integration")
class RealOCRTests(unittest.TestCase):
    def test_real_english_scanned_pdf_and_photo(self):
        self.assertIsNotNone(shutil.which("tesseract"))
        text = "Supplier: Vendor Alpha\nQuantity: 50 laptops\nUnit price: 5200 CNY"
        for extension, fmt in (("pdf", "PDF"), ("jpg", "JPEG")):
            upload = file_entry(f"fixture.{extension}", image_bytes(text, fmt))
            read_document(upload, "eng")
            self.assertEqual(upload["error"], "")
            self.assertIn("5200", upload["pages"][0].text)
            self.assertTrue(upload["pages"][0].ocr)

    def test_real_simplified_chinese(self):
        langs = subprocess.run(["tesseract", "--list-langs"], capture_output=True, text=True, check=True)
        self.assertIn("chi_sim", langs.stdout.splitlines())
        font = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
        data = image_bytes("供应商：模拟供应商甲\n数量：50台笔记本电脑\n单价：5200元", font_path=font)
        page, = read_image(file_entry("chinese.png", data), "chi_sim+eng")
        self.assertIn("供应商", page.text.replace(" ", ""))
        self.assertIn("5200", page.text)
