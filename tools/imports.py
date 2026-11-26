"""Read supplier files and prepare the existing, unconfirmed quote records."""
import hashlib
import io
import json
import re
import shutil
import subprocess
import unicodedata
import zipfile
from dataclasses import dataclass
from datetime import date, datetime
from pathlib import Path

import pdfplumber
from openpyxl import load_workbook
from openpyxl.utils import get_column_letter
from PIL import Image, ImageOps
from pydantic import ValidationError

from tools.cost import FEES, fee_detail
from tools.extractor import extract_suppliers
from tools.quotes import LABELS, csv_quotes, validate_quote

MAX_FILE_BYTES = 15 * 1024 * 1024
MAX_PAGES = 20
MAX_ROWS = 3000
MAX_COLUMNS = 100
MAX_PIXELS = 24_000_000
MAX_MODEL_CHARS = 40_000
FORMATS = {".txt": "TXT", ".csv": "CSV", ".xlsx": "Excel", ".pdf": "PDF",
           ".png": "图片", ".jpg": "图片", ".jpeg": "图片"}
MIME_TYPES = {".txt": "text/plain", ".csv": "text/csv", ".xlsx": "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
              ".pdf": "application/pdf", ".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg"}
ALIASES = {
    "supplier": ("供应商名称", "供应商名", "厂商", "厂商名称", "报价单位", "vendor", "supplier name"),
    "material": ("物料名称", "产品名称", "品名", "商品名称", "product", "item name", "description"),
    "model": ("产品型号", "规格型号", "part number", "sku"),
    "specifications": ("技术规格", "规格", "specification", "specs"),
    "quantity": ("采购数量", "报价数量", "qty"),
    "unit_price": ("含税单价", "不含税单价", "单价（元）", "unit price", "unit cost"),
    "shipping": ("运输费", "物流费", "freight", "shipping cost"),
    "installation": ("安装费用", "调试费", "installation fee"),
    "service_fee": ("服务费用", "service fee"),
    "other_fees": ("其他杂费", "other fees"),
    "delivery_days": ("交付周期（工作日）", "交期（工作日）", "交付周期（工作天）", "lead time (working days)"),
    "delivery_date": ("承诺交付日期", "delivery date"),
    "warranty_years": ("保修（年）", "质保年限", "保修期（年）", "warranty (years)"),
    "payment": ("付款方式", "付款条款", "payment terms"),
    "currency": ("货币", "报价币种"),
}
INTEGER_FIELDS = {"quantity", "delivery_days", "training_sessions", "ram_gb", "storage_gb", "resolution_dpi"}
NUMERIC_FIELDS = INTEGER_FIELDS | {"unit_price", "warranty_years"}


@dataclass(frozen=True)
class Sheet:
    name: str
    rows: tuple[tuple, ...]
    header_row: int


@dataclass(frozen=True)
class Page:
    number: int
    text: str = ""
    tables: tuple = ()
    ocr: bool = False
    error: str = ""

    @property
    def raw(self):
        table_text = "\n\n".join("\n".join("\t".join(cell or "" for cell in row) for row in table)
                                  for table in self.tables)
        return "\n\n".join(part for part in (self.text, table_text) if part)


def file_entry(name, data):
    """Keep the original upload before validation or any parser call."""
    extension = Path(name).suffix.lower()
    return {"id": hashlib.sha256(name.encode("utf-8") + b"\0" + data).hexdigest(),
            "name": name, "data": data, "extension": extension, "format": FORMATS.get(extension, "未知"),
            "mime": MIME_TYPES.get(extension, "application/octet-stream"), "pages": [],
            "status": "待解析", "error": ""}


def validate_file(upload):
    if upload["extension"] not in FORMATS:
        raise ValueError("格式不受支持。请上传 TXT、CSV、XLSX、PDF、PNG、JPG 或 JPEG。")
    if not upload["data"]:
        raise ValueError("文件为空。")
    if len(upload["data"]) > MAX_FILE_BYTES:
        raise ValueError("文件超过 15 MB 解析上限，请拆分后重传。")


def normalized_header(value):
    return re.sub(r"[\W_]+", "", unicodedata.normalize("NFKC", str(value or "")).casefold())


HEADER_FIELDS = {normalized_header(label): field for field, name in LABELS.items()
                 for label in (field, name, *ALIASES.get(field, ()))}


def suggest_mapping(headers):
    return {index: HEADER_FIELDS.get(normalized_header(header)) for index, header in enumerate(headers)}


def read_excel(upload, header_score=None):
    validate_file(upload)
    try:
        with zipfile.ZipFile(io.BytesIO(upload["data"])) as archive:
            entries = archive.infolist()
            if len(entries) > 2000 or sum(item.file_size for item in entries) > 80 * 1024 * 1024:
                raise ValueError("工作簿解压尺寸过大，请拆分文件。")
        workbook = load_workbook(io.BytesIO(upload["data"]), read_only=True, data_only=True)
    except ValueError:
        raise
    except Exception as exc:
        raise ValueError("无法打开 XLSX 工作簿，请确认文件格式及完整性。") from exc
    sheets = []
    try:
        for sheet in workbook.worksheets:
            if (sheet.max_row or 0) > MAX_ROWS or (sheet.max_column or 0) > MAX_COLUMNS:
                raise ValueError(f"工作表「{sheet.title}」超过 {MAX_ROWS} 行或 {MAX_COLUMNS} 列。")
            rows = tuple(sheet.iter_rows(max_row=min(sheet.max_row or MAX_ROWS + 1, MAX_ROWS + 1),
                                         max_col=sheet.max_column or MAX_COLUMNS, values_only=True))
            if len(rows) > MAX_ROWS and any(value is not None for value in rows[-1]):
                raise ValueError(f"工作表「{sheet.title}」超过 {MAX_ROWS} 行。")
            width = max((i + 1 for row in rows for i, value in enumerate(row) if value is not None), default=0)
            rows = tuple(row[:width] for row in rows)
            candidates = [index for index, row in enumerate(rows[:30]) if any(value is not None for value in row)]
            if candidates:
                def score(index):
                    row = rows[index]
                    matches = (header_score(row) if header_score else
                               len({field for field in suggest_mapping(row).values() if field}))
                    return matches, -index
                header = max(candidates, key=score)
                sheets.append(Sheet(sheet.title, rows, header + 1))
            else:
                sheets.append(Sheet(sheet.title, rows, 1))
    except ValueError:
        raise
    except Exception as exc:
        raise ValueError("无法读取工作表单元格，请检查文件完整性。") from exc
    finally:
        workbook.close()
    if not any(sum(any(raw_text(value).strip() for value in row) for row in sheet.rows) >= 2 for sheet in sheets):
        raise ValueError("工作簿没有包含有效表头和数据行的工作表。")
    return sheets


def column_labels(headers):
    return [f"{get_column_letter(index + 1)} · {raw_text(value) or '（无表头）'}"
            for index, value in enumerate(headers)]


def raw_text(value):
    if isinstance(value, (datetime, date)):
        return value.date().isoformat() if isinstance(value, datetime) else value.isoformat()
    return "" if value is None else str(value)


def normalize_cell(field, value):
    raw = raw_text(value).strip()
    if not raw or (field not in FEES and raw in {"-", "—", "N/A", "n/a", "待确认", "未知"}):
        return None
    if field in FEES:
        amount = re.fullmatch(r"(\d+(?:,\d{3})*(?:\.\d+)?)\s*元", raw)
        return amount[1] if amount else raw
    if field in NUMERIC_FIELDS:
        units = {"quantity": r"台|件|个|套|pcs", "delivery_days": r"个?工作日|working days?",
                 "warranty_years": r"年|years?", "unit_price": r"元"}
        if field in units:
            raw = re.sub(rf"\s*(?:{units[field]})$", "", raw, flags=re.I)
        if re.fullmatch(r"\d{1,3}(?:,\d{3})+(?:\.\d+)?", raw):
            raw = raw.replace(",", "")
        return raw
    if field == "currency":
        return {"人民币": "CNY", "美元": "USD", "欧元": "EUR", "日元": "JPY", "英镑": "GBP"}.get(raw, raw.upper())
    return raw


def excel_records(upload, sheet, header_row, mapping):
    if not 1 <= header_row < len(sheet.rows) or not any(
            raw_text(value).strip() for value in sheet.rows[header_row - 1]):
        raise ValueError("没有有效表头与数据行，请选择实际表头所在行。")
    headers = sheet.rows[header_row - 1]
    assigned = {index: field for index, field in mapping.items() if field}
    fields = list(assigned.values())
    if any(index not in range(len(headers)) for index in assigned) or any(field not in LABELS for field in fields):
        raise ValueError("字段映射包含无效列。")
    if len(fields) != len(set(fields)):
        raise ValueError("一个报价字段只能对应一列，请修正重复映射。")
    if "supplier" not in fields:
        raise ValueError("没有有效的供应商表头，请为供应商字段选择一列。")
    labels = column_labels(headers)
    records = []
    errors = []
    for row_number, row in enumerate(sheet.rows[header_row:], start=header_row + 1):
        if not any(raw_text(value).strip() for value in row):
            continue
        if not any(raw_text(row[index]).strip() for index in assigned):
            errors.append(f"第 {row_number} 行没有已映射的字段")
            continue
        values = {field: normalize_cell(field, row[index]) for index, field in assigned.items()}
        if not values["supplier"]:
            errors.append(f"第 {row_number} 行缺少供应商名称")
            continue
        evidence = {field: raw_text(row[index]) for index, field in assigned.items()
                    if raw_text(row[index]).strip()}
        issues = {}
        if values.get("delivery_date"):
            try:
                date.fromisoformat(values["delivery_date"])
            except ValueError:
                values["delivery_date"] = None
                issues["delivery_date"] = "无法确定有效的交付日期，原值已保留。"
        try:
            quote = validate_quote({**values, "evidence": evidence})
        except ValidationError as exc:
            for issue in exc.errors():
                field = issue["loc"][0]
                values[field] = None
                issues[field] = "单元格格式或单位无法确定，原值已保留。"
            quote = validate_quote({**values, "evidence": evidence})
        for field in evidence:
            if values[field] is None:
                issues.setdefault(field, "原始内容未提供可确认的取值。")
        cells = {label: raw_text(value) for label, value in zip(labels, row)}
        records.append({
            "quote": quote, "source": f"{upload['name']} · {sheet.name} · 第 {row_number} 行",
            "sheet": sheet.name, "row": row_number, "raw": json.dumps(cells, ensure_ascii=False, indent=2),
            "unmapped": {labels[index]: raw_text(value) for index, value in enumerate(row) if index not in assigned},
            "field_issues": issues, "edits": {}, "file_id": upload["id"],
            "field_locations": {field: f"{sheet.name}!{get_column_letter(index + 1)}{row_number}"
                                for index, field in assigned.items() if field in evidence},
        })
    if errors:
        summary = "；".join(errors[:10])
        if len(errors) > 10:
            summary += f"；共 {len(errors)} 行有问题"
        raise ValueError(summary + "。此工作表未导入，请调整表头、映射，或修正原表。")
    if not records:
        raise ValueError("所选表头下没有报价行。")
    return records


def ocr_image(image, language):
    executable = shutil.which("tesseract")
    if not executable:
        raise ValueError("找不到 Tesseract。请安装 tesseract-ocr 并加入 PATH。")
    if language not in {"eng", "chi_sim", "chi_sim+eng"}:
        raise ValueError("不支持的 OCR 语言。")
    try:
        languages = subprocess.run([executable, "--list-langs"], capture_output=True, text=True, timeout=10, check=True)
        missing = set(language.split("+")) - set(languages.stdout.splitlines())
        if missing:
            raise ValueError(f"OCR 缺少语言包：{', '.join(sorted(missing))}。安装说明见 README。")
        buffer = io.BytesIO()
        ImageOps.exif_transpose(image).convert("RGB").save(buffer, format="PNG")
        result = subprocess.run([executable, "stdin", "stdout", "-l", language, "--psm", "3"],
                                input=buffer.getvalue(), capture_output=True, timeout=45, check=True)
    except subprocess.TimeoutExpired as exc:
        raise ValueError("OCR 超时，请裁剪图像或拆分文档后重试。") from exc
    except (subprocess.CalledProcessError, OSError) as exc:
        raise ValueError("Tesseract 无法运行，请检查安装及语言包。") from exc
    text = result.stdout.decode("utf-8").strip()
    if not any(char.isalnum() for char in text):
        raise ValueError("OCR 未识别出报价文字。请检查清晰度、方向和所选语言。")
    return text


def read_image(upload, language):
    validate_file(upload)
    try:
        with Image.open(io.BytesIO(upload["data"])) as image:
            expected = "PNG" if upload["extension"] == ".png" else "JPEG"
            if image.format != expected:
                raise ValueError("图片内容与文件扩展名不符。")
            if image.width * image.height > MAX_PIXELS:
                raise ValueError("图片像素超过 2400 万，请缩小后重传。")
            image.load()
            return [Page(1, text=ocr_image(image, language), ocr=True)]
    except (OSError, Image.DecompressionBombError) as exc:
        raise ValueError("图片损坏或超出支持尺寸。") from exc


def read_pdf(upload, language):
    validate_file(upload)
    try:
        with pdfplumber.open(io.BytesIO(upload["data"])) as document:
            if not document.pages:
                raise ValueError("PDF 没有页面。")
            if len(document.pages) > MAX_PAGES:
                raise ValueError("PDF 超过 20 页，请拆分后重传。")
            return [read_pdf_page(page, language) for page in document.pages]
    except ValueError:
        raise
    except Exception as exc:
        raise ValueError("无法打开 PDF，请确认文件完整且未加密。") from exc


def read_pdf_page(page, language):
    text, tables = "", ()
    try:
        text = (page.extract_text() or "").strip()
        tables = tuple(page.extract_tables())
    except Exception as exc:
        return Page(page.page_number, text, tables, error=f"PDF 原生提取失败（{type(exc).__name__}）。")
    if any(char.isalnum() for char in Page(page.page_number, text, tables).raw):
        return Page(page.page_number, text, tables)
    try:
        scale = 220 / 72
        if page.width * page.height * scale**2 > MAX_PIXELS:
            raise ValueError("扫描页尺寸超过 OCR 上限。")
        image = page.to_image(resolution=220).original
        return Page(page.page_number, text=ocr_image(image, language), ocr=True)
    except ValueError as exc:
        return Page(page.page_number, ocr=True, error=str(exc))
    except Exception as exc:
        return Page(page.page_number, ocr=True, error=f"扫描页无法渲染（{type(exc).__name__}）。")


def read_document(upload, language):
    """Keep successful pages and failures together for inspection."""
    pages = read_pdf(upload, language) if upload["extension"] == ".pdf" else read_image(upload, language)
    upload["pages"] = pages
    upload["error"] = "；".join(f"第 {page.number} 页：{page.error}" for page in pages if page.error)
    upload["status"] = "有页面解析失败" if upload["error"] else "文本已提取，待结构化"


def document_records(upload):
    pages = upload["pages"]
    if not pages or not any(page.raw.strip() for page in pages):
        raise ValueError("文件没有可用于结构化的文字。")
    if any(page.error for page in pages):
        raise ValueError("有页面解析失败。请更换语言重试或补传清晰文件。")
    raw = "\n\n".join(f"【第 {page.number} 页{' · OCR' if page.ocr else ''}】\n{page.raw}" for page in pages)
    if len(raw) > MAX_MODEL_CHARS:
        raise ValueError("提取文本超过 40,000 字符，请拆分后重传。")
    records = []
    for quote in extract_suppliers.invoke({"text": raw}):
        locations = {field: [page.number for page in pages if snippet.strip() and snippet.strip() in page.raw]
                     for field, snippet in quote["evidence"].items()}
        if any(not numbers for numbers in locations.values()):
            raise ValueError("有字段无法定位到原始页面，请检查提取文本或改用人工录入。")
        page_numbers = sorted({number for numbers in locations.values() for number in numbers})
        has_ocr = any(page.ocr and page.number in page_numbers for page in pages)
        records.append({"quote": quote, "source": f"{upload['name']} · 页 {', '.join(map(str, page_numbers))}"
                        + (" · OCR" if has_ocr else ""), "raw": raw, "pages": page_numbers, "ocr": has_ocr,
                        "field_locations": {field: f"页 {', '.join(map(str, numbers))}"
                                            for field, numbers in locations.items()},
                        "file_id": upload["id"], "edits": {}})
    return records


def import_csv(upload):
    validate_file(upload)
    try:
        records = csv_quotes(upload["data"].decode("utf-8-sig"), upload["name"])
    except UnicodeError as exc:
        raise ValueError("CSV 编码无效，请保存为 UTF-8。") from exc
    return [{**record, "file_id": upload["id"]} for record in records]


def store_attempt(upload, operation, success):
    """Update file status without losing originals or previously imported records."""
    try:
        result = operation()
    except ValueError as exc:
        upload.update(status="解析失败", error=str(exc))
        return None
    if result is not None:
        upload.update(status=success, error="")
    return result


def field_coverage(records):
    if not records:
        return None, None
    filled = sum(record["quote"].get(field) is not None for record in records for field in LABELS)
    total = len(records) * len(LABELS)
    unresolved_amount = sum(
        fee_detail(record["quote"].get(field))["state"] == "unclear"
        for record in records for field in FEES
    )
    return filled / total, total - filled + unresolved_amount
