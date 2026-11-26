"""Shared quote schema and credential-free CSV import."""
import csv
import io
import json
import re
from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field, ValidationError

Amount = Annotated[float, Field(ge=0, le=1_000_000_000_000, allow_inf_nan=False)]
Count = Annotated[int, Field(ge=0, le=1_000_000_000)]
Fee = Amount | str | None

LABELS = {
    "supplier": "供应商", "material": "物料", "model": "型号", "specifications": "规格原文",
    "quantity": "数量", "unit_price": "单价", "shipping": "运费", "installation": "安装费",
    "service_fee": "服务费", "other_fees": "其他费用", "delivery_days": "交付工作日",
    "delivery_date": "交付日期", "warranty_years": "保修年限", "certifications": "质量认证",
    "payment": "付款条件", "installation_provided": "提供安装", "training": "培训说明",
    "training_sessions": "培训场次", "ram_gb": "内存 GB", "storage_gb": "存储 GB",
    "resolution_dpi": "分辨率 dpi", "network": "网络", "currency": "币种",
}


class Quote(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    supplier: str = Field(min_length=1)
    material: str | None = None
    model: str | None = None
    specifications: str | None = None
    quantity: Annotated[int, Field(gt=0, le=1_000_000_000)] | None = None
    unit_price: Amount | None = None
    shipping: Fee = None
    installation: Fee = None
    service_fee: Fee = None
    other_fees: Fee = None
    delivery_days: Count | None = None
    delivery_date: Annotated[str, Field(pattern=r"^\d{4}-\d{2}-\d{2}$")] | None = None
    warranty_years: Amount | None = None
    certifications: str | None = None
    payment: str | None = None
    installation_provided: bool | None = None
    training: str | None = None
    training_sessions: Count | None = None
    ram_gb: Count | None = None
    storage_gb: Count | None = None
    resolution_dpi: Count | None = None
    network: str | None = None
    currency: Annotated[str, Field(pattern=r"^[A-Z]{3}$")] | None = None
    technical: dict[str, str | Amount | bool | None] = Field(default_factory=dict)
    evidence: dict[str, str] = Field(default_factory=dict)


def validate_quote(values: dict) -> dict:
    clean = {key: None if isinstance(value, str) and not value.strip() else value
             for key, value in values.items()}
    for key in ("shipping", "installation", "service_fee", "other_fees", "unit_price"):
        value = clean.get(key)
        if isinstance(value, str) and (parsed := decimal_text(value)) is not None:
            clean[key] = float(parsed)
    quote = Quote.model_validate(clean)
    if quote.delivery_date:
        from datetime import date
        date.fromisoformat(quote.delivery_date)
    if any(isinstance(values.get(key), bool) for key in
           ("quantity", "unit_price", "delivery_days", "training_sessions", "ram_gb",
            "storage_gb", "warranty_years", "resolution_dpi", "shipping", "installation",
            "service_fee", "other_fees")):
        raise ValueError("数值字段不能使用布尔值")
    return quote.model_dump()


def csv_quotes(content: str, source: str = "CSV") -> list[dict]:
    """Validate every row before allowing the batch to be imported."""
    reader = csv.DictReader(io.StringIO(content.lstrip("\ufeff")), strict=True)
    try:
        return _read_quotes(reader, content, source)
    except csv.Error as exc:
        raise ValueError(f"CSV 第 {reader.line_num or 1} 行格式错误：{exc}") from exc


def _read_quotes(reader, content, source):
    columns = reader.fieldnames or []
    if "supplier" not in columns or len(set(columns)) != len(columns):
        raise ValueError("CSV 必须包含 supplier 列，且列名不得重复。")
    unknown = set(columns) - (set(LABELS) | {"technical"})
    if unknown:
        raise ValueError(f"未知 CSV 列：{', '.join(sorted(unknown))}")
    records = []
    for row in reader:
        try:
            if None in row or any(value is None for value in row.values()):
                raise ValueError("列数与表头不一致")
            cells = dict(row)
            if "technical" in row:
                row["technical"] = json.loads(row["technical"]) if row["technical"].strip() else {}
            evidence = {key: value for key, value in cells.items() if value.strip() and key != "technical"}
            if "technical" in row and isinstance(row["technical"], dict):
                evidence.update({f"technical.{key}": cells["technical"] for key in row["technical"]})
            quote = validate_quote({**row, "evidence": evidence})
        except (ValidationError, ValueError) as exc:
            raise ValueError(f"CSV 第 {reader.line_num} 行：{exc}") from exc
        line = io.StringIO()
        csv.writer(line, lineterminator="\n").writerows([columns, list(cells.values())])
        records.append({"quote": quote, "source": f"{source} · 第 {reader.line_num} 行",
                        "raw": line.getvalue(), "original": content, "edits": {}})
    if not records:
        raise ValueError("CSV 中没有报价。")
    return records


def evidence_supported(quote: dict, raw: str) -> None:
    required = {key for key in LABELS if quote.get(key) is not None}
    required.update(f"technical.{key}" for key, value in quote["technical"].items() if value is not None)
    for key in sorted(required):
        snippet = quote["evidence"].get(key, "").strip()
        if not snippet or snippet not in raw:
            raise ValueError(f"{quote['supplier']} 的 {key} 缺少可在原文中定位的依据。")
    # Supplier attribution has no normalization requirement.
    if quote["supplier"] not in quote["evidence"]["supplier"]:
        raise ValueError("供应商名称必须保留原文。")


def decimal_text(value: str) -> str | None:
    stripped = value.strip()
    if re.fullmatch(r"(?:\d+|\d{1,3}(?:,\d{3})+)(?:\.\d+)?", stripped):
        return stripped.replace(",", "")
    return None
