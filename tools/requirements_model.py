"""Validated procurement requirements and their source evidence."""
from datetime import date
from typing import Annotated, Literal
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field, model_validator

from tools.quotes import LABELS
from tools.recommend import DEFAULT_WEIGHTS

Text = Annotated[str, Field(min_length=1)]
Quantity = Annotated[int, Field(gt=0, le=1_000_000_000)]
Days = Annotated[int, Field(ge=0, le=1_000_000)]
Amount = Annotated[float, Field(ge=0, le=1_000_000_000_000, allow_inf_nan=False)]
Currency = Annotated[str, Field(pattern=r"^[A-Z]{3}$")]
Weight = Annotated[int, Field(ge=0, le=100)]
Category = Literal["硬性要求", "商务偏好", "参考信息", "待确认"]
RULE_FIELDS = {
    "backrest": ("technical.backrest", "="), "lumbar": ("technical.lumbar", "="),
    "load_kg": ("technical.load_kg", ">="),
    "delivery_days": ("delivery_days", "<="), "delivery_date": ("delivery_date", "<="),
    "warranty_years": ("warranty_years", ">="), "budget": ("total_cost", "<="),
}


class RequirementFields(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    name: Text | None = None
    material: Text | None = None
    material_category: Text | None = None
    quantity: Quantity | None = None
    unit: Text | None = None
    currency: Currency | None = None
    budget: Amount | None = None
    department: Text | None = None
    request_date: date | None = None
    product_type: Text | None = None
    technical_requirements: Text | None = None
    backrest: Text | None = None
    lumbar: Text | None = None
    load_kg: Amount | None = None
    minimum_performance: Text | None = None
    technical_certification: Text | None = None
    technical_constraints: Text | None = None
    quality_requirements: Text | None = None
    quality_certification: Text | None = None
    warranty_years: Amount | None = None
    inspection_requirements: Text | None = None
    delivery_date: date | None = None
    delivery_days: Days | None = None
    delivery_location: Text | None = None
    split_delivery: bool | None = None
    payment_preference: Text | None = None
    payment_days: Days | None = None
    after_sales: Text | None = None
    budget_constraint: Text | None = None
    hard_constraints: Text | None = None
    negotiable_conditions: Text | None = None
    evaluation_dimensions: Text | None = None


class RequirementEvidence(BaseModel):
    model_config = ConfigDict(extra="forbid")

    field: str
    value: str | int | float | bool
    original: Text
    file_id: str
    filename: str
    location: str
    ocr: bool = False
    category: Category = "参考信息"
    classification_source: str | None = None


class ProcurementRule(BaseModel):
    field: str
    op: Literal["=", ">=", "<=", "contains"]
    value: str | int | float | bool

    @model_validator(mode="after")
    def supported_field(self):
        if self.field not in LABELS and self.field != "total_cost" and not (
            self.field.startswith("technical.") and self.field.removeprefix("technical.").strip()
        ):
            raise ValueError(f"不支持的采购规则字段：{self.field}")
        return self


class ProcurementRequirement(RequirementFields):
    """A confirmed project, directly compatible with the current analysis engine."""
    project_id: str = Field(default_factory=lambda: uuid4().hex)
    name: Text
    material: Text
    quantity: Quantity
    currency: Currency
    rules: list[ProcurementRule] = Field(default_factory=list)
    weights: dict[str, Weight] = Field(default_factory=lambda: dict(DEFAULT_WEIGHTS))
    classifications: dict[str, Category] = Field(default_factory=dict)
    evidence: list[RequirementEvidence] = Field(default_factory=list)
    corrections: dict[str, dict] = Field(default_factory=dict)
    source_ids: list[str] = Field(default_factory=list)
    source_text: dict[str, list[dict]] = Field(default_factory=dict)
    rule_review: list[dict] = Field(default_factory=list)

    @model_validator(mode="after")
    def valid_decision_settings(self):
        if set(self.weights) != set(DEFAULT_WEIGHTS) or not sum(self.weights.values()):
            raise ValueError("请为现有五个评价维度设置权重，至少一个维度权重大于零。")
        return self


SECTIONS = {
    "基础信息": {"name": "项目名称", "material": "物料名称", "material_category": "物料类别",
                 "quantity": "采购数量", "unit": "计量单位", "currency": "币种", "budget": "预算金额",
                 "department": "需求部门", "request_date": "需求日期"},
    "技术规格": {"product_type": "产品型号或类型", "technical_requirements": "核心技术参数",
                 "backrest": "靠背材质", "lumbar": "腰托类型", "load_kg": "最低承重（kg）",
                 "minimum_performance": "最低性能要求", "technical_certification": "技术认证要求",
                 "technical_constraints": "其他技术约束"},
    "质量要求": {"quality_requirements": "质量标准", "quality_certification": "质量认证要求",
                 "warranty_years": "保修期限（年）", "inspection_requirements": "检验要求"},
    "交付要求": {"delivery_date": "最晚交付日期", "delivery_days": "最晚交付周期（工作日）",
                 "delivery_location": "交付地点", "split_delivery": "是否接受分批交付"},
    "商务要求": {"payment_preference": "付款方式偏好", "payment_days": "付款周期（天）",
                 "after_sales": "售后服务要求", "budget_constraint": "预算约束"},
    "采购决策设置": {"hard_constraints": "硬性约束原文", "negotiable_conditions": "可协商条件",
                     "evaluation_dimensions": "评价维度"},
}
FIELDS = {key: label for fields in SECTIONS.values() for key, label in fields.items()}
WEIGHT_FIELDS = dict(zip((f"weight_{key}" for key in DEFAULT_WEIGHTS),
                         ("价格权重", "交付权重", "质量权重", "商务权重", "风险权重")))
ALL_FIELDS = {**FIELDS, **WEIGHT_FIELDS}
CATEGORIES = ("参考信息", "商务偏好", "硬性要求", "待确认")


def core_rules(values):
    return [{"field": key, "op": "=", "value": values[key]} for key in ("material", "quantity")]


def build_requirement(values, **settings):
    return ProcurementRequirement.model_validate({**values, **settings}).model_dump(mode="json")


def to_rule_value(field, op, raw):
    from tools.cost import number

    raw = raw.strip()
    if field == "delivery_date":
        if op not in ("<=", ">=", "="):
            raise ValueError("交付日期支持 <=、>= 或 =。")
        return date.fromisoformat(raw).isoformat()
    if field == "installation_provided":
        if op != "=" or raw not in {"是", "否", "true", "false"}:
            raise ValueError("提供安装使用 =，值填写是或否。")
        return raw in {"是", "true"}
    numeric_fields = {"quantity", "ram_gb", "storage_gb", "resolution_dpi", "training_sessions",
                      "warranty_years", "delivery_days", "total_cost"}
    if field in numeric_fields or op in {">=", "<="}:
        parsed = number(raw)
        if parsed is None or op == "contains":
            raise ValueError(f"{field} 需要非负数字和数值比较符。")
        return float(parsed)
    return raw


def extra_rules(rows, reserved=()):
    rules = []
    for row in rows:
        field, op, raw = (row.get(key) for key in ("field", "op", "value"))
        if not all(isinstance(item, str) and item.strip() for item in (field, op, raw)):
            raise ValueError("请完整填写规则的字段、比较符和值。")
        field = field.strip()
        if field in {"quantity", "material"}:
            raise ValueError("物料和数量由项目基础字段生成。")
        if (field, op) in reserved:
            raise ValueError("已在上方设置此筛选条件，请删除重复规则。")
        rules.append(ProcurementRule(field=field, op=op, value=to_rule_value(field, op, raw)).model_dump())
    return rules



def build_screening_rules(values, categories, added_rules, reserved=()):
    """Compile only the rules explicitly selected for hard screening."""
    rules = core_rules(values)
    applied = []
    for field, category in categories.items():
        if category != "硬性要求":
            continue
        if field not in RULE_FIELDS:
            raise ValueError(f"「{FIELDS.get(field, field)}」尚不能直接生成硬性规则。"
                             "请在补充规则表填写结构化条件，并将原说明设为参考信息。")
        if values.get(field) is None:
            raise ValueError(f"请填写硬性要求「{FIELDS[field]}」的值。")
        quote_field, op = RULE_FIELDS[field]
        value = values[field]
        if quote_field == "technical.load_kg":
            from tools.cost import number
            if number(value) is None:
                raise ValueError("最低承重须按 kg 填写有效数字。")
        rules.append(ProcurementRule(field=quote_field, op=op, value=value).model_dump())
        applied.append((quote_field, op))
    return rules + extra_rules(added_rules, reserved=set(reserved) | set(applied))


def project_for_analysis(project):
    """Limit the analysis input to confirmed decisions and applicable preferences."""
    context = {key: value for key, value in project.items()
               if key not in {"source_text", "source_ids", "evidence", "corrections", "rule_review"}}
    categories = project.get("classifications", {})
    if categories.get("payment_preference", "商务偏好") != "商务偏好":
        context["payment_preference"] = None
    if categories.get("budget") == "待确认":
        context["budget"] = None
    return context
