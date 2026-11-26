import re

from langchain_core.tools import tool

from tools.cost import fee_detail, number
from tools.quotes import LABELS

NEGATIVE = {"无", "否", "不提供", "未提供", "不含", "不支持", "无培训", "无安装", "不提供培训", "不提供安装"}


def installation_available(supplier):
    explicit = supplier.get("installation_provided")
    if isinstance(explicit, bool):
        return explicit
    raw = supplier.get("installation")
    if isinstance(raw, str) and raw.strip() in NEGATIVE:
        return False
    fee = fee_detail(raw)
    if fee["state"] in {"included", "free"} or fee["amount"] and fee["amount"] > 0:
        return True
    return None


def training_available(supplier):
    sessions = number(supplier.get("training_sessions"))
    if sessions is not None:
        return sessions >= 1
    raw = supplier.get("training")
    if isinstance(raw, str) and raw.strip() in NEGATIVE or raw is False:
        return False
    if raw is True:
        return True
    if isinstance(raw, str):
        import re
        count = re.search(r"(\d+)\s*场", raw)
        if count:
            return int(count[1]) >= 1
    return None


def legacy_rules(requirements):
    hard = requirements.get("hard", {})
    fields = {
        "resolution_dpi_min": ("resolution_dpi", ">="), "network": ("network", "="),
        "quantity": ("quantity", "="), "delivery_days_max": ("delivery_days", "<="),
        "warranty_years_min": ("warranty_years", ">="),
    }
    rules = [{"field": field, "op": op, "value": hard[key]}
             for key, (field, op) in fields.items() if hard.get(key) is not None]
    for key, field in [("installation_required", "installation_provided"), ("training_required", "training")]:
        if hard.get(key):
            rules.append({"field": field, "op": "=", "value": True})
    return rules


def comparable_technical(field, actual, target):
    if field == "technical.load_kg" and isinstance(actual, str):
        match = re.fullmatch(r"(\d+(?:\.\d+)?)\s*(?:kg|千克|公斤)", actual.strip(), re.I)
        if match:
            actual = match[1]
    aliases = {
        "technical.backrest": {"mesh": "网布", "leather": "皮质"},
        "technical.lumbar": {"adjustable": "可调", "fixed": "固定"},
    }.get(field, {})
    if aliases:
        def canonical(value):
            if isinstance(value, str):
                return aliases.get(value.strip().casefold(), value)
            return value
        return canonical(actual), canonical(target)
    return actual, target


def evaluate_rule(actual, target, op):
    if actual is None or isinstance(actual, str) and actual.strip().casefold() in {
        "", "未知", "待定", "面议", "待确认", "待核实", "未提供", "不明确", "n/a",
    }:
        return None
    if isinstance(target, bool):
        return actual is target if isinstance(actual, bool) else None
    if op in {">=", "<="} and number(target) is not None:
        actual_number = number(actual)
        if actual_number is None:
            return None
        return actual_number >= number(target) if op == ">=" else actual_number <= number(target)
    if op in {">=", "<="}:
        from datetime import date
        try:
            pair = date.fromisoformat(str(actual)), date.fromisoformat(str(target))
        except ValueError:
            return None
        return pair[0] >= pair[1] if op == ">=" else pair[0] <= pair[1]
    if op == "=":
        if isinstance(target, (int, float)):
            return number(actual) == number(target) if number(actual) is not None else None
        return str(actual).strip().casefold() == str(target).strip().casefold()
    if op == "contains":
        # Membership in a quoted list of certifications or capabilities.
        import re
        return str(target).casefold() in {item.strip().casefold() for item in re.split(r"[,，;；、/]", str(actual))}
    raise ValueError(f"不支持的比较符：{op}")


@tool
def check_hard_requirements(suppliers: list, requirements: dict, cost_results: list | None = None) -> list:
    """执行项目结构化硬约束，返回合格、淘汰、待核实和逐项依据。"""
    rules = requirements.get("rules", legacy_rules(requirements))
    results = []
    for index, supplier in enumerate(suppliers):
        details = []
        for rule in rules:
            field, target, op = rule["field"], rule["value"], rule["op"]
            if field == "installation_provided":
                actual = installation_available(supplier)
            elif field == "training" and isinstance(target, bool):
                actual = training_available(supplier)
            elif field == "total_cost":
                actual = cost_results[index]["total_cost"] if cost_results else None
            elif field.startswith("technical."):
                actual = supplier.get("technical", {}).get(field.removeprefix("technical."))
            else:
                actual = supplier.get(field)
            compared_actual, compared_target = comparable_technical(field, actual, target)
            passed = evaluate_rule(compared_actual, compared_target, op)
            label = LABELS.get(field, "总成本" if field == "total_cost" else field.removeprefix("technical."))
            reason = f"{label}要求 {op} {target}，报价值 {actual if actual is not None else '待核实'}"
            evidence_field = "installation" if field == "installation_provided" and supplier.get(field) is None else field
            original = supplier.get("evidence", {}).get(evidence_field)
            edit_key = "technical" if field.startswith("technical.") else evidence_field
            edits = supplier.get("manual_edits", {}).get(edit_key, [])
            evidence = f"人工修订：{edits[-1]['basis']}" if edits else original
            details.append({"field": field, "actual": actual, "target": target, "op": op,
                            "passed": passed, "reason": reason, "evidence": evidence, "original_evidence": original})
        fails = [item["reason"] for item in details if item["passed"] is False]
        uncertain = [item["reason"] for item in details if item["passed"] is None]
        status = "rejected" if fails else "uncertain" if uncertain else "qualified"
        results.append({"supplier": supplier.get("supplier"), "status": status, "qualified": status == "qualified",
                        "hard_fails": fails, "uncertain": uncertain, "reasons": fails + uncertain, "details": details})
    return results
