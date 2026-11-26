from decimal import Decimal, ROUND_HALF_UP

from langchain_core.tools import tool

from tools.quotes import decimal_text

FEES = {"shipping": "运输费", "installation": "安装费", "service_fee": "服务费", "other_fees": "其他费用"}
FREE = {"免费", "赠送", "免收", "无费用", "无其他费用"}
INCLUDED = {"已包含", "包含", "已含", "已包含在单价中", "含在单价中"}


def number(value):
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float, Decimal)):
        amount = Decimal(str(value))
        return amount if amount.is_finite() and amount >= 0 else None
    parsed = decimal_text(value) if isinstance(value, str) else None
    return Decimal(parsed) if parsed is not None else None


def fee_detail(value):
    if value is None or isinstance(value, str) and not value.strip():
        return {"state": "missing", "amount": None, "raw": value}
    if isinstance(value, str):
        value = value.strip()
    if isinstance(value, str) and value in FREE:
        state, amount = "free", Decimal(0)
    elif isinstance(value, str) and value in INCLUDED:
        state, amount = "included", Decimal(0)
    elif value == "不适用":
        state, amount = "not_applicable", Decimal(0)
    else:
        amount = number(value)
        state = "quoted" if amount is not None else "unclear"
    return {"state": state, "amount": amount, "raw": value}


def money(value):
    return float(value.quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)) if value is not None else None


def calculate_cost(supplier, currency=None):
    quantity = number(supplier.get("quantity"))
    price = number(supplier.get("unit_price"))
    equipment = price * quantity if price is not None and quantity and quantity == int(quantity) else None
    fees = {key: fee_detail(supplier.get(key)) for key in FEES}
    parts = {"equipment": equipment, **{key: fee["amount"] for key, fee in fees.items()}}
    gaps = [key for key, amount in parts.items() if amount is None]
    actual_currency = supplier.get("currency")
    if currency and actual_currency != currency:
        gaps.append("currency")
    known = [amount for amount in parts.values() if amount is not None]
    subtotal = sum(known, Decimal(0)) if known else None
    total = subtotal if not gaps else None
    return {
        "supplier": supplier.get("supplier"),
        "currency": actual_currency,
        **{key: money(amount) for key, amount in parts.items()},
        "fees": {key: {**fee, "amount": money(fee["amount"])} for key, fee in fees.items()},
        "known_subtotal": money(subtotal), "total_cost": money(total),
        "unit_cost": money(total / quantity) if total is not None else None,
        "missing_components": gaps,
    }


@tool
def calculate_total_cost(suppliers: list, currency: str | None = None, budget: float | None = None) -> list:
    """计算报价 TCO、已知小计、单位成本、同币种成本排名、差额及预算偏差。"""
    costs = [calculate_cost(supplier, currency) for supplier in suppliers]
    for cost in costs:
        cost.update(cost_rank=None, difference_from_lowest=None, budget_delta=None)
    currencies = {cost["currency"] for cost in costs if cost["currency"]}
    for code in currencies:
        comparable = sorted((cost for cost in costs if cost["currency"] == code and cost["total_cost"] is not None),
                            key=lambda cost: cost["total_cost"])
        for rank, cost in enumerate(comparable, 1):
            total = number(cost["total_cost"])
            cost["cost_rank"] = rank
            cost["difference_from_lowest"] = money(total - number(comparable[0]["total_cost"]))
            if currency == code and budget is not None:
                cost["budget_delta"] = money(total - number(budget))
    return costs
