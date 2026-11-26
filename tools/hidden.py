from langchain_core.tools import tool

from tools.cost import FEES, fee_detail
from tools.quotes import LABELS


def has_advance(payment):
    return bool(payment and any(term in payment for term in ("预付", "定金", "订金"))
                and not any(term in payment for term in ("无预付", "不预付", "无需预付", "零预付")))


@tool
def analyze_hidden_costs(suppliers: list, currency: str | None = None) -> list:
    """识别缺失、模糊费用及商务风险。明确免费与明确已包含单独标记。"""
    results = []
    for supplier in suppliers:
        risks = []
        for key, label in FEES.items():
            fee = fee_detail(supplier.get(key))
            if fee["state"] not in {"missing", "unclear"}:
                continue
            issue = "未提供费用" if fee["state"] == "missing" else f"金额未确定：{fee['raw']}"
            risks.append({"field": label, "issue": issue, "risk_level": "中",
                          "suggestion": "请确认报价范围和最终金额", "needs_verification": True})
        for key in ("unit_price", "quantity"):
            if supplier.get(key) is None:
                risks.append({"field": LABELS[key], "issue": "缺失，无法计算完整成本", "risk_level": "中",
                              "suggestion": "请供应商补充", "needs_verification": True})
        if currency and supplier.get("currency") != currency:
            risks.append({"field": "币种", "issue": f"未确认可按 {currency} 比价", "risk_level": "中",
                          "suggestion": "请确认报价币种及换算口径", "needs_verification": True})
        payment = supplier.get("payment")
        if not payment or payment.strip() in {"待定", "面议", "待确认", "未知"}:
            risks.append({"field": "付款条件", "issue": "付款条款未明确", "risk_level": "中",
                          "suggestion": "确认付款节点与比例", "needs_verification": True})
        elif has_advance(payment):
            risks.append({"field": "付款条件", "issue": f"含预付：{payment}", "risk_level": "中",
                          "suggestion": "评估现金流和预付款保障", "needs_verification": False})
        results.append({"supplier": supplier.get("supplier"), "hidden_cost_risks": risks, "risk_count": len(risks)})
    return results
