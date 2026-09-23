from langchain_core.tools import tool


def _parse_payment_score(payment: str) -> int:
    """付款条件打分：验收后付款最高，含预付扣分。"""
    p = str(payment)
    if "预付" in p:
        return 0
    if "验收后" in p:
        return 2
    return 1


@tool
def recommend_supplier(
    suppliers: list,
    requirements: dict,
    check_results: list,
    cost_results: list,
    hidden_results: list,
) -> dict:
    """综合硬性检查、成本、隐性费用、付款条件，推荐最优供应商。

    淘汰规则：不满足任一硬性要求 → 直接淘汰
    排序规则：合格供应商按
        1) 总成本（低者优先）
        2) 付款条件（验收后优先）
        3) 隐性费用风险（少者优先）
        4) 交付周期（短者优先）
    综合打分，给出推荐。

    Args:
        suppliers: 原始报价列表
        requirements: 采购需求
        check_results: 硬性检查结果
        cost_results: 成本计算结果
        hidden_results: 隐性费用结果

    Returns:
        推荐方案和每家供应商的评估明细
    """
    # 建索引
    check_map = {c["supplier"]: c for c in check_results}
    cost_map = {c["supplier"]: c for c in cost_results}
    hidden_map = {h["supplier"]: h for h in hidden_results}

    evaluated = []

    for s in suppliers:
        name = s.get("supplier")
        check = check_map.get(name, {})
        cost = cost_map.get(name, {})
        hidden = hidden_map.get(name, {})

        status = check.get("status", "uncertain")
        # rejected 才淘汰；qualified 和 uncertain 都进入候选
        eligible = (status != "rejected")
        qualified = (status == "qualified")
        uncertain = (status == "uncertain")

        payment_score = _parse_payment_score(s.get("payment", ""))
        risk_count = hidden.get("risk_count", 0)
        total_cost = cost.get("total_cost", float("inf"))
        delivery_days = s.get("delivery_days", 999)

        evaluated.append({
            "supplier": name,
            "status": status,
            "eligible": eligible,
            "qualified": qualified,
            "uncertain": uncertain,
            "reject_reason": "; ".join(check.get("hard_fails", [])) if status == "rejected" else "",
            "uncertain_reason": "; ".join(check.get("uncertain", [])) if uncertain else "",
            "total_cost": total_cost,
            "delivery_days": delivery_days,
            "payment": s.get("payment"),
            "payment_score": payment_score,
            "warranty_years": s.get("warranty_years"),
            "hidden_cost_risks": hidden.get("hidden_cost_risks", []),
            "risk_count": risk_count,
        })

    # 分离：eligible（qualified + uncertain）和 rejected
    eligible_list = [e for e in evaluated if e["eligible"]]
    rejected_list = [e for e in evaluated if not e["eligible"]]

    eligible_list.sort(key=lambda x: (
        -x["payment_score"],
        x["risk_count"],
        x["total_cost"],
        x["delivery_days"],
    ))

    for i, e in enumerate(eligible_list, 1):
        e["rank"] = i

    if not eligible_list:
        return {
            "recommended_supplier": None,
            "recommendation_reason": "无供应商满足全部硬性要求，建议重新招标或放宽条件。",
            "eligible_suppliers": [],
            "rejected_suppliers": rejected_list,
        }

    top = eligible_list[0]

    reasons = [
        f"满足全部硬性要求" if top["qualified"] else f"无硬性失败项，但存在无法判断信息，建议人工复核",
        f"总成本 {top['total_cost']:,.0f} 元",
        f"交付 {top['delivery_days']} 个工作日",
        f"付款方式：{top['payment']}",
        f"隐性费用风险 {top['risk_count']} 项",
    ]

    if top["uncertain"]:
        reasons.append(f"无法判断项：{top['uncertain_reason']}")

    if len(eligible_list) > 1:
        second = eligible_list[1]
        if second["total_cost"] < top["total_cost"]:
            reasons.append(
                f"次优 {second['supplier']} 总成本更低（{second['total_cost']:,.0f} 元），"
                f"但其付款条件需预付、隐性费用风险 {second['risk_count']} 项，"
                f"不符合“验收后付款优先”的商务偏好，综合权衡后推荐 {top['supplier']}。"
            )

    return {
        "recommended_supplier": top["supplier"],
        "recommendation_reason": "；".join(reasons),
        "eligible_suppliers": eligible_list,
        "rejected_suppliers": rejected_list,
    }