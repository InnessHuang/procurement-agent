import re
from math import isfinite

from langchain_core.tools import tool

from tools.hidden import has_advance

DIMENSIONS = {"price": "价格竞争力", "delivery": "交付能力", "quality": "质量保障",
              "terms": "商务条件", "risk": "供应风险"}
DEFAULT_WEIGHTS = dict(zip(DIMENSIONS, (35, 20, 15, 20, 10)))


def score(value, basis):
    return {"score": round(value, 2) if value is not None else None, "basis": basis}


def ratio(best, actual):
    return 100 if actual == best else 100 * best / actual


@tool
def recommend_supplier(suppliers: list, requirements: dict, check_results: list,
                       cost_results: list, hidden_results: list) -> dict:
    """按调整后的权重评价合格报价。仅推荐完整 TCO 且所有启用维度均可评分的报价。"""
    weights = requirements.get("weights", DEFAULT_WEIGHTS)
    if set(weights) != set(DIMENSIONS) or any(not isfinite(w) or w < 0 for w in weights.values()) or not sum(weights.values()):
        raise ValueError("评分权重必须为非负数，且至少有一个维度大于零。")
    if any(len(items) != len(suppliers) for items in (check_results, cost_results, hidden_results)):
        raise ValueError("评估结果必须与报价逐条对应。")
    best_costs = {}
    delivery_cap = next((r["value"] for r in requirements.get("rules", [])
                         if r["field"] == "delivery_days" and r["op"] == "<="), None)
    eligible = [i for i, check in enumerate(check_results) if check["qualified"]]
    delivery = [suppliers[i]["delivery_days"] for i in eligible if suppliers[i].get("delivery_days") is not None]
    warranty = [suppliers[i]["warranty_years"] for i in eligible if suppliers[i].get("warranty_years") is not None]
    fastest = min(delivery, default=None)
    longest = max(warranty, default=None)
    for i in eligible:
        cost = cost_results[i]
        if cost["total_cost"] is not None:
            ccy, amount = cost["currency"], cost["total_cost"]
            best_costs[ccy] = min(best_costs.get(ccy, amount), amount)
    evaluated = []
    preference = requirements.get("payment_preference", "验收后付款")
    for index, (quote, check, cost, risk) in enumerate(zip(suppliers, check_results, cost_results, hidden_results)):
        total, currency = cost["total_cost"], cost["currency"]
        days, years, payment = (quote.get(key) for key in ("delivery_days", "warranty_years", "payment"))
        dimensions = {}
        if check["qualified"]:
            baseline = best_costs.get(currency)
            dimensions["price"] = score(ratio(baseline, total), f"同币种最低合格 TCO {baseline:,.2f} / 本报价 {total:,.2f}") if total is not None else score(None, "TCO 待核实")
            date = quote.get("delivery_date")
            if days is not None:
                value = ratio(fastest, days)
                dimensions["delivery"] = score(value, f"{days} 个工作日，合格报价最快 {fastest} 天" + (f"，要求不超过 {delivery_cap} 天" if delivery_cap is not None else ""))
            elif date and any(r["field"] == "delivery_date" for r in requirements.get("rules", [])):
                dimensions["delivery"] = score(100, f"承诺 {date}，满足交付日期硬约束")
            else:
                dimensions["delivery"] = score(None, "缺少可比较的交付周期")
            dimensions["quality"] = score(100 if longest == 0 else 100 * years / longest,
                                          f"保修 {years} 年，合格报价最长 {longest} 年") if years is not None else score(None, "保修期缺失")
            if not payment or payment.strip() in {"面议", "待定", "待确认", "未知"}:
                dimensions["terms"] = score(None, "付款条款待核实")
            elif not preference:
                dimensions["terms"] = score(100, f"未设付款偏好。原条款：{payment}")
            else:
                match = preference in payment or preference == "验收后付款" and "验收后" in payment
                deferred = re.search(r"验收后\s*(\d+)\s*天", payment) if preference == "验收后付款" else None
                matched_score = 90 + min(10, int(deferred[1]) / 6) if deferred else 90
                term_score = 30 if has_advance(payment) else matched_score if match else 60
                dimensions["terms"] = score(term_score, f"偏好：{preference}。原条款：{payment}")
            dimensions["risk"] = score(max(0, 100 - 20 * risk["risk_count"]),
                                       f"报价风险 {risk['risk_count']} 项，每项扣 20 分。供应商历史绩效暂无数据")
        missing = [DIMENSIONS[key] for key, item in dimensions.items() if weights[key] and item["score"] is None]
        weighted = None
        if dimensions and not missing and total is not None:
            weighted = round(sum(dimensions[key]["score"] * weight for key, weight in weights.items() if weight)
                             / sum(weights.values()), 2)
        evaluated.append({
            "quote_index": index, "supplier": quote["supplier"], "status": check["status"],
            "qualified": check["qualified"], "uncertain": check["status"] == "uncertain",
            "reject_reason": "；".join(check["hard_fails"]), "uncertain_reason": "；".join(check["uncertain"]),
            "total_cost": total, "delivery_days": days, "payment": payment,
            "warranty_years": years, "risk_count": risk["risk_count"], "dimensions": dimensions,
            "score": weighted, "unscored_dimensions": missing, "historical_performance": "暂无数据",
        })
    ranked = sorted((item for item in evaluated if item["score"] is not None),
                    key=lambda item: (-item["score"], item["total_cost"], item["quote_index"]))
    for rank, item in enumerate(ranked, 1):
        item["rank"] = rank
    top = ranked[0] if ranked else None
    reason = "暂无可推荐报价。请核实硬性条件、完整成本和启用的评分维度。"
    if top:
        strengths = "，".join(f"{DIMENSIONS[key]} {item['score']:g} 分"
                             for key, item in top["dimensions"].items() if weights[key])
        reason = (f"{top['supplier']}满足全部硬性要求，完整 TCO {top['total_cost']:,.2f}，"
                  f"加权评分 {top['score']:g} 分，排名第 1。{strengths}。")
    return {"recommended_supplier": top["supplier"] if top else None, "recommendation_reason": reason,
            "eligible_suppliers": ranked, "rejected_suppliers": [r for r in evaluated if r["status"] == "rejected"],
            "evaluations": evaluated, "weights": weights}
