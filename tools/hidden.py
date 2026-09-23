from langchain_core.tools import tool

# 模糊表述关键词，命中即视为潜在隐性费用
VAGUE_KEYWORDS = ["已包含", "免费", "赠送", "包含", "面议", "待定", "另计"]


@tool
def analyze_hidden_costs(suppliers: list) -> list:
    """识别报价中的隐性费用风险。

    重点检查：运费、安装调试、强制服务费、培训 等字段是否使用
    '已包含'、'免费'、'赠送' 等模糊表述，或缺失、未明确金额。

    Args:
        suppliers: 供应商报价列表

    Returns:
        每个供应商的隐性费用风险列表
    """
    results = []

    for s in suppliers:
        risks = []

        # 检查各个成本字段
        for field, label in [
            ("shipping", "运费"),
            ("installation", "安装调试"),
            ("service_fee", "强制服务费"),
        ]:
            value = s.get(field)

            if value is None:
                risks.append({
                    "field": label,
                    "issue": "未提供该项信息",
                    "risk_level": "中",
                    "suggestion": f"要求供应商补充{label}的具体金额或明确说明",
                })
            elif isinstance(value, str):
                v = value.strip()
                if any(k in v for k in VAGUE_KEYWORDS):
                    risks.append({
                        "field": label,
                        "issue": f"表述模糊：'{v}'",
                        "risk_level": "中",
                        "suggestion": f"要求供应商书面确认{label}是否完全无后续加价",
                    })

        # 额外风险：付款方式含预付
        payment = s.get("payment", "")
        if "预付" in str(payment):
            risks.append({
                "field": "付款方式",
                "issue": f"含预付款：{payment}",
                "risk_level": "中",
                "suggestion": "评估现金流压力，尽量争取验收后付款",
            })

        results.append({
            "supplier": s.get("supplier"),
            "hidden_cost_risks": risks,
            "risk_count": len(risks),
        })

    return results