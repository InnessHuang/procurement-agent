from langchain_core.tools import tool


def _to_number(value):
    """把 '已包含' / '免费' / None 统一成 0，数字原样返回。"""
    if value is None:
        return 0
    if isinstance(value, (int, float)):
        return value
    if isinstance(value, str):
        v = value.strip()
        if v in ("已包含", "免费", "包含", "赠送", ""):
            return 0
        # 尝试提取数字
        import re
        nums = re.findall(r"\d+(?:\.\d+)?", v)
        if nums:
            return float(nums[0])
    return 0


@tool
def calculate_total_cost(suppliers: list) -> list:
    """计算每个供应商的总成本。

    总成本 = 设备单价 × 数量 + 运费 + 安装调试 + 强制服务费

    Args:
        suppliers: 供应商报价列表

    Returns:
        每个供应商的成本明细和总成本
    """
    results = []

    for s in suppliers:
        unit_price = _to_number(s.get("unit_price"))
        quantity = _to_number(s.get("quantity"))
        shipping = _to_number(s.get("shipping"))
        installation = _to_number(s.get("installation"))
        service_fee = _to_number(s.get("service_fee"))

        equipment = unit_price * quantity
        total = equipment + shipping + installation + service_fee

        results.append({
            "supplier": s.get("supplier"),
            "equipment": equipment,
            "shipping": shipping,
            "installation": installation,
            "service_fee": service_fee,
            "total_cost": total,
        })

    return results