from langchain_core.tools import tool


def _check_one(supplier: dict, req: dict) -> dict:
    """检查单个供应商是否满足硬性要求。

    返回三种状态：
    - qualified: 全部满足
    - rejected: 明确不满足
    - uncertain: 信息缺失，无法判断
    """
    hard_fails = []    # 明确不满足
    uncertain = []     # 信息缺失

    # 分辨率
    if supplier.get("resolution_dpi") is None:
        uncertain.append("未提供分辨率，无法判断")
    elif supplier["resolution_dpi"] < req["resolution_dpi_min"]:
        hard_fails.append(
            f"分辨率 {supplier['resolution_dpi']} dpi < {req['resolution_dpi_min']} dpi"
        )

    # 网络
    if supplier.get("network") is None:
        uncertain.append("未提供网络类型，无法判断")
    else:
        net = supplier["network"]
        if not (req["network"] in net or net in req["network"]):
            hard_fails.append(f"网络为 {net}，不满足{req['network']}")

    # 数量
    if supplier.get("quantity") is None:
        uncertain.append("未提供数量，无法判断")
    elif supplier["quantity"] != req["quantity"]:
        hard_fails.append(f"数量 {supplier['quantity']} 不等于 {req['quantity']}")

    # 交付
    if supplier.get("delivery_days") is None:
        uncertain.append("未提供交付周期，无法判断")
    elif supplier["delivery_days"] > req["delivery_days_max"]:
        hard_fails.append(
            f"交付 {supplier['delivery_days']} 个工作日 > {req['delivery_days_max']} 个工作日"
        )

    # 保修
    if supplier.get("warranty_years") is None:
        uncertain.append("未提供保修年限，无法判断")
    elif supplier["warranty_years"] < req["warranty_years_min"]:
        hard_fails.append(
            f"保修 {supplier['warranty_years']} 年 < {req['warranty_years_min']} 年"
        )

    # 安装
    if req["installation_required"] and supplier.get("installation") is None:
        uncertain.append("未提供安装调试信息，无法判断")

    # 培训
    if req["training_required"] and not supplier.get("training"):
        uncertain.append("未提供培训信息，无法判断")

    # 判断状态
    if hard_fails:
        status = "rejected"
    elif uncertain:
        status = "uncertain"
    else:
        status = "qualified"

    return {
        "supplier": supplier.get("supplier"),
        "status": status,
        "qualified": status == "qualified",
        "hard_fails": hard_fails,
        "uncertain": uncertain,
        "reasons": hard_fails + uncertain,
    }


@tool
def check_hard_requirements(suppliers: list, requirements: dict) -> list:
    """检查每个供应商是否满足硬性规格要求。

    Args:
        suppliers: 供应商报价列表
        requirements: 采购硬性要求

    Returns:
        每个供应商的合格状态和不合规原因
    """
    req = requirements["hard"]
    return [_check_one(s, req) for s in suppliers]