from langchain_core.tools import tool
from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage, SystemMessage
import json
import os


EXTRACT_PROMPT = """你是一个报价信息抽取助手。请从用户提供的任意格式文本中，
抽取每个供应商的报价信息，输出 JSON 数组。

每个供应商的字段：
- supplier: 供应商名称（字符串）
- quantity: 数量（数字，没有则 null）
- resolution_dpi: 打印分辨率，单位 dpi（数字，没有则 null）
- network: 网络类型（字符串，如"有线网络"/"无线网络"，没有则 null）
- unit_price: 设备单价，单位元（数字，没有则 null）
- shipping: 运费，单位元（数字；如果是"已包含"/"免费"等模糊表述，原样保留字符串；没有则 null）
- installation: 安装调试费，单位元（数字；模糊表述原样保留；没有则 null）
- service_fee: 强制服务费，单位元（数字；没有则 null）
- training: 培训信息（字符串，没有则 null）
- delivery_days: 交付周期，单位工作日（数字，没有则 null）
- warranty_years: 整机保修年限，单位年（数字，没有则 null）
- payment: 付款方式（字符串，没有则 null）

要求：
1. 只输出 JSON 数组，不要输出任何解释。
2. 数字统一转成数字类型，不要带单位。
3. 如果某字段原文没有提到，填 null，不要猜测。
4. "已包含""免费""赠送"等模糊表述，保留原文，不要转成 0。
5. 如果交付写"两周"，换算成 10 个工作日，并在字段值上体现。
"""


@tool
def extract_suppliers(text: str) -> list:
    """从任意格式的报价文本中抽取供应商结构化信息。

    Args:
        text: 用户提供的报价原文，可以是表格、段落或混乱文本

    Returns:
        供应商结构化报价列表
    """
    llm = ChatOpenAI(
        model="deepseek-chat",
        temperature=0,
        base_url=os.getenv("OPENAI_BASE_URL"),
        api_key=os.getenv("OPENAI_API_KEY"),
    )

    response = llm.invoke([
        SystemMessage(content=EXTRACT_PROMPT),
        HumanMessage(content=text),
    ])

    content = response.content.strip()

    # 去掉可能的 markdown 代码块标记
    if content.startswith("```"):
        content = content.split("```")[1]
        if content.startswith("json"):
            content = content[4:]
        content = content.strip()

    return json.loads(content)