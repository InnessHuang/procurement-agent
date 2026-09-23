from dotenv import load_dotenv
load_dotenv()

import json
from langchain.agents import create_agent
from langchain_core.tools import tool

from tools.extractor import extract_suppliers
from tools.checker import check_hard_requirements
from tools.cost import calculate_total_cost
from tools.hidden import analyze_hidden_costs
from tools.recommend import recommend_supplier


# 读取采购需求（固定不变）
with open("data/requirements.json", encoding="utf-8") as f:
    REQUIREMENTS = json.load(f)


@tool
def run_full_analysis(quotes_text: str) -> dict:
    """对报价文本执行完整分析：抽取 → 硬性检查 → 成本 → 隐性费用 → 推荐。

    Args:
        quotes_text: 任意格式的报价原文

    Returns:
        完整的分析结果
    """
    # 1. 抽取
    suppliers = extract_suppliers.invoke({"text": quotes_text})

    # 2. 硬性检查
    check_results = check_hard_requirements.invoke({
        "suppliers": suppliers,
        "requirements": REQUIREMENTS,
    })

    # 3. 成本计算
    cost_results = calculate_total_cost.invoke({"suppliers": suppliers})

    # 4. 隐性费用
    hidden_results = analyze_hidden_costs.invoke({"suppliers": suppliers})

    # 5. 推荐
    recommendation = recommend_supplier.invoke({
        "suppliers": suppliers,
        "requirements": REQUIREMENTS,
        "check_results": check_results,
        "cost_results": cost_results,
        "hidden_results": hidden_results,
    })

    return {
        "suppliers_raw": suppliers,
        "check_results": check_results,
        "cost_results": cost_results,
        "hidden_results": hidden_results,
        "recommendation": recommendation,
    }


SYSTEM_PROMPT = """你是采购报价分析助手。用户会给你任意格式的供应商报价文本。

你的职责：
1. 调用 run_full_analysis 工具完成分析，禁止自己计算或判断。
2. 根据工具返回的结果，输出结构化分析报告。

输出必须包含：
- 推荐方案：推荐哪家供应商
- 推荐理由：为什么推荐它
- 合格供应商排名：每家总成本、交付周期、付款条件、隐性费用、风险
- 淘汰供应商：每家被淘汰的具体原因
- 隐性费用：识别出的模糊表述和风险
- 无法判断项：字段缺失或规则未覆盖时，明确说明“无法判断，建议人工复核”

严禁自己编造数字。所有结论必须来自工具返回结果。
"""

agent = create_agent(
    model="openai:deepseek-chat",
    tools=[run_full_analysis],
    system_prompt=SYSTEM_PROMPT,
)


if __name__ == "__main__":
    import sys

    # 支持三种模式：
    # 1. python main.py              → 交互式输入
    # 2. python main.py file.txt     → 从文件读取
    # 3. 直接粘贴文本后输入 END      → 交互式多行

    if len(sys.argv) > 1:
        with open(sys.argv[1], encoding="utf-8") as f:
            text = f.read()
        result = agent.invoke({"messages": [{"role": "user", "content": text}]})
        print(result["messages"][-1].content)
    else:
        print("=" * 60)
        print("采购报价分析助手")
        print("=" * 60)
        print("请粘贴报价文本，输入完成后单独一行输入 END 回车：")
        print("-" * 60)

        lines = []
        while True:
            try:
                line = input()
            except EOFError:
                break
            if line.strip() == "END":
                break
            lines.append(line)

        text = "\n".join(lines).strip()

        if not text:
            print("未输入内容，退出。")
            sys.exit(0)

        print("\n分析中，请稍候...\n")
        result = agent.invoke({"messages": [{"role": "user", "content": text}]})
        print(result["messages"][-1].content)