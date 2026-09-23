import json
import sys
import os

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from tools.checker import check_hard_requirements
from tools.cost import calculate_total_cost
from tools.hidden import analyze_hidden_costs
from tools.recommend import recommend_supplier

with open("data/requirements.json", encoding="utf-8") as f:
    req = json.load(f)

with open("data/quotes.json", encoding="utf-8") as f:
    quotes = json.load(f)

check_results = check_hard_requirements.invoke({"suppliers": quotes, "requirements": req})
cost_results = calculate_total_cost.invoke({"suppliers": quotes})
hidden_results = analyze_hidden_costs.invoke({"suppliers": quotes})

result = recommend_supplier.invoke({
    "suppliers": quotes,
    "requirements": req,
    "check_results": check_results,
    "cost_results": cost_results,
    "hidden_results": hidden_results,
})

print("=" * 50)
print(f"推荐供应商：{result['recommended_supplier']}")
print(f"推荐理由：{result['recommendation_reason']}")
print("=" * 50)

print("\n候选供应商排名：")
for e in result["eligible_suppliers"]:
    tag = "合格" if e["qualified"] else "待定（建议人工复核）"
    print(f"  #{e['rank']} {e['supplier']} [{tag}] | 总成本 {e['total_cost']:,.0f} | "
          f"交付 {e['delivery_days']}天 | 付款 {e['payment']} | 风险 {e['risk_count']}项")
    if e.get("uncertain_reason"):
        print(f"       无法判断：{e['uncertain_reason']}")

print("\n淘汰供应商：")
for e in result["rejected_suppliers"]:
    print(f"  {e['supplier']} | {e['reject_reason']}")