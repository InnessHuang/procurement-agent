import json
import sys
import os

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from tools.hidden import analyze_hidden_costs

with open("data/quotes.json", encoding="utf-8") as f:
    quotes = json.load(f)

result = analyze_hidden_costs.invoke({"suppliers": quotes})

for r in result:
    print(f"\n{r['supplier']}（{r['risk_count']} 项风险）")
    for risk in r["hidden_cost_risks"]:
        print(f"   [{risk['risk_level']}] {risk['field']}: {risk['issue']}")
        print(f"        建议：{risk['suggestion']}")