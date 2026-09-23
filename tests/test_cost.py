import json
import sys
import os

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from tools.cost import calculate_total_cost

with open("data/quotes.json", encoding="utf-8") as f:
    quotes = json.load(f)

result = calculate_total_cost.invoke({"suppliers": quotes})

for r in result:
    print(f"{r['supplier']}: 总成本 {r['total_cost']:,.0f} 元 "
          f"(设备 {r['equipment']:,.0f} + 运费 {r['shipping']:,.0f} "
          f"+ 安装 {r['installation']:,.0f} + 服务费 {r['service_fee']:,.0f})")