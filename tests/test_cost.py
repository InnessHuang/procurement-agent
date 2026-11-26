import json
import sys
import os

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from tools.cost import calculate_total_cost

with open("data/quotes.json", encoding="utf-8") as f:
    quotes = json.load(f)

result = calculate_total_cost.invoke({"suppliers": quotes})

def money(value):
    return "待核实" if value is None else f"{value:,.0f} 元"


for r in result:
    print(f"{r['supplier']}: TCO {money(r['total_cost'])}，已知小计 {money(r['known_subtotal'])}")
    print(f"  设备 {money(r['equipment'])} + 运费 {money(r['shipping'])}"
          f" + 安装 {money(r['installation'])} + 服务费 {money(r['service_fee'])}"
          f" + 其他费用 {money(r['other_fees'])}")
