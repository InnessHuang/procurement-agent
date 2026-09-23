import json
import sys
import os

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from tools.checker import check_hard_requirements

with open("data/requirements.json", encoding="utf-8") as f:
    req = json.load(f)

with open("data/quotes.json", encoding="utf-8") as f:
    quotes = json.load(f)

result = check_hard_requirements.invoke({
    "suppliers": quotes,
    "requirements": req
})

for r in result:
    print(r["supplier"], "→", "合格" if r["qualified"] else "淘汰")
    for reason in r["reasons"]:
        print("   -", reason)