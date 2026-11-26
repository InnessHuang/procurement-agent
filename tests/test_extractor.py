import sys
import os
import json

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from dotenv import load_dotenv
load_dotenv()

from tools.extractor import extract_suppliers

# 用一段非表格的混乱文本测试
text = """
甲供应商报价：40台，300dpi，有线网络，单价4800元，运费5000，安装8000，
12天交付，保修3年，验收后付款。
乙供应商：40台，分辨率203dpi，有线，单价4500，运费已包含，安装已包含，
8天交付，保修3年，50%预付。
"""

if __name__ == "__main__":
    try:
        result = extract_suppliers.invoke({"text": text})
    except ValueError as exc:
        sys.exit(str(exc))
    print(json.dumps(result, ensure_ascii=False, indent=2))