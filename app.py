import json
from datetime import date
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

from main import analyze_project, ask_agent
from tools.cost import FEES, number
from tools.extractor import extract_suppliers
from tools.quotes import LABELS, csv_quotes, validate_quote
from tools.recommend import DEFAULT_WEIGHTS, DIMENSIONS

DATA = Path(__file__).resolve().parent / "data"
STATUS = {"qualified": "合格", "rejected": "淘汰", "uncertain": "待核实"}
FEE_STATE = {"missing": "缺失", "unclear": "待核实", "included": "已包含",
             "free": "免费", "quoted": "明确报价", "not_applicable": "不适用"}
PAGES = ("工作台", "采购需求", "报价导入与确认", "成本与评价", "AI 决策助手")

st.set_page_config(page_title="Procurement Intelligence Agent", page_icon="📊", layout="wide")
st.markdown("""
<style>
[data-testid="stSidebar"] {border-right: 1px solid #8093ae38}
[data-testid="stMetric"] {border: 1px solid #8093ae38; border-radius: 12px; padding: 14px 16px}
.block-container {padding-top: 2.2rem; max-width: 1320px}
</style>
""", unsafe_allow_html=True)
for key, default in {"project": None, "records": [], "messages": [], "demo": False, "revision": 0}.items():
    st.session_state.setdefault(key, default)


def go_to(page):
    st.session_state.page = page


def reset_analysis():
    st.session_state.messages = []


def load_demo():
    st.session_state.project = json.loads((DATA / "demo_project.json").read_text(encoding="utf-8"))
    st.session_state.records = [
        {**record, "confirmed": True}
        for record in csv_quotes((DATA / "demo_quotes.csv").read_text(encoding="utf-8"), "模拟案例 CSV")
    ]
    st.session_state.demo = True
    st.session_state.revision += 1
    reset_analysis()
    go_to("工作台")


def new_project():
    st.session_state.project = None
    st.session_state.records = []
    st.session_state.demo = False
    st.session_state.revision += 1
    reset_analysis()
    go_to("采购需求")


def display_money(value):
    return "待核实" if value is None else f"{value:,.2f}"


def to_rule_value(field, op, raw):
    raw = raw.strip()
    if not raw:
        raise ValueError(f"{field} 缺少约束值。")
    if field == "delivery_date":
        if op not in ("<=", ">=", "="):
            raise ValueError("交付日期支持 <=、>= 或 =。")
        return date.fromisoformat(raw).isoformat()
    if field == "installation_provided":
        if op != "=" or raw not in {"是", "否", "true", "false"}:
            raise ValueError("提供安装使用 =，值填写是或否。")
        return raw in {"是", "true"}
    numeric_fields = {"quantity", "ram_gb", "storage_gb", "resolution_dpi", "training_sessions",
                      "warranty_years", "delivery_days", "total_cost"}
    if field in numeric_fields or op in {">=", "<="}:
        parsed = number(raw)
        if parsed is None or op == "contains":
            raise ValueError(f"{field} 需要非负数字和数值比较符。")
        return float(parsed)
    return raw


def project_form(project):
    current = project or {}
    revision = st.session_state.revision
    working_rules = [{"field": r["field"], "op": r["op"],
                      "value": ("是" if r["value"] else "否") if isinstance(r["value"], bool) else str(r["value"])}
                     for r in current.get("rules", []) if r["field"] not in {"quantity", "material"}
                     and (r["field"], r["op"]) not in {("delivery_days", "<="), ("delivery_date", "<=")}]
    limits = {(rule["field"], rule["op"]): rule["value"] for rule in current.get("rules", [])}
    cap_days = limits.get(("delivery_days", "<="))
    cap_date = limits.get(("delivery_date", "<="))
    with st.form(f"project_{revision}"):
        a, b = st.columns(2)
        name = a.text_input("项目名称", value=current.get("name", ""))
        material = b.text_input("物料名称", value=current.get("material", ""))
        a, b, c = st.columns(3)
        quantity = a.number_input("采购数量", min_value=1, max_value=1_000_000_000, value=current.get("quantity", 50))
        budget = b.number_input("预算（可空）", min_value=0.0, max_value=1_000_000_000_000.0,
                                value=float(current["budget"]) if current.get("budget") is not None else None)
        currency = c.selectbox("项目币种", ["CNY", "USD", "EUR", "JPY", "GBP"],
                               index=["CNY", "USD", "EUR", "JPY", "GBP"].index(current.get("currency", "CNY")))
        a, b = st.columns(2)
        deadline_days = a.number_input("最晚交付周期（工作日，可空）", min_value=0,
                                       value=int(cap_days) if cap_days is not None else None)
        deadline_date = b.date_input("最晚交付日期（可空）", value=date.fromisoformat(cap_date) if cap_date else None)
        a, b = st.columns(2)
        technical = a.text_area("技术规格说明", value=current.get("technical_requirements", ""))
        quality = b.text_area("质量要求说明", value=current.get("quality_requirements", ""))
        payment = st.text_input("商务偏好 · 付款", value=current.get("payment_preference", "验收后付款"))
        st.subheader("硬性约束")
        st.caption("数量和物料名称自动加入筛选。预算默认用于预警。可添加 total_cost <= 预算作为硬约束。技术和质量说明可在下表录为可计算规则。")
        st.caption("常用字段：ram_gb、storage_gb、delivery_days（工作日）、delivery_date（YYYY-MM-DD）、warranty_years、certifications、installation_provided、training_sessions。自定义字段使用 technical.字段名。")
        edited = st.data_editor(pd.DataFrame(working_rules, columns=["field", "op", "value"]),
                                num_rows="dynamic", hide_index=True, width="stretch",
                                column_config={"field": st.column_config.TextColumn("字段", required=True),
                                               "op": st.column_config.SelectboxColumn("比较", options=[">=", "<=", "=", "contains"], required=True),
                                               "value": st.column_config.TextColumn("要求值", required=True)})
        st.subheader("评分权重")
        weights = {key: column.number_input(label, min_value=0, max_value=100,
                                            value=current.get("weights", DEFAULT_WEIGHTS)[key])
                   for (key, label), column in zip(DIMENSIONS.items(), st.columns(5))}
        submitted = st.form_submit_button("保存采购需求", type="primary")
    if submitted:
        try:
            if not name.strip() or not material.strip() or not sum(weights.values()):
                raise ValueError("请填写项目名称、物料名称，并启用至少一个评分维度。")
            rules = [{"field": "material", "op": "=", "value": material.strip()},
                     {"field": "quantity", "op": "=", "value": quantity}]
            if deadline_days is not None:
                rules.append({"field": "delivery_days", "op": "<=", "value": deadline_days})
            if deadline_date is not None:
                rules.append({"field": "delivery_date", "op": "<=", "value": deadline_date.isoformat()})
            for row in edited.to_dict("records"):
                field, op, raw = row["field"], row["op"], row["value"]
                if not all(isinstance(v, str) and v.strip() for v in (field, op, raw)):
                    raise ValueError("请完整填写规则的字段、比较符和值。")
                field = field.strip()
                if field in {"quantity", "material"} or not (field in LABELS or field == "total_cost"
                                                             or field.startswith("technical.") and len(field) > 10):
                    raise ValueError(f"不可添加字段：{field}")
                value = to_rule_value(field, op, raw)
                if (field, op) in {("delivery_days", "<="), ("delivery_date", "<=")}:
                    raise ValueError("请在表格上方填写最晚交付周期或日期。")
                rules.append({"field": field, "op": op, "value": value})
            st.session_state.project = {"name": name.strip(), "material": material.strip(), "quantity": quantity,
                                        "budget": budget, "currency": currency, "technical_requirements": technical,
                                        "quality_requirements": quality, "payment_preference": payment,
                                        "rules": rules, "weights": weights}
            reset_analysis()
            st.success("采购需求已保存，分析会按最新需求更新。")
        except ValueError as exc:
            st.error(str(exc))


def add_quotes(records):
    st.session_state.records.extend({**record, "confirmed": False} for record in records)
    st.session_state.revision += 1
    reset_analysis()


def quote_editor():
    st.subheader("导入报价")
    text_tab, csv_tab = st.tabs(["报价文本 · DeepSeek", "CSV 文件"])
    with text_tab:
        raw = st.text_area("报价原文", height=160)
        if st.button("提取报价"):
            try:
                with st.spinner("DeepSeek 正在提取报价字段和证据"):
                    extracted = extract_suppliers.invoke({"text": raw})
                add_quotes([{"quote": quote, "source": "粘贴文本", "raw": raw, "edits": {}}
                            for quote in extracted])
                st.success(f"已提取 {len(extracted)} 份报价，请确认。")
            except ValueError as exc:
                st.error(str(exc))
    with csv_tab:
        st.caption("使用模板字段。空单元格保留为缺失，金额填写整个报价的费用总额。")
        st.download_button("下载模拟案例 CSV", (DATA / "demo_quotes.csv").read_bytes(),
                           "demo_quotes.csv", "text/csv")
        upload = st.file_uploader("选择报价 CSV", type="csv")
        if st.button("导入 CSV", disabled=upload is None):
            try:
                batch = csv_quotes(upload.getvalue().decode("utf-8-sig"), upload.name)
                add_quotes(batch)
                st.success(f"已导入 {len(batch)} 份报价，请确认。")
            except (ValueError, UnicodeError) as exc:
                st.error(f"导入失败：{exc}")
    records = st.session_state.records
    st.subheader("确认报价")
    if notice := st.session_state.pop("quote_notice", None):
        st.success(notice)
    if not records:
        st.info("导入后即可检查原文、字段和依据。")
        return
    if st.button("确认全部当前报价"):
        for record in records:
            record["confirmed"] = True
        reset_analysis()
        st.success(f"已确认 {len(records)} 份报价。")
    names = tuple(record["quote"]["supplier"] for record in records)
    index = st.selectbox("选择报价", range(len(records)), format_func=lambda i: f"#{i + 1} {names[i]}")
    record = records[index]
    st.caption("已确认" if record.get("confirmed") else "待确认")
    quote = record["quote"]
    with st.expander(f"原始报价 · {record['source']}"):
        st.code(record["raw"], language=None)
        if "original" in record:
            st.download_button("下载原始 CSV", record["original"], "original_quotes.csv", "text/csv")
    with st.expander("字段证据与人工修订", expanded=True):
        rows = [{"字段": LABELS.get(field, field), "原文证据": evidence}
                for field, evidence in quote["evidence"].items()]
        if rows:
            st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
        if record["edits"]:
            st.json(record["edits"])
    with st.form(f"quote_{st.session_state.revision}_{index}"):
        columns = st.columns(3)
        values = {}
        for i, (field, label) in enumerate(LABELS.items()):
            value = quote.get(field)
            values[field] = columns[i % 3].text_input(label, value="" if value is None else str(value),
                                                     key=f"value_{st.session_state.revision}_{index}_{field}")
        technical = st.text_area("自定义技术字段 JSON", value=json.dumps(quote["technical"], ensure_ascii=False))
        correction = st.text_input("人工修订依据（字段发生变化时必填）")
        submitted = st.form_submit_button("保存并确认报价", type="primary")
    if submitted:
        try:
            updated = validate_quote({**values, "technical": json.loads(technical), "evidence": quote["evidence"]})
            changed = [key for key in updated if updated[key] != quote[key]]
            if changed and not correction.strip():
                raise ValueError("请填写人工修订依据。")
            for key in changed:
                record["edits"].setdefault(key, []).append(
                    {"previous": quote[key], "value": updated[key], "basis": correction.strip()})
            record["quote"] = updated
            record["confirmed"] = True
            reset_analysis()
            st.success("报价已确认。")
        except ValueError as exc:
            st.error(str(exc))


def risk_rows(result, suppliers):
    rows = []
    for index, (risk, check, evaluation, cost, quote) in enumerate(
            zip(result["risks"], result["checks"], result["evaluation"]["evaluations"], result["costs"], suppliers), 1):
        issues = [(item["field"], item["issue"], item["needs_verification"]) for item in risk["hidden_cost_risks"]]
        issues.extend((LABELS.get(item["field"], item["field"]), item["reason"], True)
                      for item in check["details"] if item["passed"] is None)
        issues.extend((label, "缺少评分依据", True) for label in evaluation["unscored_dimensions"])
        if cost["budget_delta"] is not None and cost["budget_delta"] > 0:
            issues.append(("预算", f"完整 TCO 超预算 {cost['budget_delta']:,.2f}", False))
        rows.extend({"报价": f"#{index} {quote['supplier']}", "事项": item, "说明": issue,
                     "待核实": pending} for item, issue, pending in issues)
    return rows


def overview(project, records, suppliers, result):
    if not project:
        st.info("先创建采购需求，或从侧边栏载入笔记本采购模拟案例。")
        st.button("创建采购项目", on_click=go_to, args=("采购需求",), type="primary")
        return
    checks = result["checks"]
    risks = risk_rows(result, suppliers)
    statuses = {}
    for check in checks:
        statuses.setdefault(check["supplier"], set()).add(check["status"])
    counts = (("供应商数量", len({r["quote"]["supplier"] for r in records})), ("已导入报价", len(records)),
              ("合格供应商", sum("qualified" in states for states in statuses.values())),
              ("淘汰供应商", sum(states == {"rejected"} for states in statuses.values())),
              ("待核实事项", sum(row["待核实"] for row in risks)))
    for column, (label, value) in zip(st.columns(len(counts)), counts):
        column.metric(label, value)
    st.caption(f"已确认 {len(suppliers)} / {len(records)} 份报价。供应商可有多份报价，筛选按单份报价执行。")
    if len(records) != len(suppliers):
        st.button("前往确认报价", on_click=go_to, args=("报价导入与确认",))
    st.subheader("推荐供应商")
    recommendation = result["evaluation"]
    st.markdown(recommendation["recommendation_reason"])
    st.subheader("主要采购风险")
    if risks:
        st.dataframe(pd.DataFrame(risks), hide_index=True, width="stretch")
    else:
        st.info("当前已确认报价暂无风险事项。" if suppliers else "确认报价后生成风险事项。")


def decision_view(project, suppliers, result):
    if not suppliers:
        st.info("请先导入并确认报价。")
        return
    costs, checks, evaluation = result["costs"], result["checks"], result["evaluation"]
    if evaluation["recommended_supplier"]:
        st.success(evaluation["recommendation_reason"])
    else:
        st.info(evaluation["recommendation_reason"])
    st.subheader("供应商对比")
    currency = project["currency"]
    rows, chart_rows, matrix = [], [], []
    for index, (quote, cost, check, item) in enumerate(zip(suppliers, costs, checks, evaluation["evaluations"])):
        label = f"#{index + 1} {quote['supplier']}"
        total = cost["total_cost"]
        rows.append({"报价": label, "筛选": STATUS[check["status"]], "报价币种": cost["currency"] or "待核实",
                     f"TCO ({currency})": display_money(total), "单位成本": display_money(cost["unit_cost"]),
                     "已知小计（报价币种）": display_money(cost["known_subtotal"]),
                     "成本排名": cost["cost_rank"], "较最低完整报价差额": display_money(cost["difference_from_lowest"]),
                     "综合得分": item["score"], "综合名次": item.get("rank")})
        if cost["currency"] == currency:
            for field, part in {"equipment": "采购金额", **FEES}.items():
                if cost[field] is not None:
                    chart_rows.append({"报价": label, "费用": part, "金额": cost[field]})
        matrix.append({"报价": label, "筛选": STATUS[check["status"]], **{
            f"{name} ({evaluation['weights'][key]})": item["dimensions"].get(key, {}).get("score")
            for key, name in DIMENSIONS.items()}, "综合得分": item["score"], "历史绩效": item["historical_performance"]})
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
    st.subheader(f"成本构成 · {currency}")
    st.caption("图表仅显示同币种的已知费用。存在缺项的报价只展示可核实的成本构成。")
    if chart_rows:
        chart = alt.Chart(pd.DataFrame(chart_rows)).mark_bar().encode(
            x=alt.X("金额:Q", title=f"金额 ({currency})"),
            y=alt.Y("报价:N", sort=None), color=alt.Color("费用:N"),
            tooltip=["报价:N", "费用:N", alt.Tooltip("金额:Q", format=",.2f")])
        st.altair_chart(chart, width="stretch")
    st.subheader("供应商评价矩阵")
    st.caption("列名括号内为权重。评分维度缺失显示为空。")
    st.dataframe(pd.DataFrame(matrix), hide_index=True, width="stretch")
    for quote, cost, check, item in zip(suppliers, costs, checks, evaluation["evaluations"]):
        with st.expander(f"#{item['quote_index'] + 1} {quote['supplier']} · 筛选、费用状态和评分依据"):
            for rule in check["details"]:
                decision = {True: "满足", False: "不满足", None: "待核实"}[rule["passed"]]
                st.write(f"**{decision}** · {rule['reason']}" + (f" · {rule['evidence']}" if rule["evidence"] else ""))
            st.dataframe(pd.DataFrame([{"费用": FEES[key], "状态": FEE_STATE[fee["state"]],
                                       "金额": display_money(fee["amount"]), "原报价": str(fee["raw"]) if fee["raw"] is not None else ""}
                                      for key, fee in cost["fees"].items()]), hide_index=True, width="stretch")
            for key, dimension in item["dimensions"].items():
                st.write(f"**{DIMENSIONS[key]}** · {dimension['basis']}")


def ai_view(project, suppliers):
    if not suppliers:
        st.info("请先导入并确认报价。")
        return
    st.caption("例如：为什么推荐模拟供应商B？B和C的成本差多少？还有哪些费用需要核实？")
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
            if message.get("tools"):
                st.caption("调用工具 · " + "、".join(message["tools"]))
    if question := st.chat_input("询问当前采购项目"):
        messages = st.session_state.messages
        history = [{key: message[key] for key in ("role", "content")} for message in messages[-8:]]
        user_message = {"role": "user", "content": question}
        with st.chat_message("user"):
            st.markdown(question)
        with st.chat_message("assistant"):
            try:
                with st.spinner("正在查询项目数据"):
                    reply, tools = ask_agent(suppliers, project, [*history, user_message])
                messages.extend([user_message, {"role": "assistant", "content": reply, "tools": tools}])
                st.markdown(reply)
                st.caption("调用工具 · " + "、".join(tools))
            except ValueError as exc:
                st.error(str(exc))
            except Exception as exc:
                st.error(f"AI 请求失败（{type(exc).__name__}）。请检查模型和网络后重试。")


with st.sidebar:
    st.markdown("### Procurement Intelligence")
    page = st.radio("导航", PAGES, key="page", label_visibility="collapsed")
    st.divider()
    if not st.session_state.project and not st.session_state.records:
        st.button("载入模拟案例", on_click=load_demo, width="stretch")
    else:
        with st.expander("替换为模拟案例"):
            st.caption("载入后替换当前会话中的需求、报价和对话。")
            st.button("确认载入模拟案例", on_click=load_demo, width="stretch")
        with st.expander("新建其他采购项目"):
            st.caption("新建项目会清空当前会话中的需求、报价和对话。")
            st.button("确认清空并新建", on_click=new_project, width="stretch")
    st.caption("工作数据保存在当前浏览器会话。")

project = st.session_state.project
records = st.session_state.records
suppliers = [{**r["quote"], "source": r["source"], "manual_edits": r["edits"]}
             for r in records if r.get("confirmed")]
st.title(page)
if project:
    budget = display_money(project["budget"]) if project.get("budget") is not None else "未设"
    st.caption(f"{project['name']} · {project['quantity']} 件 · 预算 {budget} {project['currency']}")
if st.session_state.demo:
    st.info("模拟案例 · 供应商、报价和规格均为面试演示数据。")
if page == "采购需求":
    project_form(project)
elif page == "报价导入与确认":
    quote_editor()
elif not project:
    overview(project, records, suppliers, None)
elif page == "AI 决策助手":
    ai_view(project, suppliers)
else:
    result = analyze_project(suppliers, project)
    if page == "工作台":
        overview(project, records, suppliers, result)
    else:
        decision_view(project, suppliers, result)
