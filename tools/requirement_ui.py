"""Requirement draft review and confirmation controls."""
import pandas as pd
import streamlit as st

from tools.import_ui import LANGUAGES, download_file
from tools.imports import store_attempt
from tools.recommend import DEFAULT_WEIGHTS
from tools.requirement_imports import (
    DEFAULT_CATEGORY, RULE_FIELDS, confirm_requirement, extract_with_ai, grouped_files, merge_facts,
    draft_rules, read_requirement, requirement_file, rule_candidates, suggested_categories,
)
from tools.requirements_model import (
    ALL_FIELDS, CATEGORIES, SECTIONS, WEIGHT_FIELDS,
)

def rule_editor(rows, key):
    return st.data_editor(pd.DataFrame(rows, columns=["field", "op", "value"]),
                          key=key, num_rows="dynamic", hide_index=True, width="stretch",
                          column_config={
                              "field": st.column_config.TextColumn("字段", required=True),
                              "op": st.column_config.SelectboxColumn("比较", options=[">=", "<=", "=", "contains"],
                                                                    required=True),
                              "value": st.column_config.TextColumn("要求值", required=True),
                          }).to_dict("records")


def show_rule_preview(rules, values, categories, missing=(), candidates=None):
    with st.expander("硬性规则预览", expanded=True):
        if rules:
            rows = rules if candidates is None else [
                {**item, "evidence": "；".join(dict.fromkeys(
                    f"{fact['filename']} · {fact['location']}" +
                    (f"（分类依据：{fact['classification_source']}）" if fact.get("classification_source") else "")
                    for fact in item["evidence"]))}
                for item in candidates
            ]
            labels = {"field": "字段", "op": "比较", "value": "目标值", "category": "类型",
                      "source_text": "原文", "evidence": "来源"}
            st.dataframe(pd.DataFrame(rows).rename(columns=labels).astype({"目标值": str}),
                         hide_index=True, width="stretch")
        else:
            st.caption("请点击「预览硬性规则」，核对本次表单的生效清单。")
        pending = [ALL_FIELDS.get(field, field) for field in missing]
        pending.extend(ALL_FIELDS[field] for field, category in categories.items()
                       if category == "待确认" and field not in missing)
        if pending:
            st.caption("缺失或待核实：" + "、".join(dict.fromkeys(pending)))
        active = {rule["field"] for rule in rules}
        descriptions = {"technical_requirements", "hard_constraints", "quality_requirements",
                        "technical_constraints", "minimum_performance"} if candidates is None else set()
        unmapped = [ALL_FIELDS[field] for field, value in values.items()
                    if value and field in ALL_FIELDS
                    and (field in descriptions or field in RULE_FIELDS and RULE_FIELDS[field][0] not in active)]
        if unmapped:
            st.caption("尚未转化为硬性规则：" + "、".join(unmapped))


def show_requirement_import(create_project):
    files = st.session_state.requirement_files
    st.caption("上传需求书或技术附件。带字段标签的文件可离线读取，自由文本可用 DeepSeek 补充提取。")
    uploads = st.file_uploader("上传采购需求文件", type=["txt", "csv", "xlsx", "pdf", "png", "jpg", "jpeg"],
                               accept_multiple_files=True, key="requirement_upload")
    language = st.selectbox("需求 OCR 语言", list(LANGUAGES), format_func=LANGUAGES.get)
    retry = st.button("读取采购需求文件", disabled=not uploads)
    upload_ids = tuple(item.file_id for item in uploads)
    if uploads and (retry or upload_ids != st.session_state.get("requirement_upload_ids")):
        st.session_state.requirement_upload_ids = upload_ids
        batch = []
        with st.spinner("正在提取采购需求文件内容"):
            for item in uploads:
                upload = requirement_file(item.name, item.getvalue())
                entry = files.setdefault(upload["id"], upload)
                store_attempt(entry, lambda: read_requirement(entry, language), "已读取")
                if not entry["error"]:
                    entry["status"] = "已读取，待人工确认"
                batch.append(entry["id"])
        st.session_state.requirement_batch = list(dict.fromkeys(batch))
    batch = [files[key] for key in st.session_state.requirement_batch]
    if not batch:
        return
    st.dataframe(pd.DataFrame([{"文件": upload["name"], "格式": upload["format"], "状态": upload["status"],
                               "已提取事实": len(upload["evidence"]), "问题": upload["error"] or "—"}
                              for upload in batch]), hide_index=True, width="stretch")
    parsed = [upload for upload in batch if upload["segments"]]
    if st.button("用 DeepSeek 补充提取需求", disabled=not parsed):
        with st.spinner("正在逐个提取文件中的事实和原文证据"):
            for upload in parsed:
                try:
                    facts, issues = extract_with_ai(upload)
                    for fact in facts:
                        if fact not in upload["evidence"]:
                            upload["evidence"].append(fact)
                    for issue in issues:
                        if issue not in upload["issues"]:
                            upload["issues"].append(issue)
                    upload.pop("ai_error", None)
                except ValueError as exc:
                    upload["ai_error"] = str(exc)
    show_sources(batch)
    modes = ["合并为同一个项目", "每份文件分别建立项目"]
    mode = st.radio("文件与项目关系", modes, horizontal=True,
                    index=modes.index(st.session_state.get("requirement_mode", modes[0])),
                    key="requirement_mode_widget")
    st.session_state.requirement_mode = mode
    groups = grouped_files(batch, mode == modes[0])
    options = {tuple(upload["id"] for upload in group): " + ".join(upload["name"] for upload in group)
               for group in groups}
    group_ids = st.selectbox("待确认项目草稿", list(options), format_func=options.get)
    group = [files[key] for key in group_ids]
    identifier = "_".join(group_ids)
    if identifier in st.session_state.requirement_created:
        st.success("此草稿已创建正式采购项目。可从侧边栏切换项目。")
        return
    review_group(group, identifier, create_project)


def show_sources(batch):
    for upload in batch:
        with st.expander(f"原件及证据 · {upload['name']}"):
            download_file(upload, f"requirement_original_{upload['id']}")
            if upload["error"]:
                st.warning(upload["error"])
            if upload.get("ai_error"):
                st.warning(upload["ai_error"])
            for issue in upload["issues"]:
                st.warning(issue)
            if upload["evidence"]:
                rows = [{"字段": ALL_FIELDS[fact["field"]], "原始内容": fact["original"], "规范值": str(fact["value"]),
                         "位置": fact["location"], "建议分类": fact["category"]} for fact in upload["evidence"]]
                st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
            if upload["segments"]:
                location = st.selectbox("查看提取文本位置", range(len(upload["segments"])),
                                        format_func=lambda index, segments=upload["segments"]: segments[index].location,
                                        key=f"requirement_source_{upload['id']}")
                st.code(upload["segments"][location].text, language=None, wrap_lines=True)


def review_group(group, identifier, create_project):
    facts = merge_facts(group)
    conflicts = {field: values for field, values in facts.items() if len(values) > 1}
    st.subheader("检查并确认采购需求草稿")
    defaults = suggested_categories(facts)
    pending = [item for upload in group for item in upload.get("rule_review", [])]
    review_rows = [{"字段": item["field"] or "未识别", "类型": item["category"], "候选值": str(item["value"]),
                    "原文": item["source_text"],
                    "位置": f"{item['evidence']['filename']} · {item['evidence']['location']}"}
                   for item in pending]
    review_rows.extend({"字段": ALL_FIELDS[field], "类型": fact["category"], "候选值": str(fact["value"]), "原文": fact["original"],
                        "位置": f"{fact['filename']} · {fact['location']}"}
                       for field, values in facts.items() for items in values.values() for fact in items
                       if fact["category"] in {"商务偏好", "待确认"})
    if review_rows:
        with st.expander("未识别的要求、待确认条件和普通偏好", expanded=True):
            st.dataframe(pd.DataFrame(review_rows).drop_duplicates(), hide_index=True, width="stretch")
    if any(item["blocking"] for item in pending):
        st.warning("有明确硬性要求未转成规则。请核对原件并补充明确规则及修订依据。")
    missing = [ALL_FIELDS[field] for field in ALL_FIELDS if field not in facts]
    if missing:
        st.caption("原件未提取到：" + "、".join(missing))
    if conflicts:
        st.warning(f"发现 {len(conflicts)} 项字段冲突。请选择其中一个来源值，或填写核实后的值并记录依据。")
        for field, choices in conflicts.items():
            for value, sources in choices.items():
                positions = "、".join(f"{fact['filename']} · {fact['location']}" for fact in sources)
                st.write(f"{ALL_FIELDS[field]}：{value} · {positions}")
    if any(upload["error"] for upload in group):
        st.warning("此草稿包含读取失败的文件。请下载原件核对并补录缺少的要求，再确认。")
    if any(segment.ocr for upload in group for segment in upload["segments"]):
        st.caption("草稿含 OCR 来源，请逐项对照原件，尤其是数字和单位。")
    st.caption("项目名称、物料、数量和项目币种必须由用户确认。空白的选填信息将保留为空。")
    # New evidence updates only this form; it cannot overwrite a confirmed project.
    evidence_size = sum(len(upload["evidence"]) for upload in group)
    form_key = f"{identifier}_{evidence_size}"
    with st.form(f"requirement_review_{form_key}"):
        picked = {}
        typed = {}
        sections = {**SECTIONS, "评价权重": WEIGHT_FIELDS}
        for section, fields in sections.items():
            with st.expander(section, expanded=section == "基础信息" or any(field in facts for field in fields)):
                columns = st.columns(3)
                for index, (field, label) in enumerate(fields.items()):
                    column = columns[index % len(columns)]
                    choices = facts.get(field, {})
                    initial = next(iter(choices)) if len(choices) == 1 else None
                    if field in conflicts:
                        picked[field] = column.selectbox(f"{label} · 冲突来源", list(choices), index=None,
                                                        placeholder="请选择来源值", format_func=str)
                    placeholder = f"默认设置 {DEFAULT_WEIGHTS[field[7:]]}" if field in WEIGHT_FIELDS else None
                    typed[field] = column.text_input(label, value="" if initial is None else str(initial),
                                                     placeholder=placeholder)
        st.subheader("采购规则分类")
        st.caption("明确的硬性条件已自动选中。请核对原文和规则预览。待确认项可人工分类，"
                   "普通偏好默认不参与筛选。物料和数量随项目基础字段参与筛选。")
        review_fields = [field for field in ALL_FIELDS if field in (facts.keys() | RULE_FIELDS.keys())
                         and field not in {"name", "material", "quantity", "currency"} and field not in WEIGHT_FIELDS]
        category_columns = st.columns(3)
        categories = {
            field: category_columns[index % 3].selectbox(
                ALL_FIELDS[field], CATEGORIES,
                index=CATEGORIES.index(defaults.get(field, DEFAULT_CATEGORY.get(field, "参考信息"))),
                key=f"requirement_category_{form_key}_{field}")
            for index, field in enumerate(review_fields)
        }
        st.caption("补充规则字段示例：ram_gb、storage_gb、certifications。自定义字段用 technical.字段名。")
        added_rules = rule_editor([], f"requirement_extra_{form_key}")
        basis = st.text_input("人工修订依据", help="修改来源值、补录字段或解决冲突时请填写。")
        reviewed = st.checkbox("我已核对原件、冲突和规则分类")
        previewed = st.form_submit_button("预览硬性规则")
        submitted = st.form_submit_button("确认并创建采购项目", type="primary")
    missing_rules = [field for field in RULE_FIELDS if not typed.get(field) and picked.get(field) is None
                     and (field in conflicts or categories.get(field) == "硬性要求"
                          or field in {"backrest", "lumbar", "load_kg", "delivery_days", "warranty_years"})]
    project = None
    if submitted or previewed:
        try:
            if submitted and not reviewed:
                raise ValueError("请先核对原件、冲突和规则分类。")
            if submitted:
                for field, selection in categories.items():
                    has_hard = field in RULE_FIELDS and any(
                        fact["category"] == "硬性要求"
                        for sources in facts.get(field, {}).values() for fact in sources
                    )
                    if has_hard and selection == "待确认":
                        raise ValueError(f"请先确认硬性条件「{ALL_FIELDS[field]}」的分类。")
                    if has_hard and selection != "硬性要求" and not basis.strip():
                        raise ValueError(f"调整「{ALL_FIELDS[field]}」的硬性分类时请填写人工修订依据。")
            project = confirm_requirement(group, facts, typed, picked, categories, added_rules, basis)
            if submitted:
                create_project(project)
                st.session_state.requirement_created[identifier] = project["project_id"]
                st.rerun()
        except ValueError as exc:
            st.error(str(exc))
    rules = project["rules"] if project else draft_rules(facts, categories)
    show_rule_preview(rules, typed, categories, missing_rules, rule_candidates(facts, rules))
