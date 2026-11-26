"""Streamlit controls for file import, separated from procurement decisions."""
import pandas as pd
import streamlit as st

from tools.imports import (
    column_labels, document_records, excel_records, field_coverage, file_entry,
    import_csv, read_document, read_excel, store_attempt, suggest_mapping,
)
from tools.quotes import LABELS, validate_quote

LANGUAGES = {"chi_sim+eng": "简体中文 + 英文", "chi_sim": "简体中文", "eng": "英文"}


def originals():
    return st.session_state.import_files


def accept_records(upload, records, add_quotes):
    if records:
        add_quotes(records)
        upload["status"] = "已生成报价，待人工确认"
        st.success(f"{upload['name']}：新增 {len(records)} 份报价，请人工确认。")


def new_uploads(files):
    for item in files:
        entry = file_entry(item.name, item.getvalue())
        if entry["id"] in originals():
            st.warning(f"{entry['name']} 已在导入记录中。")
            continue
        originals()[entry["id"]] = entry
        yield entry


def upload_panel(kind, extensions, label, button, add_quotes):
    project_id = (st.session_state.get("project") or {}).get("project_id")
    files = st.file_uploader(label, type=extensions, accept_multiple_files=True, key=f"upload_{project_id}_{kind}")
    language = None
    if kind in {"PDF", "图片"}:
        language = st.selectbox(f"{kind} OCR 语言", list(LANGUAGES), format_func=LANGUAGES.get)
    if st.button(button, disabled=not files):
        with st.spinner(f"正在读取 {kind} 文件"):
            for entry in new_uploads(files):
                if kind == "CSV":
                    records = store_attempt(entry, lambda: import_csv(entry), "待确认")
                    accept_records(entry, records, add_quotes)
                elif kind == "Excel":
                    sheets = store_attempt(entry, lambda: read_excel(entry), "待选择工作表和字段映射")
                    if sheets:
                        entry.update(sheets=sheets, imported_sheets=set())
                else:
                    entry["language"] = language
                    store_attempt(entry, lambda: read_document(entry, language), "文本已提取")
    if kind == "Excel":
        excel_panel(add_quotes)
    elif kind in {"PDF", "图片"}:
        document_panel(kind, language, add_quotes)


def select_file(entries, label):
    names = {entry["id"]: entry["name"] for entry in entries}
    if not names:
        return None
    key = st.selectbox(label, list(names), format_func=names.get)
    return originals()[key]


def excel_panel(add_quotes):
    upload = select_file([item for item in originals().values() if item.get("sheets")], "选择 Excel 文件")
    if not upload:
        return
    key = upload["id"]
    sheets = {sheet.name: sheet for sheet in upload["sheets"]}
    name = st.selectbox("工作表", list(sheets), key=f"sheet_{key}")
    sheet = sheets[name]
    if len(sheet.rows) < 2 or not any(sheet.rows):
        st.warning("工作表没有有效表头或数据行。请选择其他工作表。")
        return
    if name in upload["imported_sheets"]:
        st.info("该工作表已导入。可选择同一文件的其他工作表。")
        return
    header_row = st.number_input("表头行号", min_value=1, max_value=len(sheet.rows) - 1,
                                 value=min(sheet.header_row, len(sheet.rows) - 1), key=f"header_{key}_{name}")
    headers = sheet.rows[header_row - 1]
    labels = column_labels(headers)
    suggestions = suggest_mapping(headers)
    st.caption("核对表头和字段。标为「保留原列」的列会随原文保存，并显示在确认页。")
    st.dataframe(pd.DataFrame(sheet.rows[header_row:header_row + 4], columns=labels).map(
        lambda cell: "" if cell is None else str(cell)), hide_index=True, width="stretch")
    unmapped = "保留原列"
    options = [unmapped] + list(LABELS)
    widget_key = f"{key}_{name}_{header_row}"
    with st.form(f"mapping_{widget_key}"):
        edited = st.data_editor(pd.DataFrame({"原始列": labels, "报价字段": [
            suggestions[index] or unmapped for index in range(len(labels))]}), key=f"mapping_data_{widget_key}",
            hide_index=True, width="stretch", disabled=["原始列"],
            column_config={"报价字段": st.column_config.SelectboxColumn(
                "报价字段", options=options, format_func=lambda field: f"{LABELS[field]} · {field}"
                if field in LABELS else unmapped)})
        submit = st.form_submit_button("按映射导入工作表", type="primary")
    if submit:
        mapping = {index: value if value in LABELS else None
                   for index, value in enumerate(edited["报价字段"])}
        records = store_attempt(upload, lambda: excel_records(upload, sheet, header_row, mapping), "待确认")
        if records:
            upload["imported_sheets"].add(name)
            accept_records(upload, records, add_quotes)


def document_panel(kind, language, add_quotes):
    upload = select_file([item for item in originals().values() if item["format"] == kind],
                         f"选择 {kind} 预览文件")
    if not upload:
        return
    file_id = upload["id"]
    download_file(upload, f"preview_{file_id}")
    if kind == "图片" and upload["pages"]:
        st.image(upload["data"], caption=upload["name"], width=340)
    if upload.get("language") != language or upload["error"]:
        if st.button("用当前语言重新提取", key=f"retry_{file_id}"):
            upload["language"] = language
            store_attempt(upload, lambda: read_document(upload, language), "文本已提取")
    for page in upload["pages"]:
        mode = "OCR" if page.ocr else "原生提取"
        with st.expander(f"第 {page.number} 页 · {mode}", expanded=len(upload["pages"]) == 1):
            if page.error:
                st.warning(page.error)
            if page.text:
                st.code(page.text, language=None, wrap_lines=True)
            for index, table in enumerate(page.tables, 1):
                st.caption(f"原生表格 {index}")
                st.dataframe(pd.DataFrame(table), hide_index=True, width="stretch")
    if any(page.ocr for page in upload["pages"]):
        st.caption("OCR 文字可能读错数字或错列。请对照原件，在报价确认表中修正。")
    ready = bool(upload["pages"]) and not any(page.error for page in upload["pages"])
    if st.button("用 DeepSeek 结构化报价", key=f"structure_{file_id}",
                 disabled=not ready or upload.get("structured", False)):
        with st.spinner("正在按文件原文和页码提取报价字段"):
            records = store_attempt(upload, lambda: document_records(upload), "待确认")
            if records:
                upload["structured"] = True
                accept_records(upload, records, add_quotes)
    with st.expander("从原件人工录入报价"):
        st.caption("可从原件录入一份或多份报价。这里只建立草稿，请在下方补齐字段、填写依据后确认。")
        with st.form(f"manual_{file_id}", clear_on_submit=True):
            supplier = st.text_input("原件上的供应商名称")
            page_numbers = [page.number for page in upload["pages"]]
            page_number = st.selectbox("来源页", page_numbers) if page_numbers else None
            submitted = st.form_submit_button("建立人工报价草稿")
        if submitted:
            try:
                quote = validate_quote({"supplier": supplier.strip()})
                page = next((page for page in upload["pages"] if page.number == page_number), None)
                record = {"quote": quote, "file_id": file_id,
                          "source": f"{upload['name']} · 人工录入" + (f" · 第 {page.number} 页" if page else ""),
                          "raw": page.raw if page else "", "ocr": page.ocr if page else False,
                          "pages": [page.number] if page else [],
                          "edits": {"supplier": [{"previous": None, "value": quote["supplier"],
                                                 "basis": "用户从原始文件录入"}]}}
                add_quotes([record])
                if upload["status"] != "解析失败" and not upload["error"]:
                    upload["status"] = "已生成报价，待人工确认"
                st.success("已建立待确认报价。")
            except ValueError:
                st.error("请录入原件上的供应商名称。")


def download_file(upload, key):
    st.download_button("下载原始文件", upload["data"], file_name=upload["name"], mime=upload["mime"], key=key)


def import_summary(records):
    if not originals():
        return
    st.subheader("文件导入记录")
    rows = []
    for key, upload in originals().items():
        related = [record for record in records if record.get("file_id") == key]
        completeness, pending = field_coverage(related)
        status = upload["status"]
        if related and all(record.get("confirmed") for record in related) and not upload["error"]:
            status = "已确认当前报价"
        rows.append({"文件名称": upload["name"], "类型": upload["format"], "解析状态": status,
                     "供应商": len({record["quote"]["supplier"] for record in related}),
                     "字段完整度": f"{completeness:.0%}" if completeness is not None else "—",
                     "待核实字段": pending, "解析失败原因": upload["error"] or "—"})
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
    st.caption("完整度按标准报价字段统计。待核实数含空字段及金额未定字段，部分空字段可能不适用当前采购。")
    with st.expander("下载导入原件"):
        upload = select_file(list(originals().values()), "原始文件")
        if upload:
            download_file(upload, "archive_original")
