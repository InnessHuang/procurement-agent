import streamlit as st
from dotenv import load_dotenv
load_dotenv()

from main import agent

st.set_page_config(page_title="采购报价分析助手", layout="wide")
st.title("采购报价分析助手")
st.caption("粘贴任意格式的供应商报价，自动完成硬性淘汰、成本计算、隐性费用识别和推荐。")

if "messages" not in st.session_state:
    st.session_state.messages = []

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

if prompt := st.chat_input("粘贴供应商报价文本..."):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        with st.spinner("分析中..."):
            result = agent.invoke({
                "messages": [{"role": "user", "content": prompt}]
            })
            reply = result["messages"][-1].content
            st.markdown(reply)

    st.session_state.messages.append({"role": "assistant", "content": reply})