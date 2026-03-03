import streamlit as st
import uuid
from langchain_core.messages import HumanMessage
from langgrapg_backend import workflow

st.set_page_config(page_title="Multi-Agent AI", page_icon="🤖")

st.title("🤖 Multi-Agent AI Chat System")

# 🔹 Session Setup
if "thread_id" not in st.session_state:
    st.session_state.thread_id = str(uuid.uuid4())

if "message_history" not in st.session_state:
    st.session_state.message_history = []

CONFIG = {"configurable": {"thread_id": st.session_state.thread_id}}

# 🔹 Sidebar Features
st.sidebar.header("⚙ Controls")

show_steps = st.sidebar.toggle("Show Agent Steps", value=True)

if st.sidebar.button("🗑 Clear Chat"):
    st.session_state.message_history = []
    st.session_state.thread_id = str(uuid.uuid4())
    st.rerun()


# 🔹 Display History
for msg in st.session_state.message_history:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])


# 🔹 Chat Input
user_input = st.chat_input("Type your message...")

if user_input:

    st.session_state.message_history.append(
        {"role": "user", "content": user_input}
    )

    with st.chat_message("user"):
        st.markdown(user_input)

    response = workflow.invoke(
        {"message": [HumanMessage(content=user_input)]},
        config=CONFIG
    )

    final_messages = response["message"]

    for msg in final_messages:
        content = msg.content

        # Hide router steps if toggle off
        if not show_steps and "[Router" in content:
            continue

        st.session_state.message_history.append(
            {"role": "assistant", "content": content}
        )

        with st.chat_message("assistant"):
            st.markdown(content)