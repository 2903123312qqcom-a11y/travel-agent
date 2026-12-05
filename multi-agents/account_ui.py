"""Login boundary for the Streamlit app."""
import time
import streamlit as st
from auth_manager import AuthManager


def clear_browser_state():
    for key in list(st.session_state):
        del st.session_state[key]


def require_login():
    identity = st.session_state.get("identity")
    if identity and time.time() - st.session_state.get("last_activity", 0) > 12 * 3600:
        clear_browser_state()
        st.rerun()
    if identity:
        st.session_state.last_activity = time.time()
        with st.sidebar:
            st.caption(f"当前账号：{identity['username']}")
            if st.button("退出登录", key="logout", on_click=clear_browser_state):
                st.rerun()
        return identity

    st.title("登录旅行规划助手")
    mode = st.radio("账号操作", ["登录", "注册"], horizontal=True)
    with st.form("account_form", clear_on_submit=True):
        username = st.text_input("用户名", max_chars=32)
        password = st.text_input("密码", type="password", max_chars=128)
        confirmation = st.text_input("确认密码", type="password", max_chars=128) if mode == "注册" else None
        submitted = st.form_submit_button(mode)
    if submitted:
        try:
            auth = AuthManager()
            if mode == "注册":
                if password != confirmation:
                    raise ValueError("两次输入的密码不一致")
                auth.register(username, password)
                st.success("注册成功，请切换到登录")
            else:
                identity = auth.authenticate(username, password)
                if identity:
                    clear_browser_state()
                    st.session_state.identity = identity
                    st.session_state.last_activity = time.time()
                    st.rerun()
                st.error("用户名或密码错误；连续失败 5 次后需等待 60 秒")
        except ValueError as error:
            st.error(str(error))
    st.stop()
