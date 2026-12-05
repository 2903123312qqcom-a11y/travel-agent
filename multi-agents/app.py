"""
智能旅游规划助手 - Streamlit UI (Multi-Agents版本)
基于LangChain + LangGraph的Multi-Agents架构
"""
import streamlit as st
import tempfile
import os
import asyncio
import warnings
import logging
import sys
from typing import List, Dict, Any

# 配置日志来静默MCP客户端的警告
logging.getLogger('mcp').setLevel(logging.ERROR)
logging.getLogger('anyio').setLevel(logging.ERROR)
logging.getLogger('asyncio').setLevel(logging.ERROR)

# suppress warnings
warnings.filterwarnings('ignore', category=DeprecationWarning)
warnings.filterwarnings('ignore', message='.*LangChainDeprecationWarning.*')
warnings.filterwarnings('ignore', category=RuntimeWarning, message='.*async_generator.*')
warnings.filterwarnings('ignore', category=RuntimeWarning, message=".*generator didn't stop.*")
warnings.filterwarnings('ignore', category=RuntimeWarning, message='.*unhandled errors in a TaskGroup.*')
warnings.filterwarnings('ignore', category=RuntimeWarning, message='.*Attempted to exit cancel scope.*')

# 全局异常钩子来静默MCP客户端清理错误
def custom_excepthook(type, value, traceback):
    # 静默MCP SSE客户端的清理错误
    if type.__name__ in ['RuntimeError', 'GeneratorExit', 'BaseExceptionGroup']:
        error_str = str(value)
        if any(keyword in error_str.lower() for keyword in [
            'async_generator', 'generator didn\'t stop', 
            'taskgroup', 'cancel scope', 'sse_client'
        ]):
            return
    # 其他错误正常打印
    sys.__excepthook__(type, value, traceback)

sys.excepthook = custom_excepthook

# 异步任务异常处理
def handle_task_exception(loop, context):
    exception = context.get('exception')
    if exception:
        error_str = str(exception)
        if any(keyword in error_str.lower() for keyword in [
            'async_generator', 'generator didn\'t stop', 
            'taskgroup', 'cancel scope', 'sse_client'
        ]):
            return
    # 其他异常正常处理
    loop.default_exception_handler(context)
from langchain_community.document_loaders import (
    TextLoader,
    PyPDFLoader,
    CSVLoader,
    DirectoryLoader
)
from langchain_chroma import Chroma
from langchain_text_splitters import (
    RecursiveCharacterTextSplitter,
    CharacterTextSplitter
)
from langchain_community.embeddings import DashScopeEmbeddings
from langchain_core.messages import HumanMessage, AIMessage
from dotenv import load_dotenv

# 设置页面配置（必须是第一个Streamlit命令）
st.set_page_config(
    page_title="🗺️ 智能旅游规划助手 (Multi-Agents)",
    page_icon="🗺️",
    layout="wide"
)

# 加载环境变量
env_path = os.path.join(os.path.dirname(__file__), '.env')
if not os.path.exists(env_path):
    env_path = os.path.join(os.path.dirname(__file__), '..', 'aggentic_RAG', '.env')
load_dotenv(dotenv_path=env_path, override=True)

# 添加项目路径到sys.path
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# 导入Multi-Agents相关模块（提前导入，避免循环依赖）
from graph.workflow import travel_graph
from graph.state import GlobalState
from chat_history_manager import get_chat_history_manager

from account_ui import require_login
from conversation_state import initial_state, restore_conversation, snapshot

identity = require_login()
user_id = identity["user_id"]
chat_manager = get_chat_history_manager()


def initialize_multi_agents_state():
    return initial_state(user_id)


def activate_session(session_id):
    messages, state = restore_conversation(chat_manager, session_id, user_id)
    st.session_state.current_session_id = session_id
    st.session_state.messages = messages
    st.session_state.multi_agents_state = state


if "current_session_id" not in st.session_state:
    last = chat_manager.get_last_session(user_id)
    activate_session(last.session_id if last else chat_manager.create_session(user_id))

st.title("智能旅游规划助手")
with st.sidebar:
    st.header("旅游攻略文档（公共知识库）")
    uploaded_files = st.file_uploader("上传旅游攻略文档", type=["txt", "md", "pdf", "csv"],
                                      accept_multiple_files=True)
    st.caption("导入的攻略供所有账号检索，请只上传可共享资料。")
    st.header("历史会话")
    if st.button("新建对话", width="stretch"):
        session_id = chat_manager.create_session(user_id)
        st.session_state.session_selector = session_id
        activate_session(session_id)
        st.rerun()
    sessions = chat_manager.get_user_sessions(user_id, limit=500)
    options = {item.session_id: f"{item.title} ({item.message_count}条消息)" for item in sessions}
    # Current session may have been removed by another browser tab.
    if st.session_state.current_session_id not in options:
        st.session_state.pop("current_session_id", None)
        st.session_state.pop("session_selector", None)
        st.rerun()
    if st.session_state.get("session_selector") not in options:
        st.session_state.session_selector = st.session_state.current_session_id
    selected = st.selectbox("选择历史对话", list(options), format_func=options.get, key="session_selector")
    if selected != st.session_state.current_session_id:
        activate_session(selected)
        st.rerun()
    with st.form(f"rename_{selected}"):
        title = st.text_input("会话名称", value=next(item.title for item in sessions if item.session_id == selected), max_chars=100)
        if st.form_submit_button("重命名"):
            try:
                chat_manager.update_session_title(selected, title, user_id)
                st.rerun()
            except ValueError as error:
                st.error(str(error))
    confirm_delete = st.checkbox("确认删除当前对话", key=f"confirm_{selected}")
    if st.button("删除当前会话", disabled=not confirm_delete, width="stretch"):
        chat_manager.delete_session(selected, user_id)
        st.session_state.pop("current_session_id", None)
        st.rerun()

# 文档上传现在是可选的
if not uploaded_files:
    st.info("💡 提示：您可以选择上传旅游攻略文档，或直接进行实时查询")

# 上传攻略：导入 Agent 实际使用的持久化知识库
import hashlib
from pathlib import Path

from config.settings import PROJECT_ROOT
from tools.rag_tool import get_rag_instance


def import_uploaded_guides(files):
    rag = get_rag_instance()

    upload_dir = PROJECT_ROOT / "data" / "uploaded_guides"
    upload_dir.mkdir(parents=True, exist_ok=True)

    for uploaded in files:
        filename = Path(uploaded.name).name

        try:
            content = uploaded.getvalue()

            if not content:
                st.warning(f"{filename} 是空文件，已跳过")
                continue

            digest = hashlib.sha256(content).hexdigest()
            saved_path = upload_dir / f"{digest}_{filename}"
            saved_path.write_bytes(content)

            before = rag.get_stats()["total"]

            rag.build_knowledge_base(
                source_path=str(saved_path),
                file_type="auto",
                force_recreate=False,
            )

            after = rag.get_stats()["total"]
            added = after - before

            if added > 0:
                st.success(
                    f"{filename} 导入成功，新增 {added} 个文本块"
                )
            else:
                st.info(
                    f"{filename} 没有新增文本块："
                    "可能已导入，或没有可提取的文字"
                )

        except Exception as exc:
            st.error(f"{filename} 导入失败：{exc}")


if uploaded_files:
    if st.button("导入攻略到知识库"):
        with st.spinner("正在解析文档并建立索引..."):
            try:
                import_uploaded_guides(uploaded_files)
            except Exception as exc:
                st.error(f"知识库初始化失败：{exc}")

# 启用嵌套asyncio支持（安全处理 uvloop）
try:
    import nest_asyncio
    import asyncio
    loop = asyncio.get_event_loop_policy().get_event_loop()
    if 'uvloop' not in str(type(loop)):
        nest_asyncio.apply()
    # 设置异步任务异常处理器
    loop.set_exception_handler(handle_task_exception)
except Exception:
    pass

async def run_multi_agents(user_query: str, state: GlobalState = None) -> GlobalState:
    """
    运行Multi-Agents旅游规划系统 - 按新架构
    
    Args:
        user_query: 用户查询
        state: 可选的已有状态（用于多轮对话）
    
    Returns:
        更新后的状态
    """
    if state is None:
        state = initialize_multi_agents_state()
    
    # 每次新查询开始时：
    # 1. 保留全局对话历史（messages）
    # 2. 重置各子 Agent 的上下文
    state["user_query"] = user_query
    state["messages"].append(HumanMessage(content=user_query))
    state["is_complete"] = False
    state["current_agent"] = None
    state["next_agent"] = None
    
    # Preserve prior facts for feedback; Main clears them for a new travel query.
    state["summarizer_context"] = None
    
    input_message_count = len(state["messages"])
    result = await travel_graph.ainvoke(state)
    
    # 把AI的回复也添加到对话历史中，支持多轮对话
    summarizer_context = result.get("summarizer_context") or {}
    planner_context = result.get("planner_context") or {}
    final_answer = (
        summarizer_context.get("final_summary")
        or (planner_context.get("clarification_question") if result.get("current_agent") == "planner" else None)
    )

    # Main 直接回答时，只读取本轮新增的消息，避免复用旧回复。
    if result.get("is_complete"):
        new_messages = result.get("messages", [])[input_message_count:]
        for msg in reversed(new_messages):
            if isinstance(msg, AIMessage) or getattr(msg, "type", None) == "ai":
                final_answer = msg.content
                break

    # 同一句失败说明在不同轮次出现时，也要分别写入对话历史。
    if final_answer:
        messages = result.setdefault("messages", [])
        last_message = messages[-1] if messages else None
        if not (
            getattr(last_message, "type", None) == "ai"
            and last_message.content == final_answer
        ):
            messages.append(AIMessage(content=final_answer))
    
    return result

# 显示历史消息
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

def summarize_chat_history(llm, middle_messages):
    """使用 LLM 总结中间对话的关键信息"""
    try:
        from langchain_openai import ChatOpenAI
        
        conversation_text = ""
        for msg in middle_messages:
            role = "用户" if msg["role"] == "user" else "助手"
            conversation_text += f"{role}: {msg['content']}\n"
        
        summary_prompt = f"""请为以下对话历史生成一个简洁的关键信息摘要，主要包括：
1. 用户的主要需求和问题
2. 已经查询过的信息（如景点、天气、交通等）
3. 重要的决策和结论

对话历史：
{conversation_text}

请用中文回答，摘要不要超过300字。"""
        
        response = llm.invoke(summary_prompt)
        return response.content
    except Exception as e:
        print(f"⚠️ 对话摘要生成失败: {e}")
        return "[... 中间对话摘要生成失败，已省略 ...]"

def compress_chat_history(messages, llm=None, max_recent_turns=6, summary_threshold=10, max_total_tokens=4000):
    """智能压缩聊天历史 - 支持 LLM 摘要"""
    total_turns = (len(messages) - 1) // 2
    
    if total_turns <= max_recent_turns or len(messages) <= max_recent_turns * 2 + 1:
        return messages
    
    compressed = []
    
    if messages:
        compressed.append(messages[0])
    
    recent_messages_count = min(max_recent_turns * 2, len(messages) - 1)
    start_idx = max(1, len(messages) - recent_messages_count)
    
    if start_idx > 1:
        middle_messages = messages[1:start_idx]
        
        if llm and total_turns >= summary_threshold:
            summary = summarize_chat_history(llm, middle_messages)
            compressed.append({
                "role": "assistant",
                "content": f"[对话摘要] {summary}"
            })
        else:
            compressed.append({
                "role": "assistant",
                "content": "[... 中间对话已省略 ...]"
            })
    
    compressed.extend(messages[start_idx:])
    
    total_chars = sum(len(msg.get("content", "")) for msg in compressed)
    char_limit = max_total_tokens * 4
    
    while total_chars > char_limit and len(compressed) > 3:
        if len(compressed) > 2 and not compressed[1].get("content", "").startswith("[对话摘要]") and compressed[1].get("content") != "[... 中间对话已省略 ...]":
            removed = compressed.pop(1)
            total_chars -= len(removed.get("content", ""))
        else:
            break
    
    return compressed

# 聊天输入框
if user_query := st.chat_input(placeholder="请输入您的旅行需求，例如：我想12月去杭州玩3天"):
    activate_session(st.session_state.current_session_id)
    # 保存用户消息到数据库
    chat_manager.add_message(
        session_id=st.session_state.current_session_id,
        user_id=user_id,
        message_type="user",
        content=user_query
    )
    
    st.session_state.messages.append({"role": "user", "content": user_query})
    
    with st.chat_message("user"):
        st.markdown(user_query)
    
    with st.chat_message("assistant"):
        with st.spinner("🤖 Multi-Agents正在协作规划您的旅行..."):
            try:
                import asyncio
                
                # 运行Multi-Agents系统
                result = asyncio.run(
                    run_multi_agents(
                        user_query, 
                        st.session_state.multi_agents_state
                    )
                )
                
                # 更新状态
                st.session_state.multi_agents_state = result
                
                # 显示当前执行的Agent信息
                current_agent = result.get("current_agent", "unknown")
                st.info(f"🤖 当前处理Agent: {current_agent}")
                
                # 获取回答 - 从新的上下文结构
                answer = "处理完成，但没有生成回答。"
                if result.get("planner_context") and result["planner_context"].get("needs_clarification", False):
                    answer = result["planner_context"].get("clarification_question", "请提供更多信息")
                elif result.get("summarizer_context") and result["summarizer_context"].get("final_summary"):
                    answer = result["summarizer_context"]["final_summary"]
                elif result.get("is_complete") and result.get("messages"):
                    # 检查最后一条消息是否是AI的回复
                    last_msg = result["messages"][-1] if result["messages"] else None
                    if last_msg and hasattr(last_msg, 'type') and last_msg.type == 'ai':
                        answer = last_msg.content
                
                if result.get("messages") and getattr(result["messages"][-1], "type", None) == "ai":
                    answer = result["messages"][-1].content

                # 保存AI回答到数据库
                chat_manager.add_message(
                    session_id=st.session_state.current_session_id,
                    user_id=user_id,
                    message_type="ai",
                    content=answer,
                    state=snapshot(result),
                )
                
                # 添加助手消息
                st.session_state.messages.append({"role": "assistant", "content": answer})
                
                # 显示回答
                st.markdown(answer)
                
            except Exception as e:
                import traceback
                traceback.print_exc()
                error_msg = f"抱歉，Multi-Agents处理您的请求时出现错误：{str(e)}"
                st.error(error_msg)
                
                # 保存错误消息到数据库
                chat_manager.add_message(
                    session_id=st.session_state.current_session_id,
                    user_id=user_id,
                    message_type="ai",
                    content=error_msg
                )
                
                st.session_state.messages.append({"role": "assistant", "content": error_msg})

# 侧边栏 - 显示当前配置
with st.sidebar:
    st.markdown("---")
    st.header("📊 当前配置")
    st.write(f"- 文档数量: {len(uploaded_files)}")
    st.write(f"- 对话轮数: {len(st.session_state.messages)}")
    
    st.markdown("---")
    st.header("🤖 Multi-Agents架构")
    st.write("包含以下Agent:")
    st.write("- 🏠 Main Agent (协调者)")
    st.write("- 📋 Planner Agent (规划者)")
    st.write("- ⚡ Executor Agent (执行者)")
    st.write("- 📝 Summarizer Agent (总结者)")
    st.write("- 💭 Feedback Agent (反馈者)")
