"""Restore Agent memory from owned conversation data, never from widget state."""
from langchain_core.messages import HumanMessage, AIMessage

CONTEXT_KEYS = ("planner_context", "executor_context", "summarizer_context")


def initial_state(user_id):
    return dict(user_id=user_id, user_query=None, messages=[],
                planner_context=None, executor_context=None, summarizer_context=None,
                current_agent=None, next_agent=None, is_complete=False)


def restore_conversation(manager, session_id, user_id):
    messages = manager.get_session_messages(session_id, user_id)
    state = initial_state(user_id)
    saved = manager.load_state(session_id, user_id) or {}
    for key in CONTEXT_KEYS:
        state[key] = saved.get(key)
    state["messages"] = [HumanMessage(content=m.content) if m.message_type == "user"
                         else AIMessage(content=m.content) for m in messages]
    return manager.messages_to_streamlit_format(messages), state


def snapshot(state):
    # Identity and messages are reconstructed from trusted ownership and message rows.
    return {key: state.get(key) for key in CONTEXT_KEYS}
