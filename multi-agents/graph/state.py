"""
LangGraph 全局状态定义 - 按架构设计
- 全局上下文：保存完整对话历史
- 各子 Agent 有自己的上下文
"""
from typing import TypedDict, List, Optional, Annotated, Dict, Any
from langchain_core.messages import BaseMessage
import operator


class PlannerContext(TypedDict):
    destination: Optional[str]           # 目的地
    origin: Optional[str]                # 出发地
    travel_days: Optional[int]           # 旅行天数
    budget: Optional[float]              # 预算
    travel_date: Optional[str]           # 出发日期
    preferences: Optional[List[str]]     # 本次旅行偏好
    raw_destination_text: Optional[str]  # 保留的目的地文本

    needs_deep_analysis: bool            # 是否标记为需要深度分析
    query_mode: Optional[str]            # 查询模式
    scenario_type: Optional[str]         # 场景类型
    tools_needed: Optional[List[str]]    # 提取出的工具需求

    needs_clarification: bool            # 是否需要追问
    clarification_question: Optional[str]  # 追问内容
    trip_request: Optional[Dict[str, Any]]  # 校验后的多城市、人数和预算口径


class ExecutorContext(TypedDict):
    """Executor Agent 自己的上下文"""
    tool_results: List[Dict[str, Any]]
    rag_results_history: List[str]
    collected_info: Optional[Dict[str, Any]]
    planning_report: Optional[Dict[str, Any]]  # 程序计算的预算和约束校验结果


class SummarizerContext(TypedDict):
    """Summarizer Agent 自己的上下文"""
    final_summary: Optional[str]


class GlobalState(TypedDict):
    """全局上下文 - 只保存对话历史，各子 Agent 有自己的上下文"""
    # ========== 全局共享：完整对话历史 ==========
    messages: Annotated[List[BaseMessage], operator.add]
    user_id: str  # Authenticated identity supplied by the app
    user_query: Optional[str]
    
    # ========== 各 Agent 自己的上下文 ==========
    planner_context: Optional[PlannerContext]
    executor_context: Optional[ExecutorContext]
    summarizer_context: Optional[SummarizerContext]
    
    # ========== 控制流 ==========
    current_agent: Optional[str]
    next_agent: Optional[str]
    is_complete: bool
    
    # ========== Feedback 相关 ==========
    needs_replan: Optional[bool]
    feedback_type: Optional[str]
    confirmation_message: Optional[str]
    preference_updates: Optional[Dict[str, Any]]
