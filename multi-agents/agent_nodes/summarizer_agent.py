"""
Summarizer Agent - 负责整合结果生成最终回答
使用自己的上下文：summarizer_context
支持用户偏好个性化
"""
from typing import Dict, Any
from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI
from config.settings import QWEN3_MODEL, QWEN3_API_BASE, DASHSCOPE_API_KEY, QWEN3_TEMPERATURE
from graph.state import GlobalState
from user_profile_manager import get_profile_manager
from planning import render_report


TOOL_LABELS = {
    "rag_search": "攻略资料",
    "gaode_weather": "天气预报",
    "gaode_poi_search": "地点信息",
    "gaode_hotel_search": "住宿信息",
    "train_query": "车票信息",
    "lucky_day": "黄历信息",
    "flight_query": "航班信息",
    "gaode_driving": "自驾路线",
    "query_plan": "查询计划",
    "executor": "查询服务",
    "react_decision": "查询执行结果",
}


async def summarizer_agent_node(state: GlobalState) -> Dict[str, Any]:
    """
    总结Agent节点
    使用自己的上下文：summarizer_context
    
    职责：
    1. 整合所有工具执行结果
    2. 结合用户偏好和兴趣
    3. 生成最终的旅游规划回答
    """
    print(f"\n{'='*60}")
    print("▶️ Summarizer Agent 开始执行")
    print(f"{'='*60}")
    
    # 从全局状态读取需要的信息
    user_query = state.get("user_query", "")
    
    # 从 Planner 的上下文中获取信息
    planner_context = state.get("planner_context") or {}
    query_mode = planner_context.get("query_mode", "full") if planner_context else "full"
    destination = planner_context.get("destination", "") if planner_context else ""
    origin = planner_context.get("origin", "") if planner_context else ""
    travel_days = planner_context.get("travel_days", 0) if planner_context else 0
    budget = planner_context.get("budget", 0) if planner_context else 0
    travel_date = planner_context.get("travel_date", "") if planner_context else ""
    preferences = planner_context.get("preferences", []) if planner_context else []
    
    # 从 Executor 的上下文中获取信息
    executor_context = state.get("executor_context") or {}
    tool_results = executor_context.get("tool_results", []) if executor_context else []
    rag_results_history = executor_context.get("rag_results_history", []) if executor_context else []
    
    # 初始化或获取自己的上下文
    summarizer_context = state.get("summarizer_context") or {
        "final_summary": None
    }

    if executor_context.get("planning_report"):
        summarizer_context["final_summary"] = render_report(executor_context["planning_report"])
        return {
            "summarizer_context": summarizer_context,
            "current_agent": "summarizer", "next_agent": None, "is_complete": True,
        }

    successful_results = [
        item for item in tool_results
        if item.get("success") is True and not item.get("error")
    ]
    failed_results = [
        item for item in tool_results
        if item.get("success") is not True or item.get("error")
    ]
    missing_labels = list(dict.fromkeys(
        TOOL_LABELS.get(item.get("tool"), "部分查询信息")
        for item in failed_results
    ))

    # 没有获取到查询依据时，直接说明失败，避免让模型补出旅行事实。
    if not successful_results and not rag_results_history:
        missing = "、".join(missing_labels) or "可用的查询结果"
        summarizer_context["final_summary"] = (
            f"本次暂时未能获取{missing}。"
            "请稍后重试，或补充、调整查询条件。"
        )
        return {
            "summarizer_context": summarizer_context,
            "current_agent": "summarizer",
            "next_agent": None,
            "is_complete": True,
        }
    
    # 获取用户偏好
    profile_manager = get_profile_manager()
    user_preferences_str = profile_manager.format_profile_for_prompt(state.get("user_id"))
    
    print(f"📊 状态信息:")
    print(f"  query_mode: {query_mode}")
    print(f"  工具执行结果数: {len(tool_results)}")
    print(f"  RAG结果数: {len(rag_results_history)}")
    
    llm = ChatOpenAI(
        model=QWEN3_MODEL,
        base_url=QWEN3_API_BASE,
        api_key=DASHSCOPE_API_KEY,
        temperature=QWEN3_TEMPERATURE
    )
    
    # 简单查询模式的提示词 - 更简洁，专注于用户的具体问题
    simple_prompt = ChatPromptTemplate.from_messages([
        ("system", """你是一个专业的旅游助手。根据用户的查询和收集到的信息，为用户提供友好、直接的回答。

{user_preferences}

请参考以下信息：
1. 用户的原始查询
2. 从知识库中检索到的相关信息
3. 天气等工具查询结果

重要规则：
- 标记为错误的工具结果只能用于说明信息缺失，不能作为事实依据。
- 部分查询失败时，说明缺失信息，并仅依据成功结果回答。
- 查询失败不代表没有车票、酒店或景点，不得混淆。
- 用户要求根据上传攻略回答时，优先依据知识库检索结果。
- 引用文档信息时注明来源文件名，不展示服务器完整文件路径。
- 检索结果没有对应内容时，明确说明“知识库检索结果中未找到该信息”，不得编造。
- 请根据用户偏好调整推荐
- 如果知识库检索结果与用户查询的目的地不相关，请明确告知用户"我的知识库中暂时没有{{目的地}}的详细攻略"，然后提供其他可行的建议
- 绝对不要编造任何不存在的景点、酒店、价格等信息
- 如果有工具查询结果（如天气），优先使用工具查询结果
- 用友好、简洁的语气回答，直接针对用户的问题，不要生成完整的旅游规划。"""),
        ("human", """用户查询：{user_query}

知识库检索结果：
{rag_results}

工具执行结果：
{tool_results}

请直接回答用户的问题：""")
    ])
    
    # 完整查询模式的提示词
    full_prompt = ChatPromptTemplate.from_messages([
        ("system", """你是一个专业的旅游规划师。根据收集到的信息，为用户生成一份详细、友好、实用的旅游规划。

{user_preferences}

请参考以下信息：
1. 用户的原始查询
2. 从知识库中检索到的相关信息
3. 天气、交通、住宿等工具查询结果
4. 用户的兴趣和偏好
5. 用户不喜欢的事物

重要规则：
- 标记为错误的工具结果只能用于说明信息缺失，不能作为事实依据。
- 部分查询失败时，说明缺失信息，并仅依据成功结果回答。
- 查询失败不代表没有车票、酒店或景点，不得混淆。
- 用户要求根据上传攻略回答时，优先依据知识库检索结果。
- 引用文档信息时注明来源文件名，不展示服务器完整文件路径。
- 检索结果没有对应内容时，明确说明“知识库检索结果中未找到该信息”，不得编造。
- 请根据用户偏好调整推荐
- 如果知识库检索结果与用户查询的目的地不相关，请明确告知用户"我的知识库中暂时没有{{目的地}}的详细攻略"
- 绝对不要编造任何不存在的景点、酒店、价格等信息
- 如果有工具查询结果，优先使用工具查询结果
- 对于没有信息的部分，明确说明"暂无相关信息"

- 用户只查询车票时，只回答查票结果，不生成旅游行程。
- 仅比较本次工具返回的车次，不声称覆盖全部车次或全局最优。
- “历时最短”和“最早到达”必须分别比较，不得混用。
- 不得补充工具未提供的准点率、班次新旧等结论。
- 余票字段为“有”时，只表述“有票”，不自行推断具体数量。


请给出一个完整的旅游规划，包括：
- 简要的行程概述
- 每日行程建议（如果有天数信息）
- 交通建议
- 住宿推荐
- 注意事项
- 根据用户兴趣的特别推荐

请用友好、专业的语气回答，确保信息准确、实用。"""),
        ("human", """用户查询：{user_query}

目的地：{destination}
出发地：{origin}
旅行天数：{travel_days}
预算：{budget}
出发日期：{travel_date}
用户偏好：{preferences}

知识库检索结果：
{rag_results}

工具执行结果：
{tool_results}

请生成旅游规划：""")
    ])
    
    rag_results = "\n---\n".join(rag_results_history)
    
    tool_results_str = ""
    for result in successful_results:
        tool_results_str += f"【{result['tool']}】成功: {result['result']}\n"
    for result in failed_results:
        error = result.get("error") or "未确认查询成功"
        tool_results_str += f"【{result['tool']}】错误（不得作为事实依据）: {error}\n"
    
    print(f"\n📝 开始生成回答，模式: {query_mode}")
    print(f"📋 用户偏好已注入")
    
    operation_hints = []
    if successful_results:
        operation_hints.append(
            f"已完成 {len(successful_results)} 项信息查询。"
        )
    if missing_labels:
        operation_hints.append(
            f"暂时未能获取：{'、'.join(missing_labels)}。相关信息尚未核实。"
        )


    mode_hint = "🔍 简单查询模式" if query_mode == "simple" else "🧠 完整规划模式"
    
    if query_mode == "simple":
        print(f"  使用简单查询提示词")
        chain = simple_prompt | llm
        response = await chain.ainvoke({
            "user_query": user_query,
            "user_preferences": user_preferences_str,
            "rag_results": rag_results,
            "tool_results": tool_results_str
        })
    else:
        print(f"  使用完整规划提示词")
        chain = full_prompt | llm
        response = await chain.ainvoke({
            "user_query": user_query,
            "user_preferences": user_preferences_str,
            "destination": destination,
            "origin": origin,
            "travel_days": travel_days,
            "budget": budget,
            "travel_date": travel_date,
            "preferences": preferences,
            "rag_results": rag_results,
            "tool_results": tool_results_str
        })
    
    # 更新自己的上下文
    summarizer_context["final_summary"] = response.content
    
    print(f"\n✅ Summarizer Agent 执行完成")
    print(f"  回答长度: {len(response.content)} 字符")
    print(f"  下一步: 结束")
    print(f"{'='*60}\n")
    
    # 将操作提示添加到最终回答的开头
    hints_str = f"{mode_hint}\n"
    if operation_hints:
        hints_str += "\n".join(operation_hints) + "\n\n"
    
    final_answer = hints_str + response.content
    summarizer_context["final_summary"] = final_answer
    
    return {
        "summarizer_context": summarizer_context,
        "current_agent": "summarizer",
        "next_agent": None,
        "is_complete": True
    }
