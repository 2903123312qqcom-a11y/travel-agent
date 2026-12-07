"""
Executor Agent - 双模式架构
- 简单模式：ReAct循环，LLM自主决策
- 复杂模式：Plan-then-Execute，先列计划再执行
使用自己的上下文：executor_context
"""
from typing import Dict, Any, List
from datetime import datetime

import asyncio
import json
from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage

from config.settings import (
    QWEN3_MODEL, QWEN3_API_BASE, DASHSCOPE_API_KEY, QWEN3_TEMPERATURE,
    R1_MODEL, DEEPSEEK_API_KEY, DEEPSEEK_BASE_URL, R1_TEMPERATURE
)
from config.prompts import REACT_THOUGHT_PROMPT
from graph.state import GlobalState
from tools.rag_tool import query_travel_knowledge
from tools.tool_registry import get_tools_description_for_llm
from planning import TripRequest, amap_pois, build_query_plan, poi_city_fields

def get_tool_error(result):
    if isinstance(result, str):
        try:
            result = json.loads(result)
        except json.JSONDecodeError:
            return None

    if isinstance(result, dict) and result.get("error"):
        error = result["error"]
        if isinstance(error, dict):
            return str(error.get("message") or error)
        return str(error)

    return None


def make_tool_record(tool_name: str, params, result, **metadata) -> Dict[str, Any]:
    """两种执行模式共用结果记录，失败数据不会被标记为成功。"""
    error = get_tool_error(result)
    record = {
        **metadata,
        "tool": tool_name if isinstance(tool_name, str) and tool_name else "invalid_tool",
        "params": dict(params) if isinstance(params, dict) else {},
        "result": result,
        "success": error is None,
    }
    if error is not None:
        record["error"] = error
    return record


async def execute_tool(tool_name: str, params: Dict, manager, 
                  destination: str, origin: str, travel_date: str) -> Any:
    """执行单个工具"""
    try:
        if not isinstance(params, dict):
            return json.dumps({
                "error": "工具参数必须是 JSON 对象",
                "error_code": "INVALID_TOOL_PARAMS",
            }, ensure_ascii=False)

        if tool_name == "rag_search":
            query = params.get("query") or destination
            k = params.get("k", 3)
            return await query_travel_knowledge(query, k=k)
        
        elif tool_name == "gaode_weather":
            city = params.get("city", destination)
            return await manager.call_tool("Gaode Server", "maps_weather", city=city)
        
        elif tool_name == "gaode_poi_search":
            keywords = params.get("keywords", f"{destination} 景点")
            city = params.get("city", destination)
            return await manager.call_tool("Gaode Server", "maps_text_search", keywords=keywords, city=city)
        
        elif tool_name == "gaode_hotel_search":
            keywords = params.get("keywords", f"{destination} 酒店")
            city = params.get("city", destination)
            return await manager.call_tool("Gaode Server", "maps_text_search", keywords=keywords, city=city)
        
        # elif tool_name == "lucky_day":
        #     date = params.get("date", travel_date)
        #     return await manager.call_tool("bazi Server", "getChineseCalendar", date=date)

        elif tool_name == "lucky_day":
            query_date = params.get("date") or travel_date

            if not query_date:
                return json.dumps(
                    {"error": "查询黄历需要日期，格式为 YYYY-MM-DD"},
                    ensure_ascii=False
                )

            try:
                query_date = datetime.strptime(
                    query_date, "%Y-%m-%d"
                ).strftime("%Y-%m-%d")
            except (ValueError, TypeError):
                return json.dumps(
                    {"error": "黄历日期无效，请使用 YYYY-MM-DD 格式"},
                    ensure_ascii=False
                )

            from tools.mcp_tools import query_remote_calendar

            return await query_remote_calendar(query_date)


        elif tool_name == "train_query":
            from_city = (
                params.get("origin")
                or params.get("departure_city")
                or params.get("from_city")
                or origin
            )
            to_city = (
                params.get("destination")
                or params.get("arrival_city")
                or params.get("to_city")
                or destination
            )
            query_date = (
                params.get("date")
                or params.get("departure_date")
                or travel_date
            )

            if not from_city or not to_city or not query_date:
                return json.dumps(
                    {"error": "查票需要出发城市、到达城市和日期"},
                    ensure_ascii=False
                )

            station_result = await manager.call_tool(
                "12306 Server",
                "get-station-code-of-citys",
                citys=f"{from_city}|{to_city}"
            )
            print(f"[12306站点原始返回] {station_result}", flush=True)

            codes_data = (
                json.loads(station_result)
                if isinstance(station_result, str)
                else station_result
            )
            if not isinstance(codes_data, dict):
                return json.dumps(
                    {"error": "站点接口返回格式异常"},
                    ensure_ascii=False
                )
            if codes_data.get("error"):
                return json.dumps(codes_data, ensure_ascii=False)

            from_info = codes_data.get(from_city) or {}
            to_info = codes_data.get(to_city) or {}
            from_code = from_info.get("station_code")
            to_code = to_info.get("station_code")

            if not from_code or not to_code:
                return json.dumps(
                    {"error": "未取得完整站点代码", "details": codes_data},
                    ensure_ascii=False
                )

            return await manager.call_tool(
                "12306 Server",
                "get-tickets",
                fromStation=from_code,
                toStation=to_code,
                date=query_date,
                limitedNum=10,
                format="json"
            )
        # elif tool_name == "train_query":
        #     from tools.mcp_tools import get_mcp_manager
        #     mgr = await get_mcp_manager()
        #
        #     # station_result = await mgr.call_tool(
        #     #     "12306 Server",
        #     #     "get-station-code-of-citys",
        #     #     citys=f"{origin},{destination}"
        #     # )
        #     station_result = await mgr.call_tool(
        #         "12306 Server",
        #         "get-station-code-of-citys",
        #         citys=f"{origin},{destination}"
        #     )
        #
        #     print(
        #         f"[12306站点原始返回] {station_result}",
        #         flush=True
        #     )
        #
        #
        #     from_code = None
        #     to_code = None
        #     if station_result and "error" not in str(station_result).lower():
        #         codes_data = json.loads(station_result) if isinstance(station_result, str) else station_result
        #         if isinstance(codes_data, dict):
        #             for city in [origin, destination]:
        #                 if city in codes_data and isinstance(codes_data[city], list) and len(codes_data[city]) > 0:
        #                     code = codes_data[city][0].get('station_code') or codes_data[city][0].get('code')
        #                     if city == origin:
        #                         from_code = code
        #                     else:
        #                         to_code = code
        #
        #     if from_code and to_code:
        #         return await mgr.call_tool(
        #             "12306 Server",
        #             "get-tickets",
        #             fromStation=from_code,
        #             toStation=to_code,
        #             date=travel_date
        #         )
        #     return "无法获取站点代码"


        return json.dumps({
            "error": f"工具尚未实现：{tool_name}",
            "error_code": "UNKNOWN_TOOL",
        }, ensure_ascii=False)

    except Exception as e:
        return json.dumps({
            "error": f"工具执行失败：{str(e)}",
            "error_code": "TOOL_EXECUTION_ERROR",
        }, ensure_ascii=False)

async def react_loop(state: GlobalState, planner_context: Dict, executor_context: Dict) -> Dict[str, Any]:
    """
    ReAct循环 - 简单模式：LLM自主决策
    
    核心逻辑：
    - 设置最大迭代次数作为安全限制
    - LLM每轮决定：继续收集信息 或 结束并生成答案
    - 只要LLM判断信息已充分，立即结束循环
    """
    print(f"\n{'='*60}")
    print("🔄 【简单模式】ReAct循环开始")
    print(f"{'='*60}")
    
    tool_results = executor_context.get("tool_results", [])
    rag_results_history = executor_context.get("rag_results_history", [])
    collected_info = executor_context.get("collected_info", {})
    
    destination = planner_context.get("destination", "")
    origin = planner_context.get("origin", "")
    travel_days = planner_context.get("travel_days", 0)
    budget = planner_context.get("budget", 0)
    travel_date = planner_context.get("travel_date", "")
    preferences = planner_context.get("preferences", [])
    user_query = state.get("user_query", "")
    
    from tools.mcp_tools import get_mcp_manager
    manager = await get_mcp_manager()
    
    qwen3_llm = ChatOpenAI(
        model=QWEN3_MODEL,
        base_url=QWEN3_API_BASE,
        api_key=DASHSCOPE_API_KEY,
        temperature=QWEN3_TEMPERATURE
    )
    
    # 最大迭代次数仅作为安全限制，防止死循环
    # LLM可以在任何时候决定提前结束
    max_iterations = 8
    iteration_count = 0
    
    print(f"\n📋 配置信息:")
    print(f"  最大迭代次数: {max_iterations} (仅作安全限制)")
    print(f"  LLM可随时判断信息充分并提前结束")
    
    while iteration_count < max_iterations:
        iteration_count += 1
        action = "react_decision"
        action_input = {}
        print(f"\n{'='*60}")
        print(f"🔄 ReAct迭代 {iteration_count}/{max_iterations}")
        print(f"{'='*60}")
        
        # 构建已收集信息
        collected_info_str = []
        
        # 显示已执行的工具列表（防止重复调用）
        if tool_results:
            collected_info_str.append("📋 已执行的工具：")
            executed_tools = set()
            for result in tool_results:
                tool_name = result.get("tool", "")
                if tool_name not in executed_tools:
                    executed_tools.add(tool_name)
                    collected_info_str.append(f"  • {tool_name}")
        
        # 显示RAG检索结果
        if rag_results_history:
            collected_info_str.append("\n📖 RAG检索结果：")
            for i, rag_result in enumerate(rag_results_history[-2:], 1):  # 只显示最近2个结果
                # 截取过长的内容
                truncated = rag_result[:300] + "..." if len(rag_result) > 300 else rag_result
                collected_info_str.append(f"  [结果{i}]: {truncated}")
        
        # 显示工具返回结果
        if tool_results:
            collected_info_str.append("\n🔧 工具返回结果：")
            for result in tool_results[-3:]:  # 只显示最近3个结果
                tool_name = result.get("tool", "")
                tool_result = str(result.get("result", ""))
                # 截取过长的内容
                truncated = tool_result[:500] + "..." if len(tool_result) > 500 else tool_result
                collected_info_str.append(f"  [{tool_name}]: {truncated}")
        
        if not collected_info_str:
            collected_info_str = "暂无信息"
        else:
            collected_info_str = "\n".join(collected_info_str)
        
        # 获取工具描述
        tools_desc = get_tools_description_for_llm()
        
        prompt = REACT_THOUGHT_PROMPT.format(
            user_query=user_query,
            destination=destination,
            origin=origin,
            travel_days=travel_days,
            budget=budget,
            travel_date=travel_date,
            preferences=preferences,
            collected_info=collected_info_str,
            iteration_count=iteration_count,
            max_iterations=max_iterations,
            available_tools=tools_desc
        )
        
        try:
            response = await qwen3_llm.ainvoke([HumanMessage(content=prompt)])
            content = response.content.strip()
            
            print(f"\n🤖 LLM响应:")
            print(content[:500])
            
            if "```json" in content:
                start = content.find("```json") + 7
                end = content.find("```", start)
                if end != -1:
                    content = content[start:end]
            elif "```" in content:
                start = content.find("```") + 3
                end = content.find("```", start)
                if end != -1:
                    content = content[start:end]
            
            if content.startswith("{"):
                brace_count = 0
                for i, char in enumerate(content):
                    if char == '{':
                        brace_count += 1
                    elif char == '}':
                        brace_count -= 1
                        if brace_count == 0:
                            content = content[:i+1]
                            break
            
            decision = json.loads(content.strip())
            
            thought = decision.get("thought", "")
            action = decision.get("action", "")
            action_input = decision.get("action_input", {})
            should_continue = decision.get("continue", True)
            
            print(f"\n💡 思考: {thought}")
            print(f"🎯 决定行动: {action}")
            print(f"📝 行动参数: {action_input}")
            print(f"➡️  继续循环: {should_continue}")
            
            # 关键逻辑：只要LLM判断信息充分，立即结束循环
            # 不需要等待走完所有迭代次数
            if action == "final_answer" or not should_continue:
                print(f"\n✅ LLM判断信息已充分，提前结束ReAct循环")
                print(f"   已执行迭代: {iteration_count}/{max_iterations}")
                break

            if not isinstance(action, str) or not action:
                raise ValueError("缺少有效的工具名称")
            if not isinstance(action_input, dict):
                raise ValueError("工具参数必须是 JSON 对象")
            
            cached = next(
                (
                    item for item in tool_results
                    if action != "rag_search"
                    and item.get("tool") == action
                    and item.get("params") == action_input
                    and item.get("success") is True
                ),
                None,
            )

            if cached is not None:
                observation = cached["result"]
            else:
                observation = await execute_tool(
                    action, action_input, manager,
                    destination, origin, travel_date
                )

                record = make_tool_record(
                    action, action_input, observation,
                    iteration=iteration_count,
                )
                tool_results.append(record)

                if record["success"]:
                    if action == "rag_search":
                        rag_results_history.append(str(observation))
                    collected_info[action] = observation
            
        except Exception as e:
            print(f"❌ ReAct迭代异常: {e}")
            import traceback
            traceback.print_exc()
            tool_results.append(make_tool_record(
                action, action_input,
                json.dumps({
                    "error": f"查询执行未完成：{str(e)}",
                    "error_code": "REACT_EXECUTION_ERROR",
                }, ensure_ascii=False),
                iteration=iteration_count,
            ))
            break
    
    print(f"\n{'='*60}")
    print(f"✅ ReAct循环结束 (实际执行: {iteration_count}次)")
    print(f"{'='*60}")
    
    # 更新自己的上下文
    executor_context["tool_results"] = tool_results
    executor_context["rag_results_history"] = rag_results_history
    executor_context["collected_info"] = collected_info
    
    return executor_context


async def execute_itinerary_queries(request: TripRequest, executor_context: Dict) -> Dict[str, Any]:
    """Query every city/leg on its actual date; query coverage is deterministic."""
    from tools.mcp_tools import get_mcp_manager
    manager = await get_mcp_manager()
    records = executor_context.setdefault("tool_results", [])
    rag = executor_context.setdefault("rag_results_history", [])
    for step in build_query_plan(request):
        params = step["params"]
        observation = await execute_tool(
            step["tool"], params, manager,
            params.get("destination") or params.get("city") or request.destinations[0],
            params.get("origin") or request.origin,
            params.get("date") or request.start_date.isoformat(),
        )
        if step["tool"] == "gaode_poi_search":
            observation = await enrich_itinerary_pois(manager, observation)
        record = make_tool_record(step["tool"], params, observation)
        records.append(record)
        if record["success"] and step["tool"] == "rag_search":
            rag.append(str(observation))
    return executor_context


async def enrich_itinerary_pois(manager, observation):
    """Look up a bounded number of POIs when text search omits city names."""
    rows = amap_pois(observation)
    if not rows:
        return observation
    missing = [row for row in rows if not (
        poi_city_fields(row).keys() & {"cityname", "city"}
    )]
    details_by_id = {}
    try:
        async with asyncio.timeout(6):
            for poi_id in list(dict.fromkeys(row["id"] for row in missing))[:4]:
                result = await manager.call_tool("Gaode Server", "maps_search_detail", id=poi_id)
                matches = [row for row in amap_pois(result) if row["id"] == poi_id]
                if len(matches) == 1:
                    detail = matches[0]
                    details_by_id[poi_id] = poi_city_fields(detail)
                    if isinstance(detail.get("address"), str) and detail["address"].strip():
                        details_by_id[poi_id]["address"] = detail["address"].strip()
    except TimeoutError:
        # Keep already resolved POIs and let the planner display the rest as pending.
        pass
    return {"pois": [{**row, **details_by_id.get(row["id"], {})}
                    if row in missing else row for row in rows]}


async def plan_then_execute(state: GlobalState, planner_context: Dict, executor_context: Dict) -> Dict[str, Any]:
    """
    Plan-then-Execute - 复杂模式：先列计划再执行
    
    核心逻辑：
    - 先由 DeepSeek R1 制定详细的查询计划
    - 然后按计划依次执行每个步骤
    - 增加容错机制：某个工具失败不影响后续步骤
    - 完整执行完所有计划步骤（因为是预先规划好的）
    """
    if planner_context.get("trip_request"):
        return await execute_itinerary_queries(
            TripRequest.model_validate(planner_context["trip_request"]), executor_context,
        )

    print(f"\n{'='*60}")
    print("📋 【复杂模式】Plan-then-Execute开始")
    print(f"{'='*60}")
    
    destination = planner_context.get("destination", "")
    origin = planner_context.get("origin", "")
    travel_days = planner_context.get("travel_days", 0)
    budget = planner_context.get("budget", 0)
    travel_date = planner_context.get("travel_date", "")
    preferences = planner_context.get("preferences", [])
    user_query = state.get("user_query", "")
    
    tool_results = executor_context.get("tool_results", [])
    rag_results_history = executor_context.get("rag_results_history", [])
    collected_info = executor_context.get("collected_info", {})
    
    from tools.mcp_tools import get_mcp_manager
    manager = await get_mcp_manager()
    
    r1_llm = ChatOpenAI(
        model=R1_MODEL,
        base_url=DEEPSEEK_BASE_URL,
        api_key=DEEPSEEK_API_KEY,
        temperature=R1_TEMPERATURE
    )
    
    problem = f"""
用户的旅行需求：
最新查询：{user_query}

已提取的信息：
- 目的地：{destination}
- 出发地：{origin}
- 总天数：{travel_days}
- 总预算：{budget}元
- 出发日期：{travel_date}
- 偏好：{', '.join(preferences) if preferences else '无'}

请制定详细的查询计划，输出JSON格式：
{{
  "query_plan": [
    {{
      "tool": "工具名",
      "params": {{"参数名": "参数值"}},
      "description": "这一步的目的"
    }}
  ]
}}

可用工具：rag_search, gaode_weather, gaode_hotel_search, lucky_day, train_query

仅根据用户当前请求制定最小查询计划：
- 用户只查询火车票、车次或余票时，query_plan 只包含 train_query。
- 用户只查询天气时，只包含 gaode_weather。
- 用户只查询酒店时，只包含 gaode_hotel_search。
- 不得为单项查询附加知识库、酒店、天气或黄历步骤。
- 只有用户明确要求完整行程规划时，才组合相关工具。
- 不得把未提供预算解释为预算为0元。
- 例外：用户明确要求依据上传攻略、本地文档或知识库回答时，query_plan 必须包含 rag_search。
- 该检索步骤的 params.query 应包含用户问题的主题和相关目的地。
"""
    
    try:
        print(f"\n🧠 DeepSeek R1开始制定计划...")
        response = await r1_llm.ainvoke([HumanMessage(content=problem)])
        content = response.content.strip()
        
        print(f"\n📋 R1返回原始内容:")
        print(content[:500])
        
        if "```json" in content:
            start = content.find("```json") + 7
            end = content.find("```", start)
            if end != -1:
                content = content[start:end]
        elif "```" in content:
            start = content.find("```") + 3
            end = content.find("```", start)
            if end != -1:
                content = content[start:end]
        
        plan_data = json.loads(content.strip())
        if not isinstance(plan_data, dict):
            raise ValueError("查询计划必须是 JSON 对象")
        query_plan = plan_data.get("query_plan")
        if not isinstance(query_plan, list) or not query_plan:
            raise ValueError("未生成有效的查询步骤")
        
        print(f"\n✅ 计划制定完成，共 {len(query_plan)} 步")
        print(f"   📝 说明：将完整执行所有计划步骤（预先规划好的）")
        failed_steps = []
        
        for i, step in enumerate(query_plan):
            step_data = step if isinstance(step, dict) else {}
            tool_name = step_data.get("tool") or "invalid_plan_step"
            params = step_data.get("params", {})
            description = step_data.get("description", "")
            
            print(f"\n{'='*60}")
            print(f"📋 执行计划步骤 {i+1}/{len(query_plan)}: {tool_name}")
            print(f"{'='*60}")
            print(f"  描述: {description}")
            print(f"  参数: {params}")
            
            try:
                if not isinstance(step, dict):
                    raise ValueError("查询步骤必须是 JSON 对象")
                if not isinstance(tool_name, str) or not step.get("tool"):
                    raise ValueError("查询步骤缺少有效工具名称")
                if not isinstance(params, dict):
                    raise ValueError("工具参数必须是 JSON 对象")

                observation = await execute_tool(
                    tool_name, params, manager,
                    destination, origin, travel_date
                )
                error = get_tool_error(observation)
                if error is not None:
                    raise RuntimeError(error)
                
                print(f"✅ 工具执行完成")
                
                tool_results.append(make_tool_record(
                    tool_name, params, observation, step=description,
                ))
                
                if tool_name == "rag_search":
                    rag_results_history.append(str(observation))
                
                collected_info[tool_name] = observation
                
            except Exception as step_error:
                print(f"⚠️ 步骤执行失败: {step_error}")
                print(f"   继续执行后续步骤...")
                
                failed_steps.append({
                    "step": i + 1,
                    "tool": tool_name,
                    "error": str(step_error)
                })
                
                tool_results.append(make_tool_record(
                    tool_name, params,
                    json.dumps({
                        "error": str(step_error),
                        "error_code": "PLAN_STEP_FAILED",
                    }, ensure_ascii=False),
                    step=description,
                ))
        
        if failed_steps:
            print(f"\n⚠️ 部分步骤执行失败 ({len(failed_steps)}/{len(query_plan)}):")
            for failed in failed_steps:
                print(f"  步骤 {failed['step']}: {failed['tool']} - {failed['error']}")
        
        print(f"\n✅ Plan-then-Execute 执行完成")
        print(f"   成功步骤: {len(query_plan) - len(failed_steps)}/{len(query_plan)}")
        
    except Exception as e:
        print(f"❌ Plan-then-Execute异常: {e}")
        import traceback
        traceback.print_exc()
        tool_results.append(make_tool_record(
            "query_plan", {},
            json.dumps({
                "error": f"查询计划生成失败：{str(e)}",
                "error_code": "QUERY_PLAN_FAILED",
            }, ensure_ascii=False),
            step="生成查询计划",
        ))
    
    # 更新自己的上下文
    executor_context["tool_results"] = tool_results
    executor_context["rag_results_history"] = rag_results_history
    executor_context["collected_info"] = collected_info
    
    return executor_context


async def executor_agent_node(state: GlobalState) -> Dict[str, Any]:
    """
    执行Agent节点 - 双模式选择
    使用自己的上下文：executor_context
    
    根据query_mode选择：
    - simple: ReAct循环，LLM自主决策
    - full: Plan-then-Execute，先列计划再执行
    """
    print(f"\n{'='*60}")
    print("▶️ Executor Agent 开始执行")
    print(f"{'='*60}")
    
    # 从 Planner 的上下文中获取信息
    planner_context = state.get("planner_context") or {}
    needs_deep_analysis = planner_context.get("needs_deep_analysis", False) if planner_context else False
    query_mode = planner_context.get("query_mode", "full") if planner_context else "full"
    
    # 初始化或获取自己的上下文
    executor_context = state.get("executor_context") or {
        "tool_results": [],
        "rag_results_history": [],
        "collected_info": {}
    }
    
    print(f"📊 状态信息:")
    print(f"  query_mode: {query_mode}")
    print(f"  needs_deep_analysis: {needs_deep_analysis}")
    
    try:
        if query_mode == "simple":
            print(f"\n✅ 【简单模式】ReAct循环，LLM自主决策")
            executor_context = await react_loop(state, planner_context, executor_context)
        else:
            print(f"\n✅ 【复杂模式】Plan-then-Execute，先列计划再执行")
            executor_context = await plan_then_execute(state, planner_context, executor_context)
    except Exception as error:
        # 初始化工具或模型失败时，也让总结器收到明确的失败记录。
        executor_context.setdefault("tool_results", []).append(make_tool_record(
            "executor", {},
            json.dumps({
                "error": f"查询初始化失败：{str(error)}",
                "error_code": "EXECUTOR_INITIALIZATION_FAILED",
            }, ensure_ascii=False),
        ))
    
    print(f"\n✅ Executor Agent 执行完成")
    print(f"  工具执行结果数: {len(executor_context.get('tool_results', []))}")
    print(f"  RAG结果数: {len(executor_context.get('rag_results_history', []))}")
    print(f"  下一步: summarizer")
    print(f"{'='*60}\n")
    
    return {
        "executor_context": executor_context,
        "current_agent": "executor",
        "next_agent": "summarizer"
    }
