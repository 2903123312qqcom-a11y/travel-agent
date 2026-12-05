"""Extract travel facts, clarify missing constraints, and normalize full trips."""
from datetime import datetime, timedelta, timezone
import json
import re
from decimal import Decimal
from typing import Any, Dict, Literal

from pydantic import BaseModel, Field
from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage

from config.settings import QWEN3_MODEL, QWEN3_API_BASE, DASHSCOPE_API_KEY
from config.prompts import PLANNER_SYSTEM_PROMPT
from graph.state import GlobalState
from planning import request_from_context


class TravelPlanExtraction(BaseModel):
    destination: str = ""
    destinations: list[str] = Field(default_factory=list)
    origin: str = ""
    travel_days: int = Field(default=0, ge=0, le=30, strict=True)
    budget: Decimal | None = None
    travel_date: str = ""
    preferences: list[str] = Field(default_factory=list)
    needs_deep_analysis: bool = False
    tools_needed: list[str] = Field(default_factory=list)
    travelers: int | None = Field(default=None, ge=1, le=30, strict=True)
    budget_scope: Literal["total", "per_person", "unknown"] = "unknown"
    rooms: int | None = Field(default=None, ge=1, le=30, strict=True)
    city_days: list[int] | None = None
    return_to_origin: bool | None = None
    objective: Literal["lowest_cost", "shortest_time"] = "lowest_cost"
    max_daily_minutes: int | None = Field(default=None, ge=60, le=960)
    transfer_buffer_minutes: int | None = Field(default=None, ge=0, le=180)
    hotel_allowance: Decimal | None = None
    meal_allowance: Decimal | None = None
    local_transport_allowance: Decimal | None = None
    ticket_allowance: Decimal | None = None
    reserve_rate: Decimal | None = Field(default=None, ge=0, le=Decimal("0.5"))


def parse_model_json(content: str) -> dict:
    """Accept a JSON object or a fenced JSON object, never surrounding prose."""
    text = content.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text, count=1)
        text = re.sub(r"\s*```$", "", text, count=1)
    result = json.loads(text)
    if not isinstance(result, dict):
        raise ValueError("模型输出必须是 JSON 对象")
    return result


def detect_multi_destination(user_query: str, extraction: dict) -> dict:
    cities = extraction.get("destinations") or re.split(r"[,，、→]|然后去|再去", extraction.get("destination") or "")
    cities = list(dict.fromkeys(city.strip() for city in cities if city.strip() and city.strip() != extraction.get("origin")))
    return {"is_multi_destination": len(cities) > 1, "detected_keywords": [], "raw_destination_text": "，".join(cities)}


def is_simple_lookup(user_query: str) -> bool:
    """A day-by-day trip takes precedence over generic words such as 推荐."""
    if re.search(r"完整(?:行程|规划)|(?:规划|安排|推荐).{0,10}(?:行程|路线)|(?:行程|旅行|旅游)规划|每日行程|每天安排|(?:玩|游玩|旅行|旅游|出行)\s*[\d一二两三四五六七八九十]+\s*天|[\d一二两三四五六七八九十]+\s*[日天]游|\d+\s*天\s*\d+\s*晚", user_query):
        return False
    words = ("天气", "景点", "美食", "攻略", "推荐", "怎么样", "如何", "好玩", "哪里", "酒店", "住宿", "民宿", "餐厅", "餐馆", "饭店", "黄历", "宜忌", "农历", "吉日", "火车", "高铁", "车票", "车次", "余票", "航班", "机票")
    return any(word in user_query for word in words)


def context_from_extraction(extraction: TravelPlanExtraction, user_query: str) -> dict:
    context = extraction.model_dump(mode="json")
    detection = detect_multi_destination(user_query, context)
    context.update(
        raw_destination_text=detection["raw_destination_text"],
        query_mode="simple" if is_simple_lookup(user_query) else "full",
        scenario_type="multi_destination" if detection["is_multi_destination"] else "simple",
        needs_clarification=False, clarification_question=None, trip_request=None,
    )
    if context["query_mode"] == "simple":
        return context
    try:
        request = request_from_context(context)
    except ValueError as error:
        context["needs_clarification"] = True
        context["clarification_question"] = str(error)
        return context
    context["trip_request"] = request.model_dump(mode="json")
    context["destination"] = "，".join(request.destinations)
    daily_budget = None if request.total_budget is None else request.total_budget / request.travelers / request.days
    # This is a routing heuristic, not an assertion that a particular budget is feasible.
    deep = extraction.needs_deep_analysis or len(request.destinations) > 1 or (daily_budget is not None and daily_budget < 400) or request.max_daily_minutes < 600
    context["needs_deep_analysis"] = bool(deep)
    context["scenario_type"] = "multi_destination" if len(request.destinations) > 1 else "complex" if deep else "simple"
    return context


async def planner_agent_node(state: GlobalState) -> Dict[str, Any]:
    user_query = state.get("user_query") or ""
    today = datetime.now(timezone(timedelta(hours=8))).date().isoformat()
    messages = [SystemMessage(content=PLANNER_SYSTEM_PROMPT.replace("{{TODAY}}", today))]
    for message in state.get("messages") or []:
        if isinstance(message, (HumanMessage, AIMessage)):
            messages.append(message)
        elif isinstance(message, dict):
            cls = HumanMessage if message.get("type") == "human" or message.get("role") == "user" else AIMessage
            messages.append(cls(content=message.get("content", "")))
    if not isinstance(messages[-1], HumanMessage) or messages[-1].content != user_query:
        messages.append(HumanMessage(content=user_query))
    llm = ChatOpenAI(model=QWEN3_MODEL, base_url=QWEN3_API_BASE, api_key=DASHSCOPE_API_KEY, temperature=0)
    try:
        try:
            extraction = await llm.with_structured_output(TravelPlanExtraction).ainvoke(messages)
            extraction = TravelPlanExtraction.model_validate(extraction)
        except Exception:
            response = await llm.ainvoke(messages)
            extraction = TravelPlanExtraction.model_validate(parse_model_json(response.content))
        context = context_from_extraction(extraction, user_query)
    except Exception:
        # Do not silently fabricate a default city, headcount, date, or zero budget.
        context = {"needs_clarification": True, "clarification_question": "暂未能完整识别旅行条件，请提供出发地、目的地、日期、天数、人数及预算口径。", "trip_request": None}
    return {
        "planner_context": context, "current_agent": "planner",
        "next_agent": None if context["needs_clarification"] else "executor",
        "is_complete": context["needs_clarification"],
    }
