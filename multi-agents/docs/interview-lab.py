r"""Offline learning examples. All travel data below is invented for arithmetic.

Run from the project root:
  .\.venv\Scripts\python.exe -B -X utf8 multi-agents\docs\interview-lab.py

No LLM, embedding, MCP connection, or existing user database is used.
"""
from __future__ import annotations

from copy import deepcopy
from pathlib import Path
import sys
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from planning import (  # noqa: E402
    ItineraryDraft, build_query_plan, evaluate_plan,
    money, request_from_context,
)


def make_request(budget="5000", objective="lowest_cost", scope="total"):
    return request_from_context({
        "origin": "上海", "destinations": ["苏州", "杭州"],
        "travel_date": "2026-12-10", "travel_days": 3,
        "travelers": 4, "budget": budget, "budget_scope": scope,
        "objective": objective,
    })


def make_records(request):
    # Synthetic numbers; these are neither current schedules nor actual fares.
    records = []
    pairs = [
        [("示例慢车1", "06:30", "08:00", "35"), ("示例快车1", "07:30", "08:00", "45")],
        [("示例慢车2", "07:00", "09:00", "60"), ("示例快车2", "08:00", "09:00", "80")],
        [("示例慢车3", "17:30", "19:00", "70"), ("示例快车3", "18:00", "19:00", "90")],
    ]
    for leg, rows in zip(request.legs(), pairs):
        records.append({
            "tool": "train_query", "params": leg, "success": True,
            "result": [{
                "station_train_code": name, "start_time": start,
                "arrive_time": end, "price": price, "available": True,
                "currency": "CNY",
            } for name, start, end, price in rows],
        })
    records.extend([
        {"tool": "rag_search", "params": {"query": "苏州 景点"},
         "success": True, "result": "教学假资料：拙政园、苏州博物馆。"},
        {"tool": "gaode_poi_search", "params": {"city": "苏州"},
         "success": True, "result": {"pois": [
             {"id": "demo-garden", "name": "拙政园", "cityname": "苏州市"},
             {"id": "demo-museum", "name": "苏州博物馆", "cityname": "苏州市"},
         ]}},
        {"tool": "gaode_poi_search", "params": {"city": "杭州"},
         "success": True, "result": {"pois": [
             {"id": "demo-lake", "name": "西湖", "cityname": "杭州市"},
         ]}},
    ])
    return records


def make_draft(request):
    activities = [
        ("拙政园", "09:00", "11:00", "tool:4", "demo-garden"),
        ("苏州博物馆", "10:00", "12:00", "tool:4", "demo-museum"),
        ("西湖", "10:00", "12:00", "tool:5", "demo-lake"),
    ]
    return ItineraryDraft.model_validate({"days": [
        {"date": str(day), "city": city, "activities": [{
            "name": name, "start": start, "end": end,
            "kind": "visit", "evidence_id": source, "poi_id": poi_id,
        }]} for (day, city), (name, start, end, source, poi_id)
        in zip(request.calendar(), activities)
    ]})


def show(label, report):
    print(f"\n{label}")
    print("  状态:", report["status"], "/", report["budget_status"])
    print("  小计/预备金/合计:", report["subtotal"], report["reserve"], report["total"])
    print("  车次:", ", ".join(x["label"] for x in report["selected_transport"]))
    print("  搜索组合数/是否完整:", report["combinations_checked"], report["search_complete"])
    if report["errors"]:
        print("  约束错误:", "；".join(report["errors"]))
    if report["missing_prices"]:
        print("  待确认:", "；".join(report["missing_prices"]))


def main():
    print("全部车次、票价与资料均为教学假数据；本脚本不会调用外部服务。")
    request = make_request()
    records = make_records(request)
    draft = make_draft(request)
    print("日期与城市:", [(str(day), city) for day, city in request.calendar()])
    print("交通分段:", request.legs())
    print("完整规划的业务查询步骤数:", len(build_query_plan(request)))
    print("金额舍入 money('1.005'):", money("1.005"))

    report = evaluate_plan(request, draft, records)
    assert report["total"] == "4290.00" and report["schedule_valid"]
    assert report["budget_status"] == "within_budget"
    show("1. 最低费用：5000 元总预算", report)

    fast_request = make_request("4500", "shortest_time")
    report = evaluate_plan(fast_request, draft, records)
    assert report["total"] == "4422.00"
    assert report["selected_transport"][-1]["label"].startswith("示例慢车3")
    show("2. 预算内乘车时间最短：放弃超预算的全快车组合", report)

    report = evaluate_plan(make_request("4000"), draft, records)
    assert report["budget_status"] == "over_budget" and report["remaining"] == "-290.00"
    assert report["allocation_suggestion"] is not None
    show("3. 超预算：原方案超出 290 元，额度建议另行提供", report)
    print("  调整默认额度后的测算:", report["allocation_suggestion"]["total"])

    # Restore evidence IDs after removing a transport record, as IDs use list indexes.
    shortened_draft = deepcopy(draft)
    for day in shortened_draft.days:
        for activity in day.activities:
            activity.evidence_id = f"tool:{int(activity.evidence_id.split(':')[1]) - 1}"
    report = evaluate_plan(request, shortened_draft, records[1:])
    assert report["budget_status"] == "unknown" and report["missing_prices"]
    show("4. 缺少第一段报价：输出已计部分，不能宣布预算达标", report)

    broken = deepcopy(draft)
    broken.days[0].activities[0].start = broken.days[0].activities[0].end
    report = evaluate_plan(request, broken, records)
    assert not report["schedule_valid"]
    show("5. JSON 结构合法，但活动结束不晚于开始：业务校验拒绝", report)

    for value, expected in [(None, "no_budget"), ("0", "over_budget")]:
        report = evaluate_plan(make_request(value), draft, records)
        assert report["budget_status"] == expected
        show(f"6. 预算 {value!r}：缺省预算与零元预算含义不同", report)
    per_person = make_request("1500", scope="per_person")
    assert per_person.total_budget == money("6000")
    print("\n7. 每人预算 1500 × 4 人，全员上限:", per_person.total_budget)

    report = evaluate_plan(request, draft, records, max_combinations=1)
    assert not report["search_complete"]
    show("8. 搜索上限设为 1：只能报告已检查组合", report)

    poisoned_records = deepcopy(records)
    poisoned_records[3]["result"] += " 西湖。"
    weak_city_draft = deepcopy(draft)
    weak_city_draft.days[0].activities[0].name = "西湖"
    weak_city_draft.days[0].activities[0].poi_id = "demo-lake"
    weak_city_draft.days[0].activities[0].evidence_id = "tool:3"
    report = evaluate_plan(request, weak_city_draft, poisoned_records)
    assert not report["schedule_valid"]
    weak_city_draft.days[0].activities[0].evidence_id = "tool:5"
    assert not evaluate_plan(request, weak_city_draft, records)["schedule_valid"]
    print("\n9. 攻略里出现西湖，或直接引用杭州的地图 POI，均不能通过苏州景点的核验。")

    from chat_history_manager import ChatHistoryManager
    from conversation_state import restore_conversation

    lab_root = Path(__file__).resolve().parent
    with tempfile.TemporaryDirectory(prefix="travel-interview-", dir=lab_root) as temp_dir:
        if Path(temp_dir).resolve().parent != lab_root:
            raise RuntimeError("Temporary database must stay inside the learning directory")
        manager = ChatHistoryManager(Path(temp_dir) / "lab.db")
        session = manager.create_session("learner-a", "教学临时会话")
        manager.add_message(session, "user", "教学问题", "learner-a")
        try:
            manager.add_message(session, "ai", "应回滚", "learner-a", state={"bad": {1, 2}})
        except TypeError:
            pass
        else:
            raise AssertionError("Expected state serialization to fail")
        assert len(manager.get_session_messages(session, "learner-a")) == 1
        assert manager.get_user_sessions("learner-a")[0].message_count == 1
        assert manager.load_state(session, "learner-a") is None
        saved = {"planner_context": {"origin": "上海"},
                 "executor_context": {"tool_results": []}, "summarizer_context": None}
        manager.add_message(session, "ai", "教学回答", "learner-a", state=saved)
        _, restored = restore_conversation(manager, session, "learner-a")
        assert restored["planner_context"]["origin"] == "上海"
        assert len(restored["messages"]) == 2
        try:
            manager.get_session_messages(session, "learner-b")
        except PermissionError:
            pass
        else:
            raise AssertionError("Cross-user access should be rejected")
    print("\n10. 临时 SQLite：失败写入回滚，消息与快照恢复成功，跨用户读取被拦截。")
    print("\n全部离线演练断言通过。")


if __name__ == "__main__":
    main()
