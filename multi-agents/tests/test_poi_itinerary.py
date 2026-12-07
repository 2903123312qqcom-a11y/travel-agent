import json
import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import graph.workflow as workflow
from agent_nodes.executor_agent import enrich_itinerary_pois
from planning import ItineraryDraft, request_from_context, validate_schedule


REQUEST = request_from_context({
    "origin": "上海", "destinations": ["苏州"], "travel_date": "2026-12-10",
    "travel_days": 1, "travelers": 2,
})
GARDEN = {"id": "garden", "name": "拙政园", "cityname": "苏州市", "citycode": "0512"}
LAKE = {"id": "lake", "name": "西湖", "cityname": "杭州市", "citycode": "0571"}


def record(*points):
    return {"tool": "gaode_poi_search", "params": {"city": "苏州"}, "success": True,
            "result": json.dumps({"pois": points}, ensure_ascii=False)}


def draft(name="拙政园", poi_id="garden"):
    return {"days": [{"city": "苏州", "date": "2026-12-10", "activities": [{
        "name": name, "poi_id": poi_id, "evidence_id": "tool:0", "kind": "visit",
        "start": "12:00", "end": "13:00",
    }]}]}


class PoiValidationTests(unittest.TestCase):
    def test_accepts_exact_id_name_and_city(self):
        self.assertEqual(validate_schedule(REQUEST, ItineraryDraft.model_validate(draft()), [record(GARDEN)]), [])

    def test_rejects_cross_city_even_when_query_names_the_right_city(self):
        self.assertTrue(validate_schedule(
            REQUEST, ItineraryDraft.model_validate(draft("西湖", "lake")), [record(GARDEN, LAKE)]))

    def test_rejects_same_name_with_wrong_id_and_missing_city(self):
        for point in ({**GARDEN, "id": "another"}, {"id": "garden", "name": "拙政园", "address": "苏州市东北街178号"}):
            with self.subTest(point=point):
                self.assertTrue(validate_schedule(
                    REQUEST, ItineraryDraft.model_validate(draft()), [record(point)]))

    def test_rejects_name_substrings_and_guide_only_evidence(self):
        self.assertTrue(validate_schedule(
            REQUEST, ItineraryDraft.model_validate(draft("拙政", "garden")), [record(GARDEN)]))
        guide = {"tool": "rag_search", "params": {"query": "苏州景点"}, "success": True,
                 "result": "苏州行程建议：拙政园"}
        self.assertTrue(validate_schedule(REQUEST, ItineraryDraft.model_validate(draft()), [guide]))


class PoiWorkflowTests(unittest.IsolatedAsyncioTestCase):
    async def run_graph(self, poi_record, responses):
        async def main(_):
            return {"next_agent": "planner"}

        async def planner(_):
            return {"planner_context": {"trip_request": REQUEST.model_dump(mode="json")}}

        async def executor(_):
            return {"executor_context": {"tool_results": [poi_record]}}

        model = SimpleNamespace(ainvoke=AsyncMock(side_effect=[
            SimpleNamespace(content=json.dumps(response, ensure_ascii=False)) for response in responses
        ]))
        profile = SimpleNamespace(format_profile_for_prompt=lambda _: "")
        with patch.multiple(workflow, main_agent_node=main, planner_agent_node=planner,
                            executor_agent_node=executor), patch(
            "agent_nodes.itinerary_agent.make_itinerary_model", return_value=model
        ), patch("agent_nodes.itinerary_agent.get_profile_manager", return_value=profile):
            result = await workflow.create_travel_planning_graph().ainvoke({
                "messages": [], "user_id": "fixture", "user_query": "苏州一日游",
            })
        return result, model

    async def test_graph_retries_cross_city_and_renders_verified_poi(self):
        result, model = await self.run_graph(record(GARDEN, LAKE), [draft("西湖", "lake"), draft()])
        self.assertEqual(model.ainvoke.await_count, 2)
        report = result["executor_context"]["planning_report"]
        self.assertTrue(report["schedule_valid"])
        self.assertEqual(report["days"][0]["activities"][0]["poi_id"], "garden")
        self.assertIn("拙政园", result["summarizer_context"]["final_summary"])

    async def test_graph_preserves_pending_itinerary_when_no_poi_is_verified(self):
        result, model = await self.run_graph(record(LAKE), [])
        model.ainvoke.assert_not_awaited()
        report = result["executor_context"]["planning_report"]
        self.assertEqual(report["days"][0]["activities"], [])
        self.assertIn("景点待确认", result["summarizer_context"]["final_summary"])

    async def test_detail_lookup_attaches_city_only_to_matching_id(self):
        manager = SimpleNamespace(call_tool=AsyncMock(side_effect=[
            json.dumps({"pois": [GARDEN]}, ensure_ascii=False),
            json.dumps({"pois": [LAKE]}, ensure_ascii=False),
        ]))
        result = await enrich_itinerary_pois(manager, {"pois": [
            {"id": "garden", "name": "拙政园"}, {"id": "unknown", "name": "未知景点"},
        ]})
        self.assertEqual(result["pois"][0]["cityname"], "苏州市")
        self.assertNotIn("cityname", result["pois"][1])
