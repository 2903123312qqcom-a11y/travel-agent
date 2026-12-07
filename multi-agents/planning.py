"""Pure itinerary validation and cost optimization; never calls a model or API.

Money is calculated with Decimal. Budget allowances are planning inputs, never
hotel/ticket quotations. The optimizer only compares the supplied train results
for the user's city order, dates and activity timetable.
"""
from __future__ import annotations

from collections import Counter
from datetime import date, datetime, time, timedelta
from decimal import Decimal, InvalidOperation, ROUND_CEILING, ROUND_FLOOR, ROUND_HALF_UP
from itertools import product
import json
import re
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


CENT = Decimal("0.01")


def money(value: Any) -> Decimal:
    if isinstance(value, bool):
        raise ValueError("金额不能是布尔值")
    try:
        result = Decimal(str(value).strip().replace("￥", "").replace("¥", ""))
    except (InvalidOperation, TypeError, ValueError) as error:
        raise ValueError("金额必须是有限的非负数") from error
    if not result.is_finite() or result < 0:
        raise ValueError("金额必须是有限的非负数")
    try:
        return result.quantize(CENT, rounding=ROUND_HALF_UP)
    except InvalidOperation as error:
        raise ValueError("金额超出可计算范围") from error


class TripRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    origin: str = Field(min_length=1, max_length=80)
    destinations: list[str] = Field(min_length=1, max_length=8)
    start_date: date
    days: int = Field(ge=1, le=30, strict=True)
    travelers: int = Field(ge=1, le=30, strict=True)
    budget: Decimal | None = None
    budget_scope: Literal["total", "per_person"] = "total"
    rooms: int = Field(ge=1, le=30, strict=True)
    return_to_origin: bool = True
    city_days: list[int] = Field(min_length=1, max_length=8)
    objective: Literal["lowest_cost", "shortest_time"] = "lowest_cost"
    max_daily_minutes: int = Field(default=600, ge=60, le=960, strict=True)
    transfer_buffer_minutes: int = Field(default=30, ge=0, le=180, strict=True)
    hotel_allowance: Decimal = Decimal("240")
    meal_allowance: Decimal = Decimal("80")
    local_transport_allowance: Decimal = Decimal("30")
    ticket_allowance: Decimal = Decimal("80")
    reserve_rate: Decimal = Field(default=Decimal("0.10"), ge=0, le=Decimal("0.50"))
    assumptions: list[str] = Field(default_factory=list)
    flexible_allowances: list[Literal["hotel_allowance", "meal_allowance", "local_transport_allowance", "ticket_allowance"]] = Field(default_factory=list)

    @field_validator("budget", "hotel_allowance", "meal_allowance", "local_transport_allowance", "ticket_allowance", mode="before")
    @classmethod
    def validate_money(cls, value):
        return None if value is None else money(value)

    @field_validator("origin")
    @classmethod
    def clean_origin(cls, value):
        if not value.strip():
            raise ValueError("出发地不能为空")
        return value.strip()

    @field_validator("destinations")
    @classmethod
    def clean_destinations(cls, value):
        cities = [city.strip() for city in value]
        if any(not city or len(city) > 80 for city in cities) or len(set(cities)) != len(cities):
            raise ValueError("目的地必须非空且不能重复")
        return cities

    @field_validator("city_days", mode="before")
    @classmethod
    def strict_city_days(cls, value):
        if not isinstance(value, list) or any(type(count) is not int for count in value):
            raise ValueError("各城市停留天数必须是整数列表")
        return value

    @model_validator(mode="after")
    def validate_trip(self):
        if self.origin in self.destinations:
            raise ValueError("目的地不应重复包含出发地；返程请使用 return_to_origin")
        if self.rooms > self.travelers:
            raise ValueError("房间数不能大于出行人数")
        if len(self.city_days) != len(self.destinations):
            raise ValueError("每个目的地都需要对应的停留天数")
        if any(type(n) is not int or n < 1 for n in self.city_days) or sum(self.city_days) != self.days:
            raise ValueError("各城市停留天数必须为正整数，且合计等于总天数")
        return self

    @property
    def total_budget(self) -> Decimal | None:
        if self.budget is None:
            return None
        return money(self.budget * (self.travelers if self.budget_scope == "per_person" else 1))

    def calendar(self) -> list[tuple[date, str]]:
        cities = [city for city, count in zip(self.destinations, self.city_days) for _ in range(count)]
        return [(self.start_date + timedelta(days=i), city) for i, city in enumerate(cities)]

    def legs(self) -> list[dict]:
        result = []
        previous, offset = self.origin, 0
        for city, count in zip(self.destinations, self.city_days):
            result.append({"origin": previous, "destination": city, "date": (self.start_date + timedelta(days=offset)).isoformat()})
            previous, offset = city, offset + count
        if self.return_to_origin:
            result.append({"origin": previous, "destination": self.origin, "date": self.calendar()[-1][0].isoformat()})
        return result


def request_from_context(context: dict) -> TripRequest:
    """Turn extracted facts into explicit, reproducible planning assumptions."""
    destinations = context.get("destinations") or re.split(r"[,，、→]|然后去|再去", context.get("destination") or "")
    destinations = [str(city).strip() for city in destinations if str(city).strip()]
    origin = (context.get("origin") or "").strip()
    destinations = [city for city in destinations if city != origin]
    missing = []
    for label, value in (("出发地", origin), ("目的地", destinations), ("出发日期", context.get("travel_date")), ("旅行天数", context.get("travel_days")), ("出行人数", context.get("travelers"))):
        if value is None or value == "" or value == [] or value == 0:
            missing.append(label)
    budget = context.get("budget")
    scope = context.get("budget_scope", "unknown")
    if budget is not None and context.get("travelers", 1) != 1 and scope not in ("total", "per_person"):
        missing.append("预算口径（全员总预算或每人预算）")
    if missing:
        raise ValueError("请补充：" + "、".join(missing))
    assumptions = []
    days = context["travel_days"]
    counts = context.get("city_days")
    if not counts:
        if type(days) is not int or days < len(destinations):
            raise ValueError("旅行天数不足以为每个目的地安排至少一天，请减少城市或增加天数")
        base, remainder = divmod(days, len(destinations))
        counts = [base + (i < remainder) for i in range(len(destinations))]
        if len(destinations) > 1:
            assumptions.append("未指定各城市停留时长，先按天数均分，保持用户给出的城市顺序。")
    rooms = context.get("rooms")
    if rooms is None:
        rooms = (context["travelers"] + 1) // 2
        assumptions.append(f"未指定房间数，暂按每间最多2人安排{rooms}间；实际入住政策待确认。")
    return_to_origin = context.get("return_to_origin")
    if return_to_origin is None:
        return_to_origin = True
        assumptions.append("未指定返程要求，暂将最后一天返回出发地计入行程。")
    allowances = {}
    for name, label, default in (("hotel_allowance", "住宿每间每晚", 240), ("meal_allowance", "餐饮每人每天", 80), ("local_transport_allowance", "市内交通每人每天", 30), ("ticket_allowance", "门票每人每天", 80)):
        value = context.get(name)
        allowances[name] = default if value is None else value
        if value is None:
            assumptions.append(f"{label}暂留预算额度{default}元，额度不是实际报价。")
    return TripRequest(
        origin=origin, destinations=destinations, start_date=context["travel_date"], days=days,
        travelers=context["travelers"], budget=budget, budget_scope=scope if scope in ("total", "per_person") else "total",
        rooms=rooms, city_days=counts, return_to_origin=return_to_origin,
        objective=context.get("objective") or "lowest_cost",
        max_daily_minutes=context.get("max_daily_minutes") if context.get("max_daily_minutes") is not None else 600,
        transfer_buffer_minutes=context.get("transfer_buffer_minutes") if context.get("transfer_buffer_minutes") is not None else 30,
        reserve_rate=context.get("reserve_rate") if context.get("reserve_rate") is not None else Decimal("0.10"),
        assumptions=assumptions,
        flexible_allowances=[name for name in allowances if context.get(name) is None],
        **allowances,
    )


class Activity(BaseModel):
    model_config = ConfigDict(extra="forbid")
    name: str = Field(min_length=1, max_length=100)
    start: time
    end: time
    kind: Literal["visit", "rest"] = "visit"
    evidence_id: str | None = None
    poi_id: str | None = Field(default=None, min_length=1, max_length=100)

    @field_validator("start", "end")
    @classmethod
    def minute_precision(cls, value):
        if value.tzinfo is not None or value.second or value.microsecond:
            raise ValueError("活动时间必须是本地 HH:MM，不包含时区或秒数")
        return value


class DayPlan(BaseModel):
    model_config = ConfigDict(extra="forbid")
    date: date
    city: str = Field(min_length=1, max_length=80)
    activities: list[Activity] = Field(default_factory=list, max_length=10)


class ItineraryDraft(BaseModel):
    model_config = ConfigDict(extra="forbid")
    days: list[DayPlan] = Field(min_length=1, max_length=30)


def evidence_records(records: list[dict]) -> dict[str, dict]:
    return {f"tool:{i}": record for i, record in enumerate(records) if record.get("success") is True and not record.get("error")}


def build_query_plan(request: TripRequest) -> list[dict]:
    result = []
    for city in request.destinations:
        for tool, params in (
            ("rag_search", {"query": f"{city} 景点 开放时间 游览时长"}),
            ("gaode_poi_search", {"city": city, "keywords": f"{city} 景点"}),
            ("gaode_weather", {"city": city}),
            ("gaode_hotel_search", {"city": city, "keywords": f"{city} 酒店"}),
        ):
            result.append({"tool": tool, "params": params})
    result.extend({"tool": "train_query", "params": leg} for leg in request.legs())
    return result


def _minute(value: time) -> int:
    return value.hour * 60 + value.minute


def _parse_payload(value):
    if isinstance(value, str):
        try:
            return json.loads(value)
        except (ValueError, TypeError):
            return None
    return value


def amap_pois(value) -> list[dict]:
    """Read the POI list from a structured Amap search or detail response."""
    payload = _parse_payload(value)
    if isinstance(payload, dict):
        if payload.get("error") or str(payload.get("status", "1")) == "0":
            return []
        if "pois" in payload:
            payload = payload["pois"]
        elif "poi" in payload:
            payload = [payload["poi"]]
        elif "data" in payload:
            return amap_pois(payload["data"])
        elif "result" in payload:
            return amap_pois(payload["result"])
        else:
            payload = [payload]
    if not isinstance(payload, list):
        return []
    return [row for row in payload if isinstance(row, dict)
            and isinstance(row.get("id"), str) and row["id"].strip()
            and isinstance(row.get("name"), str) and row["name"].strip()]


def poi_city_fields(row: dict) -> dict[str, str]:
    fields = {key: row[key].strip() for key in ("cityname", "city", "citycode", "adcode")
              if isinstance(row.get(key), str) and row[key].strip()}
    # Some Amap response versions place the municipality in pname.
    if not (fields.get("cityname") or fields.get("city")) and row.get("pname") in (
        "北京市", "上海市", "天津市", "重庆市", "北京", "上海", "天津", "重庆",
    ):
        fields["cityname"] = row["pname"]
    return fields


def poi_matches_city(row: dict, city: str) -> bool:
    fields = poi_city_fields(row)
    city = city.strip().removesuffix("市")
    if city.isascii() and city.isdigit():
        return city in (fields.get("citycode"), fields.get("adcode"))
    names = [fields[key].removesuffix("市") for key in ("cityname", "city")
             if key in fields and not fields[key].isdigit()]
    return bool(names) and all(name == city for name in names)


def _rows(value) -> list[dict]:
    if isinstance(value, list):
        return [item for item in value if isinstance(item, dict)]
    if isinstance(value, dict):
        for key in ("tickets", "trains", "data", "results"):
            if key in value:
                return _rows(value[key])
    return []


def train_options(leg: dict, request: TripRequest, records: list[dict]) -> list[dict]:
    """Accept explicit per-person CNY fares only. POI costs are never room rates."""
    options = []
    for evidence_id, record in evidence_records(records).items():
        if record.get("tool") != "train_query" or any(record.get("params", {}).get(k) != v for k, v in leg.items()):
            continue
        for row in _rows(_parse_payload(record.get("result"))):
            try:
                if row.get("currency", "CNY") not in ("CNY", "RMB", "人民币"):
                    continue
                if row.get("date", leg["date"]) != leg["date"]:
                    continue
                start_time = time.fromisoformat(row.get("start_time") or row.get("departure_time") or "")
                end_time = time.fromisoformat(row.get("arrive_time") or row.get("arrival_time") or "")
                if any(t.tzinfo is not None or t.second or t.microsecond for t in (start_time, end_time)):
                    continue
                if row.get("arrival_date", leg["date"]) != leg["date"]:
                    continue
                start, end = _minute(start_time), _minute(end_time)
                # Overnight trains need lodging-night reconciliation, so do not silently use them.
                if not 0 <= start < end <= 1439:
                    continue
                prices = row.get("prices")
                if isinstance(prices, dict):
                    fares = list(prices.items())
                else:
                    fares = [(row.get("seat_type", "票价"), row.get("price", row.get("ticket_price")))]
                for seat, raw in fares:
                    details = raw if isinstance(raw, dict) else {}
                    try:
                        price = money(details.get("price") if details else raw)
                    except ValueError:
                        continue
                    availability = details.get("available", row.get("available"))
                    if availability in (False, 0, "0", "无", "无票", "售罄"):
                        continue
                    number = row.get("station_train_code") or row.get("train_code") or row.get("train_no") or "查询返回车次"
                    options.append({
                        "label": f"{number} {seat}", **leg, "start": start, "end": end,
                        "duration": end - start, "unit_price": price,
                        "amount": money(price * request.travelers), "evidence_id": evidence_id,
                        "availability_confirmed": availability is True or availability == "有" or (type(availability) is int and availability > 0),
                    })
            except (ValueError, TypeError, InvalidOperation):
                continue
    # Distinct seats/trains can share timings. Remove duplicate returned offers only.
    unique = {}
    for option in options:
        key = (option["label"], option["start"], option["end"], option["amount"])
        unique.setdefault(key, option)
    return list(unique.values())


def validate_schedule(request: TripRequest, draft: ItineraryDraft, records: list[dict]) -> list[str]:
    errors = []
    expected = request.calendar()
    if [(day.date, day.city) for day in draft.days] != expected:
        errors.append("每日日期、城市或天数与已确认的城市停留安排不一致")
    sources = evidence_records(records)
    points = {source_id: amap_pois(record.get("result")) for source_id, record in sources.items()
              if record.get("tool") == "gaode_poi_search"}
    for day in draft.days:
        previous = None
        active = 0
        for activity in day.activities:
            start, end = _minute(activity.start), _minute(activity.end)
            if end <= start:
                errors.append(f"{day.date} {activity.name}结束时间必须晚于开始时间")
            if previous is not None and start < previous + request.transfer_buffer_minutes:
                errors.append(f"{day.date} 活动重叠或没有预留{request.transfer_buffer_minutes}分钟转场时间")
            previous = end
            if activity.kind == "visit":
                active += max(0, end - start)
                matches = [row for row in points.get(activity.evidence_id, [])
                           if row["id"] == activity.poi_id]
                if not matches or not all(
                    row["name"].strip() == activity.name.strip() and poi_matches_city(row, day.city)
                    for row in matches
                ):
                    errors.append(f"{day.date} {activity.name}的高德 POI ID、名称或所属城市无法核验")
            elif activity.name not in ("休息", "午休", "用餐", "早餐", "午餐", "晚餐", "自由休息"):
                errors.append("rest只允许休息和用餐，不能用于跳过景点来源校验")
        if active > request.max_daily_minutes:
            errors.append(f"{day.date} 游览时长超过每日上限")
    return list(dict.fromkeys(errors))


def _compatible(options: list[dict], request: TripRequest, draft: ItineraryDraft) -> bool:
    by_day = {}
    for day in draft.days:
        intervals = [(_minute(a.start), _minute(a.end)) for a in day.activities]
        active = sum(_minute(a.end) - _minute(a.start) for a in day.activities if a.kind == "visit")
        by_day[day.date.isoformat()] = (intervals, active)
    last = None
    for option in options:
        if option.get("start") is None:
            continue
        if last and (option["date"], option["start"]) < (last["date"], last["end"] + request.transfer_buffer_minutes):
            return False
        last = option
        intervals, active = by_day[option["date"]]
        intervals.append((option["start"], option["end"]))
        by_day[option["date"]] = (intervals, active + option["duration"])
    for intervals, active in by_day.values():
        ordered = sorted(intervals)
        if any(b[0] < a[1] + request.transfer_buffer_minutes for a, b in zip(ordered, ordered[1:])):
            return False
        if active + max(0, len(ordered) - 1) * request.transfer_buffer_minutes > request.max_daily_minutes:
            return False
    # Activities must happen after arrival and before leaving their city.
    for day in draft.days:
        visits = [a for a in day.activities if a.kind == "visit"]
        for option in options:
            if option["date"] != day.date.isoformat() or option.get("start") is None:
                continue
            if option["destination"] == day.city and visits and min(_minute(a.start) for a in visits) < option["end"] + request.transfer_buffer_minutes:
                return False
            if option["origin"] == day.city and visits and max(_minute(a.end) for a in visits) + request.transfer_buffer_minutes > option["start"]:
                return False
    return True


def budget_items(request: TripRequest) -> list[dict]:
    items = []
    nights = Counter(city for _, city in request.calendar()[:-1])
    for city, count in nights.items():
        items.append({"category": "住宿额度", "label": f"{city}：{request.rooms}间 × {count}晚", "unit_price": request.hotel_allowance, "quantity": request.rooms * count, "amount": money(request.hotel_allowance * request.rooms * count), "source": "allowance"})
    for category, unit in (("餐饮额度", request.meal_allowance), ("市内交通额度", request.local_transport_allowance), ("门票额度", request.ticket_allowance)):
        quantity = request.travelers * request.days
        items.append({"category": category, "label": f"{request.travelers}人 × {request.days}天", "unit_price": unit, "quantity": quantity, "amount": money(unit * quantity), "source": "allowance"})
    return items


def evaluate_plan(request: TripRequest, draft: ItineraryDraft, records: list[dict], max_combinations: int = 50000) -> dict:
    if type(max_combinations) is not int or max_combinations < 1:
        raise ValueError("候选组合检查上限必须是正整数")
    errors = validate_schedule(request, draft, records)
    items = budget_items(request)
    fixed = sum((item["amount"] for item in items), Decimal(0))
    groups, missing = [], []
    for leg in request.legs():
        choices = train_options(leg, request, records)
        if not choices:
            label = f"{leg['date']} {leg['origin']}→{leg['destination']}交通价格/时刻"
            missing.append(label)
            choices = [{**leg, "label": "交通待确认", "amount": None, "duration": 0, "start": None, "end": None}]
        groups.append(choices)
    count, best, cheapest, exhausted = 0, None, None, True
    # Bounded exhaustive search: no discretization or rounded-down budget buckets.
    if not errors:
        for combination in product(*groups):
            if count >= max_combinations:
                exhausted = False
                break
            count += 1
            choices = list(combination)
            if not _compatible(choices, request, draft):
                continue
            subtotal = fixed + sum((option["amount"] or Decimal(0) for option in choices), Decimal(0))
            reserve = money(subtotal * request.reserve_rate)
            candidate = {"choices": choices, "subtotal": subtotal, "reserve": reserve, "total": subtotal + reserve, "duration": sum(option["duration"] for option in choices)}
            if cheapest is None or (candidate["total"], candidate["duration"]) < (cheapest["total"], cheapest["duration"]):
                cheapest = candidate
            if request.total_budget is not None and candidate["total"] > request.total_budget:
                continue
            key = (candidate["duration"], candidate["total"]) if request.objective == "shortest_time" else (candidate["total"], candidate["duration"])
            if best is None or key < best[0]:
                best = (key, candidate)
    selected = best[1] if best else cheapest
    if selected is None:
        if not errors:
            errors.append("查询返回的交通候选无法同时满足活动时间、转场缓冲和每日时长上限")
        selected = {"choices": [], "subtotal": fixed, "reserve": money(fixed * request.reserve_rate), "duration": 0}
        selected["total"] = selected["subtotal"] + selected["reserve"]
        missing = list(dict.fromkeys(missing + ["可执行的交通组合"]))
    for option in selected["choices"]:
        items.append({"category": "城际交通", "label": f"{option['origin']}→{option['destination']} {option['label']}", "quantity": request.travelers, "unit_price": option.get("unit_price"), "amount": option["amount"], "source": "tool" if option.get("evidence_id") else "unknown"})
    limit = request.total_budget
    status = "unknown" if missing else "no_budget" if limit is None else "over_budget" if selected["total"] > limit else "within_budget"
    warnings = list(request.assumptions)
    warnings.append("住宿、餐饮、市内交通和门票按预算额度计入，实际价格、房态、开放时间及现场接驳仍需核实。")
    warnings.append("所有同行者暂按全价交通票计费，儿童或老人优惠未提前扣减。")
    if any(not option.get("availability_confirmed") for option in selected["choices"]):
        warnings.append("部分车次未返回明确余票，价格和可购买性需再次确认。")
    if any(not any(a.kind == "visit" for a in day.activities) for day in draft.days):
        warnings.append("部分日期尚无有来源依据的景点安排。")
    if not exhausted:
        warnings.append(f"候选组合较多，本次仅检查前{max_combinations}种，不保证已找到全部候选中的最优组合。")
    report = {
        "request": request.model_dump(mode="json"), "days": draft.model_dump(mode="json")["days"],
        "schedule_valid": not errors, "errors": errors, "warnings": warnings,
        "missing_prices": missing, "budget_status": status, "items": items,
        "subtotal": selected["subtotal"], "reserve": selected["reserve"], "total": selected["total"],
        "budget_limit": limit, "remaining": None if limit is None else limit - selected["total"],
        "per_person": money(selected["total"] / request.travelers),
        "selected_transport": selected["choices"], "combinations_checked": count, "search_complete": exhausted,
        "status": "invalid" if errors else "incomplete" if missing else "over_budget" if status == "over_budget" else "conditional",
    }
    if not errors and any(not any(a.kind == "visit" for a in day.activities) for day in draft.days):
        report["status"] = "incomplete"
    report["sources"] = [
        {"id": source_id, "label": "高德地点查询：" + record.get("params", {}).get("city", "")}
        for source_id, record in evidence_records(records).items()
        if not errors and any(a.evidence_id == source_id and a.kind == "visit" for day in draft.days for a in day.activities)
    ]
    report["allocation_suggestion"] = suggest_allocation(request, report)
    return json.loads(json.dumps(report, ensure_ascii=False, default=str))


def suggest_allocation(request: TripRequest, report: dict) -> dict | None:
    """Offer a lower spending allocation, without altering explicit user amounts.

    Floors are adjustable planning policy, not evidence of market availability.
    Unknown transport costs must be resolved before suggesting a complete budget.
    """
    limit = request.total_budget
    if limit is None or report["missing_prices"] or report["errors"] or report["total"] <= limit:
        return None
    target = (limit / (1 + request.reserve_rate)).quantize(CENT, rounding=ROUND_FLOOR)
    items = [dict(item) for item in report["items"]]
    subtotal = report["subtotal"]
    changes = []
    # Cut discretionary admission allocation first, then default accommodation.
    for field, category, floor in (("ticket_allowance", "门票额度", 0), ("hotel_allowance", "住宿额度", 120), ("local_transport_allowance", "市内交通额度", 20), ("meal_allowance", "餐饮额度", 50)):
        if field not in request.flexible_allowances:
            continue
        for item in items:
            if item["category"] != category or subtotal <= target:
                continue
            old = item["unit_price"]
            reduction = ((subtotal - target) / item["quantity"]).quantize(CENT, rounding=ROUND_CEILING)
            new = max(min(old, money(floor)), old - reduction)
            if new == old:
                continue
            item["unit_price"] = new
            amount = money(new * item["quantity"])
            subtotal -= item["amount"] - amount
            item["amount"] = amount
            changes.append({"category": category, "label": item["label"], "old_unit": old, "new_unit": new})
    if not changes:
        return None
    total = subtotal + money(subtotal * request.reserve_rate)
    return {"changes": changes, "total": total, "remaining": limit - total, "fits_allocation": total <= limit,
            "note": "仅调整未由用户指定的预算额度，保留人数、天数、房间数、明确额度和预备金；低价房源、免费景点及其他实际开销尚未核实。"}


def empty_draft(request: TripRequest) -> ItineraryDraft:
    return ItineraryDraft(days=[DayPlan(date=day, city=city) for day, city in request.calendar()])


def render_report(report: dict) -> str:
    """Render computed values directly so a language model cannot rewrite totals."""
    request = TripRequest.model_validate(report["request"])
    lines = ["**行程与预算测算**", f"路线：{request.origin} → " + " → ".join(request.destinations) + (f" → {request.origin}" if request.return_to_origin else ""), f"出发：{request.start_date}；{request.days}天、{request.travelers}人、{request.rooms}间房。"]
    if report["errors"]:
        lines += ["", "**当前方案未通过时间约束检查，暂不能作为可执行行程。**"] + [f"- {error}" for error in report["errors"]]
    else:
        for day in report["days"]:
            lines += ["", f"**{day['date']} · {day['city']}**"]
            for option in report["selected_transport"]:
                if option["date"] == day["date"]:
                    timing = "时刻待确认" if option["start"] is None else f"{option['start'] // 60:02d}:{option['start'] % 60:02d}–{option['end'] // 60:02d}:{option['end'] % 60:02d}"
                    lines.append(f"- 交通：{option['origin']}→{option['destination']}，{option['label']}，{timing}。")
            for activity in day["activities"]:
                source = f"（资料{int(activity['evidence_id'].split(':')[1]) + 1}）" if activity.get("kind") == "visit" and activity.get("evidence_id") else ""
                lines.append(f"- {activity['start'][:5]}–{activity['end'][:5]}：{activity['name']}{source}")
            if not day["activities"]:
                lines.append("- 景点与游览时间待确认。")
    lines += ["", "**费用明细（人民币，全员合计）**"]
    for item in report["items"]:
        cost = "价格待确认" if item["amount"] is None else f"{item['unit_price']}元 × {item['quantity']} = {item['amount']}元"
        lines.append(f"- {item['category']}：{item['label']}；{cost}。")
    prefix = "已计部分" if report["missing_prices"] else "测算"
    lines += [f"- {prefix}小计：{report['subtotal']}元；预备金（{request.reserve_rate * 100:g}%）：{report['reserve']}元。", f"- {prefix}合计：**{report['total']}元**；人均{report['per_person']}元。"]
    if report["budget_limit"] is not None:
        lines.append(f"- 全员预算上限：{report['budget_limit']}元。")
    if report["budget_status"] == "over_budget":
        shortfall = -Decimal(report["remaining"])
        certainty = "按当前额度和已查交通候选，至少" if report["search_complete"] else "本次已检查候选中的最低费用方案"
        lines.append(f"**{certainty}超出预算{shortfall}元。** 可减少天数/城市、降低住宿额度或增加预算；不得视为已经满足预算。")
    elif report["budget_status"] == "within_budget":
        lines.append(f"按当前预算额度测算，剩余{report['remaining']}元；实际价格仍待核实。")
    elif report["missing_prices"]:
        lines.append("**交通费用或时刻尚不完整，以上不是完整总价，暂不能判断预算是否足够。**")
    else:
        lines.append("未设置预算上限，本次仅计算费用，不作预算达标判断。")
    if report["missing_prices"]:
        lines += ["待补充：" + "；".join(report["missing_prices"]) + "。"]
    suggestion = report.get("allocation_suggestion")
    if suggestion:
        lines += ["", "**可调整的节约额度方案（需要按新额度询价）**"]
        for change in suggestion["changes"]:
            lines.append(f"- {change['category']}（{change['label']}）：每单位{change['old_unit']}元调整为{change['new_unit']}元。")
        lines.append(f"调整后含预备金测算合计{suggestion['total']}元。" + (f"额度内剩余{suggestion['remaining']}元。" if suggestion["fits_allocation"] else f"仍差{-Decimal(suggestion['remaining'])}元，需要改变行程条件。"))
        lines.append(suggestion["note"])
    if report.get("sources"):
        lines += ["", "**活动资料来源**"] + [f"- 资料{int(source['id'].split(':')[1]) + 1}：{source['label']}" for source in report["sources"]]
    lines += ["", "**测算前提与待确认事项**"] + [f"- {warning}" for warning in report["warnings"]]
    lines.append("仅比较本次返回的同日火车候选，并保持指定城市顺序；未覆盖航班、自驾、过夜交通或全部市场报价。")
    return "\n".join(lines)
