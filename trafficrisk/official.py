"""Official Tamil Nadu road-accident statistics, 2021-2024, from data.gov.in (Ministry of Road Transport and Highways).

These are state-level yearly totals, NOT accident records. They cannot train the record-level model; they are an
independent yardstick to compare it against. A committed snapshot (data/tamilnadu_official.json) keeps the API and the
tests offline; `python -m trafficrisk.official refresh` rebuilds it (needs DATA_GOV_IN_API_KEY in the environment or .env).
"""
from __future__ import annotations

import json
import os
import sys
import time
from datetime import date
from pathlib import Path

import requests

STATE = "Tamil Nadu"
ROOT = Path(__file__).resolve().parents[1]
SNAPSHOT = ROOT / "data" / "tamilnadu_official.json"
API = "https://api.data.gov.in/resource/{rid}"
# data.gov.in stalls requests that carry the default python-requests User-Agent, so identify as a browser-compatible client
USER_AGENT = "Mozilla/5.0 (compatible; trafficrisk/2.0)"
YEARS = ("2021", "2022", "2023", "2024")

KILLED = "state___ut___wise_total_number_of_persons_killed_in_road_accidents_during___"
INJURED = "state___ut___wise_total_number_of_persons_injured_in_road_accidents_during___"

# metric -> list of (resource id, title, state-name field, {year: column}); a metric may span two tables
RESOURCES: dict[str, list[tuple[str, str, str, dict[str, str]]]] = {
    "accidents": [
        ("2e4c9d75-01a2-4438-a891-7c0ddb72c2c2", "Number of Road Accidents, 2021 and 2022", "state_ut", {"2021": "_2021", "2022": "_2022"}),
        ("6c3587e4-71ca-4e59-9251-9d884aee5c57", "Increase/Decrease in Number of Road Accidents, 2023 to 2024", "state_ut",
         {"2023": "_2023__in_number_", "2024": "_2024__in_number_"}),
    ],
    "fatal_accidents": [
        ("913fd0c6-35f2-43be-acee-9240f677226a", "Number of Fatal Road Accidents, 2021 to 2024", "state_ut",
         {"2021": "_2021", "2022": "_2022", "2023": "_2023", "2024": "_2024___number"}),
    ],
    "killed": [
        ("c3af8cc2-5861-46fd-9a28-2e2075402ca6", "Persons Killed in Road Accidents, 2021 to 2024", "state_ut",
         {"2021": KILLED + "2021", "2022": KILLED + "2022", "2023": KILLED + "2023", "2024": KILLED + "2024___number"}),
    ],
    "injured": [
        ("69e505c6-bcb4-40ac-b7f4-7f114ed3e586", "Persons Injured in Road Accidents, 2021 to 2024", "state_ut",
         {"2021": INJURED + "2021", "2022": INJURED + "2022", "2023": INJURED + "2023", "2024": INJURED + "2024___number"}),
    ],
}


class OfficialDataError(RuntimeError):
    """The portal answered, but not with the table we expected. Never papered over with made-up numbers."""


def fetch(resource_id: str, key: str, session=requests, limit: int = 200, tries: int = 4, pause: float = 4.0) -> dict:
    """GET one resource. The portal is slow and occasionally times out, so retry transient failures only."""
    last = "unknown"
    for attempt in range(tries):
        try:
            r = session.get(API.format(rid=resource_id), params={"api-key": key, "format": "json", "limit": limit},
                           headers={"User-Agent": USER_AGENT}, timeout=90)
        except requests.RequestException as exc:
            last = type(exc).__name__
        else:
            if r.status_code == 200:
                try:
                    body = r.json()
                except ValueError as exc:
                    raise OfficialDataError("data.gov.in returned something that is not JSON") from exc
                if not isinstance(body.get("records"), list) or not body["records"]:
                    raise OfficialDataError(f"resource {resource_id} has no records")
                return body
            if r.status_code < 500 and r.status_code != 429:
                raise OfficialDataError(f"data.gov.in returned HTTP {r.status_code} for resource {resource_id}")
            last = f"HTTP {r.status_code}"
        if attempt < tries - 1:
            time.sleep(pause * (attempt + 1))
    raise OfficialDataError(f"data.gov.in did not answer for resource {resource_id} after {tries} tries ({last})")


def _num(v) -> int:
    if isinstance(v, bool) or v in (None, "", "NA", "-"):
        raise OfficialDataError(f"unexpected non-numeric value {v!r}")
    try:
        n = int(float(str(v).replace(",", "")))
    except ValueError as exc:
        raise OfficialDataError(f"unexpected non-numeric value {v!r}") from exc
    if n < 0:
        raise OfficialDataError(f"negative count {n}")
    return n


def _row(records: list[dict], name_field: str, wanted: str) -> dict:
    for r in records:
        if str(r.get(name_field, "")).strip().lower() == wanted.lower():
            return r
    raise OfficialDataError(f"table has no {wanted!r} row")


def parse_table(records: list[dict], name_field: str, columns: dict[str, str], state: str = STATE) -> dict[str, dict[str, int]]:
    """{year: {"state": n, "india": n}} using the explicit year -> column map. A missing column is an error."""
    s, total = _row(records, name_field, state), _row(records, name_field, "Total")
    out = {}
    for year, col in columns.items():
        if col not in s or col not in total:
            raise OfficialDataError(f"column for {year} is missing: the portal may have changed this table")
        out[year] = {"state": _num(s[col]), "india": _num(total[col])}
    return out


def build_snapshot(key: str, session=requests, today: str | None = None, pause: float = 4.0) -> dict:
    snap: dict = {"state": STATE, "retrieved": today or date.today().isoformat(),
                  "source": "data.gov.in (Ministry of Road Transport and Highways)", "resources": {}}
    for metric, parts in RESOURCES.items():
        series: dict[str, dict[str, int]] = {}
        snap["resources"][metric] = []
        for rid, title, name_field, columns in parts:
            body = fetch(rid, key, session, pause=pause)
            series.update(parse_table(body["records"], name_field, columns))
            snap["resources"][metric].append({"id": rid, "title": body.get("title", title), "portal_updated": body.get("updated_date")})
        snap[metric] = dict(sorted(series.items()))
    return snap


def validate(snap: dict) -> None:
    """Internal consistency of a snapshot; raises OfficialDataError."""
    for metric in RESOURCES:
        if set(snap[metric]) != set(YEARS):
            raise OfficialDataError(f"{metric}: expected years {YEARS}, got {tuple(snap[metric])}")
        for y, v in snap[metric].items():
            if v["state"] > v["india"]:
                raise OfficialDataError(f"{metric} {y}: state exceeds the all-India total")
    for y in YEARS:
        if snap["fatal_accidents"][y]["state"] > snap["accidents"][y]["state"]:
            raise OfficialDataError(f"{y}: more fatal accidents than accidents")
        if snap["killed"][y]["state"] < snap["fatal_accidents"][y]["state"]:
            raise OfficialDataError(f"{y}: fewer deaths than fatal accidents")


def rates(snap: dict) -> dict[str, dict[str, dict[str, float]]]:
    """Per year, for Tamil Nadu and for India: fatal share of recorded accidents, deaths and injured per 100 accidents."""
    out: dict[str, dict[str, dict[str, float]]] = {}
    for y in YEARS:
        row = {}
        for who in ("state", "india"):
            a = snap["accidents"][y][who]
            row["tamil_nadu" if who == "state" else "india"] = {
                "accidents": a,
                "fatal_share_pct": round(100 * snap["fatal_accidents"][y][who] / a, 1),
                "killed_per_100_accidents": round(100 * snap["killed"][y][who] / a, 1),
                "injured_per_100_accidents": round(100 * snap["injured"][y][who] / a, 1),
            }
        out[y] = row
    return out


def load_snapshot(path: Path = SNAPSHOT) -> dict:
    try:
        snap = json.loads(Path(path).read_text(encoding="utf-8"))
        validate(snap)
        return snap
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise OfficialDataError(f"snapshot unavailable or malformed: {type(exc).__name__}") from exc


def _key_from_env() -> str:
    key = os.environ.get("DATA_GOV_IN_API_KEY", "")
    envfile = ROOT / ".env"
    if not key and envfile.exists():
        for line in envfile.read_text(encoding="utf-8", errors="ignore").splitlines():
            if line.startswith("DATA_GOV_IN_API_KEY="):
                key = line.split("=", 1)[1].strip().strip("'\"")
    return key


if __name__ == "__main__":
    if sys.argv[1:] != ["refresh"]:
        raise SystemExit("usage: python -m trafficrisk.official refresh   (needs DATA_GOV_IN_API_KEY in the environment or .env)")
    k = _key_from_env()
    if not k:
        raise SystemExit("DATA_GOV_IN_API_KEY is not set")
    s = build_snapshot(k)
    validate(s)
    SNAPSHOT.parent.mkdir(exist_ok=True)
    SNAPSHOT.write_text(json.dumps(s, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {SNAPSHOT.relative_to(ROOT)} for {', '.join(YEARS)}")
