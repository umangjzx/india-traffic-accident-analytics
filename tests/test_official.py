import json

import pytest
import requests
from fastapi.testclient import TestClient

from trafficrisk import api, official
from trafficrisk.official import OfficialDataError


def table(name_field, cols, tn, total):
    return {"title": "t", "updated_date": "2026-06-29T00:00:00Z", "records": [
        {"sl__no_": "1", name_field: "Kerala", **{c: 1 for c in cols}},
        {"sl__no_": "23", name_field: "Tamil Nadu", **dict(zip(cols, tn))},
        {"sl__no_": "Total", name_field: "Total", **dict(zip(cols, total))}]}


class Resp:
    def __init__(self, status=200, body=None):
        self.status_code, self._b = status, body

    def json(self):
        if self._b is None:
            raise ValueError("not json")
        return self._b


class Fake:
    """Serves every configured resource from the real column map with deterministic numbers."""

    def __init__(self, fail_first=0, status=200):
        self.calls, self.fail_first, self.status = [], fail_first, status

    def get(self, url, params=None, headers=None, timeout=None):
        assert headers and headers["User-Agent"] == official.USER_AGENT
        self.calls.append(url)
        if len(self.calls) <= self.fail_first:
            raise requests.ConnectionError("down")
        if self.status != 200:
            return Resp(self.status)
        for metric, parts in official.RESOURCES.items():
            for rid, _t, nf, cols in parts:
                if rid in url:
                    base = {"accidents": 1000, "fatal_accidents": 300, "killed": 350, "injured": 800}[metric]
                    cs = list(cols.values())
                    return Resp(200, table(nf, cs, [base + i for i in range(len(cs))], [base * 10 + i for i in range(len(cs))]))
        return Resp(404)


def snap():
    return official.build_snapshot("SECRET-KEY-123", Fake(), today="2026-01-01", pause=0)


def test_build_snapshot_has_every_metric_and_year():
    s = snap()
    for m in official.RESOURCES:
        assert set(s[m]) == set(official.YEARS)
    assert s["accidents"]["2021"] == {"state": 1000, "india": 10000}
    assert s["accidents"]["2024"]["state"] == 1001  # 2023-24 come from a second table
    official.validate(s)
    assert "SECRET-KEY-123" not in json.dumps(s)  # the API key is never stored


def test_rates_are_computed_from_the_right_columns():
    r = official.rates(snap())["2021"]["tamil_nadu"]
    assert r["accidents"] == 1000 and r["fatal_share_pct"] == 30.0 and r["killed_per_100_accidents"] == 35.0


def test_retries_transient_failures_then_succeeds():
    f = Fake(fail_first=2)
    body = official.fetch(official.RESOURCES["killed"][0][0], "k", f, pause=0)
    assert body["records"] and len(f.calls) == 3


def test_gives_up_after_the_retries_and_never_invents_numbers():
    with pytest.raises(OfficialDataError, match="did not answer"):
        official.fetch("x", "k", Fake(fail_first=9), tries=3, pause=0)
    with pytest.raises(OfficialDataError, match="HTTP 403"):
        official.fetch("x", "k", Fake(status=403), pause=0)


def test_changed_table_layout_is_an_error_not_a_guess():
    recs = table("state_ut", ["_2021"], [5], [50])["records"]
    with pytest.raises(OfficialDataError, match="column for 2022"):
        official.parse_table(recs, "state_ut", {"2021": "_2021", "2022": "_2022"})
    with pytest.raises(OfficialDataError, match="no 'Goa' row"):
        official.parse_table(recs, "state_ut", {"2021": "_2021"}, state="Goa")


@pytest.mark.parametrize("bad", ["NA", "", None, -3, "abc", True])
def test_non_numeric_cells_are_rejected(bad):
    with pytest.raises(OfficialDataError):
        official._num(bad)


def test_validate_catches_impossible_data():
    s = snap()
    s["fatal_accidents"]["2022"]["state"] = s["accidents"]["2022"]["state"] + 1
    with pytest.raises(OfficialDataError, match="more fatal accidents"):
        official.validate(s)
    s = snap()
    s["killed"]["2023"]["state"] = 1
    with pytest.raises(OfficialDataError, match="fewer deaths"):
        official.validate(s)
    s = snap()
    del s["injured"]["2024"]
    with pytest.raises(OfficialDataError, match="expected years"):
        official.validate(s)


def test_committed_snapshot_is_valid_and_plausible():
    s = official.load_snapshot()
    official.validate(s)
    r = official.rates(s)
    for y in official.YEARS:
        assert 0 < r[y]["tamil_nadu"]["fatal_share_pct"] < 100
    assert s["accidents"]["2024"]["india"] > s["accidents"]["2024"]["state"] > 0


def test_load_snapshot_reports_a_broken_file(tmp_path):
    p = tmp_path / "s.json"
    p.write_text("{not json")
    with pytest.raises(OfficialDataError):
        official.load_snapshot(p)
    with pytest.raises(OfficialDataError):
        official.load_snapshot(tmp_path / "missing.json")


def test_api_endpoint_serves_the_snapshot_and_503s_without_it(monkeypatch, tmp_path):
    c = TestClient(api.app)
    j = c.get("/official/tamilnadu").json()
    assert j["state"] == "Tamil Nadu" and set(j["years"]) == set(official.YEARS) and "not published" in j["note"]
    monkeypatch.setattr(official, "SNAPSHOT", tmp_path / "none.json")
    monkeypatch.setattr(api, "load_snapshot", lambda: official.load_snapshot(tmp_path / "none.json"))
    r = c.get("/official/tamilnadu")
    assert r.status_code == 503 and "refresh" in r.json()["detail"]
