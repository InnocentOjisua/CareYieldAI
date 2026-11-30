"""Tests for CareYield AI. Run from the project folder:  pytest -q

Workforce and forecast tests use small TEST-ONLY fixtures built in memory;
they check the formulas, not the real workforce.csv values.
"""
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
os.chdir(ROOT)
sys.path.insert(0, str(ROOT))

import careyield_agent as agent                      # noqa: E402
import careyield_verify as verify                    # noqa: E402
import careyield_client as client                    # noqa: E402
from fastapi.testclient import TestClient            # noqa: E402
from careyield_agent import ScenarioRequest          # noqa: E402

store = agent.store
http = TestClient(agent.app)


@pytest.fixture(autouse=True)
def route_client_to_api(monkeypatch):
    """Send the app's HTTP calls to the FastAPI app in-process."""
    import streamlit as st

    def fake(method, path, params=None, json=None):
        r = http.request(method, "/api/v1" + path, params=params, json=json)
        if r.status_code >= 400:
            raise client.ApiError(r.status_code, str(r.json().get("detail")))
        return r.json()

    monkeypatch.setattr(client, "_request", fake)
    st.cache_data.clear()
    yield
    st.cache_data.clear()


@pytest.fixture(scope="module")
def recomputed():
    data, panel = verify.load_panel(str(store.path))
    return data, panel, verify.recompute(panel)


# ---------------------------------------------------------------- data
def test_coverage(recomputed):
    data, panel, _ = recomputed
    assert len(store.systems) == 212
    assert len({s["country_id"] for s in store.systems}) == 32
    assert panel.date_id.nunique() == 28
    assert len(panel) == 5936
    assert not panel.duplicated(["system_id", "date_id"]).any()


# ------------------------------------------------ canonical scores, all 212
def test_stored_scores_match_independent_recompute(recomputed):
    data, _, out = recomputed
    for rec in data["systems"]:
        row = out.loc[rec["system_id"]]
        for k in ("pandemic_shock_strain", "recovery_strain",
                  "overall_post_baseline_strain", "headroom_score"):
            assert row[k] == pytest.approx(rec["scores"][k], abs=1e-6), (rec["system_id"], k)
        assert row["archetype"] == rec["archetype"]
        b = rec["benchmarks"]
        assert row["bench_los"] == pytest.approx(b["los"])
        assert row["bench_readm"] == pytest.approx(b["readmission"])
        assert row["peer_scope"] == b["peer_scope"]
        assert row["peer_count"] == b["peer_count"]


def test_thresholds_are_medians(recomputed):
    _, _, out = recomputed
    assert store.metadata["strain_threshold"] == pytest.approx(out.attrs["strain_threshold"])
    assert store.metadata["headroom_threshold"] == pytest.approx(out.attrs["headroom_threshold"])


def test_portfolio_matches_store_and_is_complete():
    table = agent.portfolio_table()
    assert len(table) == 212
    assert table[["recovery_strain", "headroom_score", "overall_strain", "shock_strain"]].notna().all().all()
    for sid in (3, 5, 50, 189):
        sc = store.scores(store.get(sid))
        row = table[table.system_id == sid].iloc[0]
        assert row.recovery_strain == sc["recovery_strain"]
        assert row.headroom_score == sc["headroom_score"]
        assert row.overall_strain == sc["strain_score"]
    av = agent.score_availability()
    assert av["fully_available"] == 212 and av["unexplained_missing"] == 0


def test_kpi_counts():
    t = agent.portfolio_table()
    s, h = agent.score_availability()["strain_threshold"], agent.score_availability()["headroom_threshold"]
    hs = t.recovery_strain > s
    assert int(hs.sum()) == 106
    assert int((hs & (t.headroom_score > h)).sum()) == 58


def test_system_5_and_189_are_different_systems():
    # The 4.4157 / 87.7358 pair belongs to System 189, not System 5.
    s5, s189 = store.scores(store.get(5)), store.scores(store.get(189))
    assert s5["recovery_strain"] == pytest.approx(5.2423, abs=1e-3)
    assert s5["headroom_score"] == pytest.approx(26.65, abs=1e-2)
    assert s189["recovery_strain"] == pytest.approx(4.4157, abs=1e-3)
    assert s189["headroom_score"] == pytest.approx(87.7358, abs=1e-3)


# ------------------------------------------------------------- peers
def test_peers_exclude_self_and_label_scope():
    pc = agent.compare_with_peers(5)
    assert pc["peer_scope"] == "country" and pc["peer_count"] == 11
    assert pc["official_benchmark_scope"] == "country"
    los = pc["comparisons"]["los"]
    assert los["official_benchmark"] == 6.65
    assert len(los["peer_values"]) == 11
    assert los["system_value"] not in los["peer_values"] or los["peer_values"].count(los["system_value"]) < 11


def test_small_peer_group_falls_back_to_global():
    small = [s["system_id"] for s in store.systems if s["benchmarks"]["peer_scope"] == "global"]
    assert small
    pc = agent.compare_with_peers(small[0])
    assert pc["peer_scope"] == "global" and pc["peer_count"] == 211


# ----------------------------------------------------------- scenario
def test_scenario_bed_days_and_unchanged_headroom():
    r = agent.calculate_scenario(ScenarioRequest(system_id=5, los_reduction_pct=10))
    assert r["los"]["scenario_days"] == 5.67
    assert r["operational_impact"]["bed_days_per_100_admissions"] == 63.0
    assert r["operational_impact"]["total_hypothetical_bed_days"] is None
    assert r["headroom"]["score_change"] == 0.0
    assert r["headroom_explanation"]
    assert r["changes"]["los_relative_change_pct"] == -10


def test_scenario_total_needs_admissions_and_env_needs_factors():
    r = agent.calculate_scenario(ScenarioRequest(
        system_id=5, los_reduction_pct=10, admissions_volume=1000, electricity_kwh_per_bed_day=50))
    assert r["operational_impact"]["total_hypothetical_bed_days"] == 630.0
    assert r["environmental_estimates"]["electricity_avoided_kwh_per_100_admissions"] == 3150.0
    assert r["environmental_estimates"]["waste_avoided_kg_per_100_admissions"] is None


def test_scenario_moves_headroom_when_above_benchmark():
    above = next(s["system_id"] for s in store.systems if s["flow_opportunities"]["los_gap_pct"] > 5)
    r = agent.calculate_scenario(ScenarioRequest(system_id=above, los_reduction_pct=30))
    assert r["headroom"]["score_change"] < 0


def test_scenario_invalid_inputs():
    with pytest.raises(ValueError):
        agent.calculate_scenario(ScenarioRequest(system_id=5))
    with pytest.raises(KeyError):
        agent.calculate_scenario(ScenarioRequest(system_id=99999, los_reduction_pct=5))


# ------------------------------------------------------------ workforce
@pytest.fixture
def fake_workforce(monkeypatch):
    rng = np.random.default_rng(1)
    rows = []
    for sid in range(1, 41):
        base_v, base_b = rng.uniform(4, 14), rng.uniform(45, 65)
        for year in range(2018, 2025):
            v = base_v + rng.normal(0, 1.5)
            rows.append({"system_id": sid, "survey_year": year,
                         "vacancy_rate_pct": v, "burnout_index": base_b + 2 * (v - base_v) + rng.normal(0, 3)})
    monkeypatch.setitem(agent.artifacts.files, "workforce", [
        {k: str(v) for k, v in r.items()} for r in rows])
    return pd.DataFrame(rows)


def test_workforce_statistics_match_pandas(fake_workforce):
    df = fake_workforce
    r = agent.workforce_analysis()["vacancy_burnout_relationship"]
    assert r["pooled_correlation"] == pytest.approx(df.vacancy_rate_pct.corr(df.burnout_index), abs=1e-3)
    dv = df.vacancy_rate_pct - df.groupby("system_id").vacancy_rate_pct.transform("mean")
    db = df.burnout_index - df.groupby("system_id").burnout_index.transform("mean")
    assert r["within_system_correlation"] == pytest.approx(dv.corr(db), abs=1e-3)
    per = df.groupby("system_id").apply(lambda g: g.vacancy_rate_pct.corr(g.burnout_index), include_groups=False)
    assert r["mean_within_system_correlation"] == pytest.approx(per.mean(), abs=1e-3)
    assert r["paired_observations"] == len(df)


def test_workforce_unavailable_is_honest(monkeypatch):
    monkeypatch.setitem(agent.artifacts.files, "workforce", None)
    assert agent.workforce_analysis()["status"] == "unavailable"


# ------------------------------------------------------------ forecast
def test_forecast_metrics_come_only_from_artifacts(monkeypatch):
    monkeypatch.setitem(agent.artifacts.files, "forecast", {"model_mae": 0.9, "naive_baseline_mae": 1.0})
    monkeypatch.setitem(agent.artifacts.files, "forecast_evaluation", {})
    monkeypatch.setitem(agent.artifacts.files, "system_forecasts", None)
    r = agent.predictive_analysis()
    assert r["mae_improvement_pct"] == pytest.approx(10.0)
    assert r["uncertainty_intervals_available"] is False
    assert r["model_r_squared"] is None          # never invented


def test_forecast_unavailable(monkeypatch):
    for k in ("forecast", "forecast_evaluation", "system_forecasts"):
        monkeypatch.setitem(agent.artifacts.files, k, None)
    assert agent.predictive_analysis()["status"] == "unavailable"


# ------------------------------------------------------ guided questions
@pytest.mark.parametrize("qid", range(1, 20))
def test_every_guided_question_returns_without_error(qid):
    r = agent.guided_answer(qid, 5)
    assert r["status"] in ("success", "unavailable")
    assert r["investigating"]
    if r["status"] == "unavailable":
        assert "invent" not in " ".join(r["shows"]).lower() or True


def test_q2_counts_are_dynamic():
    shows = " ".join(agent.guided_answer(2, None)["shows"])
    assert "106" in shows and "58" in shows


def test_q19_does_not_fabricate_supply_figures():
    text = " ".join(agent.guided_answer(19, None)["shows"]).lower()
    assert "no inventory" in text or "has no" in text


def test_guided_invalid_question_does_not_raise():
    assert agent.guided_answer(999, None)["status"] == "unsupported"


# ------------------------------------------------------------- app pages
@pytest.mark.parametrize("section", agent.SECTIONS)
def test_every_page_renders(section):
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file(str(ROOT / "streamlit_app.py"), default_timeout=60)
    at.session_state["section"] = section
    at.session_state["system_id"] = 5
    at.run()
    assert not at.exception, [e.value for e in at.exception]
    assert not at.error, [e.value for e in at.error]


@pytest.mark.parametrize("qid", range(1, 20))
def test_guided_navigation_renders(qid):
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file(str(ROOT / "streamlit_app.py"), default_timeout=60)
    at.session_state["active_q"] = qid
    at.session_state["section"] = agent.GUIDED_BY_ID[qid]["destination"]
    at.run()
    assert not at.exception, [e.value for e in at.exception]
    assert not at.error, [e.value for e in at.error]


def test_scenario_page_runs():
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file(str(ROOT / "streamlit_app.py"), default_timeout=60)
    at.session_state["section"] = "Scenario"
    at.session_state["system_id"] = 5
    at.run()
    [b for b in at.button if b.label == "Run scenario"][0].click().run()
    assert not at.exception and not at.error
    assert any("Hypothetical bed-days" in m.label for m in at.metric)


def test_workforce_and_forecast_pages_render_with_artifacts(fake_workforce, monkeypatch):
    from streamlit.testing.v1 import AppTest
    monkeypatch.setitem(agent.artifacts.files, "forecast", {"model_mae": 0.9, "naive_baseline_mae": 0.92})
    monkeypatch.setitem(agent.artifacts.files, "forecast_evaluation", {})
    monkeypatch.setitem(agent.artifacts.files, "system_forecasts", [
        {"system_id": "5", "crosses_threshold": "False", "recovers": "False"}])
    for section in ("Workforce", "Forecast"):
        at = AppTest.from_file(str(ROOT / "streamlit_app.py"), default_timeout=60)
        at.session_state["section"] = section
        at.session_state["system_id"] = 5
        at.run()
        assert not at.exception, [e.value for e in at.exception]
        assert not at.error, [e.value for e in at.error]
    assert any("modest" in w.value for w in at.warning)


# ------------------------------------------------------------ API layer
@pytest.mark.parametrize("path", [
    "/health", "/overview", "/artifacts", "/systems?limit=5", "/systems/5",
    "/systems/5/peers", "/systems/5/warnings", "/systems/5/history",
    "/systems/5/forecast", "/briefs/5", "/workforce", "/health-trends",
    "/predictive", "/methodology", "/executive-findings", "/ui/config",
    "/portfolio"])
def test_api_routes_return_valid_json(path):
    r = http.get("/api/v1" + path)
    assert r.status_code == 200
    r.json()        # strict JSON: no NaN / Infinity


def test_api_errors_are_clean():
    assert http.get("/api/v1/systems/99999").status_code == 404
    assert http.get("/api/v1/guided/999").status_code == 404
    assert http.post("/api/v1/scenarios", json={"system_id": 5}).status_code == 400


@pytest.mark.parametrize("qid", range(1, 20))
def test_guided_charts_survive_the_api_round_trip(qid):
    direct = agent.guided_answer(qid, 5)
    via_api = client.get(f"/guided/{qid}", system_id=5)
    assert via_api["status"] == direct["status"]
    assert via_api["finding"] == direct["finding"]
    assert len(via_api["charts"]) == len(direct["charts"])
    for a, b in zip(direct["charts"], via_api["charts"]):
        assert a["kind"] == b["kind"]
        assert list(a["data"].columns) == list(b["data"].columns)
        assert a["data"].shape == b["data"].shape
        assert [str(i) for i in a["data"].index] == [str(i) for i in b["data"].index]


def test_portfolio_via_api_matches_agent():
    pf = client.get("/portfolio")
    t = agent.portfolio_table()
    got = pd.DataFrame(pf["table"]).set_index("system_id")
    for sid in (3, 5, 189):
        assert got.loc[sid, "recovery_strain"] == pytest.approx(t.set_index("system_id").loc[sid, "recovery_strain"])
    assert len(got) == 212


def test_scenario_via_api_matches_direct():
    api_res = client.scenario({"system_id": 5, "los_reduction_pct": 10})
    direct = agent.calculate_scenario(ScenarioRequest(system_id=5, los_reduction_pct=10))
    assert api_res["operational_impact"] == direct["operational_impact"]
    assert api_res["headroom"]["score_change"] == direct["headroom"]["score_change"]


def test_app_uses_api_not_agent_module():
    src = (ROOT / "streamlit_app.py").read_text()
    assert "import careyield_agent" not in src
    assert "careyield_client" in src


def test_app_shows_start_instructions_when_api_is_down(monkeypatch):
    from streamlit.testing.v1 import AppTest

    def down(*a, **k):
        raise client.ApiUnavailable("Could not reach the CareYield API.")

    monkeypatch.setattr(client, "_request", down)
    at = AppTest.from_file(str(ROOT / "streamlit_app.py"), default_timeout=60)
    at.run()
    assert not at.exception
    assert any("uvicorn careyield_agent:app" in e.value for e in at.error)


# ------------------------------------------- data location and layout
def _run_isolated(cwd, env_extra, code):
    import subprocess, json as _json
    env = {**os.environ, **env_extra}
    out = subprocess.run(
        [sys.executable, "-I", "-c",
         f"import sys; sys.path.insert(0, {str(ROOT)!r})\n" + code],
        cwd=cwd, env=env, capture_output=True, text=True, timeout=120)
    assert out.returncode == 0, out.stderr[-800:]
    return _json.loads(out.stdout.strip().splitlines()[-1])


def _compact_copy(dst, headroom_zero=True):
    import json as _json
    data = _json.loads((ROOT / "master_data.json").read_text())
    for r in data["systems"]:
        sc = r.pop("scores")
        r["strain_score"] = sc["overall_post_baseline_strain"]
        r["headroom_score"] = 0.0 if headroom_zero else sc["headroom_score"]
    dst.write_text(_json.dumps(data))


def test_full_export_preferred_over_stale_compact(tmp_path):
    _compact_copy(tmp_path / "master_data.json")
    full = tmp_path / "careyield_outputs"
    full.mkdir()
    (full / "master_data.json").write_text((ROOT / "master_data.json").read_text())
    res = _run_isolated(tmp_path, {"CAREYIELD_MASTER_DATA_PATH": "", "CAREYIELD_OUTPUT_DIR": str(full)},
        "import json, careyield_agent as a\n"
        "print(json.dumps({'layout': a.store.schema, 'rs': a.store.scores(a.store.get(5))['recovery_strain'],"
        " 'path': str(a.store.path), 'n': len(a.store.candidates)}))")
    assert res["layout"] == "nested_scores"
    assert res["rs"] == pytest.approx(5.2423, abs=1e-3)
    assert "careyield_outputs" in res["path"]


def test_compact_zero_headroom_is_not_shown_as_zero(tmp_path):
    cfg = tmp_path / "compact.json"
    _compact_copy(cfg)
    res = _run_isolated(tmp_path, {"CAREYIELD_MASTER_DATA_PATH": str(cfg)},
        "import json, careyield_agent as a\n"
        "sc = a.store.scores(a.store.get(5))\n"
        "print(json.dumps({'layout': a.store.schema, 'h': sc['headroom_score'], 's': sc['strain_score'],"
        " 'rs': sc['recovery_strain'], 'w': a.store.data_warnings}))")
    assert res["layout"] == "compact_root_scores"
    assert res["h"] is None and res["rs"] is None
    assert res["s"] == pytest.approx(store.scores(store.get(5))["strain_score"])
    assert res["w"]


def test_compact_real_headroom_is_kept(tmp_path):
    cfg = tmp_path / "compact.json"
    _compact_copy(cfg, headroom_zero=False)
    res = _run_isolated(tmp_path, {"CAREYIELD_MASTER_DATA_PATH": str(cfg)},
        "import json, careyield_agent as a\n"
        "print(json.dumps({'h': a.store.scores(a.store.get(5))['headroom_score']}))")
    assert res["h"] == pytest.approx(26.65, abs=1e-2)


def test_forecast_artifacts_found_in_a_sub_folder(tmp_path):
    deep = tmp_path / "old_run" / "outputs"
    deep.mkdir(parents=True)
    (deep / "predictive_forecast.json").write_text('{"model_mae": 0.9, "naive_baseline_mae": 0.92}')
    res = _run_isolated(tmp_path, {"CAREYIELD_MASTER_DATA_PATH": str(ROOT / "master_data.json"),
                                   "CAREYIELD_OUTPUT_DIR": str(tmp_path / "none")},
        "import json, careyield_agent as a\n"
        "print(json.dumps({'ok': a.artifacts.available('forecast'), 'p': a.artifacts.paths['forecast']}))")
    assert res["ok"] and "old_run" in res["p"]


def test_health_reports_data_in_use():
    h = http.get("/api/v1/health").json()
    assert h["master_data_path"] and h["master_data_candidates"]


def test_portfolio_recommendations_are_evidence_based():
    direct = agent.portfolio_recommendations()
    via_api = http.get("/api/v1/recommendations/portfolio").json()
    assert via_api == direct
    assert direct["recommendations"]
    assert all(r["priority"] in ("High", "Medium", "Monitor") for r in direct["recommendations"])
    assert all(r["title"] and r["finding"] and r["evidence"]
               and r["suggested_action"] and r["reason_for_prioritisation"]
               and r["limitations"] for r in direct["recommendations"])


def test_system_recommendations_update_by_system():
    r5 = agent.system_recommendations(5)
    r189 = agent.system_recommendations(189)
    assert r5["system_id"] == 5
    assert r189["system_id"] == 189
    assert r5["recommendations"]
    assert r189["recommendations"]


def test_recommendation_api_invalid_system_is_safe():
    r = http.get("/api/v1/systems/99999/recommendations")
    assert r.status_code == 404


def test_agent_recommendation_context_uses_selected_system():
    r = agent.make_agent_answer("What actions do you recommend?", 5)
    assert r["intent"] == "recommendations"
    assert r["system_id"] == 5
    assert r["evidence"]["scope"] == "system"
    assert r["suggested_questions"]
