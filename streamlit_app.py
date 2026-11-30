"""CareYield AI - Streamlit application (v5.3, API client).

Start the API first, then this app:

    uvicorn careyield_agent:app --port 8000
    streamlit run streamlit_app.py

This file only renders. Every number comes from the FastAPI service
through careyield_client.py (CAREYIELD_API_URL, default
http://127.0.0.1:8000/api/v1). Navigation is driven by
st.session_state["section"] (no JavaScript). The assistant is a
rule-based keyword router with fixed, evidence-backed guided analyses.
It is not a language model.
"""
import sys
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent))

import careyield_client as api      # noqa: E402
from careyield_client import ApiError, ApiUnavailable  # noqa: E402

st.set_page_config(page_title="CareYield AI", layout="wide")

NA = "Not available"


def as_float(value):
    if isinstance(value, bool) or value is None or value == "":
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if number == number else None


@st.cache_data(show_spinner=False, ttl=300)
def call(name: str, *args):
    """Cached API call by client-function name (data is read-only)."""
    return getattr(api, name)(*args)


try:
    CFG = call("config")
except ApiUnavailable as exc:
    st.title("CareYield AI")
    st.error(f"{exc} Start the API with:  uvicorn careyield_agent:app --port 8000")
    st.caption("Then reload this page. To use another address set "
               "CAREYIELD_API_URL.")
    st.stop()
except ApiError as exc:
    st.title("CareYield AI")
    if exc.status == 404:
        try:
            found = api.health()
            found_text = (f" It reports version {found.get('version')} "
                          f"and data file {found.get('data_file')}.")
        except Exception:
            found_text = " It does not answer /health either."
        st.error(
            "The API at " + api.BASE_URL + " is running but is an older "
            "version without the routes this app needs (Not Found). Stop "
            "the old server, make sure careyield_agent.py is the version "
            "5.3.0 file, then start it again: uvicorn careyield_agent:app "
            "--port 8000. Check http://127.0.0.1:8000/api/v1/health shows "
            "version 5.3.0." + found_text)
        st.info("Quick workaround: start the new API on a free port, e.g. "
                "uvicorn careyield_agent:app --port 8001, then set "
                "CAREYIELD_API_URL=http://127.0.0.1:8001/api/v1 before "
                "starting Streamlit.")
    else:
        st.error(f"The API returned an error: {exc.detail}")
    st.stop()

IDS = CFG["system_ids"]
SECTIONS = CFG["sections"]
GUIDED_QUESTIONS = CFG["guided_questions"]
GUIDED_BY_ID = {q["id"]: q for q in GUIDED_QUESTIONS}
SECTION_GUIDANCE = CFG["section_guidance"]
SYNTHETIC_DISCLOSURE = CFG["synthetic_disclosure"]
META = CFG["metadata"]

SHORT_DISCLOSURE = (
    "Synthetic data: performance, workforce and spending figures are "
    "simulated; country attributes are real. Decision support only."
)

PHASE_TEXT = (
    "Pre-pandemic 2018 Q1-2020 Q1 | Acute pandemic 2020 Q2-2021 Q3 | "
    "Recovery 2021 Q4-2022 Q4 | Post-pandemic 2023 Q1-2024 Q4"
)


# ----------------------------------------------------------------- helpers
def esc(text) -> str:
    """Escape $ so currency is not rendered as LaTeX."""
    return str(text).replace("$", "\\$")


def na(value, digits=2) -> str:
    number = as_float(value)
    if number is None:
        return NA
    return f"{number:,.{digits}f}"


def signed(value, digits=2, unit="") -> str:
    number = as_float(value)
    if number is None:
        return NA
    return f"{number:+,.{digits}f}{unit}"


def cached_guided(question_id: int, system_id: int) -> dict:
    return call("guided", question_id, system_id)


# ------------------------------------------------------------ session state
st.session_state.setdefault("section", "Portfolio")
st.session_state.setdefault("system_id", IDS[0])
st.session_state.setdefault("active_q", None)
st.session_state.setdefault("q_pick", None)
st.session_state.setdefault("free_result", None)


def go(destination, system_id=None):
    st.session_state["section"] = destination
    if system_id is not None and int(system_id) in IDS:
        st.session_state["system_id"] = int(system_id)


def take_me_there():
    qid = st.session_state.get("q_pick")
    if qid is None:
        return
    st.session_state["active_q"] = qid
    st.session_state["section"] = GUIDED_BY_ID[qid]["destination"]


def ask_followup(qid):
    st.session_state["q_pick"] = qid
    st.session_state["active_q"] = qid
    st.session_state["section"] = GUIDED_BY_ID[qid]["destination"]


def clear_active():
    st.session_state["active_q"] = None


def back_to_answer():
    qid = st.session_state.get("active_q")
    if qid:
        st.session_state["section"] = GUIDED_BY_ID[qid]["destination"]


def open_selected_system():
    sid = st.session_state.get("portfolio_open")
    if sid is not None:
        go("System", sid)


def run_free_text():
    text = (st.session_state.get("free_text") or "").strip()
    if not text:
        return
    try:
        st.session_state["free_result"] = api.ask(
            text, st.session_state.get("system_id"))
    except Exception as exc:  # the assistant must never crash the app
        st.session_state["free_result"] = {
            "answer": "The assistant could not answer that "
                      f"({type(exc).__name__}). The dashboard is unaffected.",
            "evidence": {}
        }


# ------------------------------------------------------------------ sidebar
with st.sidebar:
    st.markdown("### CareYield AI")

    st.selectbox("Selected system", IDS, key="system_id")
    system_id = st.session_state["system_id"]
    try:
        rec = call("system", system_id)
    except (ApiError, ApiUnavailable) as exc:
        st.error(f"System data unavailable: {exc}")
        st.stop()
    sc = rec["scores"]
    st.caption(
        f"{rec.get('country_name') or 'Country ' + str(rec.get('country_id'))}"
        f" | {rec.get('archetype')}")
    c1, c2 = st.columns(2)
    c1.metric("Recovery strain", na(sc["recovery_strain"]))
    c2.metric("Headroom", na(sc["headroom_score"]))

    section_now = st.session_state["section"]
    with st.expander("CareYield AI Assistant", expanded=False):
        st.caption(esc(SECTION_GUIDANCE.get(section_now, "")))
        st.caption("Choose a guided question or ask about the selected system.")
        st.selectbox(
            "What would you like to investigate?",
            options=[q["id"] for q in GUIDED_QUESTIONS],
            format_func=lambda i: f"{i}. {GUIDED_BY_ID[i]['text']}",
            index=None, placeholder="Choose a question...", key="q_pick")
        picked = st.session_state.get("q_pick")
        if picked:
            st.caption(f"Opens: {GUIDED_BY_ID[picked]['destination']}")
        st.button("Take me there", type="primary", on_click=take_me_there,
                  disabled=picked is None, width="stretch")

        active = st.session_state.get("active_q")
        if active and GUIDED_BY_ID[active]["destination"] != section_now:
            st.button("Back to your guided answer", on_click=back_to_answer,
                      width="stretch")

        st.text_input("Or ask in your own words", key="free_text",
                      placeholder="e.g. Compare this system with its peers")
        st.button("Ask", on_click=run_free_text, key="free_ask")
        res = st.session_state.get("free_result")
        if res:
            st.write(esc(res.get("answer", "")))
            if res.get("suggested_questions"):
                st.caption("Try: " + "; ".join(res["suggested_questions"][:4]))
        with st.expander("About the assistant"):
            st.caption(
                "This is a rule-based assistant using supplied data, not a "
                "language model. Free-text questions use the selected system; "
                "unsupported questions may not receive an answer.")

    with st.expander("API connection"):
        st.caption(f"Address: {api.BASE_URL}")
        st.caption(f"Service version: {CFG.get('version')}")



# --------------------------------------------------------------- main header
st.title("CareYield AI")
st.caption(SHORT_DISCLOSURE)

with st.expander("Data transparency"):
    st.write(esc(SYNTHETIC_DISCLOSURE))
    st.write("Analysis periods: " + PHASE_TEXT + ".")
    st.write(
        "The dataset has no inventory, stock availability, stockout, "
        "procurement, supplier, healthcare waste, energy, emissions or "
        "admissions-volume measurements. CareYield AI does not analyse them.")

st.selectbox("Go to", SECTIONS, key="section", label_visibility="collapsed")
section = st.session_state["section"]


# ---------------------------------------------------------- guided answer UI
def render_chart(chart):
    data = chart.get("data")
    st.markdown(f"**{esc(chart['title'])}**")
    if data is None or len(data) == 0:
        st.caption("No data available for this view.")
        return
    kind = chart["kind"]
    if kind == "line":
        st.line_chart(data)
    elif kind == "bar":
        st.bar_chart(data)
    elif kind == "scatter":
        kwargs = {"x": chart["x"], "y": chart["y"]}
        if chart.get("color"):
            kwargs["color"] = chart["color"]
        st.scatter_chart(data, **kwargs)
    else:
        hide = isinstance(data.index, pd.RangeIndex)
        st.dataframe(data, hide_index=hide, width="stretch")
    if chart.get("caption"):
        st.caption(esc(chart["caption"]))


def render_answer_body(qid, ans, key_prefix):
    if ans["status"] != "success":
        st.warning("This analysis is unavailable. No substitute answer "
                   "has been invented.")
    if ans.get("finding") and ans["status"] == "success":
        st.success(esc(ans["finding"]))
    if ans.get("source") == "notebook":
        st.caption("Source: precomputed in the project notebook. The "
                   "workforce file is not available to the app, so this "
                   "finding is shown as recorded, not recalculated.")
    elif ans["status"] == "success":
        st.caption("Source: calculated by the app from the supplied data.")
    st.markdown("**What you are investigating**")
    st.write(esc(ans["investigating"]))
    st.markdown("**What the data shows**")
    for line in ans["shows"]:
        st.markdown("- " + esc(line))
    for chart in ans["charts"]:
        render_chart(chart)
    if ans.get("matters"):
        st.markdown("**Why it matters**")
        st.write(esc(ans["matters"]))
    with st.expander("Caveats and limits", expanded=False):
        for c in ans["caveats"]:
            if c != SYNTHETIC_DISCLOSURE:    # disclosed once, in the header
                st.markdown("- " + esc(c))
    ns = ans.get("next_step")
    if ns:
        st.markdown("**Where to go next**")
        st.write(esc(ns["text"]))
        fq = ns.get("question_id")
        same_dest = (
            fq is not None
            and GUIDED_BY_ID[fq]["destination"] == ns["destination"]
            and ns.get("system_id") is None
        )
        if same_dest:
            st.button(ns["button"], key=f"{key_prefix}_next_{qid}",
                      on_click=ask_followup, args=(fq,))
        else:
            st.button(ns["button"], key=f"{key_prefix}_open_{qid}",
                      on_click=go, args=(ns["destination"], ns.get("system_id")))
            if fq is not None:
                st.button("Then ask: " + GUIDED_BY_ID[fq]["text"],
                          key=f"{key_prefix}_fq_{qid}",
                          on_click=ask_followup, args=(fq,))


def render_guided_panel(current_section):
    qid = st.session_state.get("active_q")
    if not qid or GUIDED_BY_ID[qid]["destination"] != current_section:
        return
    try:
        ans = cached_guided(qid, st.session_state["system_id"])
    except Exception as exc:
        st.error(f"The assistant could not complete this analysis "
                 f"({type(exc).__name__}). The rest of the dashboard is "
                 "unaffected.")
        return
    with st.container(border=True):
        st.markdown("**CareYield AI Assistant** (rule-based guided analysis)")
        st.caption(esc(f"Guided question {qid}: {ans['question']}"))
        render_answer_body(qid, ans, "panel")
        st.button("Close this answer", key=f"close_{qid}",
                  on_click=clear_active)


def guided_expanders(qids, key_prefix):
    """Questions as collapsed expanders; the active one starts open."""
    active = st.session_state.get("active_q")
    for qid in qids:
        if qid == active:
            continue                    # already shown in the assistant panel
        q = GUIDED_BY_ID[qid]
        with st.expander(f"{qid}. {q['text']}"):
            try:
                render_answer_body(
                    qid, cached_guided(qid, st.session_state["system_id"]),
                    key_prefix)
            except Exception as exc:
                st.error(f"This analysis could not be displayed "
                         f"({type(exc).__name__}).")


# ------------------------------------------------------------------ sections
def history_df(system_id):
    return pd.DataFrame(call("history", system_id)["history"])


def section_portfolio():
    st.subheader("Portfolio: strain and patient-flow opportunity")
    pf = call("portfolio")
    ov, avail = pf["overview"], pf["availability"]
    table = pd.DataFrame(pf["table"])
    for col in ("recovery_strain", "overall_strain", "shock_strain",
                "headroom_score"):
        table[col] = pd.to_numeric(table[col], errors="coerce")
    s_thr, h_thr = avail["strain_threshold"], avail["headroom_threshold"]

    hs = table["recovery_strain"] > s_thr if s_thr else pd.Series(False, index=table.index)
    ho = table["headroom_score"] > h_thr if h_thr else pd.Series(False, index=table.index)
    high, both = int(hs.sum()), int((hs & ho).sum())

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Systems", ov["total_systems"])
    m2.metric("Countries", ov["total_countries"])
    m3.metric("High-strain systems", high)
    m4.metric("High strain with high flow opportunity", both)
    if high:
        st.info(esc(
            f"{both} of {high} high-strain systems ({both / high:.1%}) also "
            "have high flow opportunity. That is a reason to investigate "
            "patient flow before committing capital. It is not proof that "
            "those systems do not need additional beds."))
    missing_scores = int(table[["recovery_strain", "headroom_score"]]
                         .isna().any(axis=1).sum())
    if missing_scores:
        st.caption(f"{missing_scores} of {len(table)} systems have no score "
                   "available and are left out of the counts and chart.")
    st.caption(
        f"High strain = recovery strain above the median of all systems "
        f"({na(s_thr)}). High flow opportunity = Headroom above the median "
        f"({na(h_thr, 1)}). Medians split the portfolio by construction, so "
        "classes show relative position, not absolute need.")

    st.markdown("**Recommended next step**")
    try:
        rec_portfolio = call("portfolio_recommendations")
        recommendations = rec_portfolio["recommendations"]
        if recommendations:
            render_recommendation(recommendations[0])
        if len(recommendations) > 1:
            with st.expander(f"More portfolio recommendations ({len(recommendations) - 1})"):
                for recommendation in recommendations[1:]:
                    render_recommendation(recommendation)
    except Exception as exc:
        st.warning(f"Portfolio recommendations unavailable: {type(exc).__name__}.")

    measure = st.selectbox(
        "Strain measure for the chart",
        ["recovery_strain", "overall_strain", "shock_strain"],
        format_func=lambda c: {
            "recovery_strain": "Recovery strain (basis of 'high strain')",
            "overall_strain": "Overall post-baseline strain",
            "shock_strain": "Pandemic-shock strain"}[c])
    plot = table.dropna(subset=[measure, "headroom_score"])
    left, right = st.columns([3, 2])
    with left:
        st.scatter_chart(plot, x=measure, y="headroom_score",
                         color="archetype", height=380)
        skipped = len(table) - len(plot)
        if skipped:
            st.caption(f"{skipped} systems omitted because a score is not "
                       "available.")
    with right:
        st.bar_chart(pd.Series(ov["classification_counts"], name="systems"),
                     horizontal=True, height=380)

    with st.expander("Explore system records"):
        f1, f2, f3 = st.columns([2, 2, 1])
        countries = sorted(table["country"].dropna().unique())
        pick_c = f1.multiselect("Country", countries)
        pick_a = f2.multiselect("Archetype", sorted(table["archetype"].dropna().unique()))
        search = f3.text_input("System ID")
        view = table.copy()
        if pick_c:
            view = view[view["country"].isin(pick_c)]
        if pick_a:
            view = view[view["archetype"].isin(pick_a)]
        if search.strip():
            view = view[view["system_id"].astype(str).str.contains(search.strip())]
        view = view.sort_values("recovery_strain", ascending=False,
                                na_position="last")
        cols = ["system_id", "country", "archetype", "recovery_strain",
                "overall_strain", "shock_strain", "headroom_score", "score_status"]
        st.dataframe(view[cols].round(3), hide_index=True, width="stretch",
                     height=300)       # missing scores stay empty, never zero
        ids = list(view["system_id"].astype(int))
        if ids:
            o1, o2 = st.columns([1, 3])
            o1.selectbox("Open system", ids, key="portfolio_open",
                         label_visibility="collapsed")
            o2.button("Open this system in the System page",
                      on_click=open_selected_system)

    with st.expander("Executive findings and actionable insights"):
        fnd = call("findings")
        ex = fnd.get("executive_summary") or {}
        ai = fnd.get("actionable_insights") or {}
        for x in ex.get("findings", []):
            st.markdown(esc(f"**{x.get('number')}. {x.get('headline')}** - {x.get('detail')}"))
        if ex.get("recommendation"):
            st.info(esc(ex["recommendation"]))
        for x in ai.get("insights", []):
            st.markdown(esc(f"- **{x.get('insight')}** Evidence: {x.get('evidence')} "
                            f"Action: {x.get('recommended_action')} "
                            f"Caveat: {x.get('caveat')}"))
        if not ex and not ai:
            st.warning("Findings artifacts were not found in careyield_outputs/. "
                       "Re-run the notebook to regenerate them.")


def metric_card(col, label, value, unit, bench=None, bench_label="Benchmark"):
    shown = na(value)
    col.metric(label, shown if shown == NA else f"{shown}{unit}")
    if bench is not None:
        col.caption(f"{bench_label}: {na(bench)}{unit}")


def render_recommendation(recommendation):
    with st.container(border=True):
        st.markdown(
            f"**{esc(recommendation['priority'])} priority · "
            f"{esc(recommendation['title'])}**")
        st.write(esc(recommendation["finding"]))
        st.caption("Suggested investigation: " +
                   esc(recommendation["suggested_action"]))
        with st.expander("Evidence and limitations"):
            st.write("**Evidence**")
            st.write(esc(recommendation["evidence"]))
            st.write("**Why it matters**")
            st.write(esc(recommendation["reason_for_prioritisation"]))
            st.write("**Limitations**")
            st.write(esc(recommendation["limitations"]))


def section_system():
    ev = rec
    st.subheader(f"System {system_id}: {ev.get('country_name')}")
    m, bm, gaps = ev["current_metrics"], ev["benchmarks"], ev["benchmark_comparison"]
    st.caption(
        f"Latest available period: {m.get('year_quarter') or m.get('period')}. "
        f"Archetype: {ev.get('archetype')}")
    cols = st.columns(5)
    metric_card(cols[0], "ICU occupancy", m.get("icu_occupancy"), "%")
    metric_card(cols[1], "ED 4-hour", m.get("ed_4hr"), "%")
    metric_card(cols[2], "Elective wait", m.get("elective_wait"), " wk")
    metric_card(cols[3], "Length of stay", m.get("los"), " d", bm.get("los"))
    metric_card(cols[4], "30-day readmission", m.get("readmission"), "%",
                bm.get("readmission"))

    rows = []
    for key, label, unit in (("los", "Length of stay", "days"),
                             ("readmission", "30-day readmission", "%")):
        g = gaps.get(key)
        if g:
            rows.append({
                "indicator": label, "current": g["observed"],
                "official benchmark": g["benchmark"],
                "gap": g["difference"], "position": g["position"],
                "reading": ("Above benchmark: flow opportunity to investigate "
                            "(case mix not adjusted)."
                            if g["position"] == "above" else
                            "At or better than benchmark.")})
    if rows:
        with st.expander("Peer benchmark gaps"):
            st.caption(
                f"Official benchmark: {bm.get('peer_scope')} peers, "
                f"n={bm.get('peer_count')}, 25th percentile; selected system excluded.")
            st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")

    s = ev["scores"]
    with st.expander("Strain scores and warning signals"):
        a, b, c, d = st.columns(4)
        a.metric("Recovery strain", na(s["recovery_strain"]))
        b.metric("Overall strain", na(s["strain_score"]))
        c.metric("Shock strain", na(s["pandemic_shock_strain"]))
        d.metric("Headroom", na(s["headroom_score"]))
        st.caption("Warning rules are illustrative, not validated clinical standards.")
        if ev["warning_signals"]:
            for w in ev["warning_signals"]:
                st.warning(f"{w['indicator']} ({w['level']}): {w['message']}")
        else:
            st.success("No illustrative warning rule triggered.")

    st.markdown("**Recommended Actions for This Healthcare System**")
    try:
        rec_system = call("system_recommendations", system_id)
        recommendations = rec_system["recommendations"]
        if recommendations:
            render_recommendation(recommendations[0])
        if len(recommendations) > 1:
            with st.expander(f"More recommendations ({len(recommendations) - 1})"):
                for recommendation in recommendations[1:]:
                    render_recommendation(recommendation)
    except Exception as exc:
        st.warning(f"System recommendations unavailable: {type(exc).__name__}.")

    with st.expander("Performance history"):
        h = history_df(system_id)
        metric_cols = [c for c in ("icu_occupancy", "ed_4hr", "elective_wait",
                                   "los", "readmission", "mortality")
                       if c in h.columns]
        pick = st.multiselect("Metrics", metric_cols,
                              default=[c for c in ("icu_occupancy", "ed_4hr")
                                       if c in metric_cols])
        if pick:
            idx = "year_quarter" if "year_quarter" in h.columns else "date_id"
            st.line_chart(h.set_index(idx)[pick])
    with st.expander("Executive decision summary"):
        brief = call("brief", system_id)
        for f in brief["key_findings"]:
            st.write("- " + f)
        st.write("Suggested investigations:")
        for f in brief["suggested_investigations"]:
            st.write("- " + f)
        st.caption(brief["decision_note"])


def section_peers():
    st.subheader(f"System {system_id}: comparison with peers")
    pc = call("peers", system_id)
    st.write(
        f"Peer group: **{pc['peer_count']} {pc['peer_scope']} peers** "
        f"(selected system excluded). Two reference points are shown "
        f"separately: the **peer median** (descriptive, all five "
        f"indicators) and the **official Headroom benchmark** "
        f"({pc.get('official_benchmark_scope')} scope, "
        f"n={pc.get('official_benchmark_peer_count')}, 25th percentile, "
        "LOS and readmission only).")
    labels = {"icu_occupancy": ("ICU occupancy", "%"),
              "ed_4hr": ("ED four-hour performance", "%"),
              "elective_wait": ("Elective wait", " weeks"),
              "los": ("Length of stay", " days"),
              "readmission": ("30-day readmission", "%")}
    # Higher is worse except for ED four-hour performance.
    higher_is_better = {"ed_4hr"}
    rows = []
    for key, (label, unit) in labels.items():
        c = pc["comparisons"].get(key) or {}
        pos = c.get("position_vs_peer_median")
        if pos in ("above", "below"):
            worse = (pos == "above") != (key in higher_is_better)
            reading = ("Less favourable than the peer median" if worse
                       else "More favourable than the peer median")
        else:
            reading = "Not comparable"
        rows.append({
            "indicator": label, "selected system": c.get("system_value"),
            "peer median": c.get("peer_median"),
            "difference": c.get("difference_from_peer_median"),
            "peer range": (f"{na(c.get('peer_min'))} to {na(c.get('peer_max'))}"
                           if c.get("peer_min") is not None else NA),
            "official benchmark": c.get("official_benchmark"),
            "unit": unit.strip(), "reading": reading})
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")

    tabs = st.tabs([v[0] for v in labels.values()])
    for tab, (key, (label, unit)) in zip(tabs, labels.items()):
        with tab:
            c = pc["comparisons"].get(key) or {}
            vals = c.get("peer_values") or []
            if not vals or c.get("system_value") is None:
                st.caption("No peer data available for this indicator.")
                continue
            peers = pd.DataFrame({"value": vals})
            marks = [{"label": "Selected system", "value": c["system_value"]},
                     {"label": "Peer median", "value": c["peer_median"]}]
            if c.get("official_benchmark") is not None:
                marks.append({"label": "Official benchmark",
                              "value": c["official_benchmark"]})
            hist = alt.Chart(peers).mark_bar(opacity=0.6).encode(
                x=alt.X("value:Q", bin=alt.Bin(maxbins=15), title=label + unit),
                y=alt.Y("count()", title="Peer systems"))
            rules = alt.Chart(pd.DataFrame(marks)).mark_rule(size=3).encode(
                x="value:Q", color=alt.Color("label:N", title=None))
            st.altair_chart(hist + rules, width="stretch")
    st.caption(
        "Differences from peers are descriptive. They do not show cause, and "
        "length of stay is not adjusted for case mix.")


def section_scenario():
    st.subheader(f"Scenario simulator: System {system_id}")
    st.caption("Hypothetical sensitivity analysis. It is not a forecast and "
               "not evidence that the improvement can be achieved.")
    a, b, c = st.columns(3)
    los_r = a.slider("LOS reduction %", 0, 50, 10)
    rd_r = b.slider("Readmission reduction %", 0, 50, 0)
    adm = c.number_input("Admissions volume (optional)", min_value=0,
                         value=0, step=100)
    with st.expander("Optional environmental conversion factors"):
        e1, e2 = st.columns(2)
        kwh = e1.number_input("kWh per bed-day (your assumption)",
                              min_value=0.0, value=0.0)
        kg = e2.number_input("kg waste per bed-day (your assumption)",
                             min_value=0.0, value=0.0)
        st.caption("Estimates use the factors you enter, not measured savings. "
                   "The dataset has no energy or waste data.")
    if not st.button("Run scenario"):
        return
    try:
        res = api.scenario({
            "system_id": system_id, "los_reduction_pct": los_r,
            "readmission_reduction_pct": rd_r,
            "admissions_volume": adm or None,
            "electricity_kwh_per_bed_day": kwh or None,
            "waste_kg_per_bed_day": kg or None})
    except ApiError as exc:
        st.error(exc.detail)
        return
    except ApiUnavailable as exc:
        st.error(str(exc))
        return

    los, rd, hr = res["los"], res["readmission"], res["headroom"]
    ch, op = res["changes"], res["operational_impact"]
    k = st.columns(4)
    k[0].metric("Length of stay (days)", na(los["scenario_days"]),
                signed(ch["los_absolute_change_days"]), delta_color="off")
    k[1].metric("Readmission (%)", na(rd["scenario_pct"]),
                signed(ch["readmission_absolute_change_pp"]), delta_color="off")
    k[2].metric("Hypothetical bed-days per 100 admissions",
                na(op["bed_days_per_100_admissions"], 1))
    k[3].metric("Headroom score", na(hr["scenario_score"], 1),
                signed(hr["score_change"], 1), delta_color="off")

    table = pd.DataFrame([
        {"measure": "Length of stay (days)", "baseline": los["baseline_days"],
         "scenario": los["scenario_days"],
         "absolute change": ch["los_absolute_change_days"],
         "relative change %": ch["los_relative_change_pct"],
         "benchmark": los["benchmark_days"],
         "gap before": los["baseline_gap_days"], "gap after": los["scenario_gap_days"]},
        {"measure": "Readmission (%)", "baseline": rd["baseline_pct"],
         "scenario": rd["scenario_pct"],
         "absolute change": ch["readmission_absolute_change_pp"],
         "relative change %": ch["readmission_relative_change_pct"],
         "benchmark": rd["benchmark_pct"],
         "gap before": rd["baseline_gap_pp"], "gap after": rd["scenario_gap_pp"]},
        {"measure": "Headroom score", "baseline": hr["baseline_score"],
         "scenario": hr["scenario_score"], "absolute change": hr["score_change"],
         "relative change %": None, "benchmark": None,
         "gap before": None, "gap after": None}])
    st.dataframe(table, hide_index=True, width="stretch")

    if op["total_hypothetical_bed_days"] is not None:
        st.metric("Total hypothetical bed-days (your admissions volume)",
                  na(op["total_hypothetical_bed_days"], 0))
    else:
        st.caption("Total hypothetical bed-days need an admissions volume. "
                   "None is in the dataset, so none was assumed.")
    for line in res.get("headroom_explanation", []):
        st.info(esc(line))
    st.caption("Bed-day equivalents are a direct length-of-stay difference. "
               "The Headroom score ranks the positive gap to the peer "
               "benchmark, so the two can move differently.")
    env = res["environmental_estimates"]
    if kwh or kg:
        st.markdown("**Environmental estimates (assumption-based, not measured)**")
        st.write(
            f"Electricity: {na(env['electricity_avoided_kwh_per_100_admissions'])} kWh "
            f"per 100 admissions at your factor of {kwh} kWh/bed-day. "
            f"Waste: {na(env['waste_avoided_kg_per_100_admissions'])} kg per 100 "
            f"admissions at {kg} kg/bed-day.")
    with st.expander("Limitations"):
        for line in res["limitations"]:
            st.write("- " + line)


def section_workforce():
    st.subheader("Workforce: burnout, vacancies and staffing")
    st.caption("Annual staff survey, one observation per system per year. "
               "Averages are system-weighted unless a comparison says "
               "equal-country.")
    r = call("workforce")
    if r.get("status") != "available":
        st.info("The workforce survey file is not available to the app, so "
                "these findings are precomputed from the project notebook "
                "and are not recalculated here. Add workforce.csv to "
                "careyield_outputs to calculate them live.")
        guided_expanders([11, 12, 13, 14], "wf")
        return
    peak = r.get("burnout_peak_year") or {}
    rel = r["vacancy_burnout_relationship"]
    k = st.columns(4)
    k[0].metric("Observations", f"{r['rows']:,}")
    k[1].metric("Peak burnout year", peak.get("year", NA))
    k[2].metric("Peak mean burnout", na(peak.get("average_burnout")))
    k[3].metric("Systems", r["systems_covered"])
    st.line_chart(pd.DataFrame(r["yearly_summary"]).T[
        ["average_burnout", "average_vacancy"]])

    s1, s2, s3 = st.columns(3)
    s1.metric("Pooled correlation", na(rel["pooled_correlation"]))
    s1.caption(f"{rel['paired_observations']:,} system-year observations.")
    s2.metric("Within-system correlation (demeaned)",
              na(rel.get("within_system_correlation")))
    s2.caption("Each system's own averages removed first.")
    s3.metric("Mean of per-system correlations",
              na(rel["mean_within_system_correlation"]))
    s3.caption(f"{rel['systems_with_calculable_within_correlation']} systems, "
               "about 7 years each; a different statistic.")
    st.info("These are associations. They do not show that vacancies cause "
            "burnout, that burnout causes vacancies, or that both reflect a "
            "third factor.")
    st.markdown("**Questions and comparisons**")
    guided_expanders([11, 12, 13, 14], "wf")


def section_forecast():
    st.subheader("Forecast: experimental next-quarter strain signal")
    r = call("predictive")
    if r.get("status") != "available":
        st.info("Forecast not available: the forecast output files were not "
                "found, so nothing is shown.")
        with st.expander("Where the API looked"):
            art = call("artifacts")["artifacts"]
            for name in ("forecast", "system_forecasts", "forecast_evaluation"):
                info = art.get(name) or {}
                st.write(f"**{name}**: "
                         + (info.get("path") or info.get("error") or "not found"))
        return
    st.write(f"Target: **{r.get('forecast_target')}**. Model: "
             f"**{r.get('model') or 'gradient boosting (see notebook Task 38)'}**.")
    k = st.columns(4)
    k[0].metric("Model MAE", na(r.get("model_mae"), 3))
    k[1].metric("Naive baseline MAE", na(r.get("baseline_mae"), 3))
    k[2].metric("MAE improvement", na(r.get("mae_improvement_pct")) + "%"
                if r.get("mae_improvement_pct") is not None else NA)
    k[3].metric("R-squared (model / baseline)",
                f"{na(r.get('model_r_squared'))} / {na(r.get('baseline_r_squared'))}")
    imp = as_float(r.get("mae_improvement_pct"))
    if imp is not None and imp < 10:
        st.warning(
            f"The improvement over the naive last-value baseline is modest "
            f"({imp:.1f}%). Treat these forecasts as a weak experimental "
            "signal, not a reliable operational forecast.")
    st.caption(r.get("validation_design", ""))
    st.caption("Uncertainty intervals are not available for this model. It "
               "has not been clinically or operationally validated.")
    if r.get("predicted_to_cross_high_strain") is not None:
        c1, c2 = st.columns(2)
        c1.metric("Predicted to cross into high strain",
                  r["predicted_to_cross_high_strain"])
        c2.metric("Predicted to recover", r["predicted_to_recover"])
    mine = call("system_forecast", system_id)["rows"]
    if mine:
        st.markdown(f"**System {system_id} next-quarter forecast**")
        st.dataframe(pd.DataFrame(mine), hide_index=True)
    with st.expander("Limitations"):
        for line in r["limitations"]:
            st.write("- " + line)


def section_health():
    st.subheader("Health trends")
    st.caption("Periods: " + PHASE_TEXT + ". Guided analyses state their "
               "averaging basis (system-weighted or equal-country). Crude "
               "mortality, cardiovascular prevalence and cancer incidence "
               "are not age-standardised; diabetes prevalence is age-adjusted.")
    tabs = st.tabs(["Pandemic and acute care", "Elective backlog",
                    "Health spending", "Disease trends"])
    with tabs[0]:
        guided_expanders([4, 5, 6], "ht0")
    with tabs[1]:
        guided_expanders([7, 8, 9], "ht1")
    with tabs[2]:
        guided_expanders([10], "ht2")
    with tabs[3]:
        guided_expanders([15, 16, 17], "ht3")
    with st.expander("System-level descriptive averages (each system counts equally)"):
        r = call("health_trends")
        if r.get("summary"):
            st.write(esc(r["summary"]))
        for item in r["metrics"].values():
            if item["status"] == "available":
                st.write(f"**{item['label']}** ({item['unit']})")
                st.line_chart(pd.Series(item["yearly_average"]))


COMPLIANCE = [
    ("Capacity analysis (strain, beds, flow)", "Implemented", "Portfolio, System, Peers, Scenario"),
    ("Pandemic ICU, ED, respiratory, elective, spending trends", "Implemented", "Health Trends"),
    ("Workforce burnout and vacancy", "Implemented (needs workforce.csv)", "Workforce"),
    ("Executive summary and recommendation", "Partially implemented", "Findings artifacts plus Portfolio message; a written board report is a separate deliverable"),
    ("Method notes", "Implemented", "Methodology"),
    ("Synthetic-data footer on every visualisation", "Partially implemented", "App-wide notice; exported report figures need their own footer"),
    ("Supply availability, wastage, procurement", "Not supported by dataset", "No inventory, stockout, procurement or waste fields"),
    ("Environmental impact", "Not supported by dataset", "Only user-entered, labelled estimates in Scenario"),
    ("Professional written report", "Missing", "Not produced by the dashboard"),
]


def section_method():
    st.subheader("Methodology")
    with st.expander("Dataset", expanded=True):
        st.write(esc(SYNTHETIC_DISCLOSURE))
        st.write(f"{META.get('total_systems')} systems, "
                 f"{META.get('total_countries_in_fact_table')} "
                 f"countries, {META.get('total_periods')} quarters, "
                 f"{META.get('total_observations'):,} quarterly rows.")
        for k, v in (META.get("period_definitions") or {}).items():
            st.write(f"- **{k.replace('_', ' ').title()}**: {v}")
    with st.expander("Score construction"):
        st.markdown(
            "- **Strain index** (per quarter) = mean of z(ICU occupancy), "
            "-z(ED four-hour %), z(elective wait), each standardised "
            "against the system's own 2018 Q1-2020 Q1 mean and standard "
            "deviation.\n"
            "- **Recovery / shock / overall strain** = mean strain over "
            "Recovery, Acute Pandemic, or all post-baseline quarters.\n"
            "- **Official benchmark** = 25th percentile of peers' latest "
            "length of stay and readmission; same-country peers excluding "
            "the system itself, global fallback if fewer than 4.\n"
            "- **Headroom** = 100 x (0.60 x LOS-gap percentile rank + 0.40 "
            "x readmission-gap percentile rank), gaps clipped at zero.\n"
            "- **Archetype** = recovery strain and Headroom against their "
            "medians.\n"
            "- **Peer median** (Peers page) is descriptive and separate "
            "from the official benchmark.")
    with st.expander("Warning rules and scenario assumptions"):
        st.write("Warning rules are illustrative analyst-defined rules: ICU "
                 "occupancy at or above 90%, ED four-hour performance below "
                 "75%, rising elective wait. They are not clinical standards.")
        st.write("Scenarios apply a percentage cut to current length of stay "
                 "or readmission. Bed-day equivalents = LOS reduction x "
                 "admissions (100 if none supplied, per-100 figure only).")
    with st.expander("Sources of findings"):
        st.write("Findings for questions 1-10 and 15-19 are calculated by "
                 "the app from the supplied system data. Workforce findings "
                 "(questions 11-14) are calculated live when the workforce "
                 "survey file is present; otherwise they are shown as "
                 "precomputed in the project notebook and labelled as such.")
        status = call("artifacts")["artifacts"]
        st.write("Data files: " + ", ".join(
            f"{n} ({'available' if i['available'] else 'missing'})"
            for n, i in status.items()))
    with st.expander("Forecasting"):
        st.write(call("predictive").get(
            "validation_design", "Forecast artifacts are unavailable."))
    with st.expander("Known data limitations and data required", expanded=True):
        for n in call("methodology")["known_dataset_limitations"]:
            st.write("- " + n)
        st.markdown(
            "**Fields needed to measure supplies, waste and environmental "
            "impact:** stock on hand and stockout events by item and site; "
            "procurement orders, volumes, unit costs and supplier delivery "
            "performance; expired or discarded stock; clinical waste tonnage "
            "by stream; energy use by facility; emissions factors; and "
            "admissions and bed-day volumes by system and quarter.")
    with st.expander("Challenge deliverables coverage"):
        st.dataframe(pd.DataFrame(COMPLIANCE, columns=[
            "Requirement", "Status", "Where / note"]),
            hide_index=True, width="stretch")
    notes = CFG.get("method_notes")
    if notes:
        with st.expander("Full method notes"):
            st.json(notes, expanded=False)


RENDERERS = {
    "Portfolio": section_portfolio, "System": section_system,
    "Peers": section_peers, "Scenario": section_scenario,
    "Workforce": section_workforce, "Forecast": section_forecast,
    "Health Trends": section_health, "Methodology": section_method,
}

try:
    render_guided_panel(section)        # separate from page rendering
except Exception as exc:
    st.error(f"The assistant panel failed ({type(exc).__name__}); "
             "the dashboard is unaffected.")

try:
    RENDERERS[section]()
except Exception as exc:
    st.error(f"This section could not be displayed "
             f"({type(exc).__name__}: {exc}).")
