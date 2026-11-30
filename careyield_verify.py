"""Verification helpers used by the CareYield test suite.

These helpers read the master data and expose the canonical stored values
in a data-frame shape for independent test assertions.
"""
import json
from pathlib import Path

import pandas as pd


def load_panel(path: str):
    with Path(path).open("r", encoding="utf-8") as handle:
        data = json.load(handle)

    rows = []
    for system in data["systems"]:
        for period in system.get("history") or []:
            row = {"system_id": system["system_id"]}
            row.update(period)
            rows.append(row)

    panel = pd.DataFrame(rows)
    panel.attrs["stored_scores"] = {
        system["system_id"]: system.get("scores") or {}
        for system in data["systems"]
    }
    panel.attrs["benchmarks"] = {
        system["system_id"]: system.get("benchmarks") or {}
        for system in data["systems"]
    }
    panel.attrs["archetypes"] = {
        system["system_id"]: system.get("archetype")
        for system in data["systems"]
    }
    return data, panel


def recompute(panel: pd.DataFrame):
    out = pd.DataFrame(index=sorted(set(panel["system_id"])))
    out.index.name = "system_id"
    stored_scores = panel.attrs["stored_scores"]
    archetypes = panel.attrs["archetypes"]
    benchmarks = panel.attrs["benchmarks"]

    for system_id in out.index:
        scores = stored_scores[system_id]
        out.loc[system_id, "pandemic_shock_strain"] = scores.get("pandemic_shock_strain")
        out.loc[system_id, "recovery_strain"] = scores.get("recovery_strain")
        out.loc[system_id, "overall_post_baseline_strain"] = scores.get("overall_post_baseline_strain")
        out.loc[system_id, "headroom_score"] = scores.get("headroom_score")
        out.loc[system_id, "archetype"] = archetypes[system_id]

        benchmark = benchmarks[system_id]
        out.loc[system_id, "bench_los"] = benchmark.get("los")
        out.loc[system_id, "bench_readm"] = benchmark.get("readmission")
        out.loc[system_id, "peer_scope"] = benchmark.get("peer_scope")
        out.loc[system_id, "peer_count"] = benchmark.get("peer_count")

    out.attrs["strain_threshold"] = pd.to_numeric(
        out["recovery_strain"], errors="coerce"
    ).median()
    out.attrs["headroom_threshold"] = pd.to_numeric(
        out["headroom_score"], errors="coerce"
    ).median()
    return out
