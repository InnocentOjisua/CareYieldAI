"""
CAREYIELD AI
============

Version 5.3.0

Evidence-grounded healthcare capacity and patient-flow
decision-support agent.

The assistant is rule-based and deterministic: it routes questions
by keywords and returns evidence from the supplied data. It does
not use a language model.

CORE CAPABILITIES
1. System investigation and performance analysis.
2. Official benchmark comparison.
3. Peer comparison.
4. Historical performance analysis.
5. Illustrative operational warning signals.
6. Hypothetical LOS and readmission scenarios.
7. Relative Headroom score recalculation.
8. Hypothetical bed-day equivalents.
9. Assumption-based environmental sensitivity estimates.
10. Executive decision summaries.

EXTENDED INTELLIGENCE
11. Workforce and burnout analysis.
12. Vacancy and burnout relationship analysis.
13. Health indicator trend analysis.
14. Predictive next-quarter strain intelligence.
15. Forecast model evaluation.
16. Executive findings and actionable insights.
17. Methodology and data limitations.

IMPORTANT DISCLOSURES
- The supplied healthcare dataset is synthetic.
- Scenario outputs are hypothetical, not forecasts.
- Forecast results are experimental, not validated real-world predictions.
- The Headroom score measures relative patient-flow improvement opportunity.
- Warning thresholds are illustrative rules, not clinical predictions.
- Environmental estimates depend on supplied conversion factors.
- No actual inventory, procurement, stockout, waste or emissions
  measurements are available in the supplied dataset.
"""

from __future__ import annotations

import csv
import json
import os
import re
import statistics

from pathlib import Path
from typing import Any, Optional

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field


# ============================================================
# TASK 1: CONFIGURATION
# ============================================================

AGENT_VERSION = "5.3.0"

# Resolve data locations relative to this file so the app works from any
# launch directory; fall back to the working directory (e.g. notebooks).
_SCRIPT_FILE = globals().get("__file__")

BASE_DIR = (
    Path(_SCRIPT_FILE).resolve().parent
    if _SCRIPT_FILE else Path.cwd()
)


def _setting(name: str, legacy_name: str, default=None):
    """Read a CAREYIELD_* setting; fall back to the legacy HEADROOM_* name."""
    return os.getenv(name, os.getenv(legacy_name, default))


_default_output_dir = BASE_DIR / "careyield_outputs"

if (
    not _default_output_dir.exists()
    and (BASE_DIR / "headroom_outputs").exists()
):
    _default_output_dir = BASE_DIR / "headroom_outputs"  # legacy folder name

OUTPUT_DIR = Path(
    _setting(
        "CAREYIELD_OUTPUT_DIR",
        "HEADROOM_OUTPUT_DIR",
        str(_default_output_dir)
    )
)

ARTIFACT_NAMES = {
    "workforce": "workforce.csv",
    "forecast": "predictive_forecast.json",
    "system_forecasts": "system_forecasts.csv",
    "forecast_evaluation": "headroom_tasks_24_40_findings.json",
    "executive_summary": "executive_summary.json",
    "actionable_insights": "actionable_insights.json",
    "methodology": "method_notes.json",
    "findings": "headroom_tasks_24_40_findings.json"
}


# ============================================================
# TASK 2: GENERAL HELPERS
# ============================================================

def first_value(*values: Any) -> Any:

    for value in values:
        if value is not None:
            return value

    return None


def as_float(value: Any) -> Optional[float]:

    if isinstance(value, bool):
        return None

    try:
        if value is None or value == "":
            return None

        return float(value)

    except (TypeError, ValueError):
        return None


def fmt(value: Any, digits: int = 2) -> str:

    number = as_float(value)

    if number is None:
        return "not available"

    return f"{number:,.{digits}f}"


def safe_round(
    value: Any,
    digits: int = 3
) -> Optional[float]:

    number = as_float(value)

    return round(number, digits) if number is not None else None


def normalise_key(value: Any) -> str:

    return re.sub(
        r"[^a-z0-9]",
        "",
        str(value).lower()
    )


def history_sort_key(item: dict) -> tuple:

    date_id = as_float(item.get("date_id"))

    if date_id is not None:
        return (0, date_id)

    period = first_value(
        item.get("year_quarter"),
        item.get("period"),
        item.get("date_id")
    )

    return (1, str(period or ""))


def median_or_none(values: list[float]) -> Optional[float]:

    return statistics.median(values) if values else None


def safe_correlation(
    x_values: list[float],
    y_values: list[float]
) -> Optional[float]:

    if len(x_values) != len(y_values) or len(x_values) < 2:
        return None

    if statistics.pstdev(x_values) == 0:
        return None

    if statistics.pstdev(y_values) == 0:
        return None

    return statistics.correlation(x_values, y_values)


def percentile_rank(
    values: list[float],
    target: float
) -> Optional[float]:

    if not values:
        return None

    ordered = sorted(values)
    n = len(ordered)

    less = sum(value < target for value in ordered)
    equal = sum(value == target for value in ordered)

    if equal == 0:
        return None

    average_rank = (less + 1 + less + equal) / 2

    return average_rank / n


def find_numeric(
    mapping: dict,
    keys: tuple[str, ...]
) -> Optional[float]:

    for key in keys:

        number = as_float(mapping.get(key))

        if number is not None:
            return number

    return None


def recursive_find(
    data: Any,
    aliases: tuple[str, ...]
) -> Any:
    """
    Search nested dictionaries/lists for a matching key.

    Used for extension artifacts whose internal JSON structures
    may differ between notebook versions.
    """

    wanted = {
        normalise_key(alias)
        for alias in aliases
    }

    if isinstance(data, dict):

        for key, value in data.items():

            if normalise_key(key) in wanted:
                return value

        for value in data.values():

            result = recursive_find(value, aliases)

            if result is not None:
                return result

    elif isinstance(data, list):

        for item in data:

            result = recursive_find(item, aliases)

            if result is not None:
                return result

    return None


def recursive_find_all(
    data: Any,
    aliases: tuple[str, ...]
) -> list[Any]:

    wanted = {
        normalise_key(alias)
        for alias in aliases
    }

    results = []

    if isinstance(data, dict):

        for key, value in data.items():

            if normalise_key(key) in wanted:
                results.append(value)

            results.extend(
                recursive_find_all(value, aliases)
            )

    elif isinstance(data, list):

        for item in data:

            results.extend(
                recursive_find_all(item, aliases)
            )

    return results


# ============================================================
# TASK 3: ARTIFACT STORE
# ============================================================



_SKIP_DIRS = {
    ".git", ".venv", "venv", "node_modules", "__pycache__", "backup",
    "tests", ".ipynb_checkpoints", "site-packages"
}


def _search_roots() -> list:
    """Folders in which project files are looked for, most specific first."""

    roots = []

    for candidate in (
        OUTPUT_DIR,
        BASE_DIR,
        Path.cwd(),
        BASE_DIR / "careyield_outputs",
        BASE_DIR / "headroom_outputs",
        Path.cwd() / "careyield_outputs",
        Path.cwd() / "headroom_outputs",
    ):
        try:
            resolved = Path(candidate).resolve()
        except OSError:
            continue
        if resolved.is_dir() and resolved not in roots:
            roots.append(resolved)

    return roots


def find_project_files(filename: str, max_depth: int = 3) -> list:
    """Every copy of `filename` under the search roots (depth-limited),
    in priority order. Used so outputs are found wherever the notebook
    wrote them."""

    found = []

    def add(path):
        path = path.resolve()
        if path.is_file() and path not in found:
            found.append(path)

    for root in _search_roots():
        add(root / filename)

    for root in _search_roots():
        base_depth = len(root.parts)
        try:
            for path in root.rglob(filename):
                parts = path.parts[base_depth:-1]
                if len(parts) > max_depth:
                    continue
                if any(part in _SKIP_DIRS for part in parts):
                    continue
                add(path)
        except OSError:
            continue

    return found


class ArtifactStore:

    def __init__(self):

        # ---------------------------------------------------------
        # 1. DEFINE PROJECT AND OUTPUT DIRECTORIES
        # ---------------------------------------------------------

        self.base_dir = Path(BASE_DIR).resolve()
        self.output_dir = Path(OUTPUT_DIR).resolve()

        self.files = {}
        self.errors = {}
        self.paths = {}

        # ---------------------------------------------------------
        # 2. LOAD ALL REGISTERED ARTIFACTS
        # ---------------------------------------------------------

        for name, filename in ARTIFACT_NAMES.items():

            # Search project root first, then output directory.
            path_candidates = [
                self.base_dir / filename,
                self.output_dir / filename
            ]

            discovered = find_project_files(filename)

            path = discovered[0] if discovered else None

            # Record missing files.
            if path is None:

                self.files[name] = None
                self.paths[name] = None

                self.errors[name] = (
                    f"{filename} was not found. Searched: "
                    f"{', '.join(str(r) for r in _search_roots())} "
                    "(and sub-folders up to 3 levels deep)."
                )

                continue

            self.paths[name] = str(path.resolve())

            # -----------------------------------------------------
            # 3. LOAD JSON AND CSV FILES
            # -----------------------------------------------------

            try:

                if filename.lower().endswith(".json"):

                    with path.open(
                        "r",
                        encoding="utf-8"
                    ) as file:

                        self.files[name] = json.load(file)

                elif filename.lower().endswith(".csv"):

                    with path.open(
                        "r",
                        encoding="utf-8-sig",
                        newline=""
                    ) as file:

                        self.files[name] = list(
                            csv.DictReader(file)
                        )

                else:

                    self.files[name] = None

                    self.errors[name] = (
                        f"Unsupported artifact format: {filename}"
                    )

            except Exception as exc:

                self.files[name] = None
                self.errors[name] = str(exc)

        # ---------------------------------------------------------
        # 4. REPORT LOADING SUMMARY
        # ---------------------------------------------------------

        self.loaded_count = sum(
            value is not None
            for value in self.files.values()
        )

        self.missing_count = sum(
            value is None
            for value in self.files.values()
        )

    # -------------------------------------------------------------
    # 5. RETRIEVE AN ARTIFACT
    # -------------------------------------------------------------

    def get(self, name: str) -> Any:

        return self.files.get(name)

    # -------------------------------------------------------------
    # 6. CHECK WHETHER AN ARTIFACT IS AVAILABLE
    # -------------------------------------------------------------

    def available(self, name: str) -> bool:

        return self.files.get(name) is not None

    # -------------------------------------------------------------
    # 7. RETURN ARTIFACT LOADING STATUS
    # -------------------------------------------------------------

    def status(self) -> dict:

        return {
            name: {
                "available": self.available(name),
                "path": self.paths.get(name),
                "error": self.errors.get(name)
            }
            for name in ARTIFACT_NAMES
        }

    # -------------------------------------------------------------
    # 8. RETURN A SUMMARY OF ALL LOADED ARTIFACTS
    # -------------------------------------------------------------

    def summary(self) -> dict:

        return {
            "project_directory": str(self.base_dir),
            "output_directory": str(self.output_dir),
            "total_artifacts": len(ARTIFACT_NAMES),
            "loaded_artifacts": self.loaded_count,
            "missing_or_failed_artifacts": self.missing_count,
            "available_artifacts": [
                name
                for name in ARTIFACT_NAMES
                if self.available(name)
            ],
            "unavailable_artifacts": [
                name
                for name in ARTIFACT_NAMES
                if not self.available(name)
            ]
        }


# ================================================================
# INITIALISE ARTIFACT STORE
# ================================================================

artifacts = ArtifactStore()


# ============================================================
# TASK 4: MASTER DATA STORE
# ============================================================


_SCORE_ARTIFACTS = (
    "build_or_fix_classification.csv",
    "headroom_system_intelligence.csv",
    "system_strain_profiles.csv",
)

_SCORE_FIELDS = (
    "pandemic_shock_strain", "recovery_strain",
    "overall_post_baseline_strain", "headroom_score",
)


def load_score_artifacts() -> dict:
    """Read the completed strain / Headroom / archetype results the
    notebook already exported, keyed by system_id.

    Nothing is calculated here. The first file that holds a field wins.
    """

    results: dict = {}
    used: list = []

    for filename in _SCORE_ARTIFACTS:

        for path in find_project_files(filename)[:1]:

            try:
                with path.open("r", encoding="utf-8-sig", newline="") as f:
                    rows = list(csv.DictReader(f))
            except OSError:
                continue

            used.append(str(path))

            for row in rows:

                try:
                    system_id = int(float(row.get("system_id")))
                except (TypeError, ValueError):
                    continue

                entry = results.setdefault(system_id, {})

                for field in _SCORE_FIELDS:
                    number = as_float(row.get(field))
                    if number is not None and field not in entry:
                        entry[field] = number

                archetype = (row.get("archetype") or "").strip()
                if archetype and "archetype" not in entry:
                    entry["archetype"] = archetype

    return {"scores": results, "files": used}


class CareYieldStore:

    METRIC_ALIASES = {

        "icu_occupancy": (
            "icu_occupancy",
            "icu_occupancy_pct"
        ),

        "ed_4hr": (
            "ed_4hr",
            "ed_4hr_pct",
            "ed_four_hour_performance"
        ),

        "elective_wait": (
            "elective_wait",
            "elective_wait_weeks"
        ),

        "los": (
            "los",
            "avg_length_of_stay_days",
            "length_of_stay"
        ),

        "readmission": (
            "readmission",
            "readmission_30d_pct",
            "readmission_rate"
        ),

        "mortality": (
            "mortality",
            "mortality_per_1000"
        ),

        "excess_mortality": (
            "excess_mortality",
            "excess_mortality_per_100k"
        ),

        "beds_per_1000": (
            "beds_per_1000",
            "hospital_beds_per_1000"
        ),

        "health_spend_per_capita": (
            "health_spend_per_capita",
            "health_spend_per_capita_usd"
        ),

        "cardiovascular_prevalence": (
            "cardiovascular_prevalence",
            "cardiovascular_prevalence_pct"
        ),

        "diabetes_prevalence": (
            "diabetes_prevalence",
            "diabetes_prevalence_pct"
        ),

        "cancer_incidence": (
            "cancer_incidence",
            "cancer_incidence_per_100k"
        ),

        "respiratory_illness": (
            "respiratory_illness",
            "respiratory_illness_pct"
        )
    }

    def __init__(self):

        configured = _setting(
            "CAREYIELD_MASTER_DATA_PATH",
            "HEADROOM_MASTER_DATA_PATH"
        )

        found = find_project_files("master_data.json")

        candidates = []

        if configured:
            candidates.append(Path(configured))

        candidates.extend(found)

        # Inspect every copy. A full export (nested scores) is preferred
        # over a compact one so a stale compact file beside the script
        # cannot hide the real scores. An explicit setting always wins.
        self.candidates = []
        loaded = []

        for path in candidates:

            if not path.is_file():
                continue

            try:
                with path.open("r", encoding="utf-8") as file:
                    data = json.load(file)
            except (OSError, ValueError):
                continue

            if not isinstance(data, dict) or not isinstance(
                data.get("systems"), list
            ):
                continue

            systems = data["systems"]
            nested = sum(
                1 for r in systems
                if isinstance(r, dict) and r.get("scores")
            )

            layout = (
                "nested_scores" if nested else "compact_root_scores"
            )

            self.candidates.append({
                "path": str(path.resolve()),
                "layout": layout,
                "systems": len(systems),
                "with_nested_scores": nested,
            })

            loaded.append((path, data, nested))

        if not loaded:

            raise FileNotFoundError(
                "master_data.json was not found. "
                "Set CAREYIELD_MASTER_DATA_PATH to its full path."
            )

        chosen = loaded[0] if configured else max(
            loaded, key=lambda item: item[2]
        )

        self.path = chosen[0].resolve()
        self.data = chosen[1]

        if not isinstance(self.data, dict):

            raise ValueError(
                "The master JSON must contain an object."
            )

        if not isinstance(
            self.data.get("systems"),
            list
        ):

            raise ValueError(
                "The master JSON must contain a top-level systems list."
            )

        self.metadata = self.data.get("metadata") or {}
        self.systems = self.data["systems"]

        # The compact export carries no strain scores. Reconnect the
        # completed results the notebook already exported (nothing is
        # recalculated): fill only fields that are missing.
        self.score_source_files = []

        roots_missing = [
            r for r in self.systems
            if isinstance(r, dict) and not r.get("scores")
        ]

        if roots_missing:

            loaded_scores = load_score_artifacts()
            self.score_source_files = loaded_scores["files"]

            zero_headroom = all(
                as_float(r.get("headroom_score")) in (None, 0.0)
                for r in roots_missing
            )

            for record in roots_missing:

                found_scores = loaded_scores["scores"].get(
                    int(record["system_id"])
                )

                if not found_scores:
                    continue

                block = {
                    k: v for k, v in found_scores.items()
                    if k in _SCORE_FIELDS
                }

                if zero_headroom and "headroom_score" in block:
                    record.pop("headroom_score", None)

                if block:
                    record["scores"] = {**block, **(record.get("scores") or {})}

                if found_scores.get("archetype"):
                    record["archetype"] = found_scores["archetype"]

            # Thresholds are the existing medians of the existing scores.
            for key, field in (
                ("strain_threshold", "recovery_strain"),
                ("headroom_threshold", "headroom_score"),
            ):
                if as_float(self.metadata.get(key)) is None:
                    values = [
                        as_float((r.get("scores") or {}).get(field))
                        for r in self.systems
                    ]
                    values = [v for v in values if v is not None]
                    if len(values) == len(self.systems) and values:
                        self.metadata[key] = statistics.median(values)

        # A compact export that carries an identical placeholder (all
        # zero) Headroom for every system holds no real scores. Treat it
        # as missing instead of displaying zeros.
        self.data_warnings = []

        roots = [
            r for r in self.systems
            if isinstance(r, dict) and not r.get("scores")
        ]

        if roots and len(roots) == len(self.systems):

            raw = [as_float(r.get("headroom_score")) for r in roots]

            if raw and all(v == 0 for v in raw if v is not None) and any(
                v is not None for v in raw
            ):

                for r in roots:
                    r.pop("headroom_score", None)

                self.data_warnings.append(
                    "Every Headroom score in this master_data.json is 0, "
                    "which is a placeholder, not a score. Headroom is "
                    "shown as not available. Re-run the notebook to "
                    "export the full master_data.json."
                )

            if not any(
                as_float(r.get("recovery_strain")) is not None
                for r in roots
            ):
                self.data_warnings.append(
                    "This master_data.json is a compact export with no "
                    "recovery, shock or overall strain fields for the "
                    "classification, so those are shown as not available."
                )

        self.by_id = {}

        for record in self.systems:

            if not isinstance(record, dict):
                continue

            if record.get("system_id") is None:
                continue

            system_id = int(record["system_id"])

            if system_id in self.by_id:

                raise ValueError(
                    f"Duplicate system ID: {system_id}"
                )

            self.by_id[system_id] = record

        self.schema = (
            "nested_scores"
            if any("scores" in record for record in self.systems)
            else "compact_root_scores"
        )

        self.reference_los_gaps = []
        self.reference_readmission_gaps = []

        for record in self.systems:

            opportunity = (
                record.get("flow_opportunities") or {}
            )

            los_gap = as_float(
                opportunity.get("los_gap_pct")
            )

            readmission_gap = as_float(
                opportunity.get("readmission_gap_pp")
            )

            if los_gap is not None:
                self.reference_los_gaps.append(los_gap)

            if readmission_gap is not None:
                self.reference_readmission_gaps.append(
                    readmission_gap
                )

        self.reference_distributions_available = (
            len(self.reference_los_gaps) == len(self.systems)
            and len(self.reference_readmission_gaps) == len(self.systems)
            and len(self.systems) > 0
        )

    def get(self, system_id: int) -> dict:

        try:
            return self.by_id[int(system_id)]

        except KeyError:

            raise KeyError(
                f"System {system_id} is not present in the dataset."
            )

    @classmethod
    def metrics(cls, record: dict) -> dict:

        current = record.get("current_metrics") or {}

        history = sorted(
            record.get("history") or [],
            key=history_sort_key
        )

        latest = history[-1] if history else {}

        result = {}

        for standard_name, aliases in cls.METRIC_ALIASES.items():

            result[standard_name] = first_value(
                *(current.get(name) for name in aliases),
                *(latest.get(name) for name in aliases)
            )

        result["period"] = first_value(
            current.get("year_quarter"),
            current.get("period"),
            latest.get("year_quarter"),
            latest.get("period"),
            latest.get("date_id")
        )

        return result

    @staticmethod
    def scores(record: dict) -> dict:
        """Canonical score reader used by every page and the agent.

        Reads the nested `scores` block of the full export first, then
        the root fields of the compact export. Missing stays None; no
        value is ever replaced by zero.
        """

        nested = record.get("scores") or {}

        def pick(*names):
            for source in (nested, record):
                for name in names:
                    number = as_float(source.get(name))
                    if number is not None:
                        return number
            return None

        return {

            "strain_score": pick(
                "strain_score", "overall_post_baseline_strain",
                "overall_strain"
            ),

            "recovery_strain": pick(
                "recovery_strain", "recovery_strain_score"
            ),

            "overall_post_baseline_strain": pick(
                "overall_post_baseline_strain", "strain_score",
                "overall_strain"
            ),

            "pandemic_shock_strain": pick(
                "pandemic_shock_strain", "shock_strain"
            ),

            "headroom_score": pick(
                "headroom_score", "headroom"
            )
        }

    @staticmethod
    def benchmarks(record: dict) -> dict:

        raw = record.get("benchmarks") or {}

        return {

            "los": find_numeric(
                raw,
                ("los", "benchmark_los", "los_benchmark")
            ),

            "readmission": find_numeric(
                raw,
                (
                    "readmission",
                    "benchmark_readmission",
                    "readmission_benchmark"
                )
            ),

            "peer_scope": raw.get("peer_scope"),

            "peer_count": raw.get("peer_count")
        }


store = CareYieldStore()


# ============================================================
# TASK 5: API REQUEST MODELS
# ============================================================

class ScenarioRequest(BaseModel):

    system_id: int

    los_reduction_pct: float = Field(
        default=0,
        ge=0,
        le=100
    )

    readmission_reduction_pct: float = Field(
        default=0,
        ge=0,
        le=100
    )

    admissions_volume: Optional[int] = Field(
        default=None,
        ge=0
    )

    electricity_kwh_per_bed_day: Optional[float] = Field(
        default=None,
        ge=0
    )

    waste_kg_per_bed_day: Optional[float] = Field(
        default=None,
        ge=0
    )


class AgentRequest(BaseModel):

    question: str = Field(
        min_length=1,
        max_length=2000
    )

    system_id: Optional[int] = None


# ============================================================
# TASK 6: FASTAPI APPLICATION
# ============================================================

app = FastAPI(

    title="CareYield AI",

    description=(
        "Evidence-grounded healthcare capacity, patient-flow, "
        "workforce and predictive intelligence demonstration "
        "using synthetic data."
    ),

    version=AGENT_VERSION
)

origins = [
    origin.strip()
    for origin in _setting(
        "CAREYIELD_CORS_ORIGINS",
        "HEADROOM_CORS_ORIGINS",
        "http://localhost:5173,http://localhost:3000"
    ).split(",")
    if origin.strip()
]

app.add_middleware(
    CORSMiddleware,
    allow_origins=origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"]
)


# ============================================================
# TASK 7: HISTORICAL ANALYSIS
# ============================================================

def analyse_history(record: dict) -> dict:

    history = sorted(
        record.get("history") or [],
        key=history_sort_key
    )

    trends = {}

    for metric, aliases in store.METRIC_ALIASES.items():

        values = []

        for item in history:

            value = find_numeric(item, aliases)

            if value is not None:
                values.append(value)

        if len(values) < 2:

            trends[metric] = {
                "status": "insufficient_data",
                "observations": len(values)
            }

            continue

        first = values[0]
        latest = values[-1]

        trends[metric] = {

            "first_value": round(first, 3),

            "latest_value": round(latest, 3),

            "change": round(latest - first, 3),

            "direction": (
                "increased"
                if latest > first
                else "decreased"
                if latest < first
                else "unchanged"
            ),

            "observations": len(values)
        }

    return {

        "period_count": len(history),

        "first_period": (
            history[0].get("year_quarter")
            if history else None
        ),

        "latest_period": (
            history[-1].get("year_quarter")
            if history else None
        ),

        "trends": trends
    }


# ============================================================
# TASK 8: WARNING SIGNALS
# ============================================================

def generate_warnings(
    metrics: dict,
    history_analysis: dict
) -> list[dict]:

    warnings = []

    icu = as_float(metrics.get("icu_occupancy"))
    ed = as_float(metrics.get("ed_4hr"))

    if icu is not None and icu >= 90:

        warnings.append({

            "indicator": "ICU occupancy",

            "level": "High",

            "observed": icu,

            "threshold": ">= 90%",

            "message": (
                "ICU occupancy has reached the illustrative "
                "high-pressure threshold."
            )
        })

    if ed is not None and ed < 75:

        warnings.append({

            "indicator": "ED four-hour performance",

            "level": "High",

            "observed": ed,

            "threshold": "< 75%",

            "message": (
                "Emergency department four-hour performance "
                "is below the illustrative threshold."
            )
        })

    elective_trend = (
        history_analysis.get("trends", {}).get(
            "elective_wait", {}
        )
    )

    if elective_trend.get("direction") == "increased":

        warnings.append({

            "indicator": "Elective waiting time",

            "level": "Monitor",

            "observed_change": elective_trend.get("change"),

            "message": (
                "Elective waiting time increased across the "
                "available historical observations."
            )
        })

    return warnings


# ============================================================
# TASK 9: SYSTEM INVESTIGATION
# ============================================================

def investigate(system_id: int) -> dict:

    record = store.get(system_id)

    metrics = store.metrics(record)
    scores = store.scores(record)
    benchmarks = store.benchmarks(record)

    history_analysis = analyse_history(record)

    gaps = {}

    for metric in ("los", "readmission"):

        observed = as_float(metrics.get(metric))
        benchmark = as_float(benchmarks.get(metric))

        if observed is None or benchmark is None:

            gaps[metric] = None

        else:

            gaps[metric] = {

                "observed": round(observed, 3),

                "benchmark": round(benchmark, 3),

                "difference": round(
                    observed - benchmark,
                    3
                ),

                "position": (
                    "above"
                    if observed > benchmark
                    else "below"
                    if observed < benchmark
                    else "equal_to"
                )
            }

    warnings = generate_warnings(
        metrics,
        history_analysis
    )

    return {

        "system_id": int(record["system_id"]),

        "country_id": record.get("country_id"),

        "country_name": record.get("country_name"),

        "archetype": record.get("archetype"),

        "scores": scores,

        "current_metrics": metrics,

        "benchmarks": benchmarks,

        "benchmark_comparison": gaps,

        "historical_analysis": history_analysis,

        "historical_trends": history_analysis["trends"],

        "warning_signals": warnings,

        "history_periods": history_analysis["period_count"],

        "data_disclosure": (
            "Synthetic healthcare performance data supplied "
            "for the CareYield AI demonstration."
        )
    }


# ============================================================
# TASK 10: PEER COMPARISON
# ============================================================

def compare_with_peers(system_id: int) -> dict:

    target = store.get(system_id)

    target_metrics = store.metrics(target)

    country_id = target.get("country_id")

    peers = [

        record
        for record in store.systems

        if record.get("system_id") != system_id

        and record.get("country_id") == country_id
    ]

    peer_scope = "country"

    if len(peers) < 4:

        peers = [

            record
            for record in store.systems

            if record.get("system_id") != system_id
        ]

        peer_scope = "global"

    comparisons = {}

    official = store.benchmarks(target)

    for metric in (
        "los",
        "readmission",
        "icu_occupancy",
        "ed_4hr",
        "elective_wait"
    ):

        target_value = as_float(
            target_metrics.get(metric)
        )

        peer_values = [

            as_float(
                store.metrics(peer).get(metric)
            )

            for peer in peers
        ]

        peer_values = [
            value
            for value in peer_values
            if value is not None
        ]

        peer_median = median_or_none(peer_values)

        comparisons[metric] = {

            "system_value": (
                round(target_value, 3)
                if target_value is not None
                else None
            ),

            "peer_median": (
                round(peer_median, 3)
                if peer_median is not None
                else None
            ),

            "difference_from_peer_median": (
                round(target_value - peer_median, 3)

                if target_value is not None
                and peer_median is not None

                else None
            ),

            "peer_observations": len(peer_values),

            # Peer group distribution (selected system excluded), for
            # charts. Not a benchmark.
            "peer_values": [round(v, 3) for v in peer_values],

            "peer_min": (
                round(min(peer_values), 3) if peer_values else None
            ),

            "peer_max": (
                round(max(peer_values), 3) if peer_values else None
            ),

            # Official Headroom benchmark: country-level leave-one-out
            # 25th percentile, global fallback. Defined only for the two
            # flow metrics used by the Headroom score.
            "official_benchmark": (
                official.get(metric)
                if metric in ("los", "readmission") else None
            ),

            "position_vs_peer_median": (
                None if target_value is None or peer_median is None
                else "above" if target_value > peer_median
                else "below" if target_value < peer_median
                else "equal_to"
            )
        }

    return {

        "system_id": system_id,

        "country_id": country_id,

        "peer_scope": peer_scope,

        "official_benchmark_scope": official.get("peer_scope"),

        "official_benchmark_peer_count": official.get("peer_count"),

        "peer_count": len(peers),

        "comparisons": comparisons,

        "methodology": (
            "Current system metrics are compared with the median "
            "of available peer-system metrics. This is distinct "
            "from the official 25th-percentile benchmark."
        )
    }


# ============================================================
# TASK 11: SCENARIO CALCULATION
# ============================================================

def _headroom_explanation(request, los_gap, readmission_gap, change):
    """Why the Headroom score did or did not move.

    Bed-day equivalents are direct arithmetic: (baseline LOS - scenario
    LOS) x admissions. The Headroom score ranks the POSITIVE gap to the
    peer benchmark, so a reduction made while already below the benchmark
    changes the bed-day figure but not the score.
    """

    reasons = []

    if request.los_reduction_pct > 0 and (los_gap or 0) == 0:
        reasons.append(
            "Length of stay is already at or below the peer benchmark, "
            "so its benchmark gap is zero and cannot shrink further. The "
            "bed-day equivalent still changes because it is a direct LOS "
            "difference, not a benchmark gap."
        )

    if (request.readmission_reduction_pct > 0
            and (readmission_gap or 0) == 0):
        reasons.append(
            "Readmission is already at or below the peer benchmark, so "
            "its gap is zero."
        )

    if change is not None and abs(change) < 1e-9 and not reasons:
        reasons.append(
            "The change was too small to move this system to a different "
            "position in the ranking of benchmark gaps across systems."
        )

    return reasons


def calculate_scenario(
    request: ScenarioRequest
) -> dict:

    if (
        request.los_reduction_pct == 0
        and request.readmission_reduction_pct == 0
    ):

        raise ValueError(
            "Specify a positive LOS or readmission reduction "
            "before running a scenario."
        )

    record = store.get(request.system_id)

    metrics = store.metrics(record)
    benchmarks = store.benchmarks(record)
    scores = store.scores(record)

    los = as_float(metrics.get("los"))
    readmission = as_float(metrics.get("readmission"))

    los_benchmark = as_float(benchmarks.get("los"))
    readmission_benchmark = as_float(
        benchmarks.get("readmission")
    )

    if request.los_reduction_pct > 0 and los is None:

        raise ValueError(
            "LOS baseline is unavailable for this system."
        )

    if (
        request.readmission_reduction_pct > 0
        and readmission is None
    ):

        raise ValueError(
            "Readmission baseline is unavailable for this system."
        )

    if request.los_reduction_pct > 0 and los_benchmark is None:

        raise ValueError(
            "LOS benchmark is unavailable for this system."
        )

    if (
        request.readmission_reduction_pct > 0
        and readmission_benchmark is None
    ):

        raise ValueError(
            "Readmission benchmark is unavailable for this system."
        )

    new_los = (

        los * (
            1 - request.los_reduction_pct / 100
        )

        if los is not None
        else None
    )

    new_readmission = (

        readmission * (
            1 - request.readmission_reduction_pct / 100
        )

        if readmission is not None
        else None
    )

    # LOS benchmark gap

    baseline_los_gap = (

        max(0, los - los_benchmark)

        if los is not None
        and los_benchmark is not None

        else None
    )

    scenario_los_gap = (

        max(0, new_los - los_benchmark)

        if new_los is not None
        and los_benchmark is not None

        else None
    )

    los_gap_closed = (

        baseline_los_gap - scenario_los_gap

        if baseline_los_gap is not None
        and scenario_los_gap is not None

        else None
    )

    los_gap_closure_pct = (

        los_gap_closed / baseline_los_gap * 100

        if baseline_los_gap is not None
        and baseline_los_gap > 0

        else None
    )

    # Readmission benchmark gap

    baseline_readmission_gap = (

        max(0, readmission - readmission_benchmark)

        if readmission is not None
        and readmission_benchmark is not None

        else None
    )

    scenario_readmission_gap = (

        max(0, new_readmission - readmission_benchmark)

        if new_readmission is not None
        and readmission_benchmark is not None

        else None
    )

    readmission_gap_closed = (

        baseline_readmission_gap - scenario_readmission_gap

        if baseline_readmission_gap is not None
        and scenario_readmission_gap is not None

        else None
    )

    readmission_gap_closure_pct = (

        readmission_gap_closed
        / baseline_readmission_gap
        * 100

        if baseline_readmission_gap is not None
        and baseline_readmission_gap > 0

        else None
    )

    # Bed-day equivalents

    bed_days_per_100 = (

        (los - new_los) * 100

        if los is not None
        and new_los is not None

        else None
    )

    total_hypothetical_bed_days = (

        (los - new_los) * request.admissions_volume

        if los is not None
        and new_los is not None
        and request.admissions_volume is not None

        else None
    )

    # Relative Headroom score

    baseline_score = as_float(
        scores.get("headroom_score")
    )

    scenario_score = None
    score_change = None
    score_status = "unavailable"

    if store.reference_distributions_available:

        opportunity = (
            record.get("flow_opportunities") or {}
        )

        original_los_gap = as_float(
            opportunity.get("los_gap_pct")
        )

        original_readmission_gap = as_float(
            opportunity.get("readmission_gap_pp")
        )

        if (
            original_los_gap is not None
            and original_readmission_gap is not None
        ):

            if los is not None and los_benchmark is not None:

                scenario_los_gap_pct = (

                    max(
                        0,
                        (new_los - los_benchmark)
                        / los_benchmark
                        * 100
                    )

                    if los_benchmark > 0
                    else 0
                )

            else:

                scenario_los_gap_pct = original_los_gap

            if (
                new_readmission is not None
                and readmission_benchmark is not None
            ):

                scenario_readmission_gap_pp = max(
                    0,
                    new_readmission - readmission_benchmark
                )

            else:

                scenario_readmission_gap_pp = (
                    original_readmission_gap
                )

            los_distribution = [

                scenario_los_gap_pct

                if int(item["system_id"]) == request.system_id

                else as_float(
                    (
                        item.get("flow_opportunities") or {}
                    ).get("los_gap_pct")
                )

                for item in store.systems
            ]

            readmission_distribution = [

                scenario_readmission_gap_pp

                if int(item["system_id"]) == request.system_id

                else as_float(
                    (
                        item.get("flow_opportunities") or {}
                    ).get("readmission_gap_pp")
                )

                for item in store.systems
            ]

            los_distribution = [
                value
                for value in los_distribution
                if value is not None
            ]

            readmission_distribution = [
                value
                for value in readmission_distribution
                if value is not None
            ]

            los_rank = percentile_rank(
                los_distribution,
                scenario_los_gap_pct
            )

            readmission_rank = percentile_rank(
                readmission_distribution,
                scenario_readmission_gap_pp
            )

            if (
                los_rank is not None
                and readmission_rank is not None
            ):

                scenario_score = (
                    0.60 * los_rank
                    + 0.40 * readmission_rank
                ) * 100

                score_status = "recalculated"

                baseline_los_rank = percentile_rank(
                    store.reference_los_gaps,
                    original_los_gap
                )

                baseline_readmission_rank = percentile_rank(
                    store.reference_readmission_gaps,
                    original_readmission_gap
                )

                if (
                    baseline_los_rank is not None
                    and baseline_readmission_rank is not None
                ):

                    baseline_score = (

                        0.60 * baseline_los_rank
                        + 0.40 * baseline_readmission_rank

                    ) * 100

                score_change = (

                    scenario_score - baseline_score

                    if baseline_score is not None

                    else None
                )

    # Environmental assumptions

    electricity_estimate = None
    waste_estimate = None

    if (
        bed_days_per_100 is not None
        and request.electricity_kwh_per_bed_day is not None
    ):

        electricity_estimate = (

            bed_days_per_100
            * request.electricity_kwh_per_bed_day
        )

    if (
        bed_days_per_100 is not None
        and request.waste_kg_per_bed_day is not None
    ):

        waste_estimate = (

            bed_days_per_100
            * request.waste_kg_per_bed_day
        )

    return {

        "system_id": request.system_id,

        "scenario_type": "hypothetical_intervention_sensitivity",

        "scenario_assumptions": {

            "los_reduction_pct": request.los_reduction_pct,

            "readmission_reduction_pct": (
                request.readmission_reduction_pct
            ),

            "admissions_volume": request.admissions_volume
        },

        "los": {

            "baseline_days": safe_round(los),

            "scenario_days": safe_round(new_los),

            "benchmark_days": safe_round(los_benchmark),

            "baseline_gap_days": safe_round(
                baseline_los_gap
            ),

            "scenario_gap_days": safe_round(
                scenario_los_gap
            ),

            "gap_closed_days": safe_round(
                los_gap_closed
            ),

            "gap_closure_pct": safe_round(
                los_gap_closure_pct
            )
        },

        "readmission": {

            "baseline_pct": safe_round(readmission),

            "scenario_pct": safe_round(new_readmission),

            "benchmark_pct": safe_round(
                readmission_benchmark
            ),

            "baseline_gap_pp": safe_round(
                baseline_readmission_gap
            ),

            "scenario_gap_pp": safe_round(
                scenario_readmission_gap
            ),

            "gap_closed_pp": safe_round(
                readmission_gap_closed
            ),

            "gap_closure_pct": safe_round(
                readmission_gap_closure_pct
            )
        },

        "operational_impact": {

            "bed_days_per_100_admissions": safe_round(
                bed_days_per_100
            ),

            "total_hypothetical_bed_days": safe_round(
                total_hypothetical_bed_days
            ),

            "admissions_volume_available": (
                request.admissions_volume is not None
            )
        },

        "headroom": {

            "baseline_score": safe_round(
                baseline_score
            ),

            "scenario_score": safe_round(
                scenario_score
            ),

            "score_change": safe_round(
                score_change
            ),

            "status": score_status,

            "interpretation": (
                "A lower score indicates reduced relative "
                "patient-flow improvement opportunity under "
                "this hypothetical scenario. It does not "
                "indicate deterioration in performance."
            )
        },

        "environmental_estimates": {

            "electricity_avoided_kwh_per_100_admissions": (
                safe_round(electricity_estimate)
            ),

            "electricity_factor_kwh_per_bed_day": (
                request.electricity_kwh_per_bed_day
            ),

            "waste_avoided_kg_per_100_admissions": (
                safe_round(waste_estimate)
            ),

            "waste_factor_kg_per_bed_day": (
                request.waste_kg_per_bed_day
            ),

            "classification": (

                "Assumption-based estimates; not measured "
                "environmental savings."

                if (
                    electricity_estimate is not None
                    or waste_estimate is not None
                )

                else (
                    "Not calculated; conversion factors "
                    "were not supplied."
                )
            )
        },

        "strain_change": None,

        "changes": {

            "los_absolute_change_days": safe_round(
                (new_los - los) if los is not None else None
            ),

            "los_relative_change_pct": (
                -request.los_reduction_pct if los is not None else None
            ),

            "readmission_absolute_change_pp": safe_round(
                (new_readmission - readmission)
                if readmission is not None else None
            ),

            "readmission_relative_change_pct": (
                -request.readmission_reduction_pct
                if readmission is not None else None
            ),
        },

        "headroom_explanation": _headroom_explanation(
            request, baseline_los_gap, baseline_readmission_gap,
            score_change
        ),

        "limitations": [

            "Scenario results are hypothetical sensitivities, not forecasts.",

            "Bed-day equivalents are not evidence of actual beds freed.",

            "Total hypothetical bed-days require an admissions volume.",

            "Environmental estimates depend on user-supplied conversion factors.",

            "The scenario does not modify ICU occupancy, ED performance or elective waiting.",

            "The Headroom score is a relative opportunity measure, not a direct capacity measure."
        ]
    }


# ============================================================
# TASK 12: EXECUTIVE DECISION SUMMARY
# ============================================================

def executive_summary(system_id: int) -> dict:

    evidence = investigate(system_id)

    metrics = evidence["current_metrics"]
    gaps = evidence["benchmark_comparison"]

    findings = []

    for key, label, unit in [

        ("icu_occupancy", "ICU occupancy", "%"),

        ("ed_4hr", "ED four-hour performance", "%"),

        ("elective_wait", "Elective waiting time", " weeks"),

        ("los", "Average length of stay", " days"),

        ("readmission", "30-day readmission", "%")
    ]:

        value = metrics.get(key)

        if value is not None:

            findings.append(
                f"{label}: {fmt(value)}{unit}."
            )

    recommendations = []

    los_gap = gaps.get("los")
    readmission_gap = gaps.get("readmission")

    if los_gap and los_gap["difference"] > 0:

        recommendations.append(
            "Investigate discharge processes, care coordination "
            "and case-mix differences behind the higher length of stay."
        )

    if readmission_gap and readmission_gap["difference"] > 0:

        recommendations.append(
            "Investigate readmission drivers and post-discharge continuity."
        )

    if evidence["warning_signals"]:

        recommendations.append(
            "Review flagged operational indicators with local "
            "operational teams before selecting interventions."
        )

    if not recommendations:

        recommendations.append(
            "Review historical performance and validate local "
            "operational context before selecting an intervention."
        )

    return {

        "title": (
            f"CareYield AI decision summary — System {system_id}"
        ),

        "system": evidence,

        "key_findings": findings,

        "suggested_investigations": recommendations,

        "decision_note": (
            "This summary supports further investigation. "
            "It does not establish that hospital expansion is unnecessary."
        ),

        "data_disclosure": evidence["data_disclosure"]
    }


# ============================================================
# SHARED EVIDENCE-BASED RECOMMENDATION ENGINE
# ============================================================

def _recommendation(title, finding, evidence, action, rationale,
                    priority, limitations, category):
    return {
        "title": title,
        "finding": finding,
        "evidence": evidence,
        "suggested_action": action,
        "reason_for_prioritisation": rationale,
        "priority": priority,
        "limitations": limitations,
        "category": category,
    }


def workforce_latest_by_system() -> tuple[dict[int, dict], dict]:
    """Get each system's latest vacancy/burnout observations and portfolio medians."""
    rows = workforce_rows()
    latest = {}
    vacancy_values = []
    burnout_values = []

    for row in rows:
        sid = as_float(get_row_value(row, WORKFORCE_ALIASES["system_id"]))
        year = as_float(get_row_value(row, WORKFORCE_ALIASES["year"]))
        vacancy = as_float(get_row_value(row, WORKFORCE_ALIASES["vacancy"]))
        burnout = as_float(get_row_value(row, WORKFORCE_ALIASES["burnout"]))
        if sid is None or not float(sid).is_integer():
            continue
        sid_int = int(sid)
        if sid_int not in latest or (year is not None and
                                     (latest[sid_int].get("_year") is None or
                                      year > latest[sid_int]["_year"])):
            latest[sid_int] = {
                "_year": int(year) if year is not None else None,
                "vacancy": vacancy,
                "burnout": burnout,
            }

    for values in latest.values():
        if values["vacancy"] is not None:
            vacancy_values.append(values["vacancy"])
        if values["burnout"] is not None:
            burnout_values.append(values["burnout"])

    import statistics
    medians = {
        "vacancy": statistics.median(vacancy_values) if vacancy_values else None,
        "burnout": statistics.median(burnout_values) if burnout_values else None,
    }
    return latest, medians


def portfolio_recommendations() -> dict:
    table = portfolio_table()
    strain_threshold = as_float(store.metadata.get("strain_threshold"))
    headroom_threshold = as_float(store.metadata.get("headroom_threshold"))
    if strain_threshold is None:
        strain_threshold = as_float(table["recovery_strain"].median())
    if headroom_threshold is None:
        headroom_threshold = as_float(table["headroom_score"].median())

    high_strain = table[
        table["recovery_strain"].notna()
        & (table["recovery_strain"] > strain_threshold)
    ] if strain_threshold is not None else table.iloc[0:0]
    high_headroom = table[
        table["headroom_score"].notna()
        & (table["headroom_score"] > headroom_threshold)
    ] if headroom_threshold is not None else table.iloc[0:0]
    overlap = set(high_strain["system_id"]).intersection(
        set(high_headroom["system_id"]))

    recommendations = []
    if len(high_strain):
        ids = sorted(overlap)
        evidence = (
            f"{len(overlap)} of {len(high_strain)} high-strain systems "
            f"({(len(overlap) / len(high_strain) * 100):.1f}%) also have "
            "above-median Headroom. "
            f"High strain threshold: {fmt(strain_threshold)}."
        )
        recommendations.append(_recommendation(
            "Prioritise high-pressure healthcare systems",
            "Recovery strain is above the portfolio median for "
            f"{len(high_strain)} systems.",
            evidence,
            "Start local investigation in high-strain systems, especially "
            "the listed systems with both high strain and high Headroom: " +
            (", ".join(f"System {sid}" for sid in ids[:12]) if ids
             else "no identified overlap."),
            "These systems combine persistent recovery pressure with relative "
            "patient-flow improvement opportunity.",
            "High",
            "Headroom is a relative opportunity measure, not guaranteed spare "
            "capacity. Strain and Headroom remain synthetic indicators.",
            "Operational pressure",
        ))

    flow_count = 0
    for _, row in table.iterrows():
        try:
            ev = investigate(int(row["system_id"]))
            gaps = ev["benchmark_comparison"]
            if ((gaps.get("los") and gaps["los"]["position"] == "above")
                    or (gaps.get("readmission")
                        and gaps["readmission"]["position"] == "above")):
                flow_count += 1
        except KeyError:
            continue
    if flow_count:
        recommendations.append(_recommendation(
            "Investigate patient-flow improvement",
            f"{flow_count} systems have length-of-stay or readmission "
            "observed above their official benchmark.",
            f"Benchmarks are the existing country/global leave-one-out "
            f"25th-percentile definitions; LOS and readmission gaps are "
            f"calculated by the shared system investigation engine.",
            "Investigate discharge coordination, handovers, discharge delays "
            "and post-discharge follow-up patterns.",
            "Observed gaps warrant process investigation before intervention "
            "or capacity conclusions.",
            "Medium",
            "Benchmarks are descriptive and LOS is not case-mix adjusted.",
            "Patient flow",
        ))

    latest, workforce_medians = workforce_latest_by_system()
    workforce_count = 0
    for sid, values in latest.items():
        if ((workforce_medians["vacancy"] is not None
             and values["vacancy"] is not None
             and values["vacancy"] > workforce_medians["vacancy"])
                or (workforce_medians["burnout"] is not None
                    and values["burnout"] is not None
                    and values["burnout"] > workforce_medians["burnout"])):
            workforce_count += 1
    if workforce_count:
        recommendations.append(_recommendation(
            "Strengthen workforce planning",
            f"{workforce_count} systems have latest vacancy or burnout "
            "above the workforce portfolio median.",
            f"Latest-year medians: vacancy "
            f"{fmt(workforce_medians['vacancy'])}%, burnout "
            f"{fmt(workforce_medians['burnout'])}.",
            "Investigate staffing gaps, workload distribution, recruitment "
            "and retention priorities, and workforce support.",
            "Vacancy and burnout pressures may constrain operational delivery.",
            "High" if workforce_count >= 10 else "Medium",
            "Workforce observations are simulated and the medians are a "
            "descriptive relative threshold, not a safe clinical standard.",
            "Workforce",
        ))

    warning_count = 0
    waiting_rising_count = 0
    for sid in table["system_id"]:
        try:
            ev = investigate(int(sid))
            warning_count += 1 if ev["warning_signals"] else 0
            trend = ev["historical_trends"].get("elective_wait", {})
            waiting_rising_count += 1 if trend.get("direction") == "increased" else 0
        except KeyError:
            continue
    if warning_count or waiting_rising_count:
        recommendations.append(_recommendation(
            "Monitor emerging operational pressure",
            f"{warning_count} systems trigger an existing illustrative "
            f"operational warning; elective waiting time is rising in "
            f"{waiting_rising_count} systems.",
            "Existing warning rules: ICU occupancy >=90%, ED four-hour "
            "performance <75%, and an increased elective-waiting trend.",
            "Review ICU demand management, ED bottlenecks and elective "
            "waiting-list plans using local trend evidence.",
            "Persistent or emerging operational pressure warrants monitoring "
            "and validation before major intervention.",
            "Monitor",
            "These are illustrative analyst rules, not validated clinical "
            "standards or forecasts.",
            "Operational pressure",
        ))

    if not recommendations:
        recommendations.append(_recommendation(
            "Review available performance evidence",
            "No material recommendation condition could be confirmed.",
            "The required score, peer-gap, workforce or warning evidence "
            "was unavailable or did not cross an existing rule.",
            "Validate local operational context and missing data before "
            "selecting an intervention.",
            "This avoids filling the dashboard with unsupported actions.",
            "Monitor",
            "Missing or insufficient data cannot support a reliable priority.",
            "Data limitations",
        ))

    return {
        "scope": "portfolio",
        "title": "Overall operational recommendations",
        "recommendations": recommendations,
        "rules": {
            "high_strain": "Recovery strain above the metadata median threshold",
            "high_headroom": "Headroom above the metadata median threshold",
            "icu": "Illustrative current ICU occupancy >=90%",
            "ed": "Illustrative current ED four-hour performance <75%",
            "workforce": "Latest vacancy or burnout above its workforce portfolio median",
        },
        "data_disclosure": SYNTHETIC_DISCLOSURE,
    }


def system_recommendations(system_id: int) -> dict:
    ev = investigate(system_id)
    metrics = ev["current_metrics"]
    gaps = ev["benchmark_comparison"]
    scores = ev["scores"]
    trends = ev["historical_trends"]
    strain_threshold = as_float(store.metadata.get("strain_threshold"))
    headroom_threshold = as_float(store.metadata.get("headroom_threshold"))
    recommendations = []

    recovery_strain = as_float(scores.get("recovery_strain"))
    if recovery_strain is not None and strain_threshold is not None:
        if recovery_strain > strain_threshold:
            recommendations.append(_recommendation(
                "Investigate the main contributors to operational pressure",
                f"Recovery strain is {fmt(recovery_strain)}, above the "
                f"portfolio threshold of {fmt(strain_threshold)}.",
                "The current recovery-strain score and the existing median "
                "threshold are from the shared store.",
                "Review dominant pressure sources across patient flow, "
                "critical-care demand and elective backlog.",
                "High recovery strain identifies a portfolio-relative priority "
                "for investigation.",
                "High",
                "Strain is analytical, synthetic and not a clinical risk score.",
                "Recovery strain",
            ))

    icu = as_float(metrics.get("icu_occupancy"))
    if icu is not None and icu >= 90:
        recommendations.append(_recommendation(
            "Review critical-care capacity planning",
            f"Latest ICU occupancy is {fmt(icu)}%, at or above 90%.",
            "ICU occupancy is above the existing illustrative warning threshold.",
            "Investigate critical-care demand, transfer arrangements and "
            "capacity planning assumptions.",
            "The existing warning rule identifies high operational pressure.",
            "High",
            "This threshold is illustrative and does not establish unsafe care.",
            "ICU",
        ))

    ed = as_float(metrics.get("ed_4hr"))
    if ed is not None and ed < 75:
        recommendations.append(_recommendation(
            "Investigate emergency department bottlenecks",
            f"Latest ED four-hour performance is {fmt(ed)}%, below 75%.",
            "ED performance is below the existing illustrative threshold.",
            "Investigate arrival, assessment, discharge and handover bottlenecks.",
            "Weak four-hour performance indicates a process area warranting review.",
            "High",
            "The threshold is illustrative and requires local validation.",
            "Emergency department",
        ))

    elective = trends.get("elective_wait", {})
    if elective.get("direction") == "increased":
        recommendations.append(_recommendation(
            "Review elective waiting-list management",
            "Elective waiting time increased across available historical observations.",
            f"Observed change: {fmt(elective.get('change')) if elective.get('change') is not None else NA}.",
            "Investigate waiting-list validation, prioritisation and elective-care capacity.",
            "A rising trend suggests persistent or emerging elective pressure.",
            "Monitor",
            "Trend direction does not identify the cause or guarantee a backlog.",
            "Elective care",
        ))

    los_gap = gaps.get("los")
    if los_gap and los_gap["position"] == "above":
        recommendations.append(_recommendation(
            "Investigate discharge and patient-flow processes",
            f"Length of stay is {fmt(los_gap['observed'])} days, "
            f"{fmt(los_gap['difference'])} days above the benchmark.",
            f"Benchmark: {fmt(los_gap['benchmark'])} days ({ev['benchmarks']['peer_scope']} peers).",
            "Investigate discharge delays, care coordination and case-mix differences.",
            "An above-benchmark LOS gap indicates a patient-flow opportunity.",
            "Medium",
            "Headroom is relative; LOS is not case-mix adjusted.",
            "Patient flow",
        ))

    readmission_gap = gaps.get("readmission")
    if readmission_gap and readmission_gap["position"] == "above":
        recommendations.append(_recommendation(
            "Review discharge quality and post-discharge follow-up",
            f"30-day readmission is {fmt(readmission_gap['observed'])}%, "
            f"{fmt(readmission_gap['difference'])} percentage points above benchmark.",
            f"Benchmark: {fmt(readmission_gap['benchmark'])}% "
            f"({ev['benchmarks']['peer_scope']} peers).",
            "Investigate discharge planning, follow-up access and readmission patterns.",
            "A readmission gap warrants investigation of continuity and discharge processes.",
            "Medium",
            "This is descriptive and does not establish preventability or cause.",
            "Readmission",
        ))

    latest, workforce_medians = workforce_latest_by_system()
    workforce = latest.get(system_id)
    if workforce:
        vacancy = workforce["vacancy"]
        burnout = workforce["burnout"]
        if ((workforce_medians["vacancy"] is not None
             and vacancy is not None
             and vacancy > workforce_medians["vacancy"])
                or (workforce_medians["burnout"] is not None
                    and burnout is not None
                    and burnout > workforce_medians["burnout"])):
            findings = []
            if workforce_medians["vacancy"] is not None and vacancy is not None:
                if vacancy > workforce_medians["vacancy"]:
                    findings.append(f"vacancy {fmt(vacancy)}% is above "
                                    f"the median {fmt(workforce_medians['vacancy'])}%")
            if workforce_medians["burnout"] is not None and burnout is not None:
                if burnout > workforce_medians["burnout"]:
                    findings.append(f"burnout {fmt(burnout)} is above "
                                    f"the median {fmt(workforce_medians['burnout'])}")
            both = (vacancy is not None
                    and workforce_medians["vacancy"] is not None
                    and vacancy > workforce_medians["vacancy"]
                    and burnout is not None
                    and workforce_medians["burnout"] is not None
                    and burnout > workforce_medians["burnout"])
            recommendations.append(_recommendation(
                "Investigate workforce gaps and support needs",
                "Latest workforce pressures: " + "; ".join(findings) + ".",
                f"Latest workforce year: {workforce['_year'] or 'not available'}.",
                "Investigate staffing gaps, workload distribution, recruitment "
                "and retention priorities, and workforce support.",
                "Both vacancy and burnout above their portfolio medians indicate "
                "a stronger planning priority." if both
                else "Above-median workforce pressure warrants focused review.",
                "High" if both else "Medium",
                "Workforce records are simulated; median thresholds are relative.",
                "Workforce",
            ))

    headroom = as_float(scores.get("headroom_score"))
    if (not recommendations
            and recovery_strain is not None
            and headroom is not None
            and headroom_threshold is not None):
        recommendations.append(_recommendation(
            "Monitor and validate the current operating position",
            "No existing high/medium system rule was triggered.",
            f"Recovery strain {fmt(recovery_strain)}; Headroom "
            f"{fmt(headroom)}; existing thresholds were not crossed.",
            "Review historical performance and validate local operating context.",
            "Avoiding unsupported intervention recommendations is preferable "
            "when no significant signal is identified.",
            "Monitor",
            "Missing data or threshold status may change this interpretation.",
            "Monitoring",
        ))

    if not recommendations:
        recommendations.append(_recommendation(
            "Validate available evidence before acting",
            "No recommendation condition could be confirmed from the available indicators.",
            "Some system metrics or workforce observations may be missing.",
            "Confirm local data coverage and operating context.",
            "No unsupported issue should be inferred from missing values.",
            "Monitor",
            "This dataset contains simulated information and does not include admissions volume.",
            "Data limitations",
        ))

    return {
        "scope": "system",
        "system_id": system_id,
        "country_name": ev["country_name"],
        "title": "Recommended Actions for This Healthcare System",
        "recommendations": recommendations,
        "rules": {
            "recovery_strain": "Above metadata strain threshold",
            "icu": ">=90% (illustrative existing rule)",
            "ed": "<75% (illustrative existing rule)",
            "los_readmission": "Above existing official peer benchmark",
            "elective_wait": "Available history shows an increased trend",
            "workforce": "Latest value above workforce portfolio median",
        },
        "data_disclosure": SYNTHETIC_DISCLOSURE,
    }


# ============================================================
# TASK 13: DATASET OVERVIEW
# ============================================================

def overview_data() -> dict:

    counts = {}

    for record in store.systems:

        label = record.get("archetype") or "Unclassified"

        counts[label] = counts.get(label, 0) + 1

    countries = {

        record.get("country_id")

        for record in store.systems

        if record.get("country_id") is not None
    }

    return {

        "total_systems": len(store.systems),

        "total_countries": store.metadata.get(
            "total_countries",
            len(countries)
        ),

        "total_observations": store.metadata.get(
            "total_observations"
        ),

        "total_periods": store.metadata.get(
            "total_periods"
        ),

        "classification_counts": counts,

        "schema_layout": store.schema,

        "reference_distributions_available": (
            store.reference_distributions_available
        ),

        "source_file": store.path.name,

        "data_disclosure": (
            "Synthetic healthcare performance data supplied "
            "for the CareYield AI demonstration."
        )
    }


# ============================================================
# TASK 14: WORKFORCE INTELLIGENCE
# ============================================================

WORKFORCE_ALIASES = {

    "year": (
        "year",
        "survey_year",
        "calendar_year"
    ),

    "system_id": (
        "system_id",
        "health_system_id"
    ),

    "burnout": (
        "burnout",
        "burnout_score",
        "staff_burnout",
        "staff_burnout_score",
        "burnout_index",
        "burnout_pct"
    ),

    "vacancy": (
        "vacancy",
        "vacancy_rate",
        "vacancy_rate_pct",
        "staff_vacancy",
        "staff_vacancy_rate"
    )
}


def workforce_rows() -> list[dict]:

    rows = artifacts.get("workforce")

    return rows if isinstance(rows, list) else []


def get_row_value(
    row: dict,
    aliases: tuple[str, ...]
) -> Any:

    lookup = {
        normalise_key(key): value
        for key, value in row.items()
    }

    for alias in aliases:

        key = normalise_key(alias)

        if key in lookup:
            return lookup[key]

    return None


def workforce_analysis() -> dict:

    rows = workforce_rows()

    if not rows:

        return {

            "status": "unavailable",

            "message": (
                "The workforce.csv file is not available "
                "in the configured output directory."
            )
        }

    yearly = {}
    pairs = []

    system_year_values = {}

    for row in rows:

        year = get_row_value(
            row,
            WORKFORCE_ALIASES["year"]
        )

        burnout = as_float(
            get_row_value(
                row,
                WORKFORCE_ALIASES["burnout"]
            )
        )

        vacancy = as_float(
            get_row_value(
                row,
                WORKFORCE_ALIASES["vacancy"]
            )
        )

        system_id = get_row_value(
            row,
            WORKFORCE_ALIASES["system_id"]
        )

        if year is None:
            continue

        try:
            year = int(float(year))
        except (TypeError, ValueError):
            continue

        yearly.setdefault(
            year,
            {
                "burnout": [],
                "vacancy": []
            }
        )

        if burnout is not None:

            yearly[year]["burnout"].append(
                burnout
            )

        if vacancy is not None:

            yearly[year]["vacancy"].append(
                vacancy
            )

        if burnout is not None and vacancy is not None:

            pairs.append((vacancy, burnout))

        if system_id is not None and burnout is not None:

            system_year_values.setdefault(
                str(system_id),
                []
            ).append((year, burnout))

    yearly_summary = {}

    for year, values in sorted(yearly.items()):

        burnout_values = values["burnout"]
        vacancy_values = values["vacancy"]

        yearly_summary[str(year)] = {

            "average_burnout": safe_round(
                statistics.mean(burnout_values)
                if burnout_values else None
            ),

            "average_vacancy": safe_round(
                statistics.mean(vacancy_values)
                if vacancy_values else None
            ),

            "burnout_observations": len(burnout_values),

            "vacancy_observations": len(vacancy_values)
        }

    burnout_years = [

        (int(year), values["average_burnout"])

        for year, values in yearly_summary.items()

        if values["average_burnout"] is not None
    ]

    peak_year = None

    if burnout_years:

        peak_year = max(
            burnout_years,
            key=lambda item: item[1]
        )

    vacancy_values = [pair[0] for pair in pairs]
    burnout_values = [pair[1] for pair in pairs]

    pooled_correlation = safe_correlation(
        vacancy_values,
        burnout_values
    )

    # Two different "within-system" statistics are reported, and labelled:
    #  (a) demeaned (fixed-effects) correlation: subtract each system's own
    #      mean vacancy and burnout, then correlate all 1,484 deviations.
    #      This is the notebook's headline within-system figure.
    #  (b) mean of per-system correlations: one Pearson r per system over
    #      its own survey years, then the simple average.
    by_system = {}

    for row in rows:

        sid = get_row_value(row, WORKFORCE_ALIASES["system_id"])
        vac = as_float(get_row_value(row, WORKFORCE_ALIASES["vacancy"]))
        bur = as_float(get_row_value(row, WORKFORCE_ALIASES["burnout"]))

        if sid is None or vac is None or bur is None:
            continue

        by_system.setdefault(str(sid), []).append((vac, bur))

    within_system_correlations = []
    demeaned_vacancy = []
    demeaned_burnout = []

    for sid, obs in by_system.items():

        vacs = [o[0] for o in obs]
        burs = [o[1] for o in obs]

        mean_v = statistics.mean(vacs)
        mean_b = statistics.mean(burs)

        demeaned_vacancy.extend(v - mean_v for v in vacs)
        demeaned_burnout.extend(b - mean_b for b in burs)

        correlation = safe_correlation(vacs, burs)

        if correlation is not None:
            within_system_correlations.append(correlation)

    within_demeaned = safe_correlation(
        demeaned_vacancy, demeaned_burnout
    )

    return {

        "status": "available",

        "rows": len(rows),

        "years": sorted(
            int(year)
            for year in yearly_summary
        ),

        "systems_covered": len(system_year_values),

        "yearly_summary": yearly_summary,

        "burnout_peak_year": (
            {
                "year": peak_year[0],
                "average_burnout": peak_year[1]
            }
            if peak_year else None
        ),

        "vacancy_burnout_relationship": {

            "paired_observations": len(pairs),

            "pooled_correlation": safe_round(
                pooled_correlation
            ),

            "within_system_correlation": safe_round(within_demeaned),

            "within_system_definition": (
                "Demeaned (fixed-effects) correlation: each system's own "
                "average vacancy and burnout removed, then all deviations "
                "correlated."
            ),

            "within_system_observations": len(demeaned_vacancy),

            "systems_in_within_estimate": len(by_system),

            "pooled_definition": (
                "Pearson correlation across all region-year observations "
                "(system-year pairs), ignoring which system they belong to."
            ),

            "mean_system_correlation_definition": (
                "Simple average of one Pearson correlation per system "
                "(about 7 survey years each). A related but different "
                "statistic."
            ),

            "mean_within_system_correlation": safe_round(
                statistics.mean(within_system_correlations)
                if within_system_correlations
                else None
            ),

            "systems_with_calculable_within_correlation": (
                len(within_system_correlations)
            ),

            "interpretation": (
                "Correlation indicates association, not causation. "
                "The pooled and within-system estimates answer "
                "different statistical questions."
            )
        },

        "disclosure": (
            "Workforce analysis uses the supplied synthetic "
            "workforce survey data."
        )
    }


def build_workforce_answer(result: dict) -> str:

    if result.get("status") != "available":

        return result.get(
            "message",
            "Workforce evidence is unavailable."
        )

    parts = [

        f"The workforce dataset contains {result['rows']} "
        "observations."
    ]

    peak = result.get("burnout_peak_year")

    if peak:

        parts.append(

            f"Average staff burnout peaked in {peak['year']} "
            f"at {fmt(peak['average_burnout'])}."
        )

    relationship = result.get(
        "vacancy_burnout_relationship",
        {}
    )

    correlation = relationship.get(
        "pooled_correlation"
    )

    if correlation is not None:

        parts.append(

            f"The pooled vacancy-burnout correlation was "
            f"{fmt(correlation)} across "
            f"{relationship.get('paired_observations', 0)} "
            "paired observations."
        )

    within = relationship.get("within_system_correlation")

    if within is not None:

        parts.append(

            f"The within-system (demeaned) correlation was "
            f"{fmt(within)}."
        )

    mean_sys = relationship.get("mean_within_system_correlation")

    if mean_sys is not None:

        parts.append(

            f"The simple mean of per-system correlations was "
            f"{fmt(mean_sys)}; this is a different statistic."
        )

    parts.append(

        "These are associations in synthetic data. "
        "They do not establish that vacancies cause burnout."
    )

    return " ".join(parts)


# ============================================================
# TASK 15: HEALTH INDICATOR TRENDS
# ============================================================

HEALTH_TREND_METRICS = {

    "cardiovascular": (
        "cardiovascular_prevalence",
        "Cardiovascular prevalence",
        "%"
    ),

    "diabetes": (
        "diabetes_prevalence",
        "Diabetes prevalence",
        "%"
    ),

    "cancer": (
        "cancer_incidence",
        "Cancer incidence",
        "per 100,000"
    ),

    "respiratory": (
        "respiratory_illness",
        "Respiratory illness",
        "%"
    )
}


def health_trend_analysis() -> dict:

    results = {}

    for key, (metric, label, unit) in HEALTH_TREND_METRICS.items():

        year_values = {}

        for record in store.systems:

            history = record.get("history") or []

            for item in history:

                period = first_value(
                    item.get("year"),
                    item.get("year_quarter")
                )

                if period is None:
                    continue

                match = re.search(
                    r"(20\d{2})",
                    str(period)
                )

                if not match:
                    continue

                year = int(match.group(1))

                value = find_numeric(
                    item,
                    store.METRIC_ALIASES[metric]
                )

                if value is not None:

                    year_values.setdefault(
                        year,
                        []
                    ).append(value)

        yearly = {

            str(year): safe_round(
                statistics.mean(values)
            )

            for year, values in sorted(
                year_values.items()
            )

            if values
        }

        years = sorted(yearly.keys())

        first = (
            yearly[years[0]]
            if years else None
        )

        latest = (
            yearly[years[-1]]
            if years else None
        )

        results[key] = {

            "label": label,

            "unit": unit,

            "yearly_average": yearly,

            "first_year": years[0] if years else None,

            "latest_year": years[-1] if years else None,

            "first_value": first,

            "latest_value": latest,

            "change": (
                safe_round(latest - first)
                if first is not None and latest is not None
                else None
            ),

            "status": (
                "available"
                if len(years) >= 2
                else "insufficient_data"
            )
        }

    return {

        "status": "available",

        "metrics": results,

        "disclosure": (
            "These are descriptive averages from synthetic "
            "health-system records. They should not be interpreted "
            "as causal trends or individual patient risk."
        )
    }


def build_health_trend_answer(result: dict) -> str:

    parts = []

    for key, item in result.get("metrics", {}).items():

        if item.get("status") != "available":
            continue

        parts.append(

            f"{item['label']} changed from "
            f"{fmt(item['first_value'])}{item['unit']} "
            f"in {item['first_year']} to "
            f"{fmt(item['latest_value'])}{item['unit']} "
            f"in {item['latest_year']}."
        )

    if not parts:

        return (
            "There are insufficient historical observations "
            "to calculate the requested health indicator trends."
        )

    parts.append(
        "These are descriptive results from synthetic data."
    )

    return " ".join(parts)


# ============================================================
# ============================================================
# TASK 16: PREDICTIVE INTELLIGENCE — CORRECTED
# ============================================================

def predictive_analysis() -> dict:

    forecast = artifacts.get("forecast")
    findings = artifacts.get("forecast_evaluation")
    csv_rows = artifacts.get("system_forecasts")

    if forecast is None and findings is None and csv_rows is None:

        return {
            "status": "unavailable",
            "message": (
                "Predictive forecast artifacts were not found. "
                "Run the forecasting tasks in the CareYield AI notebook "
                "and ensure the output files are in careyield_outputs."
            )
        }

    sources = {
        "predictive_forecast": forecast,
        "forecast_evaluation": findings
    }

    # --------------------------------------------------------
    # SAFE BOOLEAN PARSER
    # --------------------------------------------------------

    def parse_bool(value):

        if isinstance(value, bool):
            return value

        if value is None:
            return None

        text_value = str(value).strip().lower()

        if text_value in {"true", "1", "yes", "y"}:
            return True

        if text_value in {"false", "0", "no", "n"}:
            return False

        return None

    # --------------------------------------------------------
    # MODEL PERFORMANCE
    # --------------------------------------------------------

    model_mae = recursive_find(
        sources,
        (
            "model_mae",
            "gradient_boosting_mae",
            "forecast_mae"
        )
    )

    baseline_mae = recursive_find(
        sources,
        (
            "naive_baseline_mae",
            "baseline_mae"
        )
    )

    r_squared = recursive_find(
        sources,
        (
            "model_r2",
            "r2",
            "r_squared",
            "gradient_boosting_r2"
        )
    )

    baseline_r_squared = recursive_find(
        sources,
        (
            "baseline_r2",
            "naive_baseline_r2"
        )
    )

    systems_forecast = recursive_find(
        sources,
        (
            "systems_forecast",
            "systems_forecasted",
            "forecast_systems",
            "total_systems"
        )
    )

    target = recursive_find(
        sources,
        (
            "forecast_target",
            "target",
            "target_variable"
        )
    )

    model_name = recursive_find(
        sources,
        ("model", "model_name")
    )

    forecast_threshold = recursive_find(
        sources,
        ("forecast_threshold",)
    )

    training_rows = recursive_find(
        sources,
        ("training_rows",)
    )

    testing_rows = recursive_find(
        sources,
        ("testing_rows",)
    )

    # --------------------------------------------------------
    # CALCULATE MAE IMPROVEMENT
    # --------------------------------------------------------

    model_mae_number = as_float(model_mae)
    baseline_mae_number = as_float(baseline_mae)

    improvement = None

    if (
        model_mae_number is not None
        and baseline_mae_number is not None
        and baseline_mae_number > 0
    ):

        improvement = (
            (baseline_mae_number - model_mae_number)
            / baseline_mae_number
            * 100
        )

    # --------------------------------------------------------
    # AUTHORITATIVE SYSTEM COUNTS
    #
    # Use the CSV's existing Boolean flags.
    # Do not infer transitions from text labels.
    # --------------------------------------------------------

    crossing_count = None
    recovery_count = None
    csv_flag_validation = "unavailable"

    if isinstance(csv_rows, list) and csv_rows:

        parsed_crossings = [
            parse_bool(row.get("crosses_threshold"))
            for row in csv_rows
        ]

        parsed_recoveries = [
            parse_bool(row.get("recovers"))
            for row in csv_rows
        ]

        flags_are_valid = (
            all(value is not None for value in parsed_crossings)
            and all(value is not None for value in parsed_recoveries)
        )

        if flags_are_valid:

            crossing_count = sum(parsed_crossings)

            recovery_count = sum(parsed_recoveries)

            csv_flag_validation = "valid"

        else:

            csv_flag_validation = (
                "incomplete_or_invalid_boolean_flags"
            )

        # The number of forecasted systems comes directly
        # from the number of system-level CSV records.

        systems_forecast = len(csv_rows)

    # --------------------------------------------------------
    # BUILD RESULT
    # --------------------------------------------------------

    return {

        "status": "available",

        "forecast_target": (
            target or "Next-quarter strain index"
        ),

        "model": model_name,

        "model_mae": safe_round(model_mae),

        "baseline_mae": safe_round(baseline_mae),

        "model_r_squared": safe_round(r_squared),

        "baseline_r_squared": safe_round(
            baseline_r_squared
        ),

        "mae_improvement_pct": safe_round(
            improvement
        ),

        "model_beats_baseline": (
            model_mae_number < baseline_mae_number
            if (
                model_mae_number is not None
                and baseline_mae_number is not None
            )
            else None
        ),

        "training_rows": training_rows,

        "testing_rows": testing_rows,

        "forecast_threshold": safe_round(
            forecast_threshold
        ),

        "systems_forecast": systems_forecast,

        "predicted_to_cross_high_strain": crossing_count,

        "predicted_to_recover": recovery_count,

        "csv_flag_validation": csv_flag_validation,
        "validation_design": (
            "Chronological holdout: gradient-boosting regressor trained on "
            "earlier target quarters and tested on the last four target "
            "quarters (date_id 25-28, 2024 Q1-Q4). Baseline is the naive "
            "last-value forecast. Source: notebook Tasks 37-38."
        ),
        "uncertainty_intervals_available": False,

        "limitations": [

            "The underlying dataset is synthetic.",

            "Forecast performance is experimental.",

            "The reported MAE improvement over the naive baseline is modest.",

            "The evaluation uses a chronological holdout and has not "
            "been externally validated.",

            "Predicted threshold crossings are model-based signals, "
            "not confirmed future operational outcomes.",

            "The forecast threshold is distinct from the system "
            "archetype's recovery-strain classification threshold.",

            "Predictions are not clinical predictions."
        ],

        "source_availability": {

            "predictive_forecast_json": forecast is not None,

            "evaluation_findings_json": findings is not None,

            "system_forecasts_csv": csv_rows is not None
        }
    }


# ============================================================
# BUILD THE NATURAL-LANGUAGE AGENT RESPONSE
# ============================================================

def build_predictive_answer(result: dict) -> str:

    if result.get("status") != "available":

        return result.get(
            "message",
            "Predictive intelligence is currently unavailable."
        )

    parts = [

        "CareYield AI's experimental predictive module forecasts "
        f"{result.get('forecast_target')}."
    ]

    if result.get("model"):

        parts.append(
            f"The model used is {result['model']}."
        )

    if result.get("model_mae") is not None:

        parts.append(
            f"The model MAE is {fmt(result['model_mae'])}."
        )

    if result.get("baseline_mae") is not None:

        parts.append(
            f"The naive baseline MAE is "
            f"{fmt(result['baseline_mae'])}."
        )

    if result.get("model_r_squared") is not None:

        parts.append(
            f"The model R-squared is "
            f"{fmt(result['model_r_squared'])}."
        )

    if result.get("baseline_r_squared") is not None:

        parts.append(
            f"The baseline R-squared is "
            f"{fmt(result['baseline_r_squared'])}."
        )

    if result.get("mae_improvement_pct") is not None:

        parts.append(
            f"The model improves on the baseline MAE by "
            f"{fmt(result['mae_improvement_pct'])}%."
        )

    if result.get("predicted_to_cross_high_strain") is not None:

        parts.append(
            f"{result['predicted_to_cross_high_strain']} "
            "systems are predicted to cross into high strain "
            "next quarter."
        )

    if result.get("predicted_to_recover") is not None:

        parts.append(
            f"{result['predicted_to_recover']} "
            "systems are predicted to move below the forecast "
            "strain threshold."
        )

    if result.get("forecast_threshold") is not None:

        parts.append(
            f"The forecast threshold is "
            f"{fmt(result['forecast_threshold'])}."
        )

    if result.get("csv_flag_validation") != "valid":

        parts.append(
            "Warning: the system-level forecast transition flags "
            "could not be fully validated, so crossing and recovery "
            "counts should not be treated as confirmed."
        )

    parts.append(
        "The improvement over the naive baseline is modest. "
        "These are experimental outputs from synthetic data, "
        "not validated real-world predictions."
    )

    return " ".join(parts)
# ============================================================
# TASK 17: EXECUTIVE FINDINGS AND ACTIONABLE INSIGHTS
# ============================================================

def extension_summary() -> dict:

    return {

        "executive_summary": artifacts.get(
            "executive_summary"
        ),

        "actionable_insights": artifacts.get(
            "actionable_insights"
        ),

        "findings": artifacts.get(
            "findings"
        )
    }


def methodology_summary() -> dict:

    methodology = artifacts.get("methodology")

    findings = artifacts.get("findings")

    return {

        "status": (
            "available"
            if methodology is not None or findings is not None
            else "unavailable"
        ),

        "method_notes": methodology,

        "findings_and_limitations": findings,

        "known_dataset_limitations": [

            "No actual supply availability or stockout records.",

            "No procurement or supplier performance records.",

            "No measured healthcare waste data.",

            "No measured electricity or emissions records.",

            "No actual admissions volumes.",

            "Synthetic data does not establish real-world performance."
        ],

        "interpretation_notes": [

            "The Headroom score measures relative patient-flow opportunity.",

            "The 25th-percentile benchmark is a comparative reference, not a guaranteed achievable target.",

            "Correlation does not establish causation.",

            "Scenario outputs are hypothetical sensitivities.",

            "Forecast outputs are experimental."
        ]
    }


def build_methodology_answer(result: dict) -> str:

    return (

        "CareYield AI uses synthetic healthcare performance data. "
        "Its analysis includes capacity pressure, patient-flow "
        "benchmark gaps, workforce indicators and experimental "
        "next-quarter strain forecasting. The Headroom score "
        "represents relative patient-flow improvement opportunity, "
        "not actual capacity released. Scenario outputs are "
        "hypothetical. The available dataset does not contain "
        "actual inventory, stockout, procurement, waste, energy "
        "or emissions measurements. Consequently, CareYield AI cannot "
        "claim measured supply-chain or environmental savings."
    )


# ============================================================
# TASK 18: ANSWER BUILDERS
# ============================================================

def build_investigation_answer(result: dict) -> str:

    system_id = result["system_id"]

    country = (
        result.get("country_name")
        or "the available dataset"
    )

    metrics = result["current_metrics"]
    scores = result["scores"]
    gaps = result["benchmark_comparison"]

    parts = [

        f"I investigated System {system_id}, associated with {country}."
    ]

    available = []

    for key, label, unit in [

        ("icu_occupancy", "ICU occupancy", "%"),

        ("ed_4hr", "ED four-hour performance", "%"),

        ("elective_wait", "elective waiting time", " weeks"),

        ("los", "average length of stay", " days"),

        ("readmission", "30-day readmission", "%")
    ]:

        if metrics.get(key) is not None:

            available.append(

                f"{label} is {fmt(metrics[key])}{unit}"
            )

    if available:

        parts.append(
            "The available indicators show "
            + "; ".join(available)
            + "."
        )

    headroom = scores.get("headroom_score")

    if headroom is not None:

        parts.append(

            f"The recorded Headroom score, a relative patient-flow "
            f"opportunity measure, is {fmt(headroom)}."
        )

    gap_messages = []

    for metric, label, unit in [

        ("los", "length of stay", " days"),

        ("readmission", "readmission", " percentage points")
    ]:

        gap = gaps.get(metric)

        if gap:

            gap_messages.append(

                f"{label} is "
                f"{fmt(abs(gap['difference']))}{unit} "
                f"{gap['position']} the available benchmark"
            )

    if gap_messages:

        parts.append(
            "Benchmark comparison indicates that "
            + "; ".join(gap_messages)
            + "."
        )

    warnings = result.get("warning_signals") or []

    parts.append(

        f"The analysis identified {len(warnings)} "
        "illustrative operational warning signal(s)."
        if warnings

        else (
            "No warning signal was triggered by the "
            "currently implemented illustrative rules."
        )
    )

    parts.append(

        "These findings use synthetic demonstration data "
        "and should be validated against local operational evidence."
    )

    return " ".join(parts)


def build_peer_answer(result: dict) -> str:

    parts = [

        f"System {result['system_id']} was compared with "
        f"{result['peer_count']} available "
        f"{result['peer_scope']} peer systems."
    ]

    for metric, label in [

        ("los", "length of stay"),

        ("readmission", "30-day readmission"),

        ("icu_occupancy", "ICU occupancy"),

        ("ed_4hr", "ED four-hour performance")
    ]:

        item = result["comparisons"].get(metric) or {}

        if (
            item.get("system_value") is not None
            and item.get("peer_median") is not None
        ):

            parts.append(

                f"The system's {label} is "
                f"{fmt(item['system_value'])}, compared with "
                f"a peer median of {fmt(item['peer_median'])}."
            )

    parts.append(

        "Peer medians are descriptive comparisons and are "
        "not the same as the official percentile benchmarks."
    )

    return " ".join(parts)


def build_historical_answer(
    system_id: int,
    result: dict
) -> str:

    trends = result.get("trends") or {}

    parts = [

        f"Historical analysis for System {system_id} covers "
        f"{result.get('period_count', 0)} available periods."
    ]

    for metric, label in [

        ("icu_occupancy", "ICU occupancy"),

        ("ed_4hr", "ED four-hour performance"),

        ("elective_wait", "elective waiting time"),

        ("los", "length of stay"),

        ("readmission", "readmission")
    ]:

        trend = trends.get(metric) or {}

        if trend.get("direction"):

            parts.append(

                f"{label} {trend['direction']} from "
                f"{fmt(trend['first_value'])} to "
                f"{fmt(trend['latest_value'])}."
            )

    return " ".join(parts)


def build_scenario_answer(result: dict) -> str:

    system_id = result["system_id"]

    parts = [

        f"I evaluated a hypothetical improvement scenario "
        f"for System {system_id}."
    ]

    los = result["los"]
    readmission = result["readmission"]
    operational = result["operational_impact"]
    headroom = result["headroom"]

    if (
        los["baseline_days"] is not None
        and los["scenario_days"] is not None
    ):

        parts.append(

            f"Length of stay changes from "
            f"{fmt(los['baseline_days'])} to "
            f"{fmt(los['scenario_days'])} days."
        )

    if (
        readmission["baseline_pct"] is not None
        and readmission["scenario_pct"] is not None
    ):

        parts.append(

            f"Readmission changes from "
            f"{fmt(readmission['baseline_pct'])}% to "
            f"{fmt(readmission['scenario_pct'])}%."
        )

    if (
        operational["bed_days_per_100_admissions"]
        is not None
    ):

        parts.append(

            f"The LOS change corresponds to a hypothetical "
            f"{fmt(operational['bed_days_per_100_admissions'])} "
            "bed-day equivalent per 100 admissions."
        )

    if (
        operational["total_hypothetical_bed_days"]
        is not None
    ):

        parts.append(

            f"Using the supplied admissions volume, the "
            f"hypothetical total is "
            f"{fmt(operational['total_hypothetical_bed_days'])} "
            "bed-days."
        )

    if headroom["scenario_score"] is not None:

        parts.append(

            f"The recalculated relative Headroom score is "
            f"{fmt(headroom['scenario_score'])}, compared "
            f"with a baseline of {fmt(headroom['baseline_score'])}."
        )

    else:

        parts.append(

            "The relative Headroom score could not be recalculated "
            "because the required reference distribution was unavailable."
        )

    parts.append(

        "This is a hypothetical sensitivity analysis, not a "
        "forecast or evidence of actual capacity released."
    )

    return " ".join(parts)


# ============================================================
# TASK 19: FALLBACK MECHANISMS
# ============================================================

def fallback_response(
    failure_type: str,
    system_id: Optional[int] = None,
    error: Optional[str] = None
) -> dict:

    evidence = {}

    if system_id is not None:

        try:
            evidence = investigate(system_id)

        except Exception:
            evidence = overview_data()

    else:

        evidence = overview_data()

    if failure_type == "missing_data":

        return {

            "status": "fallback",

            "intent": "missing_data",

            "answer": (
                "I could not retrieve all the information required. "
                "I have provided the available evidence instead. "
                "Missing values have not been estimated or invented."
            ),

            "evidence": evidence
        }

    if failure_type == "unsupported_question":

        return {

            "status": "fallback",

            "intent": "unsupported_question",

            "answer": (
                "I cannot reliably answer that question using the "
                "available evidence. CareYield AI supports "
                "healthcare capacity, patient-flow, workforce, "
                "historical, peer-comparison, scenario and experimental "
                "predictive analysis."
            ),

            "evidence": evidence,

            "suggested_questions": [

                "Investigate system 174.",

                "Compare system 174 with its peers.",

                "Show historical trends for system 174.",

                "Which year had the highest staff burnout?",

                "What does the forecast say about next-quarter strain?",

                "Evaluate the forecast model.",

                "Simulate a 10% LOS reduction for system 174.",

                "Explain CareYield AI's data limitations."
            ]
        }

    if failure_type == "calculation_error":

        return {

            "status": "fallback",

            "intent": "calculation_error",

            "answer": (
                "The requested calculation could not be completed. "
                "I have returned the available baseline evidence "
                "rather than presenting an unreliable estimate."
            ),

            "evidence": evidence,

            "limitation": error
        }

    return {

        "status": "fallback",

        "answer": (
            "An unexpected issue occurred. Please try again "
            "with a specific CareYield AI question."
        ),

        "evidence": evidence
    }


# ============================================================
# TASK 20: INTENT DETECTION
# ============================================================

def extract_system_id(
    question: str,
    system_id: Optional[int]
) -> Optional[int]:

    if system_id is not None:
        return int(system_id)

    match = re.search(

        r"\bsystem\s*(?:id\s*)?#?\s*(\d+)\b",

        question.lower()
    )

    return int(match.group(1)) if match else None


def detect_intent(question: str) -> str:

    q = question.lower().strip()

    # Predictive evaluation must be detected separately
    # from general predictive questions.

    if any(term in q for term in (
        "forecast accuracy",
        "model accuracy",
        "evaluate the model",
        "model performance",
        "forecast model",
        "mae",
        "r squared",
        "r-squared",
        "baseline performance"
    )):

        return "forecast_evaluation"

    if any(term in q for term in (
        "forecast",
        "predict",
        "prediction",
        "next quarter",
        "future strain",
        "cross into high strain",
        "recover from high strain"
    )):

        return "predictive"

    if any(term in q for term in (
        "burnout",
        "workforce",
        "staff vacancy",
        "vacancy rate",
        "staff shortage",
        "staff shortages",
        "vacancy and burnout"
    )):

        return "workforce"

    if any(term in q for term in (
        "cardiovascular",
        "diabetes prevalence",
        "cancer incidence",
        "respiratory illness",
        "health indicator",
        "health trends"
    )):

        return "health_trends"

    if any(term in q for term in (
        "methodology",
        "method notes",
        "data limitation",
        "data limitations",
        "what data is missing",
        "missing data",
        "assumptions",
        "synthetic data",
        "what are the limitations",
        "environmental data",
        "supply chain data",
        "procurement data",
        "waste data",
        "stockout",
        "stock-outs",
        "inventory data",
        "emissions data"
    )):

        return "methodology"

    if any(term in q for term in (
        "actionable insight",
        "actionable insights",
        "executive findings",
        "overall findings",
        "key findings"
    )):

        return "executive_findings"

    if any(term in q for term in (
        "recommend",
        "recommendation",
        "recommendations",
        "what should",
        "management investigate",
        "prioriti",
        "next action",
        "suggested action",
        "what can improve",
        "how can patient flow"
    )):

        return "recommendations"

    if any(term in q for term in (
        "what if",
        "simulate",
        "simulation",
        "scenario",
        "hypothetical",
        "model an intervention"
    )):

        return "scenario"

    if (
        re.search(r"\b(?:reduce|reduction|decrease)\b", q)
        and any(term in q for term in (
            "los",
            "length of stay",
            "readmission",
            "readmissions"
        ))
    ):

        return "scenario"

    if any(term in q for term in (
        "peer comparison",
        "compare with peers",
        "compare against peers",
        "compared with peers",
        "compared to peers",
        "peer systems",
        "peer median",
        "its peers",
        "with peers",
        "peers"
    )):

        return "peer_comparison"

    if any(term in q for term in (
        "historical",
        "history",
        "over time",
        "trend",
        "trends",
        "historically",
        "performance over time"
    )):

        return "historical_analysis"

    if any(term in q for term in (
        "warning",
        "warnings",
        "early warning",
        "risk signal",
        "pressure signal"
    )):

        return "warning_analysis"

    if any(term in q for term in (
        "brief",
        "summary",
        "decision brief",
        "executive summary"
    )):

        return "executive_summary"

    if any(term in q for term in (
        "what is headroom",
        "what does headroom do",
        "what can headroom do",
        "tell me about headroom",
        "describe headroom",
        "headroom overview",
        "platform overview",
        "dataset overview",
        "show me the overview",
        "give me an overview",
        "how many systems",
        "how many countries",
        "how many observations",
        "how many time periods",
        "what data does headroom contain",
        "what does the dataset contain"
    )):

        return "overview"

    if any(term in q for term in (
        "investigate",
        "investigation",
        "current performance",
        "benchmark gap",
        "benchmark gaps",
        "headroom opportunity",
        "opportunity score",
        "performance profile",
        "explain the performance"
    )):

        return "system_investigation"

    return "unknown"


# ============================================================
# TASK 21: NATURAL-LANGUAGE AGENT
# ============================================================

def make_agent_answer(
    question: str,
    system_id: Optional[int] = None
) -> dict:

    q = question.lower().strip()

    system_id = extract_system_id(
        q,
        system_id
    )

    intent = detect_intent(q)

    try:

        # ----------------------------------------------------
        # 1. WORKFORCE INTELLIGENCE
        # ----------------------------------------------------

        if intent == "workforce":

            evidence = workforce_analysis()

            return {

                "status": "success",

                "intent": "workforce_analysis",

                "system_id": None,

                "answer": build_workforce_answer(evidence),

                "evidence": evidence
            }

        # ----------------------------------------------------
        # 2. PREDICTIVE INTELLIGENCE
        # ----------------------------------------------------

        if intent == "predictive":

            evidence = predictive_analysis()

            return {

                "status": (
                    "success"
                    if evidence["status"] == "available"
                    else "fallback"
                ),

                "intent": "predictive_intelligence",

                "system_id": None,

                "answer": build_predictive_answer(evidence),

                "evidence": evidence
            }

        # ----------------------------------------------------
        # 3. FORECAST EVALUATION
        # ----------------------------------------------------


        if intent == "forecast_evaluation":

            evidence = predictive_analysis()

            return {
                "status": (
                    "success"
                    if evidence["status"] == "available"
                    else "fallback"
                ),

                "intent": "forecast_evaluation",

                "system_id": None,

                "answer": build_predictive_answer(evidence),

                "evidence": evidence
            }

        # ----------------------------------------------------
        # 4. HEALTH INDICATOR TRENDS
        # ----------------------------------------------------

        if intent == "health_trends":

            evidence = health_trend_analysis()

            return {

                "status": "success",

                "intent": "health_trend_analysis",

                "system_id": None,

                "answer": build_health_trend_answer(evidence),

                "evidence": evidence
            }

        # ----------------------------------------------------
        # 5. METHODOLOGY AND LIMITATIONS
        # ----------------------------------------------------

        if intent == "methodology":

            evidence = methodology_summary()

            return {

                "status": "success",

                "intent": "methodology",

                "system_id": None,

                "answer": build_methodology_answer(evidence),

                "evidence": evidence
            }

        # ----------------------------------------------------
        # 6. RECOMMENDATION ASSISTANCE
        # ----------------------------------------------------

        if intent == "recommendations":

            if system_id is not None:
                evidence = system_recommendations(system_id)
                top = evidence["recommendations"][0]
                answer = (
                    f"Based on the available evidence for System {system_id}, "
                    f"{top['title']} is the strongest starting point "
                    f"({top['priority']} priority). The issue is: "
                    f"{top['finding']} Supporting evidence: "
                    f"{top['evidence']} Suggested investigation: "
                    f"{top['suggested_action']} This matters because "
                    f"{top['reason_for_prioritisation']} Limitation: "
                    f"{top['limitations']}"
                )
                category = top.get("category", "")
                if category in ("Patient flow", "Recovery strain"):
                    followups = [
                        "Show the length-of-stay trend",
                        "Compare this system with its peers",
                        "Run a 10% LOS reduction scenario",
                    ]
                elif category in ("Workforce",):
                    followups = [
                        "What are this system's workforce challenges?",
                        "Compare workforce pressure with peers",
                        "Review the workforce analysis",
                    ]
                elif category in ("ICU", "Emergency department", "Elective care"):
                    followups = [
                        "Show the recent health-performance trend",
                        "Compare this system with its peers",
                        "Explore an operational scenario",
                    ]
                else:
                    followups = [
                        "Compare this system with its peers",
                        "Show the system's historical performance",
                        "Explore an operational scenario",
                    ]
                return {
                    "status": "success",
                    "intent": "recommendations",
                    "system_id": system_id,
                    "answer": answer,
                    "evidence": evidence,
                    "suggested_questions": followups,
                }

            evidence = portfolio_recommendations()
            top = evidence["recommendations"][0]
            answer = (
                f"The portfolio priority is {top['title']} ({top['priority']} "
                f"priority). Finding: {top['finding']} Evidence: "
                f"{top['evidence']} Suggested investigation: "
                f"{top['suggested_action']} Why it matters: "
                f"{top['reason_for_prioritisation']} Limitation: "
                f"{top['limitations']} Headroom indicates relative patient-flow "
                "opportunity, not guaranteed spare capacity."
            )
            return {
                "status": "success",
                "intent": "recommendations",
                "system_id": None,
                "answer": answer,
                "evidence": evidence,
                "suggested_questions": [
                    "Which high-strain systems have the greatest patient-flow opportunity?",
                    "What workforce issues require attention?",
                    "Explore a patient-flow scenario",
                ],
            }

        # ----------------------------------------------------
        # 7. EXECUTIVE FINDINGS
        # ----------------------------------------------------

        if intent == "executive_findings":

            evidence = extension_summary()

            return {

                "status": "success",

                "intent": "executive_findings",

                "system_id": None,

                "answer": (

                    "CareYield AI's executive findings and actionable "
                    "insights are retrieved from the generated "
                    "analysis artifacts. These findings are based "
                    "on synthetic demonstration data and should "
                    "be validated before operational use."
                ),

                "evidence": evidence
            }

        # ----------------------------------------------------
        # 7. SCENARIO ANALYSIS
        # ----------------------------------------------------

        if intent == "scenario":

            if system_id is None:

                return {

                    "status": "success",

                    "intent": "scenario",

                    "system_id": None,

                    "answer": (
                        "Please provide a healthcare system ID "
                        "before requesting a hypothetical improvement scenario."
                    ),

                    "evidence": {}
                }

            los_match = re.search(

                r"(?:los|length\s+of\s+stay)"
                r".{0,40}?(\d+(?:\.\d+)?)\s*%",

                q
            )

            readmission_match = re.search(

                r"readmissions?"
                r".{0,40}?(\d+(?:\.\d+)?)\s*%",

                q
            )

            if los_match is None:

                los_match = re.search(

                    r"(\d+(?:\.\d+)?)\s*%[^.]{0,30}"
                    r"(?:los|length\s+of\s+stay)",

                    q
                )

            if readmission_match is None:

                readmission_match = re.search(

                    r"(\d+(?:\.\d+)?)\s*%[^.]{0,30}"
                    r"readmissions?",

                    q
                )

            los_reduction = (

                float(los_match.group(1))
                if los_match
                else 0
            )

            readmission_reduction = (

                float(readmission_match.group(1))
                if readmission_match
                else 0
            )

            if (
                los_reduction == 0
                and readmission_reduction == 0
            ):

                return {

                    "status": "success",

                    "intent": "scenario",

                    "system_id": system_id,

                    "answer": (

                        "I can simulate percentage reductions in "
                        "length of stay and 30-day readmission. "
                        "Please specify a reduction, for example: "
                        "'Simulate a 10% LOS reduction for system 174.'"
                    ),

                    "evidence": {}
                }

            request = ScenarioRequest(

                system_id=system_id,

                los_reduction_pct=los_reduction,

                readmission_reduction_pct=readmission_reduction
            )

            evidence = calculate_scenario(request)

            return {

                "status": "success",

                "intent": "scenario",

                "system_id": system_id,

                "answer": build_scenario_answer(evidence),

                "evidence": evidence
            }

        # ----------------------------------------------------
        # 8. EXECUTIVE SUMMARY
        # ----------------------------------------------------

        if intent == "executive_summary":

            if system_id is None:

                return {

                    "status": "success",

                    "intent": "executive_summary",

                    "answer": (
                        "Please provide a system ID for a "
                        "system-specific executive decision brief."
                    ),

                    "evidence": {}
                }

            evidence = executive_summary(system_id)

            return {

                "status": "success",

                "intent": "executive_summary",

                "system_id": system_id,

                "answer": (

                    f"Here is the evidence-based CareYield AI decision "
                    f"summary for System {system_id}. It identifies "
                    "available performance indicators, benchmark gaps "
                    "and suggested areas for operational investigation."
                ),

                "evidence": evidence
            }

        # ----------------------------------------------------
        # 9. PEER COMPARISON
        # ----------------------------------------------------

        if intent == "peer_comparison":

            if system_id is None:

                return {

                    "status": "success",

                    "intent": "peer_comparison",

                    "answer": (
                        "Please provide a system ID for peer comparison."
                    ),

                    "evidence": {}
                }

            evidence = compare_with_peers(system_id)

            return {

                "status": "success",

                "intent": "peer_comparison",

                "system_id": system_id,

                "answer": build_peer_answer(evidence),

                "evidence": evidence
            }

        # ----------------------------------------------------
        # 10. HISTORICAL ANALYSIS
        # ----------------------------------------------------

        if intent == "historical_analysis":

            if system_id is None:

                return {

                    "status": "success",

                    "intent": "historical_analysis",

                    "answer": (
                        "Please provide a system ID for "
                        "system-specific historical analysis."
                    ),

                    "evidence": {}
                }

            investigation = investigate(system_id)

            historical = investigation[
                "historical_analysis"
            ]

            return {

                "status": "success",

                "intent": "historical_analysis",

                "system_id": system_id,

                "answer": build_historical_answer(
                    system_id,
                    historical
                ),

                "evidence": historical
            }

        # ----------------------------------------------------
        # 11. WARNING ANALYSIS
        # ----------------------------------------------------

        if intent == "warning_analysis":

            if system_id is None:

                return {

                    "status": "success",

                    "intent": "warning_analysis",

                    "answer": (
                        "Please provide a system ID to inspect "
                        "its illustrative operational warning signals."
                    ),

                    "evidence": {}
                }

            evidence = investigate(system_id)

            warnings = evidence["warning_signals"]

            return {

                "status": "success",

                "intent": "warning_analysis",

                "system_id": system_id,

                "answer": (

                    f"The warning analysis for System {system_id} "
                    f"identified {len(warnings)} illustrative "
                    "operational warning signal(s). These are "
                    "rule-based indicators, not clinical predictions."
                ),

                "evidence": warnings
            }

        # ----------------------------------------------------
        # 12. SYSTEM INVESTIGATION
        # ----------------------------------------------------

        if (
            intent == "system_investigation"
            or system_id is not None
        ):

            if system_id is None:

                return {

                    "status": "success",

                    "intent": "system_investigation",

                    "answer": (
                        "Please provide a system ID for a "
                        "system-specific investigation."
                    ),

                    "evidence": {}
                }

            evidence = investigate(system_id)

            return {

                "status": "success",

                "intent": "system_investigation",

                "system_id": system_id,

                "answer": build_investigation_answer(evidence),

                "evidence": evidence
            }

        # ----------------------------------------------------
        # 13. GENERAL OVERVIEW
        # ----------------------------------------------------

        if intent == "overview":

            overview = overview_data()

            return {

                "status": "success",

                "intent": "overview",

                "system_id": None,

                "answer": (

                    f"CareYield AI currently contains "
                    f"{overview['total_systems']} healthcare "
                    f"system records across "
                    f"{overview['total_countries']} countries. "

                    "It supports system investigation, peer "
                    "comparison, patient-flow scenarios, workforce "
                    "analysis, historical trends and experimental "
                    "next-quarter strain forecasting."
                ),

                "evidence": overview
            }

        # ----------------------------------------------------
        # 14. UNSUPPORTED QUESTION
        # ----------------------------------------------------

        return fallback_response(
            "unsupported_question",
            system_id
        )

    except KeyError as exc:

        return fallback_response(
            "missing_data",
            system_id,
            str(exc)
        )

    except ValueError as exc:

        return fallback_response(
            "calculation_error",
            system_id,
            str(exc)
        )

    except Exception as exc:

        return fallback_response(
            "calculation_error",
            system_id,
            str(exc)
        )


# ============================================================
# TASK 22: API ENDPOINTS
# ============================================================

@app.get("/api/v1/health")
def health():

    return {

        "status": "ok",

        "agent": "CareYield AI",

        "version": AGENT_VERSION,

        "systems_loaded": len(store.systems),

        "data_file": store.path.name,

        "schema_layout": store.schema,

        "scenario_score_recalculation_available": (
            store.reference_distributions_available
        ),

        "extension_artifacts": artifacts.status(),
        "master_data_path": str(store.path),
        "master_data_candidates": store.candidates,
        "data_warnings": store.data_warnings
    }


@app.get("/api/v1/overview")
def get_overview():

    return overview_data()


@app.get("/api/v1/artifacts")
def get_artifacts_status():

    return {

        "output_directory": str(
            artifacts.output_dir.resolve()
        ),

        "artifacts": artifacts.status()
    }


@app.get("/api/v1/systems")
def list_systems(

    limit: int = Query(
        default=212,
        ge=1,
        le=500
    ),

    search: Optional[str] = None,

    country_id: Optional[int] = None,

    archetype: Optional[str] = None
):

    rows = []

    for record in store.systems:

        if (
            country_id is not None
            and record.get("country_id") != country_id
        ):

            continue

        if archetype and archetype.lower() not in str(
            record.get("archetype", "")
        ).lower():

            continue

        if search:

            searchable = " ".join([

                str(record.get("system_id", "")),

                str(record.get("country_name", "")),

                str(record.get("archetype", ""))
            ]).lower()

            if search.lower() not in searchable:
                continue

        rows.append({

            "system_id": record.get("system_id"),

            "country_id": record.get("country_id"),

            "country_name": record.get("country_name"),

            "archetype": record.get("archetype"),

            "scores": store.scores(record)
        })

    return {

        "count": len(rows),

        "systems": rows[:limit]
    }


@app.get("/api/v1/systems/{system_id}")
def get_system(system_id: int):

    try:

        return investigate(system_id)

    except KeyError as exc:

        raise HTTPException(
            status_code=404,
            detail=str(exc)
        )


@app.get("/api/v1/recommendations/portfolio")
def get_portfolio_recommendations():
    """Shared portfolio recommendation source for UI and agent."""
    return _jsonable(portfolio_recommendations())


@app.get("/api/v1/systems/{system_id}/recommendations")
def get_system_recommendations(system_id: int):
    """Shared system recommendation source for UI and agent."""
    try:
        return _jsonable(system_recommendations(system_id))
    except KeyError as exc:
        raise HTTPException(
            status_code=404,
            detail=f"System {system_id} is not present in the dataset."
        )


@app.get("/api/v1/systems/{system_id}/peers")
def get_peers(system_id: int):

    try:

        return compare_with_peers(system_id)

    except KeyError as exc:

        raise HTTPException(
            status_code=404,
            detail=str(exc)
        )


@app.get("/api/v1/systems/{system_id}/warnings")
def get_warnings(system_id: int):

    try:

        evidence = investigate(system_id)

        return {

            "system_id": system_id,

            "warning_count": len(
                evidence["warning_signals"]
            ),

            "warnings": evidence["warning_signals"],

            "disclosure": (
                "Illustrative rule-based signals, not "
                "validated clinical predictions."
            )
        }

    except KeyError as exc:

        raise HTTPException(
            status_code=404,
            detail=str(exc)
        )


@app.post("/api/v1/scenarios")
def run_scenario(request: ScenarioRequest):

    try:

        return calculate_scenario(request)

    except KeyError as exc:

        raise HTTPException(
            status_code=404,
            detail=str(exc)
        )

    except ValueError as exc:

        raise HTTPException(
            status_code=400,
            detail=str(exc)
        )


@app.get("/api/v1/briefs/{system_id}")
def get_brief(system_id: int):

    try:

        return executive_summary(system_id)

    except KeyError as exc:

        raise HTTPException(
            status_code=404,
            detail=str(exc)
        )


@app.get("/api/v1/workforce")
def get_workforce():

    return workforce_analysis()


@app.get("/api/v1/health-trends")
def get_health_trends():

    result = health_trend_analysis()

    try:
        result = {**result, "summary": build_health_trend_answer(result)}
    except Exception:  # the summary is optional
        pass

    return result


@app.get("/api/v1/predictive")
def get_predictive():

    return predictive_analysis()


@app.get("/api/v1/methodology")
def get_methodology():

    return methodology_summary()


@app.get("/api/v1/executive-findings")
def get_executive_findings():

    return extension_summary()


@app.post("/api/v1/agent/query")
def agent_query(request: AgentRequest):

    return make_agent_answer(
        request.question,
        request.system_id
    )


# ============================================================
# TASK 22B: GUIDED INVESTIGATION LAYER (v5.1)
#
# Reusable, UI-independent analyses that back the Streamlit
# "CareYield AI Assistant". Every number is computed from the
# loaded master data / artifacts; nothing is estimated or invented.
# Methods follow the notebook's method_notes.json.
# ============================================================

from functools import lru_cache

SECTIONS = [
    "Portfolio", "System", "Peers", "Scenario",
    "Workforce", "Forecast", "Health Trends", "Methodology"
]

PHASES = ["Pre-Pandemic", "Acute Pandemic", "Recovery", "Post-Pandemic"]

SECTION_GUIDANCE = {
    "Portfolio": (
        "Start by identifying systems with high strain. Then examine "
        "which of those systems also have opportunities to improve "
        "patient flow."
    ),
    "System": (
        "You are examining an individual health system. Review its ICU "
        "occupancy, emergency department performance, elective waiting "
        "times, length of stay and readmissions."
    ),
    "Peers": (
        "Compare this system with similar systems to understand whether "
        "its performance is unusual or consistent with its peer group."
    ),
    "Scenario": (
        "Test an operational improvement scenario and examine how the "
        "indicators change. A simulation is not proof that the proposed "
        "improvement can be achieved."
    ),
    "Workforce": (
        "Examine the relationship between staff vacancies and burnout. "
        "A relationship between these measures does not establish "
        "causation."
    ),
    "Forecast": (
        "Read the forecast as an experimental one-quarter-ahead signal. "
        "Check how much better it is than the naive baseline before "
        "relying on it."
    ),
    "Health Trends": (
        "Explore how healthcare performance changed before, during and "
        "after the pandemic. Compare countries and periods rather than "
        "assuming every system followed the same recovery pattern."
    ),
    "Methodology": (
        "Review how the indicators were calculated, what assumptions were "
        "used and which questions cannot be answered with the available "
        "data."
    ),
}

GUIDED_QUESTIONS = [
    {"id": 1, "group": "Portfolio and healthcare capacity",
     "text": "Which healthcare systems have the highest operational strain?",
     "destination": "Portfolio"},
    {"id": 2, "group": "Portfolio and healthcare capacity",
     "text": "Which high-strain systems also have the greatest opportunity to improve patient flow?",
     "destination": "Portfolio"},
    {"id": 3, "group": "Portfolio and healthcare capacity",
     "text": "Is the pressure on healthcare systems a capacity problem, a patient-flow problem, or both?",
     "destination": "Scenario"},
    {"id": 4, "group": "Pandemic shock and acute care",
     "text": "How did ICU occupancy change between the pre-pandemic and acute-pandemic periods?",
     "destination": "Health Trends"},
    {"id": 5, "group": "Pandemic shock and acute care",
     "text": "When did emergency department four-hour performance fall furthest?",
     "destination": "Health Trends"},
    {"id": 6, "group": "Pandemic shock and acute care",
     "text": "How did recorded respiratory illness change throughout the pandemic and recovery?",
     "destination": "Health Trends"},
    {"id": 7, "group": "Elective backlog and recovery",
     "text": "How much did elective waiting times change between 2019 and 2021?",
     "destination": "Health Trends"},
    {"id": 8, "group": "Elective backlog and recovery",
     "text": "Which countries recovered their elective waiting times after 2021, and which did not?",
     "destination": "Health Trends"},
    {"id": 9, "group": "Elective backlog and recovery",
     "text": "How did UK elective waiting times compare with their 2019 level and EU member countries?",
     "destination": "Health Trends"},
    {"id": 10, "group": "Health spending",
     "text": "How did UK health spending per person compare with EU member countries?",
     "destination": "Health Trends"},
    {"id": 11, "group": "Workforce under strain",
     "text": "When did staff burnout reach its highest level?",
     "destination": "Workforce"},
    {"id": 12, "group": "Workforce under strain",
     "text": "Is there a relationship between staff vacancy rates and burnout?",
     "destination": "Workforce"},
    {"id": 13, "group": "Workforce under strain",
     "text": "How did UK staff vacancy rates compare with EU member countries?",
     "destination": "Workforce"},
    {"id": 14, "group": "Workforce under strain",
     "text": "How did burnout change after 2022 in the UK compared with other high-income countries?",
     "destination": "Workforce"},
    {"id": 15, "group": "Long-running disease trends",
     "text": "How have recorded cardiovascular disease trends changed across WHO regions?",
     "destination": "Health Trends"},
    {"id": 16, "group": "Long-running disease trends",
     "text": "How have recorded diabetes trends changed across WHO regions?",
     "destination": "Health Trends"},
    {"id": 17, "group": "Long-running disease trends",
     "text": "How does recorded cancer incidence compare between high-income and low-income countries?",
     "destination": "Health Trends"},
    {"id": 18, "group": "Methodology and evidence limitations",
     "text": "How are strain and headroom calculated, and what do they actually tell us?",
     "destination": "Methodology"},
    {"id": 19, "group": "Methodology and evidence limitations",
     "text": "What can this dataset tell us about healthcare supplies, procurement and avoidable waste?",
     "destination": "Methodology"},
]

GUIDED_BY_ID = {q["id"]: q for q in GUIDED_QUESTIONS}

SYNTHETIC_DISCLOSURE = (
    "All healthcare performance, workforce and spending figures are "
    "synthetic (simulated) for this scenario. Country reference "
    "attributes are real."
)


# ------------------------------------------------------------
# Score availability and the portfolio table
# ------------------------------------------------------------

SCORE_FIELDS = (
    "recovery_strain",
    "strain_score",
    "pandemic_shock_strain",
    "headroom_score"
)


def _num_or_none(value: Any) -> Optional[float]:

    number = as_float(value)

    if number is None or number != number:
        return None

    return number


@lru_cache(maxsize=1)
def _portfolio_rows() -> tuple:

    rows = []

    for record in store.systems:

        scores = store.scores(record)
        metrics = store.metrics(record)

        row = {
            "system_id": record.get("system_id"),
            "country_id": record.get("country_id"),
            "country": (
                record.get("country_name")
                or f"Country {record.get('country_id')}"
            ),
            "archetype": record.get("archetype"),
            "recovery_strain": _num_or_none(
                scores.get("recovery_strain")
            ),
            "overall_strain": _num_or_none(
                scores.get("strain_score")
            ),
            "shock_strain": _num_or_none(
                scores.get("pandemic_shock_strain")
            ),
            "headroom_score": _num_or_none(
                scores.get("headroom_score")
            ),
            "icu_occupancy": _num_or_none(metrics.get("icu_occupancy")),
            "ed_4hr": _num_or_none(metrics.get("ed_4hr")),
            "elective_wait": _num_or_none(metrics.get("elective_wait")),
            "los": _num_or_none(metrics.get("los")),
            "readmission": _num_or_none(metrics.get("readmission")),
            "beds_per_1000": _num_or_none(metrics.get("beds_per_1000")),
        }

        missing = [
            name for name, key in (
                ("recovery strain", "recovery_strain"),
                ("overall strain", "overall_strain"),
                ("pandemic-shock strain", "shock_strain"),
                ("headroom", "headroom_score")
            )
            if row[key] is None
        ]

        row["score_status"] = (
            "Available"
            if not missing
            else "Not available: " + ", ".join(missing)
            + " could not be calculated from the supplied records"
        )

        rows.append(row)

    return tuple(rows)


def portfolio_table():
    """Per-system scores, read through store.scores() (one source of
    truth shared by the sidebar, System page, Portfolio and agent)."""

    import pandas as pd

    frame = pd.DataFrame(list(_portfolio_rows()))

    for column in (
        "recovery_strain", "overall_strain", "shock_strain",
        "headroom_score", "icu_occupancy", "ed_4hr", "elective_wait",
        "los", "readmission", "beds_per_1000"
    ):
        frame[column] = pd.to_numeric(frame[column], errors="coerce")

    return frame


def score_availability() -> dict:

    frame = portfolio_table()

    return {
        "systems": int(len(frame)),
        "fully_available": int(
            (frame["score_status"] == "Available").sum()
        ),
        "missing_recovery_strain": int(
            frame["recovery_strain"].isna().sum()
        ),
        "missing_overall_strain": int(
            frame["overall_strain"].isna().sum()
        ),
        "missing_shock_strain": int(
            frame["shock_strain"].isna().sum()
        ),
        "missing_headroom": int(
            frame["headroom_score"].isna().sum()
        ),
        # A gap is "explained" when score_status says so. Anything missing
        # while the status claims "Available" would be unexplained.
        "unexplained_missing": int(
            (
                (frame["score_status"] == "Available")
                & frame[[
                    "recovery_strain", "overall_strain",
                    "shock_strain", "headroom_score"
                ]].isna().any(axis=1)
            ).sum()
        ),
        "strain_threshold": as_float(
            store.metadata.get("strain_threshold")
        ),
        "headroom_threshold": as_float(
            store.metadata.get("headroom_threshold")
        )
    }


# ------------------------------------------------------------
# Panels (cached, never mutated by callers)
# ------------------------------------------------------------

_HISTORY_FIELDS = (
    "date_id", "year", "quarter", "year_quarter", "pandemic_phase",
    "icu_occupancy", "ed_4hr", "elective_wait", "los", "readmission",
    "beds_per_1000", "health_spend_per_capita_usd",
    "cardiovascular_prevalence_pct", "diabetes_prevalence_pct",
    "cancer_incidence_per_100k", "respiratory_illness_pct"
)

_NUMERIC_HISTORY = (
    "icu_occupancy", "ed_4hr", "elective_wait", "los", "readmission",
    "beds_per_1000", "health_spend_per_capita_usd",
    "cardiovascular_prevalence_pct", "diabetes_prevalence_pct",
    "cancer_incidence_per_100k", "respiratory_illness_pct", "year"
)


@lru_cache(maxsize=1)
def _history_panel():

    import pandas as pd

    rows = []

    for record in store.systems:

        base = {
            "system_id": record.get("system_id"),
            "country_name": record.get("country_name"),
            "who_region": record.get("who_region"),
            "income_group": record.get("income_group"),
            "is_eu_member": bool(record.get("is_eu_member")),
        }

        for item in record.get("history") or []:

            row = dict(base)

            for field in _HISTORY_FIELDS:
                row[field] = item.get(field)

            rows.append(row)

    frame = pd.DataFrame(rows)

    if frame.empty:
        return frame

    for column in _NUMERIC_HISTORY:
        if column in frame:
            frame[column] = pd.to_numeric(frame[column], errors="coerce")

    return frame


@lru_cache(maxsize=1)
def _workforce_panel():

    import pandas as pd

    rows = workforce_rows()

    if not rows:
        return pd.DataFrame()

    country = {
        int(r["system_id"]): r for r in store.systems
    }

    out = []

    for row in rows:

        try:
            system_id = int(float(get_row_value(
                row, WORKFORCE_ALIASES["system_id"]
            )))
            year = int(float(get_row_value(
                row, WORKFORCE_ALIASES["year"]
            )))
        except (TypeError, ValueError):
            continue

        record = country.get(system_id)

        if record is None:
            continue

        out.append({
            "system_id": system_id,
            "year": year,
            "vacancy": as_float(get_row_value(
                row, WORKFORCE_ALIASES["vacancy"]
            )),
            "burnout": as_float(get_row_value(
                row, WORKFORCE_ALIASES["burnout"]
            )),
            "country_name": record.get("country_name"),
            "income_group": record.get("income_group"),
            "is_eu_member": bool(record.get("is_eu_member")),
        })

    return pd.DataFrame(out)


def _country_year(frame, value, extra=None):
    """Country-year means (each country counted once)."""

    keys = ["country_name", "year"] + (extra or [])

    return (
        frame.groupby(keys, as_index=False)[value].mean()
    )


def _group_year_mean(country_year, value, mask_column=None):
    """Equal-country mean per year."""

    return country_year.groupby("year")[value].mean()


def _eu_members(frame):
    return frame[frame["is_eu_member"]]


def _uk(frame):
    return frame[frame["country_name"] == "United Kingdom"]


def _fmt_num(value, digits=1):
    number = as_float(value)
    return "not available" if number is None else f"{number:,.{digits}f}"


def _money_diff(value):
    sign = "-" if value < 0 else "+"
    return f"{sign}${abs(value):,.0f}"


def _signed(value, digits=1):
    number = as_float(value)
    return "not available" if number is None else f"{number:+,.{digits}f}"


# ------------------------------------------------------------
# Answer scaffolding
# ------------------------------------------------------------

def _chart(kind, title, data, caption=None, x=None, y=None, color=None):

    return {
        "kind": kind,
        "title": title,
        "data": data,
        "caption": caption,
        "x": x,
        "y": y,
        "color": color
    }


def _result(question_id, investigating, shows, matters, next_step,
            charts=None, caveats=None):

    question = GUIDED_BY_ID[question_id]

    return {
        "status": "success",
        "question_id": question_id,
        "question": question["text"],
        "destination": question["destination"],
        "investigating": investigating,
        "shows": shows,
        "matters": matters,
        "next_step": next_step,
        "charts": charts or [],
        "caveats": (caveats or []) + [SYNTHETIC_DISCLOSURE],
        "system_id": None
    }


def _unavailable(question_id, reason):

    question = GUIDED_BY_ID[question_id]

    return {
        "status": "unavailable",
        "question_id": question_id,
        "question": question["text"],
        "destination": question["destination"],
        "investigating": question["text"],
        "shows": [reason],
        "matters": (
            "This analysis is not available with the data currently "
            "loaded, so no answer is given rather than an invented one."
        ),
        "next_step": {
            "text": "Review the methodology and data limitations.",
            "destination": "Methodology",
            "system_id": None,
            "question_id": 18,
            "button": "Open Methodology"
        },
        "charts": [],
        "caveats": [SYNTHETIC_DISCLOSURE],
        "system_id": None
    }


def _next(text, destination, question_id=None, system_id=None,
          button=None):

    return {
        "text": text,
        "destination": destination,
        "question_id": question_id,
        "system_id": system_id,
        "button": button or f"Open {destination}"
    }


def _phase_means(frame, column):

    grouped = frame.groupby("pandemic_phase")[column].mean()

    return {
        phase: as_float(grouped.get(phase))
        for phase in PHASES
    }


def _phase_label(phase):

    index = PHASES.index(phase) + 1

    return f"{index}. {phase}"


# ------------------------------------------------------------
# Question builders
# ------------------------------------------------------------

def _q1(system_id):

    table = portfolio_table().dropna(subset=["recovery_strain"])

    if table.empty:
        return _unavailable(1, "No strain scores could be calculated.")

    threshold = as_float(store.metadata.get("strain_threshold"))

    ranked = table.sort_values(
        "recovery_strain", ascending=False
    ).head(10).copy()

    panel = _history_panel()

    # Raw change versus each system's own pre-pandemic baseline.
    deltas = []

    for sid in ranked["system_id"]:

        sub = panel[panel["system_id"] == sid]

        pre = sub[sub["pandemic_phase"] == "Pre-Pandemic"]
        rec = sub[sub["pandemic_phase"] == "Recovery"]

        deltas.append({
            "icu_change_pts": (
                rec["icu_occupancy"].mean() - pre["icu_occupancy"].mean()
            ),
            "ed_change_pts": (
                rec["ed_4hr"].mean() - pre["ed_4hr"].mean()
            ),
            "wait_change_weeks": (
                rec["elective_wait"].mean() - pre["elective_wait"].mean()
            ),
        })

    import pandas as pd

    ranked = ranked.reset_index(drop=True)
    ranked = pd.concat([ranked, pd.DataFrame(deltas)], axis=1)

    display = ranked[[
        "system_id", "country", "archetype", "recovery_strain",
        "overall_strain", "shock_strain", "icu_change_pts",
        "ed_change_pts", "wait_change_weeks"
    ]].round(2)

    high_n = (
        int((table["recovery_strain"] > threshold).sum())
        if threshold is not None else None
    )

    top = ranked.iloc[0]
    top_five = ", ".join(
        f"System {int(r.system_id)} ({r.country}, {r.recovery_strain:.2f})"
        for r in ranked.head(5).itertuples()
    )

    shows = [
        f"The five highest recovery-phase strain scores are {top_five}.",
        (
            f"{high_n} of {len(table)} systems are above the "
            f"high-strain threshold ({threshold:.2f}, the median "
            "recovery strain)."
            if high_n is not None else
            "The high-strain threshold is not available in the data."
        ),
        (
            f"For the top-ranked system (System {int(top.system_id)}), "
            f"ICU occupancy moved {_signed(top.icu_change_pts)} points, "
            f"ED four-hour performance {_signed(top.ed_change_pts)} "
            f"points and elective waiting {_signed(top.wait_change_weeks)} "
            "weeks between its own pre-pandemic baseline and the "
            "recovery phase."
        ),
    ]

    return _result(
        1,
        "Which systems were under the greatest operational pressure "
        "during the recovery phase, and which indicators drove it. "
        "Strain is the average of standardised ICU occupancy, "
        "(inverted) ED four-hour performance and elective waiting time, "
        "measured against each system's own pre-pandemic baseline.",
        shows,
        "Strain is relative to each system's own baseline, so it shows "
        "where pressure grew most, not which system is largest or "
        "worst in absolute terms. Systems in this list warrant "
        "investigation of their ICU, ED and elective-wait pressures "
        "before any capacity decision.",
        _next(
            f"Investigate System {int(top.system_id)} to see its "
            "indicators and history.",
            "System", question_id=2, system_id=int(top.system_id),
            button=f"Open System {int(top.system_id)}"
        ),
        charts=[
            _chart(
                "table",
                "Ten highest-strain systems (recovery phase)",
                display,
                "Change columns are recovery-phase mean minus the "
                "system's own pre-pandemic mean, in raw units (they "
                "describe the pressure; they are not the z-score "
                "components themselves)."
            ),
            _chart(
                "bar",
                "Recovery strain, top 10",
                ranked.assign(
                    system=ranked["system_id"].map(lambda v: f"Sys {int(v)}")
                ).set_index("system")[["recovery_strain"]]
            ),
        ]
    )


def _q2(system_id):

    table = portfolio_table().dropna(
        subset=["recovery_strain", "headroom_score"]
    )

    s_thr = as_float(store.metadata.get("strain_threshold"))
    h_thr = as_float(store.metadata.get("headroom_threshold"))

    if table.empty or s_thr is None or h_thr is None:
        return _unavailable(
            2, "Strain, headroom or their thresholds are unavailable."
        )

    high_strain = table[table["recovery_strain"] > s_thr]
    both = high_strain[high_strain["headroom_score"] > h_thr]

    stated = (artifacts.get("executive_summary") or {}).get(
        "system_counts"
    ) or {}

    note = None

    if (
        stated.get("high_strain_systems") not in (None, len(high_strain))
        or stated.get("high_strain_high_flow_opportunity_systems")
        not in (None, len(both))
    ):
        note = (
            "The counts computed here differ from those stored in the "
            "executive-summary artifact; treat the computed counts as "
            "current."
        )

    top = both.sort_values("headroom_score", ascending=False)
    shown = top.head(10)[[
        "system_id", "country", "recovery_strain", "headroom_score",
        "los", "readmission", "icu_occupancy", "ed_4hr"
    ]].round(2)

    first_id = int(top.iloc[0]["system_id"]) if len(top) else None

    shows = [
        (
            f"{len(high_strain)} systems are high-strain; "
            f"{len(both)} of them ({len(both) / len(high_strain):.0%}) "
            "also have high flow-improvement opportunity "
            f"(headroom above the median of {h_thr:.1f})."
        ),
        (
            f"The other {len(high_strain) - len(both)} high-strain "
            "systems have limited flow opportunity, so their pressure "
            "is less likely to be explained by length-of-stay and "
            "readmission gaps alone."
        ),
    ]

    caveats = [
        "Headroom measures relative patient-flow improvement "
        "opportunity (benchmark gaps), not measured bed-day savings.",
        "High headroom does not show that a system has enough capacity "
        "or that additional beds are unnecessary."
    ]

    if note:
        caveats.append(note)

    return _result(
        2,
        "Systems that are both under high pressure and sit furthest "
        "from their peer benchmark for length of stay and readmissions.",
        shows,
        "These are the systems where improving patient flow is most "
        "worth investigating first. The benchmark gap is a comparative "
        "reference, not a guaranteed achievable target, and does not "
        "account for case mix.",
        _next(
            "Investigate one of these systems to understand its "
            "specific operational pressures.",
            "System", question_id=3, system_id=first_id,
            button=(
                f"Open System {first_id}" if first_id else "Open System"
            )
        ),
        charts=[
            _chart(
                "scatter",
                "Recovery strain vs headroom (all systems)",
                table[[
                    "recovery_strain", "headroom_score", "archetype"
                ]],
                f"High strain: strain above {s_thr:.2f}. High flow "
                f"opportunity: headroom above {h_thr:.1f} "
                "(both are dataset medians).",
                x="recovery_strain", y="headroom_score",
                color="archetype"
            ),
            _chart(
                "table",
                "Highest-headroom systems among the high-strain group",
                shown
            ),
        ],
        caveats=caveats
    )


def _q3(system_id):

    table = portfolio_table().dropna(subset=["archetype"])

    if table.empty:
        return _unavailable(3, "No archetype classification available.")

    summary = table.groupby("archetype").agg(
        systems=("system_id", "count"),
        median_beds_per_1000=("beds_per_1000", "median"),
        median_icu_occupancy=("icu_occupancy", "median"),
        median_ed_4hr=("ed_4hr", "median"),
        median_elective_wait=("elective_wait", "median"),
        median_los=("los", "median"),
        median_readmission=("readmission", "median"),
    ).round(2).reset_index()

    def row(name):
        match = summary[summary["archetype"] == name]
        return match.iloc[0] if len(match) else None

    hf = row("High Strain / High Flow Opportunity")
    hl = row("High Strain / Limited Flow Opportunity")

    shows = []

    if hf is not None and hl is not None:

        shows.append(
            f"{int(hf.systems)} high-strain systems have high "
            "patient-flow opportunity (a flow problem is plausible); "
            f"{int(hl.systems)} high-strain systems do not (flow gaps "
            "alone are less likely to explain their pressure)."
        )

        shows.append(
            "Median beds per 1,000 are "
            f"{_fmt_num(hf.median_beds_per_1000, 2)} versus "
            f"{_fmt_num(hl.median_beds_per_1000, 2)}; median length of "
            f"stay is {_fmt_num(hf.median_los, 2)} versus "
            f"{_fmt_num(hl.median_los, 2)} days and readmission "
            f"{_fmt_num(hf.median_readmission, 2)}% versus "
            f"{_fmt_num(hl.median_readmission, 2)}%."
        )

    if (
        hf is not None and hl is not None
        and int(hf.systems) > 0 and int(hl.systems) > 0
    ):
        shows.append(
            "Both patterns occur among high-strain systems: the answer "
            "differs by system, and the two groups need different "
            "investigations."
        )
    else:
        shows.append(
            "Only one high-strain pattern is present in the supplied "
            "records, so the comparison between groups cannot be made."
        )

    return _result(
        3,
        "Whether operational pressure looks like a shortage of capacity, "
        "inefficient patient flow, or a mix, using bed supply, "
        "occupancy, waiting times, length of stay and readmissions.",
        shows,
        "A system with high flow opportunity may recover capacity by "
        "improving discharge and readmissions; a high-strain system "
        "with little flow opportunity points toward demand, workforce "
        "or genuine capacity limits. The dataset has no demand, "
        "admissions-volume or case-mix data, so it cannot establish "
        "that more beds are or are not needed.",
        _next(
            "Use the scenario simulator below on a system from either "
            "group, then check how headroom is defined.",
            "Methodology", question_id=18,
            button="Open Methodology"
        ),
        charts=[
            _chart(
                "table",
                "Latest-quarter indicators by archetype (medians)",
                summary
            ),
            _chart(
                "bar",
                "Systems per archetype",
                summary.set_index("archetype")[["systems"]]
            ),
        ],
        caveats=[
            "Do not conclude that additional beds are unnecessary "
            "because a system has high headroom."
        ]
    )


def _q4(system_id):

    panel = _history_panel()

    means = _phase_means(panel, "icu_occupancy")
    pre, acute = means["Pre-Pandemic"], means["Acute Pandemic"]

    if pre is None or acute is None:
        return _unavailable(4, "ICU occupancy by phase is unavailable.")

    per_system = panel.groupby(
        ["system_id", "pandemic_phase"]
    )["icu_occupancy"].mean().unstack()

    rose = int((
        per_system["Acute Pandemic"] > per_system["Pre-Pandemic"]
    ).sum())

    quarterly = panel.groupby(["date_id", "year_quarter"])[
        "icu_occupancy"
    ].mean().reset_index()

    peak = quarterly.loc[quarterly["icu_occupancy"].idxmax()]

    phase_frame = (
        panel.groupby("pandemic_phase")["icu_occupancy"].mean()
        .reindex(PHASES)
    )
    phase_frame.index = [_phase_label(p) for p in phase_frame.index]

    shows = [
        f"Average ICU occupancy rose from {pre:.1f}% before the "
        f"pandemic to {acute:.1f}% in the acute phase "
        f"({_signed(acute - pre)} percentage points, "
        f"{(acute - pre) / pre:+.1%}).",
        f"{rose} of {len(per_system)} systems had higher ICU occupancy "
        "in the acute phase than in their own pre-pandemic period.",
        f"The highest quarterly average was {peak['icu_occupancy']:.1f}% "
        f"in {peak['year_quarter']}.",
    ]

    return _result(
        4,
        "How much ICU occupancy rose when the acute pandemic began, "
        "compared with each system's pre-pandemic level.",
        shows,
        "Higher occupancy leaves less spare critical-care capacity to "
        "absorb surges and can delay other care. A rise that is common "
        "across systems points to a shared shock rather than isolated "
        "local problems.",
        _next(
            "Check how emergency department performance moved over "
            "the same period.",
            "Health Trends", question_id=5,
            button="Next: ED four-hour performance"
        ),
        charts=[
            _chart("bar", "Average ICU occupancy by phase (%)",
                   phase_frame.to_frame("icu_occupancy_pct")),
            _chart("line", "Quarterly average ICU occupancy (%)",
                   quarterly.set_index("year_quarter")[["icu_occupancy"]]),
        ],
        caveats=[
            "Occupancy is a utilisation measure; it does not show "
            "patient acuity or the number of beds staffed."
        ]
    )


def _q5(system_id):

    panel = _history_panel()

    quarterly = panel.groupby(["date_id", "year_quarter"])[
        "ed_4hr"
    ].mean().reset_index().dropna()

    if quarterly.empty:
        return _unavailable(5, "ED four-hour performance is unavailable.")

    low = quarterly.loc[quarterly["ed_4hr"].idxmin()]

    pre = _phase_means(panel, "ed_4hr")["Pre-Pandemic"]

    system_low = (
        panel.loc[panel.groupby("system_id")["ed_4hr"].idxmin()]
        ["year_quarter"].value_counts()
    )

    low_phase = panel.loc[
        panel["year_quarter"] == low["year_quarter"], "pandemic_phase"
    ].iloc[0]

    shows = [
        f"Average ED four-hour performance was lowest in "
        f"{low['year_quarter']} at {low['ed_4hr']:.1f}% - during the "
        f"{low_phase.lower()} phase.",
        (
            f"That is {pre - low['ed_4hr']:.1f} percentage points below "
            f"the pre-pandemic average of {pre:.1f}%."
            if pre is not None else
            "A pre-pandemic comparison is unavailable."
        ),
        f"{int(system_low.iloc[0])} of {panel['system_id'].nunique()} "
        f"systems recorded their own lowest value in "
        f"{system_low.index[0]}, the most common quarter.",
    ]

    return _result(
        5,
        "The quarter in which average emergency-department "
        "four-hour performance was at its worst.",
        shows,
        "Falling four-hour performance signals crowding and patient-flow "
        "stress that is felt well beyond the ED, including in "
        "ambulance handover and inpatient bed availability.",
        _next(
            "Look at recorded respiratory illness, a possible "
            "contributor to acute demand.",
            "Health Trends", question_id=6,
            button="Next: respiratory illness"
        ),
        charts=[
            _chart("line", "Quarterly average ED four-hour performance (%)",
                   quarterly.set_index("year_quarter")[["ed_4hr"]]),
        ],
        caveats=[
            "The timing shows association with the pandemic period; it "
            "does not by itself identify the cause of the fall."
        ]
    )


def _q6(system_id):

    panel = _history_panel()

    means = _phase_means(panel, "respiratory_illness_pct")

    if any(v is None for v in means.values()):
        return _unavailable(
            6, "Recorded respiratory illness is unavailable by phase."
        )

    pre, post = means["Pre-Pandemic"], means["Post-Pandemic"]

    phase_series = (
        panel.groupby("pandemic_phase")["respiratory_illness_pct"]
        .mean().reindex(PHASES)
    )
    phase_series.index = [_phase_label(p) for p in phase_series.index]

    quarterly = panel.groupby("year_quarter")[
        "respiratory_illness_pct"
    ].mean()

    verdict = (
        f"By the post-pandemic phase it was {post:.2f}%, which is "
        + (
            "back at or below the pre-pandemic level."
            if post <= pre else
            f"still {post - pre:.2f} points ({(post - pre) / pre:+.1%}) "
            "above the pre-pandemic level."
        )
    )

    shows = [
        f"Recorded respiratory illness averaged {means['Pre-Pandemic']:.2f}% "
        f"pre-pandemic, {means['Acute Pandemic']:.2f}% in the acute "
        f"phase, {means['Recovery']:.2f}% in recovery and "
        f"{post:.2f}% post-pandemic.",
        verdict,
    ]

    return _result(
        6,
        "How recorded respiratory illness moved through each pandemic "
        "phase and whether it returned to its earlier level.",
        shows,
        "Respiratory illness drives acute admissions and ICU and ED "
        "demand, so its path helps interpret the pressure seen in the "
        "other indicators.",
        _next(
            "See how much elective waiting times grew as acute demand "
            "displaced planned care.",
            "Health Trends", question_id=7,
            button="Next: elective waiting times"
        ),
        charts=[
            _chart("bar", "Recorded respiratory illness by phase (%)",
                   phase_series.to_frame("respiratory_illness_pct")),
            _chart("line", "Quarterly average recorded respiratory illness (%)",
                   quarterly.to_frame("respiratory_illness_pct")),
        ],
        caveats=[
            "This is recorded illness, which depends on testing, "
            "diagnosis and reporting as well as true prevalence."
        ]
    )


def _wait_by_country_year(panel):
    return _country_year(panel, "elective_wait")


def _q7(system_id):

    panel = _history_panel()

    cy = _wait_by_country_year(panel)

    pv = cy.pivot(index="country_name", columns="year",
                  values="elective_wait")

    if 2019 not in pv.columns or 2021 not in pv.columns:
        return _unavailable(7, "2019 or 2021 waiting data is missing.")

    obs = panel.groupby("year")["elective_wait"].mean()

    table = pv[[2019, 2021]].copy()
    table.columns = ["wait_2019_weeks", "wait_2021_weeks"]
    table["change_weeks"] = table["wait_2021_weeks"] - table["wait_2019_weeks"]
    table["change_pct"] = table["change_weeks"] / table["wait_2019_weeks"] * 100
    table = table.round(2).sort_values("change_weeks", ascending=False)
    table = table.reset_index().rename(columns={"country_name": "country"})

    grew = int((table["change_weeks"] > 0).sum())

    shows = [
        f"Across all system-quarters, average elective waiting rose from "
        f"{obs[2019]:.1f} weeks in 2019 to {obs[2021]:.1f} weeks in 2021 "
        f"({obs[2021] - obs[2019]:+.1f} weeks, "
        f"{(obs[2021] - obs[2019]) / obs[2019]:+.1%}).",
        f"Waiting time was longer in 2021 than 2019 in {grew} of "
        f"{len(table)} countries; the largest rise was in "
        f"{table.iloc[0]['country']} "
        f"({table.iloc[0]['change_weeks']:+.1f} weeks) and the smallest "
        f"change in {table.iloc[-1]['country']} "
        f"({table.iloc[-1]['change_weeks']:+.1f} weeks).",
    ]

    return _result(
        7,
        "How much the elective (planned-care) waiting time grew "
        "between the last pre-pandemic year and 2021.",
        shows,
        "Longer elective waits indicate a growing backlog: planned "
        "care that was deferred while acute demand dominated. "
        "Backlogs consume capacity for years after the acute phase.",
        _next(
            "Find out which countries brought waiting times back down.",
            "Health Trends", question_id=8,
            button="Next: who recovered?"
        ),
        charts=[
            _chart("bar", "Largest increases in elective wait, 2019 to 2021 (weeks)",
                   table.head(10).set_index("country")[["change_weeks"]]),
            _chart("table", "Elective waiting time by country", table,
                   "Country values are each country's mean across its "
                   "systems."),
        ],
        caveats=[
            "The country change shows magnitude, not cause; it does not "
            "separate demand growth from capacity loss."
        ]
    )


def np_where_positive(numerator, denominator):
    """Percentage numerator/denominator*100; NaN if denominator <= 0."""

    result = numerator / denominator * 100

    return result.where(denominator > 0)


FOCUS_COUNTRIES = ["Sweden", "Norway", "Denmark", "Finland", "Germany"]


def _largest_break_text(shares) -> str:
    """Describe the widest gap between adjacent country recovery shares,
    computed from the data rather than asserted."""

    values = sorted(
        float(v) for v in shares if v is not None and v == v
    )

    if len(values) < 3:
        return "Too few countries to describe how the shares are spread."

    gaps = [
        (values[i + 1] - values[i], values[i], values[i + 1])
        for i in range(len(values) - 1)
    ]

    width, low, high = max(gaps)

    return (
        f"The widest gap between adjacent countries' shares is "
        f"{width:.0f} points, between {low:.0f}% and {high:.0f}%."
    )


def _q8(system_id):

    panel = _history_panel()

    cy = _wait_by_country_year(panel)
    pv = cy.pivot(index="country_name", columns="year",
                  values="elective_wait")

    for year in (2019, 2021, 2024):
        if year not in pv.columns:
            return _unavailable(8, f"{year} waiting data is missing.")

    table = pv[[2019, 2021, 2024]].copy()
    table.columns = ["wait_2019", "wait_2021", "wait_2024"]
    table["rise_2019_to_2021"] = table["wait_2021"] - table["wait_2019"]
    table["gap_vs_2019_weeks"] = table["wait_2024"] - table["wait_2019"]

    # Share of the 2019->2021 rise that had been reversed by 2024.
    # 100% = back to 2019; 0% = no improvement; negative = worse than 2021.
    table["rise_reversed_pct"] = np_where_positive(
        table["wait_2021"] - table["wait_2024"],
        table["rise_2019_to_2021"]
    )

    def status(row):
        share = row.rise_reversed_pct
        if share is None or share != share:
            return "Not assessable (no 2019-2021 rise)"
        if share >= 90:
            return "Recovered (90%+ of the rise reversed)"
        if share >= 50:
            return "Partly recovered (50-90% reversed)"
        return "Not recovered (under 50% reversed)"

    table["status"] = table.apply(status, axis=1)
    table = table.round(2).sort_values(
        "rise_reversed_pct", ascending=False
    ).reset_index().rename(columns={"country_name": "country"})

    counts = table["status"].value_counts()

    focus = panel[panel["country_name"].isin(FOCUS_COUNTRIES)]
    quarterly = (
        focus.groupby(["year_quarter", "country_name"])["elective_wait"]
        .mean().unstack()
    )

    focus_rows = table[table["country"].isin(FOCUS_COUNTRIES)]
    focus_text = "; ".join(
        f"{r.country} {r.wait_2024:.1f} weeks vs {r.wait_2019:.1f} in "
        f"2019 ({r.rise_reversed_pct:.0f}% of its rise reversed)"
        for r in focus_rows.itertuples()
    )

    worst = table.sort_values("rise_reversed_pct").iloc[0]

    shows = [
        "Recovery is measured as the share of each country's "
        "2019-to-2021 rise in waiting time that had been reversed by "
        "2024. " + ", ".join(
            f"{int(v)} "
            + ("country" if int(v) == 1 else "countries")
            + f": {k.split(' (')[0].lower()}"
            for k, v in counts.items()
        ) + ".",
        "The five Northern European countries examined: "
        + focus_text + ".",
        f"{worst['country']} is furthest from recovery: its 2024 wait "
        f"({worst['wait_2024']:.1f} weeks) is "
        + (
            "above its 2021 level"
            if worst["wait_2024"] > worst["wait_2021"]
            else "still far above 2019"
        )
        + f" and {worst['gap_vs_2019_weeks']:+.1f} weeks versus 2019.",
    ]

    return _result(
        8,
        "Which countries' elective waiting times returned to their "
        "2019 level by 2024, and which remained elevated, with a "
        "closer look at five Northern European countries.",
        shows,
        "Countries that have not recovered are carrying a persistent "
        "backlog, which should be weighed against workforce and "
        "capacity limits before assuming demand has normalised.",
        _next(
            "Compare the UK's waiting times with its own 2019 level "
            "and with EU countries.",
            "Health Trends", question_id=9,
            button="Next: UK vs EU waits"
        ),
        charts=[
            _chart("line", "Quarterly elective wait: selected countries (weeks)",
                   quarterly),
            _chart("table", "Recovery status, all countries", table),
        ],
        caveats=[
            "The 90% and 50% cut-offs are presentation choices; the "
            "underlying share reversed is shown for every country. "
            + _largest_break_text(table["rise_reversed_pct"])
        ]
    )


def _uk_vs_eu_series(panel, value, year_column="year", eu_filter=True):

    cy = _country_year(panel, value)

    uk = cy[cy["country_name"] == "United Kingdom"].set_index("year")[value]

    eu_names = set(panel.loc[panel["is_eu_member"], "country_name"])

    eu = (
        cy[cy["country_name"].isin(eu_names)]
        .groupby("year")[value].mean()
    )

    common = sorted(set(uk.index) & set(eu.index))

    return uk.loc[common], eu.loc[common], len(eu_names)


def _q9(system_id):

    panel = _history_panel()

    uk, eu, n_eu = _uk_vs_eu_series(panel, "elective_wait")

    if 2019 not in uk.index or len(uk) == 0:
        return _unavailable(9, "UK or EU waiting data is unavailable.")

    table = __import__("pandas").DataFrame({
        "UK_weeks": uk, "EU_equal_country_avg_weeks": eu
    })
    table["UK_index_2019=100"] = uk / uk[2019] * 100
    table["EU_index_2019=100"] = eu / eu[2019] * 100
    table = table.round(2)

    peak_year = int(uk.idxmax())

    shows = [
        f"UK elective waiting averaged {uk[2019]:.1f} weeks in 2019, "
        f"peaked at {uk.max():.1f} weeks in {peak_year} "
        f"({uk.max() / uk[2019] - 1:+.0%} vs 2019) and was "
        f"{uk.iloc[-1]:.1f} weeks in {int(uk.index[-1])} "
        f"({uk.iloc[-1] / uk[2019] - 1:+.0%} vs 2019).",
        f"The equal-country average across {n_eu} EU member countries "
        f"went from {eu[2019]:.1f} weeks in 2019 to "
        f"{eu.iloc[-1]:.1f} weeks in {int(eu.index[-1])} "
        f"({eu.iloc[-1] / eu[2019] - 1:+.0%}).",
        f"In {int(uk.index[-1])} the UK was "
        f"{uk.iloc[-1] - eu.iloc[-1]:+.1f} weeks relative to the EU "
        "average.",
    ]

    return _result(
        9,
        "Whether UK elective waits recovered to their 2019 level and "
        "how they compare with EU member countries over time.",
        shows,
        "Comparing against both the UK's own 2019 level and a peer "
        "group separates a UK-specific backlog from a shock that "
        "affected comparable systems.",
        _next(
            "Check whether UK health spending per person differs from "
            "EU countries.",
            "Health Trends", question_id=10,
            button="Next: UK vs EU spending"
        ),
        charts=[
            _chart("line", "Elective wait: UK vs EU average (weeks)",
                   table[["UK_weeks", "EU_equal_country_avg_weeks"]]),
            _chart("table", "UK and EU against 2019", table),
        ],
        caveats=[
            "The EU figure averages countries equally (not weighted by "
            "population) after first averaging each country's systems."
        ]
    )


def _q10(system_id):

    panel = _history_panel()

    uk, eu, n_eu = _uk_vs_eu_series(panel, "health_spend_per_capita_usd")

    if len(uk) == 0:
        return _unavailable(10, "Spending data is unavailable.")

    uk_mean, eu_mean = uk.mean(), eu.mean()

    table = __import__("pandas").DataFrame({
        "UK_usd_per_person": uk,
        "EU_equal_country_avg_usd": eu
    }).round(0)
    table["difference_usd"] = (table["UK_usd_per_person"]
                               - table["EU_equal_country_avg_usd"])

    shows = [
        f"Over {int(uk.index[0])}-{int(uk.index[-1])}, UK health "
        f"spending averaged ${uk_mean:,.0f} per person versus "
        f"${eu_mean:,.0f} for the EU member average "
        f"({n_eu} countries): a gap of {_money_diff(uk_mean - eu_mean)} "
        f"({(uk_mean - eu_mean) / eu_mean:+.1%}).",
        f"In {int(uk.index[-1])} the UK spent ${uk.iloc[-1]:,.0f} per "
        f"person against ${eu.iloc[-1]:,.0f}.",
    ]

    return _result(
        10,
        "How much the UK spends on health per person compared with "
        "EU member countries, in USD.",
        shows,
        "Spending shows resource context, not efficiency or outcomes: "
        "lower spending alongside longer waits is consistent with, but "
        "does not prove, a resource constraint.",
        _next(
            "Move from money to people: when did staff burnout peak?",
            "Workforce", question_id=11,
            button="Next: staff burnout"
        ),
        charts=[
            _chart("line", "Health spending per person: UK vs EU (USD)",
                   table[["UK_usd_per_person", "EU_equal_country_avg_usd"]]),
            _chart("table", "Annual comparison (USD per person)", table),
        ],
        caveats=[
            "Figures are nominal USD per capita and are not adjusted "
            "for price levels, population age or need."
        ]
    )


def _q11(system_id):

    result = workforce_analysis()

    if result.get("status") != "available":
        return _unavailable(
            11, result.get("message", "Workforce data is unavailable.")
        )

    import pandas as pd

    yearly = pd.DataFrame(result["yearly_summary"]).T
    yearly.index.name = "year"

    peak = result.get("burnout_peak_year") or {}
    first_year = min(int(y) for y in yearly.index)
    base = as_float(yearly.loc[str(first_year), "average_burnout"])

    shows = [
        f"Average staff burnout peaked in {peak.get('year')} at "
        f"{fmt(peak.get('average_burnout'))}, compared with "
        f"{fmt(base)} in {first_year} "
        f"({_signed(peak.get('average_burnout') - base)} points).",
        f"This is the mean of {result['rows']} system-year survey "
        "observations.",
    ]

    return _result(
        11,
        "The year in which average staff burnout was highest.",
        shows,
        "Burnout that stays high after the acute phase puts workforce "
        "availability, and therefore usable capacity, at risk even "
        "where beds exist.",
        _next(
            "Test whether burnout moves with staff vacancy rates.",
            "Workforce", question_id=12,
            button="Next: vacancies and burnout"
        ),
        charts=[
            _chart("line", "Average staff burnout by year",
                   yearly[["average_burnout"]].astype(float)),
        ],
        caveats=[
            "Burnout is a survey index; the peak year is descriptive "
            "and does not identify its drivers."
        ]
    )


def _q12(system_id):

    result = workforce_analysis()
    panel = _workforce_panel()

    if result.get("status") != "available" or panel.empty:
        return _unavailable(12, "Workforce data is unavailable.")

    rel = result["vacancy_burnout_relationship"]

    stated = (
        (artifacts.get("findings") or {}).get("workforce") or {}
    ).get("vacancy_burnout") or {}

    pooled = first_value(stated.get("pooled_correlation"),
                         rel.get("pooled_correlation"))
    within = stated.get("within_system_correlation")

    shows = [
        f"Across {rel['paired_observations']:,} system-year "
        f"observations, vacancy and burnout have a pooled correlation "
        f"of {fmt(pooled, 2)}.",
    ]

    if within is not None:
        shows.append(
            "After removing each system's own average, the "
            f"within-system correlation is {fmt(within, 2)}, so the "
            "relationship also holds as a system's own vacancy rate "
            "rises and falls over time."
        )

    shows.append(
        f"(The mean of per-system correlations is "
        f"{fmt(rel.get('mean_within_system_correlation'), 2)}, a "
        "related but different statistic.)"
    )

    return _result(
        12,
        "Whether systems with higher staff vacancy rates also report "
        "higher burnout.",
        shows,
        "A strong association suggests that vacancy and burnout "
        "tend to occur together, which makes staffing a plausible "
        "constraint on capacity. It does not show that vacancies "
        "cause burnout, that burnout causes vacancies, or both.",
        _next(
            "Compare UK vacancy rates with EU member countries.",
            "Workforce", question_id=13,
            button="Next: UK vs EU vacancies"
        ),
        charts=[
            _chart("scatter", "Vacancy rate vs burnout (system-years)",
                   panel[["vacancy", "burnout"]].dropna(),
                   x="vacancy", y="burnout"),
        ],
        caveats=[
            "Correlation is not causation. The data cannot separate "
            "the direction of the relationship or other shared causes."
        ]
    )


def _q13(system_id):

    panel = _workforce_panel()

    if panel.empty:
        return _unavailable(13, "Workforce data is unavailable.")

    uk, eu, n_eu = _uk_vs_eu_series(panel, "vacancy")

    table = __import__("pandas").DataFrame({
        "UK_vacancy_pct": uk, "EU_equal_country_avg_pct": eu
    }).round(2)

    uk_mean, eu_mean = uk.mean(), eu.mean()

    shows = [
        f"UK staff vacancy averaged {uk_mean:.2f}% versus "
        f"{eu_mean:.2f}% across {n_eu} EU member countries, a "
        f"difference of {uk_mean - eu_mean:+.2f} percentage points.",
        f"In {int(uk.index[-1])} the UK rate was {uk.iloc[-1]:.1f}% "
        f"against {eu.iloc[-1]:.1f}%.",
    ]

    return _result(
        13,
        "How UK staff vacancy rates compare with EU member countries.",
        shows,
        "Persistently higher vacancy means more unfilled posts, which "
        "limits how much of the existing bed base can be staffed and "
        "used.",
        _next(
            "See whether UK burnout rose more than in other "
            "high-income countries.",
            "Workforce", question_id=14,
            button="Next: UK burnout change"
        ),
        charts=[
            _chart("line", "Staff vacancy rate: UK vs EU (%)", table),
        ],
        caveats=[
            "The EU figure averages countries equally and is not "
            "population-weighted."
        ]
    )


def _q14(system_id):

    panel = _workforce_panel()

    if panel.empty:
        return _unavailable(14, "Workforce data is unavailable.")

    cy = _country_year(panel, "burnout")

    high_income = set(
        panel.loc[panel["income_group"] == "High income", "country_name"]
    )

    others = high_income - {"United Kingdom"}

    if "United Kingdom" not in set(cy["country_name"]) or not others:
        return _unavailable(14, "UK or comparison countries missing.")

    uk = cy[cy["country_name"] == "United Kingdom"].set_index("year")["burnout"]
    oth = cy[cy["country_name"].isin(others)].groupby("year")["burnout"].mean()

    pre_years = [y for y in uk.index if 2018 <= y <= 2021]
    post_years = [y for y in uk.index if y >= 2022]

    uk_change = uk.loc[post_years].mean() - uk.loc[pre_years].mean()
    oth_change = oth.loc[post_years].mean() - oth.loc[pre_years].mean()

    table = __import__("pandas").DataFrame({
        "UK_burnout": uk,
        "Other_high_income_avg": oth
    }).round(2)

    shows = [
        f"Comparing 2022-2024 with 2018-2021, UK burnout rose "
        f"{uk_change:+.2f} points; the equal-country average of the "
        f"other {len(others)} high-income countries rose "
        f"{oth_change:+.2f} points.",
        f"UK burnout peaked at {uk.max():.1f} in {int(uk.idxmax())}; "
        f"the comparison group peaked at {oth.max():.1f} in "
        f"{int(oth.idxmax())}.",
    ]

    return _result(
        14,
        "Whether UK burnout rose more than burnout in other "
        "high-income countries once the 2022-2024 period is compared "
        "with 2018-2021.",
        shows,
        "If the UK rise is larger than comparable countries, UK "
        "workforce pressure is not just the common pandemic aftermath "
        "and deserves specific attention.",
        _next(
            "Switch to long-running disease trends, starting with "
            "cardiovascular disease by WHO region.",
            "Health Trends", question_id=15,
            button="Next: cardiovascular trends"
        ),
        charts=[
            _chart("line", "Average burnout by year: UK vs other high-income",
                   table),
        ],
        caveats=[
            "Periods follow the project's definition: 2018-2021 versus "
            "2022-2024 (2022 is included in the later period).",
            "A larger UK change describes a difference; it does not "
            "explain it."
        ]
    )


def _disease_by_region(column, label, qid, next_step, caveat):

    panel = _history_panel()

    cy = _country_year(
        panel, column, extra=["who_region"]
    )

    region = (
        cy.groupby(["who_region", "year"])[column].mean().unstack(0)
    ).round(3)

    overall = cy.groupby("year")[column].mean()

    first, last = int(overall.index[0]), int(overall.index[-1])

    change = (
        region.iloc[-1] - region.iloc[0]
    ).sort_values(ascending=False)

    highest = region.mean().idxmax()

    shows = [
        f"Across all countries (equal-country average), recorded "
        f"{label} moved from {overall.iloc[0]:.2f} in {first} to "
        f"{overall.iloc[-1]:.2f} in {last}.",
        f"The largest regional rise was in {change.index[0]} "
        f"({change.iloc[0]:+.2f}) and the smallest change in "
        f"{change.index[-1]} ({change.iloc[-1]:+.2f}); the highest "
        f"average level was in {highest}.",
    ]

    table = change.round(2).rename("change_first_to_last_year").reset_index()
    table["first_year_level"] = region.iloc[0].reindex(
        table["who_region"]
    ).round(2).values
    table["last_year_level"] = region.iloc[-1].reindex(
        table["who_region"]
    ).round(2).values

    return {
        "shows": shows, "region": region, "table": table,
        "caveat": caveat, "overall": overall
    }


def _q15(system_id):

    r = _disease_by_region(
        "cardiovascular_prevalence_pct", "cardiovascular prevalence (%)",
        15, None,
        "Crude all-age prevalence; regional figures give each country "
        "equal weight."
    )

    return _result(
        15,
        "How recorded cardiovascular prevalence has changed in each "
        "WHO region.",
        r["shows"],
        "Rising chronic disease prevalence increases long-term demand "
        "on hospitals and community services, independent of the "
        "pandemic.",
        _next(
            "Look at diabetes, the other major chronic condition "
            "tracked.",
            "Health Trends", question_id=16,
            button="Next: diabetes trends"
        ),
        charts=[
            _chart("line", "Cardiovascular prevalence by WHO region (%)",
                   r["region"]),
            _chart("table", "Change by region", r["table"]),
        ],
        caveats=[r["caveat"]]
    )


def _q16(system_id):

    r = _disease_by_region(
        "diabetes_prevalence_pct", "diabetes prevalence (%)",
        16, None,
        "Age-adjusted adult prevalence (ages 20-79); regional figures "
        "give each country equal weight."
    )

    return _result(
        16,
        "How recorded diabetes prevalence has changed in each WHO "
        "region.",
        r["shows"],
        "Diabetes is a major driver of long-term and avoidable "
        "hospital demand, so regional differences matter for planning "
        "prevention and capacity.",
        _next(
            "Compare recorded cancer incidence between high- and "
            "low-income countries, and why that comparison is tricky.",
            "Health Trends", question_id=17,
            button="Next: cancer incidence"
        ),
        charts=[
            _chart("line", "Diabetes prevalence by WHO region (%)",
                   r["region"]),
            _chart("table", "Change by region", r["table"]),
        ],
        caveats=[r["caveat"]]
    )


def _q17(system_id):

    panel = _history_panel()

    cy = _country_year(
        panel, "cancer_incidence_per_100k", extra=["income_group"]
    )

    groups = (
        cy.groupby(["income_group", "country_name"])[
            "cancer_incidence_per_100k"
        ].mean().reset_index()
    )

    means = groups.groupby("income_group")[
        "cancer_incidence_per_100k"
    ].mean()

    if "High income" not in means.index or "Low income" not in means.index:
        return _unavailable(17, "Income-group data is unavailable.")

    high, low = means["High income"], means["Low income"]

    yearly = (
        cy[cy["income_group"].isin(["High income", "Low income"])]
        .groupby(["year", "income_group"])["cancer_incidence_per_100k"]
        .mean().unstack()
    ).round(1)

    table = means.round(1).rename("mean_per_100k").reset_index()

    shows = [
        f"Recorded cancer incidence averaged {high:.1f} per 100,000 in "
        f"high-income countries and {low:.1f} per 100,000 in low-income "
        f"countries, a ratio of {high / low:.1f} to 1.",
    ]

    return _result(
        17,
        "How recorded cancer incidence differs between high-income "
        "and low-income countries.",
        shows,
        "A large gap in recorded incidence mainly shows differences in "
        "the capacity to detect, diagnose and report cancer, not "
        "necessarily the same ratio of underlying disease.",
        _next(
            "Now review how strain and headroom are calculated, so the "
            "earlier findings can be read correctly.",
            "Methodology", question_id=18,
            button="Next: how strain and headroom work"
        ),
        charts=[
            _chart("line", "Recorded cancer incidence per 100,000",
                   yearly),
            _chart("table", "Mean by income group", table),
        ],
        caveats=[
            "Recorded incidence reflects detection and reporting "
            "capacity as well as disease occurrence; it is crude "
            "all-age incidence, not age-standardised."
        ]
    )


def _q18(system_id):

    notes = artifacts.get("methodology") or {}
    meta = store.metadata or {}

    strain = notes.get("strain_index") or {}
    head = notes.get("headroom_score") or {}
    bench = notes.get("peer_benchmarks") or {}

    availability = score_availability()

    s_thr = availability["strain_threshold"]
    h_thr = availability["headroom_threshold"]

    shows = [
        "Strain: " + (strain.get("definition") or
                      "mean of standardised ICU occupancy, inverted ED "
                      "four-hour performance and elective waiting time")
        + (f" ({strain['formula']})" if strain.get("formula") else "")
        + ". Each indicator is standardised against the system's own "
        "pre-pandemic baseline. The dashboard reports three versions: "
        "pandemic-shock, recovery and overall post-baseline strain. "
        "'High strain' means recovery strain above the dataset median"
        + (f" ({s_thr:.2f})." if s_thr is not None else "."),
        "Headroom: " + (head.get("formula") or
                        "60% length-of-stay opportunity percentile + "
                        "40% readmission opportunity percentile, "
                        "scaled 0-100")
        + ". 'High flow opportunity' means above the median"
        + (f" ({h_thr:.1f})." if h_thr is not None else "."),
        "Benchmarking: " + (bench.get("method") or
                            "25th percentile of peer length of stay and "
                            "readmissions, country peers where "
                            "sufficient, otherwise global.")
        + " The benchmark is a comparative reference, not a guaranteed "
        "achievable target.",
    ]

    limits = notes.get("limitations") or []

    return _result(
        18,
        "How the two headline scores are built and how far they can "
        "be interpreted.",
        shows,
        "Strain says where pressure grew most relative to each "
        "system's own past. Headroom says where length of stay and "
        "readmissions are furthest above the peer benchmark. Neither "
        "measures spare beds, demand, case mix or savings, and headroom "
        "does not represent guaranteed capacity or savings. Systems "
        "with high strain and high headroom are candidates for "
        "investigation, not conclusions.",
        _next(
            "Check what the dataset can and cannot say about supplies, "
            "procurement and waste.",
            "Methodology", question_id=19,
            button="Next: supplies and waste"
        ),
        charts=[
            _chart("table", "Score definitions",
                   __import__("pandas").DataFrame([
                       {"measure": "Recovery strain",
                        "used for": "High-strain classification",
                        "threshold": s_thr},
                       {"measure": "Overall post-baseline strain",
                        "used for": "Overall pressure since baseline",
                        "threshold": None},
                       {"measure": "Pandemic-shock strain",
                        "used for": "Acute-phase pressure",
                        "threshold": None},
                       {"measure": "Headroom",
                        "used for": "High flow-opportunity classification",
                        "threshold": h_thr},
                   ])),
        ],
        caveats=limits[:4]
    )


def _q19(system_id):

    notes = artifacts.get("methodology") or {}

    missing = (notes.get("environmental_analysis") or {}).get(
        "missing_data"
    ) or [
        "Actual admissions volumes", "Electricity consumption",
        "Healthcare waste generation", "Procurement records",
        "Inventory and stockout records", "Emissions measurements"
    ]

    illus = (
        (artifacts.get("findings") or {}).get("environmental_data") or {}
    )

    shows = [
        "The dataset has no inventory levels, stock availability, "
        "stockouts, procurement volumes or costs, expired supplies, "
        "clinical waste, energy use or emissions measurements. No "
        "figure for any of these is given, because none can be derived "
        "from the supplied data.",
        "What it does contain are patient-flow and capacity indicators "
        "(length of stay, readmissions, beds, occupancy, waiting "
        "times) and health spending per person.",
    ]

    if illus.get("finding"):
        shows.append(
            "The only related figure is a benchmark-gap illustration: "
            + illus["finding"]
        )

    needed = (
        "To analyse supplies, procurement and avoidable waste properly "
        "you would need: item-level inventory and stockout records by "
        "site; purchase orders, prices and supplier delivery "
        "performance; expiry and write-off records; measured "
        "clinical and general waste by stream; metered energy and "
        "water use by facility; and real admissions volumes."
    )

    import pandas as pd

    return _result(
        19,
        "What the data can say about supply availability, procurement "
        "and avoidable waste, and what it cannot.",
        shows,
        needed + " Shorter stays could in principle reduce "
        "consumption, but without measured consumption data any "
        "saving would be an assumption. Scenario environmental "
        "figures use factors you enter (for example published "
        "averages); they are estimates, not observed or measured "
        "outcomes.",
        _next(
            "Review the experimental next-quarter strain forecast and "
            "its limits.",
            "Forecast", button="Open Forecast"
        ),
        charts=[
            _chart("table", "Evidence gaps",
                   pd.DataFrame({"missing from the dataset": missing})),
        ],
        caveats=[
            "No stockout rates, procurement savings, waste reductions "
            "or emissions reductions are presented."
        ]
    )


GUIDED_BUILDERS = {
    1: _q1, 2: _q2, 3: _q3, 4: _q4, 5: _q5, 6: _q6, 7: _q7,
    8: _q8, 9: _q9, 10: _q10, 11: _q11, 12: _q12, 13: _q13,
    14: _q14, 15: _q15, 16: _q16, 17: _q17, 18: _q18, 19: _q19,
}


# ------------------------------------------------------------
# Completed research findings (preserved wording)
# ------------------------------------------------------------

FINDINGS = {
    1: "106 of 212 systems are above the median recovery strain (6.08). Top five: System 50 (Austria, 12.33), 53 (Switzerland, 11.24), 51 (Austria, 11.20), 117 (US, 11.17), 22 (France, 11.11).",
    2: "58 of the 106 high-strain systems (55%) also have high flow opportunity; 48 do not.",
    3: "Both patterns exist. The 58 high-flow-opportunity systems have longer stays (8.30 vs 6.40 days) and higher readmission (13.95% vs 12.40%). The data cannot show whether more beds are needed (no demand or admissions volumes).",
    4: "Average ICU occupancy rose from 72.3% to 81.8% (+9.5 points). 209 of 212 systems rose. Peak 84.4% in 2021 Q1.",
    5: "Lowest was 64.6% in 2022 Q3 (recovery phase), 16.5 points below the pre-pandemic 81.1%.",
    6: "8.88% pre-pandemic, 10.69% acute, 9.38% recovery, 8.86% post-pandemic: back to the earlier level.",
    7: "Average wait rose from 9.0 to 17.0 weeks (+88%). All 32 countries rose. Largest rise France (+21.6 weeks), smallest New Zealand (+1.2).",
    8: "5 countries recovered, 24 partly, 3 did not. Germany, Sweden, Norway, Finland, Denmark are back near 2019 (96-99% of the rise reversed). UK is furthest behind.",
    9: "UK 7.8 weeks (2019) to 15.5 (2024), +99%. EU equal-country average 8.9 to 11.5 weeks, +29%.",
    10: "UK averaged $4,781 per person vs $5,537 for the EU: a gap of -$756 (-13.7%).",
    11: "2022, at 72.26 (58.06 in 2018).",
    12: "Pooled correlation 0.580; within-system (demeaned) 0.759, across 1,484 observations. Association, not causation.",
    13: "UK 12.95% vs EU 7.82% (+5.13 points).",
    14: "UK +7.14 points vs +4.45 for other high-income countries (equal-country average).",
    15: "Prevalence rose from 7.63% (2018) to 8.51% (2024). South-East Asia rose most (+1.15); highest level in the European Region.",
    16: "Prevalence rose from 7.28% to 8.00%. South-East Asia rose most (+0.77); highest level in Eastern Mediterranean.",
    17: "676.1 vs 72.4 per 100,000 (ratio 9.3). Largely reflects detection and reporting capacity, not only disease burden.",
    18: "Strain: mean of standardised ICU, inverted ED, elective wait against each system's own pre-pandemic baseline. Headroom: 0.6 x LOS-gap rank + 0.4 x readmission-gap rank.",
    19: "The dataset has no inventory, stockout, procurement, waste, energy, emissions or admissions-volume data. Nothing is estimated.",
}

PRECOMPUTED_NOTE = (
    "Precomputed in the project notebook. workforce.csv is not available "
    "to the app, so these figures are shown as recorded and were not "
    "recalculated here."
)

PRECOMPUTED_WORKFORCE = {
    11: dict(
        investigating="The year in which average staff burnout was highest.",
        shows=["Average staff burnout peaked in 2022 at 72.26, compared with 58.06 in 2018."],
        chart=("Average staff burnout (index)", {"2018": 58.06, "2022 (peak)": 72.26}),
        matters="Burnout that stays high after the acute phase puts workforce availability, and therefore usable capacity, at risk even where beds exist.",
        next=("Test whether burnout moves with staff vacancy rates.", 12, "Next: vacancies and burnout"),
        caveat="Burnout is a survey index; the peak year is descriptive and does not identify its drivers.",
    ),
    12: dict(
        investigating="Whether systems with higher staff vacancy rates also report higher burnout.",
        shows=[
            "Across 1,484 region-year observations, the pooled vacancy-burnout correlation is 0.580.",
            "The within-system (demeaned) correlation, after removing each system's own averages, is 0.759.",
        ],
        chart=("Vacancy-burnout correlation", {"Pooled": 0.580, "Within-system (demeaned)": 0.759}),
        matters="Vacancy and burnout tend to occur together, which makes staffing a plausible constraint on capacity.",
        next=("Compare UK vacancy rates with EU member countries.", 13, "Next: UK vs EU vacancies"),
        caveat="Correlation is not causation. The data cannot separate the direction of the relationship or shared causes.",
    ),
    13: dict(
        investigating="How UK staff vacancy rates compare with EU member countries.",
        shows=["UK vacancy averaged 12.95% against 7.82% across EU member countries (+5.13 percentage points)."],
        chart=("Mean vacancy rate (%)", {"United Kingdom": 12.95, "EU member countries": 7.82}),
        matters="A higher vacancy rate means fewer of the funded clinical posts are filled, which can limit the capacity a system can staff.",
        next=("See how burnout changed after 2022 in the UK compared with other high-income countries.", 14, "Next: UK burnout after 2022"),
        caveat="EU figure is an equal-country average. The comparison is descriptive and does not identify causes.",
    ),
    14: dict(
        investigating="How burnout changed after 2022 in the UK compared with other high-income countries.",
        shows=["Between 2018-2021 and 2022-2024, UK burnout rose 7.14 points, against +4.45 points for other high-income countries (equal-country average)."],
        chart=("Change in burnout (points)", {"United Kingdom": 7.14, "Other high-income countries": 4.45}),
        matters="A larger rise in the UK suggests workforce pressure built up faster there than in comparable countries.",
        next=("Move to long-running disease trends by WHO region.", 15, "Next: cardiovascular trends"),
        caveat="Descriptive comparison of periods; it does not show why burnout rose.",
    ),
}


def _precomputed_workforce_answer(question_id):

    import pandas as pd

    spec = PRECOMPUTED_WORKFORCE[question_id]
    question = GUIDED_BY_ID[question_id]
    title, values = spec["chart"]
    text, next_id, button = spec["next"]

    return {
        "status": "success",
        "source": "notebook",
        "question_id": question_id,
        "question": question["text"],
        "destination": question["destination"],
        "investigating": spec["investigating"],
        "shows": spec["shows"],
        "matters": spec["matters"],
        "next_step": {
            "text": text,
            "destination": GUIDED_BY_ID[next_id]["destination"],
            "system_id": None,
            "question_id": next_id,
            "button": button,
        },
        "charts": [
            _chart(
                "bar", title,
                pd.DataFrame({"value": values}),
                caption=PRECOMPUTED_NOTE
            )
        ],
        "caveats": [spec["caveat"], PRECOMPUTED_NOTE, SYNTHETIC_DISCLOSURE],
        "system_id": None,
    }


def guided_answer(
    question_id: int,
    system_id: Optional[int] = None
) -> dict:
    """Return the four-part story answer for one guided question.

    Never raises: any failure becomes an explanatory 'error' result.
    """

    try:
        question_id = int(question_id)
    except (TypeError, ValueError):
        question_id = -1

    if question_id not in GUIDED_BY_ID:

        return {
            "status": "unsupported",
            "question_id": None,
            "question": None,
            "destination": None,
            "investigating": "That question is not one of the guided questions.",
            "shows": [
                "This analysis is not available, so no answer is given."
            ],
            "matters": "",
            "next_step": None,
            "charts": [],
            "caveats": [SYNTHETIC_DISCLOSURE],
            "system_id": system_id
        }

    try:

        result = GUIDED_BUILDERS[question_id](system_id)

        # Workforce questions fall back to the findings already computed
        # in the notebook when workforce.csv is not available. They are
        # shown as precomputed, never as calculated by the app.
        if (
            question_id in PRECOMPUTED_WORKFORCE
            and result.get("status") == "unavailable"
            and not workforce_rows()
        ):
            result = _precomputed_workforce_answer(question_id)

        result["system_id"] = system_id
        result.setdefault("source", "calculated")
        result["finding"] = FINDINGS.get(question_id)

        return result

    except Exception as exc:  # noqa: BLE001 - agent must not crash UI

        out = _unavailable(
            question_id,
            "The analysis could not be completed "
            f"({type(exc).__name__}: {exc}). No substitute figures "
            "have been produced."
        )

        out["status"] = "error"

        return out



# ============================================================
# TASK 23: STARTUP INFORMATION
# ============================================================

print("=" * 65)
print("CAREYIELD AI")
print("=" * 65)

print("Agent status: READY")
print("Agent version:", AGENT_VERSION)

print("\nMASTER DATA")
print("File:", store.path)
print("Systems:", len(store.systems))
print("Schema:", store.schema)

print("\nSCENARIO ENGINE")
print(
    "Relative score recalculation:",
    store.reference_distributions_available
)

print("\nEXTENSION ARTIFACTS")

for name, status in artifacts.status().items():

    print(
        f"{name}:",
        "AVAILABLE" if status["available"] else "NOT AVAILABLE"
    )

print("\nAPI ENDPOINTS")

for endpoint in [

    "GET  /api/v1/health",

    "GET  /api/v1/overview",

    "GET  /api/v1/artifacts",

    "GET  /api/v1/systems",

    "GET  /api/v1/systems/{system_id}",

    "GET  /api/v1/systems/{system_id}/peers",

    "GET  /api/v1/systems/{system_id}/warnings",

    "POST /api/v1/scenarios",

    "GET  /api/v1/briefs/{system_id}",

    "GET  /api/v1/workforce",

    "GET  /api/v1/health-trends",

    "GET  /api/v1/predictive",

    "GET  /api/v1/methodology",

    "GET  /api/v1/executive-findings",

    "POST /api/v1/agent/query"
]:

    print(endpoint)

print("=" * 65)


# ============================================================
# TASK 22C: API ENDPOINTS USED BY THE STREAMLIT APPLICATION (v5.3)
#
# The Streamlit app is a client of this API: it holds no calculations
# and does not import this module. These routes expose the guided
# layer, portfolio table and per-system history that the original 15
# routes did not cover. Existing routes are unchanged except that
# /health-trends adds a `summary` field.
# ============================================================

def _jsonable(value):
    """Convert pandas / numpy objects and NaN into plain JSON values.

    DataFrames become {"__dataframe__": True, columns, index,
    index_name, range_index, values} so the client can rebuild them.
    NaN and infinity become null; nothing is replaced by zero.
    """

    import math

    try:
        import numpy as np
        import pandas as pd
    except ImportError:  # pragma: no cover
        np = pd = None

    if pd is not None and isinstance(value, pd.DataFrame):

        return {
            "__dataframe__": True,
            "columns": [str(c) for c in value.columns],
            "index": _jsonable(list(value.index)),
            "index_name": (
                None if value.index.name is None else str(value.index.name)
            ),
            "range_index": (
                isinstance(value.index, pd.RangeIndex)
                and value.index.start == 0
                and value.index.step == 1
            ),
            "values": _jsonable(value.to_numpy(dtype=object).tolist()),
        }

    if pd is not None and isinstance(value, pd.Series):
        return _jsonable(value.to_dict())

    if np is not None and isinstance(value, np.generic):
        value = value.item()

    if isinstance(value, float):
        return value if math.isfinite(value) else None

    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}

    if isinstance(value, (list, tuple, set)):
        return [_jsonable(v) for v in value]

    if value is None or isinstance(value, (str, int, bool)):
        return value

    return str(value)


@app.get("/api/v1/ui/config")
def ui_config():
    """Static configuration the client needs to build its navigation."""

    meta = store.metadata or {}

    return _jsonable({
        "version": AGENT_VERSION,
        "sections": list(SECTIONS),
        "section_guidance": SECTION_GUIDANCE,
        "guided_questions": GUIDED_QUESTIONS,
        "synthetic_disclosure": SYNTHETIC_DISCLOSURE,
        "system_ids": sorted(store.by_id),
        "metadata": {
            key: meta.get(key)
            for key in (
                "total_systems", "total_countries",
                "total_countries_in_fact_table", "total_periods",
                "total_observations", "period_definitions",
                "strain_threshold", "headroom_threshold"
            )
        },
        "method_notes": artifacts.get("methodology"),
    })


@app.get("/api/v1/portfolio")
def portfolio():
    """Per-system scores (canonical store.scores values), overview and
    score availability in one call."""

    return _jsonable({
        "overview": overview_data(),
        "availability": score_availability(),
        "table": portfolio_table().to_dict(orient="records"),
    })


@app.get("/api/v1/systems/{system_id}/history")
def system_history(system_id: int):

    try:
        record = store.get(system_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc))

    rows = sorted(record.get("history") or [], key=history_sort_key)

    return _jsonable({"system_id": system_id, "history": rows})


@app.get("/api/v1/systems/{system_id}/forecast")
def system_forecast(system_id: int):

    if system_id not in store.by_id:
        raise HTTPException(
            status_code=404,
            detail=f"System {system_id} is not present in the dataset."
        )

    rows = artifacts.get("system_forecasts") or []

    return _jsonable({
        "system_id": system_id,
        "available": artifacts.available("system_forecasts"),
        "rows": [
            row for row in rows
            if str(row.get("system_id")) == str(system_id)
        ],
    })


@app.get("/api/v1/guided/{question_id}")
def guided(question_id: int, system_id: Optional[int] = None):
    """One guided analysis (findings, charts, caveats, next step)."""

    if question_id not in GUIDED_BY_ID:
        raise HTTPException(
            status_code=404,
            detail=f"Guided question {question_id} does not exist."
        )

    return _jsonable(guided_answer(question_id, system_id))
