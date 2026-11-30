"""HTTP client for the CareYield AI API.

The Streamlit app talks to the FastAPI service only through this module.
Set CAREYIELD_API_URL to change the address (default below).
"""
import os
from typing import Any, Optional

import pandas as pd
import requests

BASE_URL = os.getenv(
    "CAREYIELD_API_URL", "http://127.0.0.1:8000/api/v1"
).rstrip("/")

TIMEOUT_SECONDS = 60


class ApiUnavailable(Exception):
    """The API could not be reached."""


class ApiError(Exception):
    """The API answered with an error status."""

    def __init__(self, status: int, detail: str):
        super().__init__(detail)
        self.status = status
        self.detail = detail


def _request(method: str, path: str, params: Optional[dict] = None,
             json: Any = None) -> Any:
    """Send one request and return the decoded JSON body.

    Tests replace this function to route calls into an in-process client.
    """

    try:
        response = requests.request(
            method, f"{BASE_URL}{path}", params=params, json=json,
            timeout=TIMEOUT_SECONDS)
    except requests.RequestException as exc:
        raise ApiUnavailable(
            f"Could not reach the CareYield API at {BASE_URL} "
            f"({type(exc).__name__})."
        ) from exc

    if response.status_code >= 400:
        try:
            detail = response.json().get("detail", response.text)
        except ValueError:
            detail = response.text
        if isinstance(detail, list):          # pydantic validation errors
            detail = "; ".join(str(d.get("msg", d)) for d in detail)
        raise ApiError(response.status_code, str(detail))

    return response.json()


def decode(value: Any) -> Any:
    """Rebuild DataFrames that the API serialised."""

    if isinstance(value, dict):
        if value.get("__dataframe__"):
            if value.get("range_index"):
                index = None
            else:
                index = pd.Index(value["index"], name=value.get("index_name"))
            return pd.DataFrame(
                value["values"], columns=value["columns"], index=index)
        return {k: decode(v) for k, v in value.items()}
    if isinstance(value, list):
        return [decode(v) for v in value]
    return value


def get(path: str, **params) -> Any:
    clean = {k: v for k, v in params.items() if v is not None}
    return decode(_request("GET", path, params=clean or None))


def post(path: str, payload: dict) -> Any:
    return decode(_request("POST", path, json=payload))


# ---- named calls, one per API route the app uses ------------------------
def config():            return get("/ui/config")
def health():            return get("/health")
def artifacts():         return get("/artifacts")
def portfolio():         return get("/portfolio")
def portfolio_recommendations(): return get("/recommendations/portfolio")
def system(sid):         return get(f"/systems/{int(sid)}")
def system_recommendations(sid): return get(f"/systems/{int(sid)}/recommendations")
def history(sid):        return get(f"/systems/{int(sid)}/history")
def peers(sid):          return get(f"/systems/{int(sid)}/peers")
def brief(sid):          return get(f"/briefs/{int(sid)}")
def system_forecast(sid): return get(f"/systems/{int(sid)}/forecast")
def workforce():         return get("/workforce")
def predictive():        return get("/predictive")
def health_trends():     return get("/health-trends")
def methodology():       return get("/methodology")
def findings():          return get("/executive-findings")
def guided(qid, sid):    return get(f"/guided/{int(qid)}", system_id=sid)
def scenario(payload):   return post("/scenarios", payload)
def ask(question, sid):  return post("/agent/query",
                                     {"question": question, "system_id": sid})
