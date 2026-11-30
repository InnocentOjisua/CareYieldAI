# CareYield AI Architecture

## Purpose

CareYield AI is a healthcare operational decision-support application built from three connected components:

1. A Streamlit user interface
2. A FastAPI service
3. A rule-based CareYield Intelligence Agent

The application does not use a generative AI model or an LLM. The agent routes supported questions to existing analytical functions and returns evidence from the loaded data.

All portfolio and system recommendations originate from shared FastAPI functions. Streamlit and the agent must call these functions through API endpoints rather than duplicate recommendation rules.

## Component Overview

### Streamlit frontend

The frontend is implemented in `streamlit_app.py`.

Responsibilities:

- Render Portfolio, System, Peer, Scenario, Workforce, Forecast, Health Trends and Methodology pages.
- Maintain the selected section and selected system in Streamlit session state.
- Display portfolio-level and system-level recommendations.
- Send free-text questions to the FastAPI agent endpoint.
- Display guided questions and relevant follow-up suggestions.
- Never import or execute recommendation calculations directly from `careyield_agent.py`.

Streamlit communicates with the service through `careyield_client.py`.

### FastAPI backend

The backend is implemented in `careyield_agent.py`.

Responsibilities:

- Load and validate the master dataset.
- Calculate or retrieve healthcare, peer, workforce and forecast evidence.
- Own the shared portfolio recommendation engine.
- Own the shared system recommendation engine.
- Run hypothetical scenarios using the existing scenario engine.
- Route agent questions through a transparent keyword-based intent classifier.
- Expose data and recommendations to Streamlit through versioned `/api/v1` endpoints.

### CareYield Intelligence Agent

The agent is a rule-based component implemented inside `careyield_agent.py`.

Responsibilities:

- Understand the currently selected system.
- Distinguish portfolio, system, peer, workforce, trend, forecast and scenario questions.
- Call shared analytical and recommendation functions.
- Explain findings, evidence, limitations and suitable next steps.
- Return concise follow-up questions relevant to the result.
- Safely report unsupported or missing-data questions instead of inventing answers.

The agent is not a clinical prediction model and is not a generative chatbot.

## Request and Data Flow

### Dashboard request

```text
Streamlit page
  -> careyield_client.py
  -> FastAPI endpoint
  -> existing data store or analytical function
  -> JSON response
  -> Streamlit rendering
```

The API client is the only HTTP boundary used by Streamlit.

### Portfolio recommendation request

```text
Streamlit Portfolio page
  -> portfolio_recommendations()
  -> GET /api/v1/recommendations/portfolio
  -> portfolio_recommendations()
  -> portfolio table
  -> data-derived portfolio recommendations
  -> Streamlit recommendation cards
```

The agent can receive the same portfolio source when it asks for portfolio recommendations:

```text
User question
  -> POST /api/v1/agent/query
  -> intent classification
  -> portfolio_recommendations()
  -> structured recommendation response
  -> agent explanation and follow-up suggestions
```

### System recommendation request

```text
Selected system ID
  -> Streamlit System page
  -> careyield_client.system_recommendations(system_id)
  -> GET /api/v1/systems/{system_id}/recommendations
  -> investigate(system_id)
  -> system_recommendations(system_id)
  -> system-specific JSON response
  -> Streamlit recommendation cards
```

Changing the selected system changes the system ID sent to the API. This causes the system recommendations to be recalculated for the new system.

The agent uses the same system response for system-specific recommendation questions:

```text
Selected system ID
  -> POST /api/v1/agent/query
  -> recommendation intent
  -> system_recommendations(selected_system_id)
  -> same evidence and priority labels as Streamlit
```

## Shared Data and Analysis Sources

The recommendation engines reuse existing application sources:

- `store.metrics(record)` for latest system indicators.
- `store.scores(record)` for recovery strain, overall strain, pandemic-shock strain and Headroom.
- `store.benchmarks(record)` for LOS and readmission benchmark values.
- `investigate(system_id)` for benchmark gaps, histories and warning signals.
- `analyse_history(record)` for historical trend direction.
- `workforce_rows()` and `workforce_analysis()` for vacancy and burnout evidence.
- `portfolio_table()` for portfolio strain and Headroom classifications.
- `generate_warnings(metrics, history_analysis)` for existing operational warning rules.

No second portfolio, peer, workforce or scenario engine is created for recommendations.

## Portfolio Recommendation Rules

Portfolio recommendations are generated only when available data supports each rule.

### 1. Prioritise high-pressure systems

**Input**

- Recovery strain
- Recovery-strain median threshold
- Headroom
- Headroom median threshold

**Trigger**

- A system has recovery strain above the existing metadata median threshold.
- Its Headroom is also above the existing metadata median threshold.

**Priority**

- `High`

**Interpretation**

High-strain systems with high relative patient-flow opportunity warrant investigation. The 58-of-106 overlap finding remains descriptive.

**Limitation**

Headroom represents relative improvement opportunity. It does not prove that spare beds or admissions capacity exists.

### 2. Investigate patient-flow improvements

**Input**

- Latest length of stay
- Latest 30-day readmission
- Existing official LOS and readmission benchmarks

**Trigger**

- At least one system has LOS above benchmark, or readmission above benchmark.

**Priority**

- `Medium`

**Interpretation**

The recommendation is to investigate discharge coordination, care coordination, discharge delays and post-discharge continuity.

**Limitations**

- LOS is not case-mix adjusted.
- Above-benchmark performance is descriptive and not evidence of causation.

### 3. Strengthen workforce planning

**Input**

- Latest vacancy observations by system
- Latest burnout observations by system
- Portfolio medians for vacancy and burnout

**Trigger**

- Latest vacancy or burnout is above its respective workforce portfolio median.

**Priority**

- `High` when workforce pressure is widespread.
- `Medium` for a smaller or single-indicator portfolio pressure.

**Interpretation**

The dashboard recommends investigating staffing gaps, workload distribution, recruitment, retention and workforce support.

**Limitations**

The workforce data is simulated and the median thresholds are descriptive relative measures, not clinical workforce standards.

### 4. Monitor operational pressure

**Input**

- ICU occupancy
- ED four-hour performance
- Elective waiting-time history

**Existing triggers**

- ICU occupancy of at least 90%
- ED four-hour performance below 75%
- An increased historical elective-wait trend

**Priority**

- `Monitor`

**Limitations**

These warning thresholds are illustrative analyst rules, not validated clinical standards or forecasts.

If no material rule is confirmed, a data-limitation or monitoring fallback is used. Missing values do not create actions.

## System Recommendation Rules

System recommendations are conditionally generated in `system_recommendations(system_id)`.

| Existing condition | Recommendation | Priority |
|---|---|---|
| Recovery strain above the portfolio median threshold | Investigate main contributors to operational pressure | High |
| ICU occupancy at least 90% | Review critical-care capacity planning and demand management | High |
| ED four-hour performance below 75% | Investigate emergency department bottlenecks | High |
| Elective waiting time has increased historically | Review waiting-list management and elective capacity | Monitor |
| LOS above the official peer benchmark | Investigate discharge delays and patient-flow processes | Medium |
| Readmission above the official peer benchmark | Review discharge quality and post-discharge follow-up | Medium |
| Vacancy or burnout above workforce portfolio median | Investigate staffing gaps and workforce support | Medium or High |
| No existing significant rule triggers | Review and validate the local operating context | Monitor |
| Required evidence is missing | Confirm local data coverage and avoid unsupported conclusions | Monitor |

Recommendations are combined only conceptually by the ordered list. The engine does not calculate clinical outcomes or synthesize new interventions.

## Priority Model

Each priority is assigned using transparent, existing rules:

- `High`: recovery-strain pressure, the existing ICU/ED warning thresholds, or sufficiently widespread workforce pressure.
- `Medium`: LOS/readmission peer gaps or narrower workforce pressure.
- `Monitor`: rising elective waiting time, absence of a triggered issue, or missing/insufficient evidence.

The engine does not invent arbitrary numerical scores to assign priority.

## Recommendation Response Shape

Every portfolio and system recommendation contains:

- `title`
- `finding`
- `evidence`
- `suggested_action`
- `reason_for_prioritisation`
- `priority`
- `limitations`
- `category`

The response also includes:

- Portfolio or system scope.
- Applicable rule descriptions.
- A synthetic-data disclosure.

## API Surface

### Recommendation endpoints

```text
GET /api/v1/recommendations/portfolio
GET /api/v1/systems/{system_id}/recommendations
```

### Existing supporting endpoints

```text
GET  /api/v1/ui/config
GET  /api/v1/portfolio
GET  /api/v1/systems/{system_id}
GET  /api/v1/systems/{system_id}/history
GET  /api/v1/systems/{system_id}/peers
GET  /api/v1/briefs/{system_id}
GET  /api/v1/workforce
POST /api/v1/scenarios
POST /api/v1/agent/query
```

Invalid system IDs return HTTP 404 for system-specific recommendation requests.

## Agent Intent Routing

The agent uses `detect_intent(question)` to identify supported question categories.

Recommendation questions are identified by terms including:

- recommend or recommendation
- what should
- management investigate
- priority or prioritise
- next action
- suggested action
- how can patient flow improve

For recommendation intent:

- A selected system causes `system_recommendations(system_id)` to be called.
- No selected system causes `portfolio_recommendations()` to be called.
- The answer explains one priority and returns context-specific follow-up suggestions.

Unsupported questions receive a safe fallback that lists supported capabilities and does not fabricate evidence.

## Scenario Integration

Scenario calculations use the existing `calculate_scenario(ScenarioRequest)` function.

The agent:

- Parses LOS and readmission percentage reductions.
- Calls the existing scenario engine.
- Reports results as hypothetical sensitivity analysis.
- Uses the existing 100-admission convention when admissions volume is omitted.
- Does not create a second scenario calculation engine.

Streamlit uses the same scenario endpoint:

```text
POST /api/v1/scenarios
```

Scenario results are not forecasts or guaranteed outcomes.

## Data Limitations

The dataset contains simulated healthcare performance, workforce and spending information.

It does not contain:

- Admissions volumes
- Patient-level records
- Actual bed availability
- Inventory or stockout data
- Procurement or supplier data
- Medical supply consumption
- Healthcare waste measurements
- Energy consumption
- Carbon emissions

Therefore, the application must not claim:

- Guaranteed capacity increases
- Guaranteed bed savings
- Guaranteed cost savings
- Guaranteed clinical outcome improvements
- Supply-shortage measurement
- Procurement, waste or emissions measurement

The dashboard and agent disclose that figures are synthetic and require local operational validation.

## Context and Selection State

Streamlit stores:

- `section`: the active page
- `system_id`: the currently selected healthcare system
- `active_q`: a currently displayed guided question
- `free_result`: the latest free-text agent result

System-page, peer-page, scenario-page and agent requests use the same `system_id` session value.

## Testing

The main test file is `test_careyield.py`.

Focused recommendation checks cover:

- Portfolio recommendation structure
- Valid recommendation priority values
- System recommendations changing by system ID
- 404 responses for invalid system IDs
- Portfolio and system API responses
- Agent recommendation intent
- Agent selected-system context

Current validation:

```text
pytest -q test_careyield.py -k "portfolio_recommendations or system_recommendations or recommendation_api or agent_recommendation"
```

Expected targeted result:

```text
4 passed
```

Compilation should be verified with:

```text
python -m py_compile careyield_agent.py careyield_client.py careyield_verify.py streamlit_app.py test_careyield.py
```

## Running the Application

Start FastAPI and Streamlit together:

```powershell
python run_careyield.py
```

Or start the components separately:

```powershell
uvicorn careyield_agent:app --port 8000
streamlit run streamlit_app.py
```

Streamlit expects the API at:

```text
http://127.0.0.1:8000/api/v1
```

This can be changed with:

```text
CAREYIELD_API_URL
```
