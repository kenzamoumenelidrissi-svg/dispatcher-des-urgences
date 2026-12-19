# Le Dispatcher des Urgences — Casablanca

Intelligent decision-support system for real-time emergency triage, ambulance dispatch, and prehospital routing for Casablanca's emergency network (reference site: **Hôpital Moulay Youssef**).

**Team:** Kenza Moumen El Idrissi, Meryem Yaacoubi, Ahlam Traik — 2nd-year Engineering Program, Digital Health Engineering (*Génie Digital en Santé*, GDS2), ESM6ISS / UM6SS (Casablanca)  
**Academic Supervisor:** Pr. Fatimazahra Benbouazza

---

## 1. What the Project Does

* **Audio capture & automatic transcription (Whisper):** records an emergency call from the microphone (or triggers the simulated demo call button) and automatically transcribes Darija / French speech on the server.
* **Automatic NLP extraction:** detects the clinical category (e.g., `CARDIAC`, `RESPIRATORY`, `TRAUMA`) and associated symptoms directly from the transcribed text.
* **Automatic triage & prioritization:** computes the acuity tier (`P1_CRITICAL` to `P4_NON_URGENT`) by combining the call transcript with vital signs (SpO₂, heart rate), then sorts the queue from most critical to least urgent.
* **Safe dispatch & optimal routing:** assigns a compatible ambulance and hospital using deterministic logic safety guardrails and computes the fastest route across Casablanca using the **A\*** algorithm.
* **Real-time multi-role updates (3 roles):** synchronizes incoming calls, paramedic-entered vital signs, and hospital saturation states instantly across browser tabs via **SQLite** and **WebSocket**.

---

## 2. AI Engine Architecture (`ai_engine/`)

| File | Role | Validated Result |
| :--- | :--- | :--- |
| `module_a_triage.py` | **Bayesian Triage (Darija/French) + Asymmetric MEU:** combines text (Arabizi `3`/`7`/`9` + French), vitals (SpO₂, HR), and a clinical cost matrix that heavily penalizes critical under-triage. | **97.92%** LOOCV accuracy (vs. 95.83% MAP), **0** `P1_CRITICAL` under-triage |
| `module_b_dispatch_fol.py` | **First-Order Logic (FOL):** verifies 6 deterministic rules before assignment (`AVAILABLE`, `SMUR_ALS` for `P1_CRITICAL`, defibrillator/oxygen, `~Saturated` & available beds, `HasCathLab` for `CARDIAC` P1, `TraumaLevel`). | **100%** guardrail compliance |
| `module_c_routing.py` | **Heuristic Search (BFS, DFS, Greedy, A\*, Weighted A\*):** admissible Haversine heuristic (`v_max = 90 km/h`) over 15 urban nodes and 40 directed road segments. | Example `N15 → N01` (rush hour): **11.06 min** (A\*, 8.63 km) vs. **17.46 min** (DFS, 13.23 km) |
| `module_d_replanning.py` | **Online Replanning (Belief State):** monitors vital-sign breaches (SpO₂ < 85%, ST-elevation), blocked roads, and saturated hospitals to escalate or reroute. | **10/10 (100%)** exact matches on the IoT stream |
| `nlp_service.py` | Server-side audio transcription (`faster-whisper`) and automatic clinical category/symptom extraction. | Integrated into the dashboard |
| `state_store.py` | Local persistence for calls, vital signs, and hospital states in SQLite (`ai_engine/dispatcher.db`). | State preserved after page reload (F5) |
| `realtime_routes.py` | Real-time REST routes and **WebSocket (WS)** broadcasting across views. | Multi-tab synchronization |
| `api.py` | **FastAPI v1.0.0** REST API (port `8001`, CORS enabled, Swagger UI at `/docs`). | Status: `En ligne · v1.0.0 · WS` |

---

## 3. Network Datasets (`data/`)

| File | Contents |
| :--- | :--- |
| `emergency_calls.csv` | **48** emergency calls (`27 DARIJA_FR`, `21 FRENCH` — `14 P1_CRITICAL`, `14 P2_URGENT`, `12 P3_DELAYED`, `8 P4_NON_URGENT`) |
| `hospitals.csv` | **6** Casablanca hospitals (`HOSP_01` Moulay Youssef, `HOSP_02` CHU Ibn Rochd, `HOSP_03` Cheikh Khalifa, `HOSP_04` El Hassani saturated by default, `HOSP_05` Mohammed V, `HOSP_06` Al Mansour) — 105 total ER beds (20 available), 5 Cath-Labs |
| `ambulances.csv` | **10** units (`5 SMUR_ALS`, `5 BLS` — 8 `AVAILABLE`, 1 `EN_ROUTE_SCENE`, 1 `TRANSPORTING`) |
| `casablanca_road_network.csv` | **15** nodes (`N01`–`N15`) and **40** weighted road segments (distance, speed limit, base travel time, rush-hour factor, blockage flag) |
| `live_telemetry_events.csv` | **10** sequential IoT telemetry events (`TEL_01`–`TEL_10`) |

---

## 4. Project Structure

```text
dispatcher-des-urgences/
├── ai_engine/
│   ├── __init__.py
│   ├── api.py                     # FastAPI entry point (port 8001)
│   ├── casablanca_helper.py       # Casablanca road graph & Haversine heuristic
│   ├── dispatcher.db              # SQLite database (generated at runtime, gitignored)
│   ├── module_a_triage.py         # Darija/French Bayesian triage + MEU
│   ├── module_b_dispatch_fol.py   # FOL safety guardrails + assignment
│   ├── module_c_routing.py        # BFS, DFS, Greedy, A*, Weighted A*
│   ├── module_d_replanning.py     # Online replanning engine
│   ├── nlp_service.py             # Server-side Whisper + NLP extraction
│   ├── realtime_routes.py         # Real-time endpoints + WebSocket
│   └── state_store.py             # SQLite persistence layer
├── data/
│   ├── ambulances.csv
│   ├── casablanca_road_network.csv
│   ├── emergency_calls.csv
│   ├── hospitals.csv
│   └── live_telemetry_events.csv
├── notebooks/
│   └── Dispatcher_Agent_Experiments.ipynb
├── outputs/
│   ├── astar_search_corridor_N15_N01.png
│   ├── casablanca_network_overview.png
│   ├── replan_blocked_road_TEL10.png
│   └── triage_confusion_matrix.png
├── tests/
│   └── test_dispatcher_pipeline.py
├── dashboard.html                 # Real-time web interface (5 tabs + Leaflet map)
├── requirements.txt
├── .gitignore
└── README.md
```

---

## 5. Installation (Windows PowerShell)

```powershell
# 1. Create and activate the virtual environment
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 2. Install core dependencies
pip install -r requirements.txt

# 3. Install audio & real-time packages (not listed in requirements.txt)
pip install faster-whisper python-multipart websockets
```

---

## 6. Running the Application (2 Terminals)

### Terminal 1 — FastAPI AI Backend (port `8001`)

```powershell
.\.venv\Scripts\Activate.ps1
python -m uvicorn ai_engine.api:app --host 127.0.0.1 --port 8001
```

* Health check: `http://127.0.0.1:8001/health` (returns `"status": "ok"`).
* Interactive API docs (Swagger): `http://127.0.0.1:8001/docs`.

### Terminal 2 — Web Dashboard Server (port `5500`)

```powershell
python -m http.server 5500
```

*(Alternatively, click **Go Live** in the bottom-right corner of VS Code.)*

> **Important:** Open `dashboard.html` via `http://127.0.0.1:5500/...` in Chrome or Edge — **not** via `file:///...` — otherwise microphone capture will be blocked by the browser.

---

## 7. Using the Dashboard (`dashboard.html`)

The interface includes **5 tabs** (*Appels & Tri*, *Ambulancier*, *Service Urgences*, *Routage*, *Benchmarks*) and can open directly into any role view. *(Note: the dashboard UI labels remain in French.)*

| Role | URL | Purpose |
| :--- | :--- | :--- |
| **Dispatch Center (Calls & Triage)** | `http://127.0.0.1:5500/dashboard.html?role=calls` | Whisper mic input (*Écouter micro*), simulated call (*Appel entrant (demo)*), `P1 → P4` sorted queue, and *Vider* button to clear the queue. |
| **Paramedic** | `http://127.0.0.1:5500/dashboard.html?role=amb` | Enter vital signs (SpO₂, HR, ST-elevation) to trigger live automatic re-triage. |
| **Emergency Department** | `http://127.0.0.1:5500/dashboard.html?role=hosp&hospital=HOSP_01` | Monitor a specific hospital (replace `HOSP_01` with `HOSP_02`, etc.) and toggle *Service saturé*. |

Confirm the status badge in the top-right corner displays **`En ligne · v1.0.0 · WS`** in green.

---

## 8. Main REST Endpoints (`ai_engine/api.py`)

| Method | Route | Description |
| :--- | :--- | :--- |
| `GET` | `/health` | Server status and network entity counts |
| `GET` | `/api/v1/network` | Road nodes, hospitals, and ambulance fleet |
| `POST` | `/api/v1/triage` | Bayesian + MEU triage for a single call |
| `POST` | `/api/v1/dispatch` | Triage + FOL assignment + optimal A\* route |
| `POST` | `/api/v1/routing/compare` | Benchmark comparison of BFS, DFS, Greedy, A\*, and Weighted A\* |
| `POST` | `/api/v1/telemetry/replan` | Online replanning on an incoming telemetry event |
| `GET` | `/api/v1/benchmarks` | LOOCV metrics (Module A) and telemetry score (Module D) |

Real-time routes (Whisper transcription, SQLite queue management, paramedic vitals, hospital saturation toggles, and WebSocket streams) are defined in `ai_engine/realtime_routes.py` and registered inside `api.py`.

---

## 9. Automated Tests

```powershell
python -m unittest discover -s tests -v
```

Runs **6 unit tests** (`tests/test_dispatcher_pipeline.py`) verifying CSV integrity, Haversine heuristic admissibility across all node pairs, zero `P1_CRITICAL` under-triage, FOL safety axioms, A\* optimality, and the `10/10` telemetry replanning score.

---

## 10. Git & Demo Notes

* **Before pushing to GitHub:** confirm `.gitignore` excludes `.venv/`, `__pycache__/`, `*.py[cod]`, and `ai_engine/dispatcher.db`.
* **Before a live demo:** click **Vider** to start from a clean queue. In a noisy room, use **Appel entrant (demo)** as a fallback to the microphone.
* **Laravel 11 integration:** the FastAPI backend runs standalone on port `8001`; it can be called from a Laravel controller or serve `dashboard.html` embedded inside a Blade template.