"""
FastAPI Microservice for Le Dispatcher des Urgences (Milestone 1).
Exposes the 4-Module AI Decision Engine (Darija/French MEU Triage, FOL Guardrails,
Admissible/Weighted A* Routing, and Belief-State Online Replanning) over REST JSON
for the Laravel 11 web control plane.

Run locally:
    uvicorn ai_engine.api:app --host 127.0.0.1 --port 8001 --reload
"""

import os
from pathlib import Path
from typing import Optional
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from .casablanca_helper import load_environment
from .module_a_triage import DarijaFrenchTriageAgent
from .module_b_dispatch_fol import dispatch_optimal_resources
from .module_c_routing import (
    bfs_search,
    dfs_search,
    greedy_best_first_search,
    a_star_search,
    weighted_a_star_search,
)
from .module_d_replanning import BeliefStateReplanAgent

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = str(BASE_DIR / "data")

app = FastAPI(
    title="Le Dispatcher des Urgences — AI Decision Engine",
    description="Hybrid Probabilistic, Symbolic (FOL), Heuristic Search (A*), and Online Belief-State AI Engine for Casablanca Prehospital Dispatch.",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

from .realtime_routes import router as realtime_router

app.include_router(realtime_router)

ENV = load_environment(DATA_DIR)
TRIAGE_AGENT = DarijaFrenchTriageAgent(alpha=1.0).fit(ENV["calls"])
REPLAN_AGENT = BeliefStateReplanAgent(ENV["graph"], ENV["hospitals"], ENV["ambulances"])


class TriageRequest(BaseModel):
    caller_transcript: str = Field(..., example="Allo 3afakom baba tay7 f salon, qalbo kaywje3o bezzaf!")
    extracted_symptoms: str = Field(default="", example="chest_pain|collapse|dyspnea")
    reported_spo2: float = Field(default=98.0, ge=40.0, le=100.0)
    reported_hr_bpm: float = Field(default=82.0, ge=20.0, le=250.0)


class EmergencyCallRequest(TriageRequest):
    call_id: str = Field(default="CALL_LIVE_01")
    clinical_category: str = Field(default="CARDIAC")
    nearest_node_id: str = Field(default="N07")
    rush_hour: bool = Field(default=True)


class RouteCompareRequest(BaseModel):
    start_node: str = Field(default="N15")
    goal_node: str = Field(default="N01")
    rush_hour: bool = Field(default=True)
    weight: float = Field(default=1.5, ge=1.0, le=5.0)


class TelemetryEventRequest(BaseModel):
    event_id: str = Field(default="TEL_LIVE_01")
    dispatch_id: str = Field(default="DSP_01")
    ambulance_id: str = Field(default="AMB_03")
    current_node_id: str = Field(default="N07")
    patient_spo2: float = Field(default=81.0)
    patient_hr_bpm: float = Field(default=151.0)
    ecg_st_elevation: bool = Field(default=True)
    traffic_alert: str = Field(default="NONE")
    target_hospital_id: str = Field(default="HOSP_01")
    target_hospital_saturated: bool = Field(default=True)


@app.get("/health")
def health_check():
    return {
        "status": "ok",
        "service": "dispatcher-des-urgences-ai-engine",
        "milestone": "1.0.0",
        "network_nodes": len(ENV["graph"].nodes),
        "network_edges": len(ENV["graph"].edges_by_id),
        "hospitals": len(ENV["hospitals"]),
        "ambulances": len(ENV["ambulances"]),
    }


@app.get("/api/v1/network")
def get_network_state():
    return {
        "nodes": ENV["graph"].nodes,
        "hospitals": ENV["hospitals"].to_dict(orient="records"),
        "ambulances": ENV["ambulances"].to_dict(orient="records"),
    }


@app.post("/api/v1/triage")
def triage_call(req: TriageRequest):
    return TRIAGE_AGENT.decide_triage(
        transcript=req.caller_transcript,
        symptoms=req.extracted_symptoms,
        spo2=req.reported_spo2,
        hr_bpm=req.reported_hr_bpm,
    )


@app.post("/api/v1/dispatch")
def triage_and_dispatch(req: EmergencyCallRequest):
    if req.nearest_node_id not in ENV["graph"].nodes:
        raise HTTPException(status_code=400, detail=f"Unknown Casablanca hub node_id: {req.nearest_node_id}")

    triage = TRIAGE_AGENT.decide_triage(
        transcript=req.caller_transcript,
        symptoms=req.extracted_symptoms,
        spo2=req.reported_spo2,
        hr_bpm=req.reported_hr_bpm,
    )
    allocation = dispatch_optimal_resources(
        call_node=req.nearest_node_id,
        call_acuity=triage["recommended_acuity"],
        clinical_category=req.clinical_category,
        graph=ENV["graph"],
        ambulances_df=ENV["ambulances"],
        hospitals_df=ENV["hospitals"],
        rush_hour=req.rush_hour,
    )
    return {
        "call_id": req.call_id,
        "triage": triage,
        "dispatch": allocation,
    }


@app.post("/api/v1/routing/compare")
def compare_routing_algorithms(req: RouteCompareRequest):
    g = ENV["graph"]
    if req.start_node not in g.nodes or req.goal_node not in g.nodes:
        raise HTTPException(status_code=400, detail="Invalid start_node or goal_node.")

    algos = [
        bfs_search(g, req.start_node, req.goal_node, rush_hour=req.rush_hour),
        dfs_search(g, req.start_node, req.goal_node, rush_hour=req.rush_hour),
        greedy_best_first_search(g, req.start_node, req.goal_node, rush_hour=req.rush_hour),
        a_star_search(g, req.start_node, req.goal_node, rush_hour=req.rush_hour),
        weighted_a_star_search(g, req.start_node, req.goal_node, weight=req.weight, rush_hour=req.rush_hour),
    ]
    # Strip Python sets before JSON serialization
    cleaned = []
    for res in algos:
        item = {k: v for k, v in res.items() if k not in {"explored", "frontier"}}
        cleaned.append(item)
    return {"start_node": req.start_node, "goal_node": req.goal_node, "rush_hour": req.rush_hour, "results": cleaned}


@app.post("/api/v1/telemetry/replan")
def online_replan(evt: TelemetryEventRequest):
    return REPLAN_AGENT.process_event(evt.model_dump())


@app.get("/api/v1/benchmarks")
def run_benchmarks():
    loocv = DarijaFrenchTriageAgent.evaluate_loocv(ENV["calls"])
    tel_df = REPLAN_AGENT.evaluate_telemetry_stream(ENV["telemetry"])
    return {
        "module_a_loocv": {
            "total_calls": loocv["total_calls"],
            "meu_accuracy_pct": loocv["meu_accuracy"],
            "map_accuracy_pct": loocv["map_accuracy"],
            "p1_critical_under_triage_count": loocv["p1_critical_under_triage_count"],
        },
        "module_d_telemetry": {
            "total_events": len(tel_df),
            "exact_matches": int(tel_df["match"].sum()),
            "accuracy_pct": round(float(tel_df["match"].mean() * 100.0), 2),
        },
    }
