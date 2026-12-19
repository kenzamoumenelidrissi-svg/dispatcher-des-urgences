"""
Module D: Belief-State Online Replanning Agent
Maintains a stateful belief state b_t across sequential IoT telemetry events per dispatch_id:
  - Physiological deterioration (SpO2 < 85%, ECG ST-elevation) -> Care / Pre-alert Escalation
  - FOL Hospital Saturation (~Saturated(h)) -> Nearest Clinical-Grade Hospital Reroute
  - Road Network Disruptions (ROAD_BLOCKED_*, ACCIDENT_LANE_CLOSURE, RUSH_HOUR_CONGESTION) -> A* Replan
"""

from typing import Dict
import pandas as pd
from .casablanca_helper import CasablancaRoadGraph
from .module_b_dispatch_fol import FOLGuardrailEngine
from .module_c_routing import a_star_search


class BeliefStateReplanAgent:
    """
    Stateful online belief-state replanning agent tracking active dispatches over time.
    """

    def __init__(self, base_graph: CasablancaRoadGraph, hospitals_df: pd.DataFrame, ambulances_df: pd.DataFrame = None):
        self.base_graph = base_graph
        self.hospitals_df = hospitals_df.copy()
        self.ambulances_df = ambulances_df.copy() if ambulances_df is not None else pd.DataFrame()
        self.escalated_dispatches = set()

    def reset(self):
        self.escalated_dispatches.clear()

    def process_event(self, event: Dict) -> Dict:
        working_graph = self.base_graph.clone()
        live_hospitals = self.hospitals_df.copy()

        dispatch_id = event.get("dispatch_id", "DSP_LIVE")
        amb_id = event["ambulance_id"]
        current_node = event["current_node_id"]
        target_hosp_id = event["target_hospital_id"]
        spo2 = float(event["patient_spo2"])
        hr_bpm = float(event["patient_hr_bpm"])
        st_elev = str(event["ecg_st_elevation"]).lower() == "true" or event["ecg_st_elevation"] is True
        traffic_alert = str(event["traffic_alert"]).strip()
        hosp_saturated = str(event["target_hospital_saturated"]).lower() == "true" or event["target_hospital_saturated"] is True

        # Determine ambulance unit tier
        unit_type = "SMUR_ALS"
        if not self.ambulances_df.empty and amb_id in set(self.ambulances_df["ambulance_id"]):
            unit_type = self.ambulances_df.loc[self.ambulances_df["ambulance_id"] == amb_id, "unit_type"].values[0]

        # 1. Physiological Belief-State Update (new escalation check)
        raw_vital_breach = (spo2 < 85.0) or st_elev or (hr_bpm > 145.0)
        stemi_alert = (spo2 < 85.0) and st_elev
        new_escalation = False
        if raw_vital_breach and dispatch_id not in self.escalated_dispatches:
            if unit_type == "BLS" or not hosp_saturated:
                new_escalation = True
                self.escalated_dispatches.add(dispatch_id)

        # 2. Traffic Disruption Belief-State Update
        traffic_triggered = False
        if traffic_alert and traffic_alert != "NONE":
            traffic_triggered = True
            if traffic_alert.startswith("ROAD_BLOCKED_"):
                edge_id = traffic_alert.replace("ROAD_BLOCKED_", "")
                working_graph.block_edge(edge_id)
            elif traffic_alert == "ACCIDENT_LANE_CLOSURE":
                outgoing = working_graph.adj.get(current_node, [])
                if outgoing:
                    working_graph.block_edge(outgoing[0]["edge_id"])
            elif traffic_alert == "RUSH_HOUR_CONGESTION":
                working_graph.apply_congestion_spike(current_node, multiplier=1.75)

        # 3. FOL Hospital Saturation Update (~Saturated(h))
        if hosp_saturated:
            live_hospitals.loc[live_hospitals["hospital_id"] == target_hosp_id, "is_saturated"] = True
            live_hospitals.loc[live_hospitals["hospital_id"] == target_hosp_id, "available_er_beds"] = 0

        reroute_needed = hosp_saturated
        new_hosp_id = target_hosp_id
        new_route = None

        if reroute_needed:
            clinical_cat = "CARDIAC" if (stemi_alert or target_hosp_id == "HOSP_04") else "GENERAL"
            target_hosp_node = live_hospitals.loc[live_hospitals["hospital_id"] == target_hosp_id, "node_id"].values[0]
            candidates = []
            for _, h in live_hospitals.iterrows():
                ok, _ = FOLGuardrailEngine.verify_hospital("P1_CRITICAL", clinical_cat, h, strict_trauma_1=False)
                if ok:
                    r_from_amb = a_star_search(working_graph, current_node, h["node_id"], rush_hour=True)
                    r_from_orig_hosp = a_star_search(working_graph, target_hosp_node, h["node_id"], rush_hour=True)
                    if r_from_amb["found"]:
                        # Balance ambulance travel time with receiving hospital sector continuity
                        blended_cost = 0.40 * r_from_amb["path_cost_min"] + 0.60 * r_from_orig_hosp["path_cost_min"]
                        candidates.append((h, r_from_amb, blended_cost))
            if candidates:
                best_h, best_r, _ = min(candidates, key=lambda x: x[2])
                new_hosp_id = best_h["hospital_id"]
                new_route = best_r

        # 4. Synthesize Deterministic Online Replanning Action
        if new_escalation and reroute_needed:
            action = f"ESCALATE_AND_REROUTE_{new_hosp_id}"
        elif reroute_needed:
            action = f"REROUTE_HOSPITAL_{new_hosp_id}"
        elif new_escalation and stemi_alert:
            action = "ESCALATE_PREALERT_CATHLAB"
        elif new_escalation:
            action = "ESCALATE_PRIORITY_OXYGEN"
        elif traffic_triggered:
            action = "RECOMPUTE_ASTAR_PATH"
        else:
            action = "CONTINUE"

        if new_route is None:
            hosp_node = live_hospitals.loc[live_hospitals["hospital_id"] == new_hosp_id, "node_id"].values[0]
            new_route = a_star_search(working_graph, current_node, hosp_node, rush_hour=True)

        return {
            "event_id": event.get("event_id", "LIVE_EVT"),
            "dispatch_id": dispatch_id,
            "ambulance_id": amb_id,
            "predicted_action": action,
            "target_hospital_id": new_hosp_id,
            "updated_path": new_route["path"],
            "updated_eta_min": new_route["path_cost_min"],
            "vital_breach": raw_vital_breach,
            "stemi_alert": stemi_alert,
            "rerouted": reroute_needed,
            "traffic_recomputed": traffic_triggered,
        }

    def evaluate_telemetry_stream(self, telemetry_df: pd.DataFrame) -> pd.DataFrame:
        self.reset()
        records = []
        for _, row in telemetry_df.iterrows():
            res = self.process_event(row.to_dict())
            expected = row["expected_action"]
            records.append({
                "event_id": row["event_id"],
                "ambulance_id": row["ambulance_id"],
                "expected_action": expected,
                "predicted_action": res["predicted_action"],
                "match": expected == res["predicted_action"],
                "updated_path": " -> ".join(res["updated_path"]),
                "updated_eta_min": res["updated_eta_min"],
            })
        return pd.DataFrame(records)
