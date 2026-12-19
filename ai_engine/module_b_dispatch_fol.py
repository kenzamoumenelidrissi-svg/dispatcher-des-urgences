"""
Module B: First-Order Logic (FOL) Guardrails & Multi-Constraint Resource Dispatcher
Verifies hard safety axioms before matching an emergency call to an ambulance unit
and a receiving emergency department, optimizing total A* end-to-end response time.
"""

import math
from typing import Dict, List, Tuple
import pandas as pd
from .casablanca_helper import CasablancaRoadGraph
from .module_c_routing import a_star_search


class FOLGuardrailEngine:
    """
    Deterministic First-Order Logic forward-chaining rule verifier:
      Axiom 1: Available(a) <=> status(a) == 'AVAILABLE'
      Axiom 2: Acuity(c, P1_CRITICAL) => UnitType(a, SMUR_ALS)
      Axiom 3: CardiacOrResp(c) ^ UrgentOrCritical(c) => HasDefib(a) ^ HasOxygen(a)
      Axiom 4: AssignHospital(c, h) => ~Saturated(h) ^ AvailableBeds(h) > 0
      Axiom 5: Category(c, CARDIAC) ^ Acuity(c, P1_CRITICAL) => HasCathLab(h)
      Axiom 6: Category(c, TRAUMA) ^ Acuity(c, P1_CRITICAL) => TraumaLevel(h) == 1 (fallback Level 2)
    """

    @staticmethod
    def verify_ambulance(call_acuity: str, clinical_category: str, amb_row: pd.Series) -> Tuple[bool, List[str]]:
        proof = []
        if amb_row["status"] != "AVAILABLE":
            return False, [f"FAIL Axiom 1: ~Available({amb_row['ambulance_id']}) [status={amb_row['status']}]"]
        proof.append(f"SAT Axiom 1: Available({amb_row['ambulance_id']})")

        if call_acuity == "P1_CRITICAL" and amb_row["unit_type"] != "SMUR_ALS":
            return False, [f"FAIL Axiom 2: Acuity(P1_CRITICAL) requires SMUR_ALS, got {amb_row['unit_type']}"]
        proof.append(f"SAT Axiom 2: UnitType({amb_row['ambulance_id']}, {amb_row['unit_type']})")

        equip = set(str(amb_row["equipment"]).split("|"))
        if clinical_category in {"CARDIAC", "RESPIRATORY", "STROKE"} and call_acuity in {"P1_CRITICAL", "P2_URGENT"}:
            if not {"Defibrillator", "Oxygen"}.issubset(equip):
                return False, [f"FAIL Axiom 3: Missing Defibrillator/Oxygen on {amb_row['ambulance_id']}"]
            proof.append(f"SAT Axiom 3: HasDefib({amb_row['ambulance_id']}) ^ HasOxygen({amb_row['ambulance_id']})")

        return True, proof

    @staticmethod
    def verify_hospital(
        call_acuity: str,
        clinical_category: str,
        hosp_row: pd.Series,
        strict_trauma_1: bool = True,
    ) -> Tuple[bool, List[str]]:
        proof = []
        hid = hosp_row["hospital_id"]
        if bool(hosp_row["is_saturated"]) or int(hosp_row["available_er_beds"]) <= 0:
            return False, [f"FAIL Axiom 4: Saturated({hid}) [beds={hosp_row['available_er_beds']}]"]
        proof.append(f"SAT Axiom 4: ~Saturated({hid}) ^ Beds({hid})={hosp_row['available_er_beds']}")

        if clinical_category == "CARDIAC" and call_acuity == "P1_CRITICAL":
            if not bool(hosp_row["has_cath_lab"]):
                return False, [f"FAIL Axiom 5: Cardiac P1 requires HasCathLab({hid})"]
            proof.append(f"SAT Axiom 5: HasCathLab({hid})")

        if clinical_category == "TRAUMA" and call_acuity == "P1_CRITICAL" and strict_trauma_1:
            if int(hosp_row["trauma_level"]) != 1:
                return False, [f"FAIL Axiom 6: Trauma P1 prefers TraumaLevel({hid})==1"]
            proof.append(f"SAT Axiom 6: TraumaLevel({hid})==1")

        return True, proof


def dispatch_optimal_resources(
    call_node: str,
    call_acuity: str,
    clinical_category: str,
    graph: CasablancaRoadGraph,
    ambulances_df: pd.DataFrame,
    hospitals_df: pd.DataFrame,
    rush_hour: bool = True,
) -> Dict:
    """
    Finds the globally optimal (Ambulance, Hospital) assignment satisfying all FOL guardrails
    and minimizing total A* travel time: T(ambulance -> scene) + T(scene -> hospital).
    """
    if call_acuity == "P4_NON_URGENT":
        return {
            "status": "TELECONSULTATION_REDIRECT",
            "reason": "Acuity P4_NON_URGENT: No emergency ambulance dispatched; routed to outpatient clinic / tele-advice.",
            "fol_axioms_verified": ["SAT Policy: Acuity(P4_NON_URGENT) => OutpatientRedirect"],
        }

    # Filter candidate ambulances via FOL
    valid_ambulances = []
    for _, amb in ambulances_df.iterrows():
        ok, proof = FOLGuardrailEngine.verify_ambulance(call_acuity, clinical_category, amb)
        if ok:
            route_to_scene = a_star_search(graph, amb["current_node_id"], call_node, rush_hour=rush_hour)
            if route_to_scene["found"]:
                valid_ambulances.append((amb, proof, route_to_scene))

    # Filter candidate hospitals via FOL (with Trauma Level fallback if needed)
    valid_hospitals = []
    for strict_t1 in (True, False):
        for _, hosp in hospitals_df.iterrows():
            ok, proof = FOLGuardrailEngine.verify_hospital(call_acuity, clinical_category, hosp, strict_trauma_1=strict_t1)
            if ok:
                route_to_hosp = a_star_search(graph, call_node, hosp["node_id"], rush_hour=rush_hour)
                if route_to_hosp["found"]:
                    valid_hospitals.append((hosp, proof, route_to_hosp))
        if valid_hospitals:
            break

    if not valid_ambulances or not valid_hospitals:
        return {
            "status": "ESCALATE_REGIONAL_MUTUAL_AID",
            "reason": "No feasible (Ambulance, Hospital) pair satisfies FOL safety constraints.",
        }

    best_amb, amb_proof, best_leg1 = min(valid_ambulances, key=lambda x: x[2]["path_cost_min"])
    best_hosp, hosp_proof, best_leg2 = min(valid_hospitals, key=lambda x: x[2]["path_cost_min"])

    total_time = round(best_leg1["path_cost_min"] + best_leg2["path_cost_min"], 2)
    total_dist = round(best_leg1["distance_km"] + best_leg2["distance_km"], 2)

    return {
        "status": "DISPATCH_CONFIRMED",
        "ambulance_id": best_amb["ambulance_id"],
        "ambulance_type": best_amb["unit_type"],
        "ambulance_origin_node": best_amb["current_node_id"],
        "hospital_id": best_hosp["hospital_id"],
        "hospital_name": best_hosp["hospital_name"],
        "hospital_node": best_hosp["node_id"],
        "eta_to_scene_min": best_leg1["path_cost_min"],
        "eta_scene_to_hospital_min": best_leg2["path_cost_min"],
        "total_mission_min": total_time,
        "total_distance_km": total_dist,
        "leg1_path": best_leg1["path"],
        "leg2_path": best_leg2["path"],
        "leg2_metrics": {
            "nodes_expanded": best_leg2["nodes_expanded"],
            "max_tree_depth": best_leg2["max_tree_depth"],
            "max_frontier_size": best_leg2["max_frontier_size"],
        },
        "fol_axioms_verified": amb_proof + hosp_proof,
    }
