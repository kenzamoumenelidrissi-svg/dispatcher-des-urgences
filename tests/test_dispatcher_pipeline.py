"""
Automated Verification Suite for Le Dispatcher des Urgences (Milestone 1).
Compatible with both `python -m unittest` and `pytest`.
"""

import os
import sys
import unittest
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

from ai_engine.casablanca_helper import load_environment
from ai_engine.module_a_triage import DarijaFrenchTriageAgent
from ai_engine.module_b_dispatch_fol import FOLGuardrailEngine, dispatch_optimal_resources
from ai_engine.module_c_routing import (
    bfs_search,
    dfs_search,
    greedy_best_first_search,
    a_star_search,
    weighted_a_star_search,
    haversine_time_heuristic,
)
from ai_engine.module_d_replanning import BeliefStateReplanAgent


class TestDispatcherMilestone1(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.env = load_environment(str(ROOT_DIR / "data"))
        cls.triage_agent = DarijaFrenchTriageAgent(alpha=1.0).fit(cls.env["calls"])
        cls.replan_agent = BeliefStateReplanAgent(
            cls.env["graph"], cls.env["hospitals"], cls.env["ambulances"]
        )

    def test_01_dataset_integrity(self):
        self.assertEqual(len(self.env["calls"]), 48)
        self.assertEqual(len(self.env["hospitals"]), 6)
        self.assertEqual(len(self.env["ambulances"]), 10)
        self.assertEqual(len(self.env["graph"].nodes), 15)
        self.assertEqual(len(self.env["graph"].edges_by_id), 40)
        self.assertEqual(len(self.env["telemetry"]), 10)

    def test_02_heuristic_admissibility_all_pairs(self):
        """Verify h(u, v) <= optimal travel time h*(u, v) across all 15x15 hub pairs."""
        g = self.env["graph"]
        nodes = sorted(g.nodes.keys())
        for u in nodes:
            for v in nodes:
                h_val = haversine_time_heuristic(g, u, v)
                opt = a_star_search(g, u, v, rush_hour=False)
                self.assertTrue(opt["found"])
                self.assertLessEqual(
                    h_val,
                    opt["path_cost_min"] + 1e-6,
                    f"Heuristic inadmissible between {u} and {v}: h={h_val} > h*={opt['path_cost_min']}",
                )

    def test_03_module_a_loocv_zero_p1_undertriage(self):
        res = DarijaFrenchTriageAgent.evaluate_loocv(self.env["calls"])
        self.assertGreaterEqual(res["meu_accuracy"], 95.0)
        self.assertEqual(res["p1_critical_under_triage_count"], 0)

    def test_04_module_b_fol_safety_axioms(self):
        # Saturated hospital HOSP_04 must be rejected by Axiom 4
        hosp_04 = self.env["hospitals"][self.env["hospitals"]["hospital_id"] == "HOSP_04"].iloc[0]
        ok_h, proof_h = FOLGuardrailEngine.verify_hospital("P1_CRITICAL", "CARDIAC", hosp_04)
        self.assertFalse(ok_h)
        self.assertIn("Axiom 4", proof_h[0])

        # BLS unit AMB_02 must be rejected on P1_CRITICAL by Axiom 2
        amb_02 = self.env["ambulances"][self.env["ambulances"]["ambulance_id"] == "AMB_02"].iloc[0]
        ok_a, proof_a = FOLGuardrailEngine.verify_ambulance("P1_CRITICAL", "CARDIAC", amb_02)
        self.assertFalse(ok_a)
        self.assertIn("Axiom 2", proof_a[0])

        # P4_NON_URGENT call must redirect to teleconsultation without wasting an ambulance
        disp_p4 = dispatch_optimal_resources(
            call_node="N01",
            call_acuity="P4_NON_URGENT",
            clinical_category="INFORMATION",
            graph=self.env["graph"],
            ambulances_df=self.env["ambulances"],
            hospitals_df=self.env["hospitals"],
        )
        self.assertEqual(disp_p4["status"], "TELECONSULTATION_REDIRECT")

    def test_05_module_c_astar_optimality_vs_dfs_bfs(self):
        g = self.env["graph"]
        for start, goal in [("N15", "N01"), ("N14", "N02"), ("N10", "N05"), ("N04", "N06")]:
            astar = a_star_search(g, start, goal, rush_hour=True)
            dfs = dfs_search(g, start, goal, rush_hour=True)
            bfs = bfs_search(g, start, goal, rush_hour=True)
            self.assertTrue(astar["found"])
            self.assertLessEqual(astar["path_cost_min"], dfs["path_cost_min"])
            self.assertLessEqual(astar["path_cost_min"], bfs["path_cost_min"])

    def test_06_module_d_telemetry_replanning_10_of_10(self):
        eval_df = self.replan_agent.evaluate_telemetry_stream(self.env["telemetry"])
        self.assertEqual(int(eval_df["match"].sum()), 10)


if __name__ == "__main__":
    unittest.main(verbosity=2)
