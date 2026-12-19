"""
Module A: Multilingual Darija/French Triage Agent
Combines Multinomial Naive Bayes (over Darija/French caller transcripts and extracted symptoms),
Gaussian physiological vital-sign likelihoods (SpO2, Heart Rate), and an Asymmetric Maximum
Expected Utility (MEU) decision rule that heavily penalizes under-triaging critical emergencies.
"""

import math
import re
from collections import Counter, defaultdict
from typing import Dict, List, Tuple
import numpy as np
import pandas as pd


ACUITY_CLASSES = ["P1_CRITICAL", "P2_URGENT", "P3_DELAYED", "P4_NON_URGENT"]

# Asymmetric Clinical Utility Matrix U(Action = row, True State = col)
# Under-triaging P1_CRITICAL incurs severe clinical harm (-120 to -200);
# slight over-triage incurs a modest operational cost (-8 to -25).
CLINICAL_UTILITY_MATRIX = {
    "P1_CRITICAL":   {"P1_CRITICAL": 100.0, "P2_URGENT": -8.0,  "P3_DELAYED": -35.0, "P4_NON_URGENT": -65.0},
    "P2_URGENT":     {"P1_CRITICAL": -95.0, "P2_URGENT": 90.0,  "P3_DELAYED": -10.0, "P4_NON_URGENT": -30.0},
    "P3_DELAYED":    {"P1_CRITICAL": -160.0,"P2_URGENT": -55.0, "P3_DELAYED": 85.0,  "P4_NON_URGENT": -10.0},
    "P4_NON_URGENT": {"P1_CRITICAL": -220.0,"P2_URGENT": -110.0,"P3_DELAYED": -40.0, "P4_NON_URGENT": 95.0},
}


def tokenize_darija_french(transcript: str, symptoms: str = "") -> List[str]:
    """
    Domain-aware tokenizer preserving Moroccan Arabizi digits (3, 7, 9)
    and underscore-separated clinical symptom tags.
    """
    text = f"{transcript} {symptoms.replace('|', ' ')}".lower()
    tokens = re.findall(r"[a-z0-9àâäéèêëîïôöùûüç_]+", text)
    stopwords = {"le", "la", "les", "de", "du", "des", "et", "est", "un", "une", "a", "f", "l", "d", "w", "mn", "b"}
    return [t for t in tokens if len(t) > 1 and t not in stopwords]


class DarijaFrenchTriageAgent:
    """Bayesian + Asymmetric MEU Triage Classifier."""

    def __init__(self, alpha: float = 1.0):
        self.alpha = alpha
        self.class_priors = {}
        self.token_log_probs = {}
        self.unk_log_probs = {}
        self.vital_stats = {}
        self.vocab = set()
        self.is_fitted = False

    def fit(self, df: pd.DataFrame):
        n_total = len(df)
        self.vocab = set()
        token_counts = {c: Counter() for c in ACUITY_CLASSES}
        total_tokens = {c: 0 for c in ACUITY_CLASSES}

        for _, row in df.iterrows():
            c = row["ground_truth_acuity"]
            toks = tokenize_darija_french(row["caller_transcript"], row.get("extracted_symptoms", ""))
            token_counts[c].update(toks)
            total_tokens[c] += len(toks)
            self.vocab.update(toks)

        vocab_size = max(len(self.vocab), 1)
        for c in ACUITY_CLASSES:
            sub = df[df["ground_truth_acuity"] == c]
            self.class_priors[c] = math.log((len(sub) + 0.5) / (n_total + 0.5 * len(ACUITY_CLASSES)))
            denom = total_tokens[c] + self.alpha * vocab_size
            self.token_log_probs[c] = {
                tok: math.log((token_counts[c][tok] + self.alpha) / denom) for tok in self.vocab
            }
            self.unk_log_probs[c] = math.log(self.alpha / denom)

            # Physiological Gaussian priors (SpO2 %, Heart Rate bpm)
            spo2_vals = sub["reported_spo2"].astype(float).values
            hr_vals = sub["reported_hr_bpm"].astype(float).values
            self.vital_stats[c] = {
                "spo2_mean": float(np.mean(spo2_vals)),
                "spo2_std": max(float(np.std(spo2_vals)), 1.5),
                "hr_mean": float(np.mean(hr_vals)),
                "hr_std": max(float(np.std(hr_vals)), 5.0),
            }

        self.is_fitted = True
        return self

    def _gaussian_log_likelihood(self, x: float, mean: float, std: float) -> float:
        return -0.5 * math.log(2.0 * math.pi * (std ** 2)) - ((x - mean) ** 2) / (2.0 * (std ** 2))

    def predict_proba(self, transcript: str, symptoms: str = "", spo2: float = 98.0, hr_bpm: float = 80.0) -> Dict[str, float]:
        if not self.is_fitted:
            raise RuntimeError("DarijaFrenchTriageAgent must be fitted before inference.")

        toks = tokenize_darija_french(transcript, symptoms)
        log_scores = {}

        for c in ACUITY_CLASSES:
            score = self.class_priors[c]
            for tok in toks:
                score += self.token_log_probs[c].get(tok, self.unk_log_probs[c])

            vs = self.vital_stats[c]
            # Weighted physiological log-likelihood fusion
            score += 0.65 * self._gaussian_log_likelihood(spo2, vs["spo2_mean"], vs["spo2_std"])
            score += 0.35 * self._gaussian_log_likelihood(hr_bpm, vs["hr_mean"], vs["hr_std"])
            log_scores[c] = score

        max_log = max(log_scores.values())
        exp_scores = {c: math.exp(log_scores[c] - max_log) for c in ACUITY_CLASSES}
        z = sum(exp_scores.values())
        return {c: round(exp_scores[c] / z, 4) for c in ACUITY_CLASSES}

    def decide_triage(
        self,
        transcript: str,
        symptoms: str = "",
        spo2: float = 98.0,
        hr_bpm: float = 80.0,
    ) -> Dict:
        probs = self.predict_proba(transcript, symptoms, spo2, hr_bpm)
        expected_utilities = {}
        for action in ACUITY_CLASSES:
            eu = sum(probs[state] * CLINICAL_UTILITY_MATRIX[action][state] for state in ACUITY_CLASSES)
            expected_utilities[action] = round(eu, 2)

        best_action = max(expected_utilities.items(), key=lambda kv: kv[1])[0]
        map_class = max(probs.items(), key=lambda kv: kv[1])[0]

        return {
            "recommended_acuity": best_action,
            "map_acuity": map_class,
            "posterior_probabilities": probs,
            "expected_utilities": expected_utilities,
            "asymmetric_override": best_action != map_class,
        }

    @staticmethod
    def evaluate_loocv(df: pd.DataFrame) -> Dict:
        """Leave-One-Out Cross-Validation across all emergency calls."""
        y_true, y_pred, y_map = [], [], []
        p1_under_triaged = 0

        for idx in range(len(df)):
            train_df = df.drop(index=idx).reset_index(drop=True)
            row = df.iloc[idx]
            model = DarijaFrenchTriageAgent(alpha=1.0).fit(train_df)
            res = model.decide_triage(
                transcript=row["caller_transcript"],
                symptoms=row.get("extracted_symptoms", ""),
                spo2=float(row["reported_spo2"]),
                hr_bpm=float(row["reported_hr_bpm"]),
            )
            gt = row["ground_truth_acuity"]
            pred = res["recommended_acuity"]
            y_true.append(gt)
            y_pred.append(pred)
            y_map.append(res["map_acuity"])

            if gt == "P1_CRITICAL" and pred != "P1_CRITICAL":
                p1_under_triaged += 1

        accuracy = sum(1 for a, b in zip(y_true, y_pred) if a == b) / len(y_true)
        map_accuracy = sum(1 for a, b in zip(y_true, y_map) if a == b) / len(y_true)
        return {
            "total_calls": len(y_true),
            "meu_accuracy": round(accuracy * 100.0, 2),
            "map_accuracy": round(map_accuracy * 100.0, 2),
            "p1_critical_under_triage_count": p1_under_triaged,
            "y_true": y_true,
            "y_pred": y_pred,
        }
