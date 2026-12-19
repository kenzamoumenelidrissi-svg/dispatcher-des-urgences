import math
import os
import re
import threading
import wave
from typing import Any

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

SEED_SAMPLES: list[tuple[str, str]] = [
    ("Allo baba tay7 f salon qalbo kaywje3o bezzaf", "CARDIAC"),
    ("douleur thoracique forte avec sueurs et palpitations", "CARDIAC"),
    ("malaise cardiaque syncope sder kaywje3ni", "CARDIAC"),
    ("mon pere a mal a la poitrine et il s est evanoui", "CARDIAC"),
    ("galb kaydreb bzzaf w kay7ess b ddiq f sder", "CARDIAC"),
    ("crise cardiaque infarctus suspecte sueurs froides", "CARDIAC"),
    ("khouya 3ando crise d asthme grave maqadrch ytnfes", "RESPIRATORY"),
    ("difficulte respiratoire essoufflement important sifflement", "RESPIRATORY"),
    ("baba kaytkhne9 maqadrch yjbed nafas", "RESPIRATORY"),
    ("patient cyanose levres bleues detresse respiratoire", "RESPIRATORY"),
    ("asthme aigu etouffement tirage intercostal", "RESPIRATORY"),
    ("ma3andoch nafas sifflement f sder", "RESPIRATORY"),
    ("mmi fiha dokha w fomha ma3waj makatqderch thder", "NEURO"),
    ("suspicion avc paralysie bras gauche trouble parole", "NEURO"),
    ("patient inconscient ne repond plus coma", "NEURO"),
    ("convulsions crise epilepsie perte de connaissance", "NEURO"),
    ("faiblesse soudaine cote droit visage devie", "NEURO"),
    ("dwkha kbira w kayhder b sso3oba", "NEURO"),
    ("accident de moto saignement f rejlo mais conscient", "TRAUMA"),
    ("chute mn droj douleur dos fracture suspectee", "TRAUMA"),
    ("ksida voiture hemorragie plaie profonde", "TRAUMA"),
    ("entorse cheville terrain pas de saignement", "TRAUMA"),
    ("blesse accident route jambe cassee dam", "TRAUMA"),
    ("brulement chute echelle traumatisme cranien", "TRAUMA"),
    ("waj3 rrass w skhana 38.7 mn lbarh kayterja", "GENERAL"),
    ("fievre persistante fatigue vomissements", "GENERAL"),
    ("mal au ventre diarrhee douleurs abdominales", "GENERAL"),
    ("migraine legere vertiges depuis ce matin", "GENERAL"),
    ("toux seche petite fievre mal de gorge", "GENERAL"),
    ("malaise general sans douleur thoracique", "GENERAL"),
]

SYMPTOM_RULES: list[tuple[str, str, str]] = [
    ("CARDIAC", "chest_pain", r"qalb|galb|9alb|sder|sdri|sadr|poitrine|thoracique|قلب|صدر"),
    ("CARDIAC", "collapse", r"tay7|taye7|évanoui|evanoui|syncope|malaise|collapse|طاح|سخف"),
    ("CARDIAC", "palpitations", r"palpitation|battement|cardiaque|infarctus|sueurs"),
    ("RESPIRATORY", "dyspnea", r"ytnfes|tnfs|tnafes|nafas|nefs|tkhne9|souffle|respir|étouff|etouff|dyspn|نفس|تنفس|خنق"),
    ("RESPIRATORY", "wheezing", r"asthme|astma|siffl|tsaffar|tirage|الربو"),
    ("RESPIRATORY", "cyanosis", r"cyanose|bleue|bleu|زرق"),
    ("NEURO", "slurred_speech", r"ma3waj|m3waj|thder|yhder|parler|fomha|معوج"),
    ("NEURO", "weakness", r"dokha|dwkha|paralys|avc|faiblesse|دوخة|شلل"),
    ("NEURO", "loss_of_consciousness", r"inconscient|coma|convuls|épi|epi"),
    ("TRAUMA", "bleeding", r"\bdam\b|\bdem\b|saigne|saignement|hémorrag|hemorrag|دم"),
    ("TRAUMA", "fracture", r"fracture|cass|mheress|كسر"),
    ("TRAUMA", "trauma", r"accident|ksida|moto|voiture|tomobil|chute|droj|entorse|bless|كسيدة"),
    ("GENERAL", "fever", r"skhana|fièvre|fievre|harara|سخانة|حرارة"),
    ("GENERAL", "headache", r"rrass|rass|tête|tete|migraine"),
    ("GENERAL", "vomiting", r"terja|vomiss|diarrh|karch|ventre"),
    ("GENERAL", "pain", r"douleur|waj3|wje3|\bmal\b|sso3oba"),
]


def _num(val: Any) -> float | None:
    if isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(val):
        return float(val)
    return None


def _read_wav_16k(path: str) -> np.ndarray | None:
    try:
        with wave.open(path, "rb") as wf:
            if wf.getnchannels() == 1 and wf.getsampwidth() == 2 and wf.getframerate() == 16000:
                raw = wf.readframes(wf.getnframes())
                return np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    except Exception:
        return None
    return None


class ClinicalExtractor:
    def __init__(self) -> None:
        texts = [t for t, _ in SEED_SAMPLES]
        labels = [c for _, c in SEED_SAMPLES]
        self.pipeline = Pipeline([
            ("tfidf", TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)),
            ("clf", LogisticRegression(max_iter=500)),
        ])
        self.pipeline.fit(texts, labels)

    def extract(self, transcript: str, vitals: dict[str, Any] | None = None) -> dict[str, Any]:
        text = (transcript or "").lower().strip()
        rule_scores = {"CARDIAC": 0, "RESPIRATORY": 0, "NEURO": 0, "TRAUMA": 0, "GENERAL": 0}
        transcript_symptoms: list[str] = []
        vital_symptoms: list[str] = []

        for cat, sym, pattern in SYMPTOM_RULES:
            if re.search(pattern, text):
                rule_scores[cat] += 2
                if sym not in transcript_symptoms:
                    transcript_symptoms.append(sym)

        if text:
            probs = self.pipeline.predict_proba([text])[0]
            classes = list(self.pipeline.classes_)
            best_idx = int(probs.argmax())
            ml_cat = classes[best_idx]
            ml_conf = float(probs[best_idx])
        else:
            ml_cat, ml_conf = "GENERAL", 0.0

        if vitals:
            spo2 = _num(vitals.get("spo2"))
            hr = _num(vitals.get("hr"))
            bp_sys = _num(vitals.get("bp_sys"))
            temp = _num(vitals.get("temp"))
            gcs = _num(vitals.get("gcs"))

            if spo2 is not None:
                if spo2 < 90:
                    vital_symptoms.append("severe_hypoxia")
                    rule_scores["RESPIRATORY"] += 2
                elif spo2 < 94:
                    vital_symptoms.append("hypoxia")
                    rule_scores["RESPIRATORY"] += 1
            if hr is not None:
                if hr > 125:
                    vital_symptoms.append("tachycardia")
                elif hr < 50:
                    vital_symptoms.append("bradycardia")
            if vitals.get("st_elevation"):
                vital_symptoms.append("st_elevation")
                rule_scores["CARDIAC"] += 5
            if bp_sys is not None and bp_sys < 90:
                vital_symptoms.append("hypotension")
            if temp is not None and temp >= 38.5:
                vital_symptoms.append("fever")
                rule_scores["GENERAL"] += 1
            if gcs is not None and gcs <= 8:
                vital_symptoms.append("coma")
                rule_scores["NEURO"] += 4

        best_rule_cat = max(rule_scores, key=lambda c: rule_scores[c])
        if rule_scores[best_rule_cat] >= 4:
            category = best_rule_cat
        elif ml_conf >= 0.38:
            category = ml_cat
        elif rule_scores[best_rule_cat] > 0:
            category = best_rule_cat
        else:
            category = "GENERAL"

        all_symptoms = transcript_symptoms + [s for s in vital_symptoms if s not in transcript_symptoms]
        if not all_symptoms:
            all_symptoms = ["general_malaise"]

        return {
            "clinical_category": category,
            "category_confidence": round(ml_conf, 3),
            "extracted_symptoms": "|".join(all_symptoms),
            "transcript_symptoms": transcript_symptoms,
            "vital_symptoms": vital_symptoms,
        }


class AudioTranscriber:
    def __init__(self) -> None:
        self._model = None
        self._lock = threading.Lock()
        self.model_size = os.getenv("WHISPER_MODEL", "small")
        self.device = os.getenv("WHISPER_DEVICE", "cpu")
        self.compute_type = "float16" if self.device == "cuda" else "int8"

    def _get_model(self):
        if self._model is None:
            with self._lock:
                if self._model is None:
                    from faster_whisper import WhisperModel
                    self._model = WhisperModel(
                        self.model_size,
                        device=self.device,
                        compute_type=self.compute_type,
                    )
        return self._model

    def transcribe_file(self, path: str, language: str | None = None) -> tuple[str, str]:
        lang_code = None
        if language:
            low = language.lower().strip()
            if low.startswith("fr"):
                lang_code = "fr"
            elif low.startswith("ar"):
                lang_code = "ar"

        wav_audio = _read_wav_16k(path)
        if wav_audio is not None and wav_audio.size == 0:
            return "", (lang_code or "unknown")

        model = self._get_model()
        source = wav_audio if wav_audio is not None else path
        segments, info = model.transcribe(
            source,
            language=lang_code,
            beam_size=5,
            vad_filter=False,
            initial_prompt=(
                "Urgence médicale Casablanca, français et darija marocaine: "
                "douleur thoracique, asthme, accident, AVC, qalb, nafas, saignement, skhana."
            ),
        )
        text = " ".join(seg.text.strip() for seg in segments).strip()
        return text, (info.language or lang_code or "unknown")


extractor = ClinicalExtractor()
transcriber = AudioTranscriber()