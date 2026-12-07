"""
Clinical Triage & Decision Support Engine:
Combines ClinicalNLPPipeline + ClassicalMLEnsemble + PyTorch ClinicalAttentionNet,
with Negation Consistency Scoring, Red-Flag Emergency Triage, Dynamic Follow-up
Clarifying Questions, Personalized Allergy/Comorbidity Safety Guardrails, and Explainability.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from ml_engine.dl_model import DLClassifierWrapper
from ml_engine.ml_models import ClassicalMLEnsemble, StructuredSymptomFeaturizer
from ml_engine.nlp_pipeline import ClinicalNLPPipeline, SYNONYM_MAP


ROOT_DIR = Path(__file__).resolve().parent.parent
DEFAULT_KB_PATH = ROOT_DIR / "data" / "clinical_knowledge_base.csv"
DEFAULT_MODEL_DIR = ROOT_DIR / "model"

ALLERGY_CROSS_REACTIVITY: Dict[str, List[str]] = {
    "penicillin": ["penicillin", "amoxicillin", "ampicillin"],
    "amoxicillin": ["penicillin", "amoxicillin", "ampicillin"],
    "sulfa": ["sulfa", "sulfamethoxazole", "nitrofurantoin", "bactrim"],
    "nsaid": ["nsaid", "nsaids", "ibuprofen", "naproxen", "aspirin"],
    "ibuprofen": ["nsaid", "nsaids", "ibuprofen", "naproxen", "aspirin"],
    "aspirin": ["aspirin", "nsaid", "nsaids", "ibuprofen"],
}


def _humanize_dosage(raw: str) -> str:
    """Expand clinical Latin abbreviations (bid, tid, qd, PRN) into plain English."""
    import re
    replacements = [
        (r"\bbid\b", "twice daily (bid)"),
        (r"\btid\b", "three times daily (tid)"),
        (r"\bqid\b", "four times daily (qid)"),
        (r"\bqd\b", "once daily (qd)"),
        (r"\bq6h\b", "every 6 hours"),
        (r"\bq8h\b", "every 8 hours"),
        (r"\bPRN\b", "as needed"),
    ]
    out = raw
    for pat, rep in replacements:
        out = re.sub(pat, rep, out, flags=re.IGNORECASE)
    return out


class ClinicalTriageEngine:
    """Thread-safe hybrid NLP + ML + DL clinical triage engine."""

    def __init__(
        self,
        kb_path: Path = DEFAULT_KB_PATH,
        model_dir: Path = DEFAULT_MODEL_DIR,
    ) -> None:
        self.kb_path = Path(kb_path)
        self.model_dir = Path(model_dir)
        self.nlp = ClinicalNLPPipeline()

        self.kb_df = pd.read_csv(self.kb_path).fillna("")
        self.disease_info: Dict[str, Dict] = {}
        self.disease_symptoms_map: Dict[str, set] = {}

        for _, row in self.kb_df.iterrows():
            d = str(row["disease"]).strip()
            all_syms = {
                self.nlp.canonicalize(s)
                for s in str(row["all_symptoms"]).split(";")
                if s.strip()
            }
            core_syms = {
                self.nlp.canonicalize(s)
                for s in str(row["core_symptoms"]).split(";")
                if s.strip()
            }
            self.disease_symptoms_map[d] = all_syms
            self.disease_info[d] = {
                "disease": d,
                "core_symptoms": sorted(core_syms),
                "all_symptoms": sorted(all_syms),
                "description": str(row["description"]),
                "supportive_care": str(row["supportive_care"]),
                "adult_dosage": str(row["adult_dosage"]),
                "child_dosage": str(row["child_dosage"]),
                "precautions": str(row["precautions"]),
                "diet": str(row["diet"]),
                "workout": [w.strip() for w in str(row["workout"]).split(",") if w.strip()],
                "severity_score": int(float(row["severity_score"])) if row["severity_score"] != "" else 5,
                "recovery_time": str(row["recovery_time"]),
                "emergency_signs": str(row["emergency_signs"]),
                "comorbidities": str(row["comorbidities"]),
                "alternative_therapies": str(row["alternative_therapies"]),
                "diagnostic_tests": str(row["diagnostic_tests"]),
                "contraindications": str(row["contraindications"]),
                "triage_level": str(row["triage_level"]),
            }

        self.ml_ensemble: Optional[ClassicalMLEnsemble] = None
        self.dl_model: Optional[DLClassifierWrapper] = None
        self.featurizer: Optional[StructuredSymptomFeaturizer] = None
        self.metrics: Dict = {}
        self._load_models()

        # Lightweight semantic fallback for colloquial queries with no exact/fuzzy match
        self._syn_phrases = sorted(SYNONYM_MAP.keys())
        self._fallback_vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5))
        self._fallback_mat = self._fallback_vec.fit_transform(self._syn_phrases)

    def _semantic_symptom_fallback(self, text: str, top_k: int = 2) -> List[str]:
        if not text or not text.strip():
            return []
        q = self._fallback_vec.transform([text.lower()])
        sims = cosine_similarity(q, self._fallback_mat)[0]
        top_idx = np.argsort(sims)[::-1][:top_k]
        recovered = []
        for idx in top_idx:
            if sims[idx] >= 0.36:
                canon = SYNONYM_MAP[self._syn_phrases[idx]]
                if canon not in recovered:
                    recovered.append(canon)
        return recovered

    def _load_models(self) -> None:
        ml_path = self.model_dir / "classical_ml_ensemble.joblib"
        dl_pt_path = self.model_dir / "clinical_attention_net.pt"
        dl_npz_path = self.model_dir / "clinical_attention_weights.npz"
        metrics_path = self.model_dir / "metrics.json"

        if ml_path.exists():
            self.ml_ensemble = ClassicalMLEnsemble.load(self.model_dir)
            self.featurizer = self.ml_ensemble.featurizer
        if dl_pt_path.exists() or dl_npz_path.exists():
            self.dl_model = DLClassifierWrapper.load(self.model_dir)
            if self.featurizer is None:
                self.featurizer = StructuredSymptomFeaturizer(self.dl_model.symptom_names)
        if metrics_path.exists():
            self.metrics = json.loads(metrics_path.read_text(encoding="utf-8"))

    @property
    def is_ready(self) -> bool:
        return self.ml_ensemble is not None and self.dl_model is not None

    def available_symptoms(self) -> List[str]:
        all_s = set()
        for syms in self.disease_symptoms_map.values():
            all_s.update(syms)
        return sorted(all_s)

    def _detect_red_flags(
        self, pos_syms: List[str], sev_mods: List[str], top_disease: str
    ) -> Tuple[str, List[str]]:
        """Evaluate clinical red-flag emergencies regardless of ML/DL rank."""
        pos_set = set(pos_syms)
        sev_set = set(sev_mods)
        alerts: List[str] = []
        urgency = "routine"

        # Cardiac / Acute Coronary red flag
        if "chest pain" in pos_set and (
            {"shortness of breath", "sweating", "dizziness", "nausea", "vomiting"} & pos_set
            or {"severe", "crushing", "intense", "sudden"} & sev_set
        ):
            urgency = "emergency"
            alerts.append(
                "🚨 EMERGENCY RED FLAG: Chest pain with shortness of breath, sweating, or dizziness may indicate a cardiac emergency. Call emergency services (911/112) immediately."
            )

        # Stroke / Neurological red flag
        if "weakness of one body side" in pos_set or "altered sensorium" in pos_set:
            urgency = "emergency"
            alerts.append(
                "🚨 EMERGENCY RED FLAG: One-sided weakness or sudden confusion/altered sensorium requires immediate stroke/neurological emergency care."
            )

        # Meningeal / Severe febrile neurological sign
        if {"high fever", "stiff neck", "headache"}.issubset(pos_set) or (
            "fever" in pos_set and "stiff neck" in pos_set and "photophobia" in pos_set
        ):
            urgency = "emergency"
            alerts.append(
                "🚨 EMERGENCY RED FLAG: Fever with stiff neck and severe headache/light sensitivity warrants immediate emergency evaluation."
            )

        # Respiratory distress
        if "shortness of breath" in pos_set and (
            {"wheezing", "chest tightness", "high fever"} & pos_set
            or {"severe", "intense", "extreme"} & sev_set
        ):
            if urgency != "emergency":
                urgency = "urgent"
            alerts.append(
                "⚠️ URGENT RESPIRATORY ALERT: Breathing difficulty combined with wheezing, chest tightness, or high fever requires prompt medical evaluation."
            )

        # GI bleeding / Severe dehydration
        if "bloody stool" in pos_set and ({"dizziness", "lightheadedness"} & pos_set or "severe" in sev_set):
            urgency = "emergency"
            alerts.append(
                "🚨 EMERGENCY RED FLAG: Bloody stool with dizziness/lightheadedness requires urgent evaluation for GI bleeding."
            )

        # Hepatic / Jaundice warning
        if {"yellowish skin", "yellowing of eyes"} & pos_set:
            if urgency == "routine":
                urgency = "urgent"
            alerts.append(
                "⚠️ PROMPT CARE RECOMMENDED: Yellowing of the skin or eyes (jaundice) requires prompt medical evaluation and liver function testing."
            )

        # Condition-level escalation
        if not alerts:
            info = self.disease_info.get(top_disease, {})
            triage = info.get("triage_level", "routine")
            sev_score = info.get("severity_score", 5)
            d_syms = self.disease_symptoms_map.get(top_disease, set())
            matched_count = len(pos_set & d_syms)
            if (triage == "emergency" or sev_score >= 9) and matched_count >= 2:
                urgency = "emergency"
                alerts.append(
                    f"🚨 EMERGENCY WARNING: Your symptom combination overlaps with {top_disease}. Seek immediate emergency care."
                )
            elif "shortness of breath" in pos_set:
                urgency = "urgent"
                alerts.append(
                    "⚠️ PROMPT CARE RECOMMENDED: Breathing difficulty should be evaluated promptly by a healthcare professional (seek emergency care if severe or paired with chest pain)."
                )
            elif triage == "urgent" or sev_score >= 7:
                urgency = "urgent"
                alerts.append(
                    f"⚠️ PROMPT CARE RECOMMENDED: {top_disease} (Severity {sev_score}/10) should be evaluated promptly by a clinician."
                )
            elif triage == "soon":
                urgency = "soon"

        return urgency, alerts

    def _compute_clarifying_questions(
        self,
        top_diseases: List[str],
        mentioned_pos: set,
        mentioned_neg: set,
        max_questions: int = 4,
    ) -> List[str]:
        """Select high-discrimination symptoms that separate Top-1 from Top-2/Top-3."""
        if len(top_diseases) < 2:
            return []
        already = mentioned_pos | mentioned_neg
        candidate_scores: Dict[str, float] = {}
        n_cands = len(top_diseases)

        all_cand_syms = set()
        for d in top_diseases:
            all_cand_syms.update(self.disease_symptoms_map.get(d, set()))

        for sym in all_cand_syms:
            if sym in already:
                continue
            presence = [1 if sym in self.disease_symptoms_map.get(d, set()) else 0 for d in top_diseases]
            count = sum(presence)
            # Highest information gain when present in some (especially top-1 vs top-2) but not all
            if 0 < count < n_cands:
                # Favor symptoms that separate top-1 and top-2
                sep_bonus = 1.5 if presence[0] != presence[1] else 1.0
                candidate_scores[sym] = sep_bonus * (1.0 - abs(count / n_cands - 0.5))

        ranked = sorted(candidate_scores.items(), key=lambda x: x[1], reverse=True)
        return [sym for sym, _ in ranked[:max_questions]]

    def _evaluate_safety_guardrails(
        self, info: Dict, user_profile: Dict
    ) -> Tuple[List[str], bool]:
        """Check age group, drug-class allergy cross-reactivity, comorbidities, and past meds."""
        warnings: List[str] = []
        history_match = False

        age = int(user_profile.get("age", 30) or 30)
        allergies_raw = str(user_profile.get("allergies", "") or "").lower()
        conditions_raw = str(user_profile.get("medical_conditions", "") or "").lower()
        past_meds_raw = str(user_profile.get("past_medications", "") or "").lower()

        dosage_text = info["child_dosage"] if age < 18 else info["adult_dosage"]
        dosage_lower = dosage_text.lower()
        contra_lower = info["contraindications"].lower()
        comorb_lower = info["comorbidities"].lower()

        # 1. Allergy & Cross-Reactivity Check
        if allergies_raw.strip():
            user_allergy_tokens = [a.strip() for a in allergies_raw.split(",") if a.strip()]
            for allergy in user_allergy_tokens:
                related_drugs = ALLERGY_CROSS_REACTIVITY.get(allergy, [allergy])
                if any(drug in dosage_lower or drug in contra_lower for drug in related_drugs):
                    warnings.append(
                        f"⚠️ ALLERGY CONTRAINDICATION: You reported '{allergy}' allergy, which may conflict with standard therapy ({dosage_text}). Discuss safe alternatives: {info['alternative_therapies']}."
                    )

        # 2. Comorbidity & Condition Check
        if conditions_raw.strip():
            user_conds = [c.strip() for c in conditions_raw.split(",") if c.strip()]
            disease_lower = info["disease"].lower()
            for cond in user_conds:
                if cond in disease_lower or disease_lower in cond:
                    history_match = True
                    warnings.append(
                        f"🩺 MEDICAL HISTORY MATCH: Matches your recorded condition '{cond}'. Share this flare-up with your physician."
                    )
                if cond in contra_lower:
                    warnings.append(
                        f"⚠️ CONTRAINDICATION ALERT: Your condition '{cond}' is listed as a precaution/contraindication ({info['contraindications']}). Do not self-medicate without medical review."
                    )
                elif cond in comorb_lower:
                    warnings.append(
                        f"ℹ️ COMORBIDITY RISK: '{cond}' increases complication risk with {info['disease']}."
                    )

        # 3. Past Medications Awareness
        if past_meds_raw.strip() and info["disease"] == "Drug Reaction":
            warnings.append(
                f"💊 MEDICATION REVIEW: Possible adverse drug reaction — review recent medications ({user_profile.get('past_medications')}) with a clinician before stopping critical drugs."
            )

        if age < 18:
            warnings.append("👶 PEDIATRIC GUIDANCE (<18 yrs): Pediatric dosing & evaluation require physician/pharmacist confirmation.")
        elif age >= 65:
            warnings.append("👵 SENIOR GUIDANCE (65+ yrs): Monitor renal/cardiac interactions closely with a clinician.")

        return warnings, history_match

    def predict(
        self,
        user_input: str,
        user_profile: Optional[Dict] = None,
        confirmed_symptoms: Optional[List[str]] = None,
        denied_symptoms: Optional[List[str]] = None,
    ) -> Tuple[Dict, bool]:
        if not self.is_ready:
            return {"message": "ML/DL models are not trained yet. Run train_models.py."}, False

        user_profile = user_profile or {"age": 30, "allergies": "", "medical_conditions": "", "past_medications": ""}
        nlp_res = self.nlp.extract(user_input)

        # Merge interactive follow-up answers if provided
        pos_syms = list(nlp_res.positive_symptoms)
        neg_syms = list(nlp_res.negated_symptoms)
        for s in confirmed_symptoms or []:
            cs = self.nlp.canonicalize(s)
            if cs in neg_syms:
                neg_syms.remove(cs)
            if cs not in pos_syms:
                pos_syms.append(cs)
        for s in denied_symptoms or []:
            cs = self.nlp.canonicalize(s)
            if cs in pos_syms:
                pos_syms.remove(cs)
            if cs not in neg_syms:
                neg_syms.append(cs)

        if not pos_syms and not neg_syms:
            pos_syms = self._semantic_symptom_fallback(user_input)

        if not pos_syms:
            if neg_syms:
                return {
                    "message": f"You mentioned symptoms you don't have ({', '.join(neg_syms)}). Please tell us what symptoms you ARE currently feeling.",
                    "nlp": nlp_res.to_dict(),
                }, False
            return {
                "message": "We couldn't quite match that description yet. Try everyday terms like 'heavy breathing', 'fever and cough', or tap a symptom below.",
                "nlp": nlp_res.to_dict(),
            }, False

        # Rebuild normalized text including any interactive follow-ups
        norm_parts = list(pos_syms) + [f"not_{s.replace(' ', '_')}" for s in neg_syms]
        if nlp_res.severity_modifiers:
            norm_parts.extend(nlp_res.severity_modifiers)
        norm_text = " , ".join(norm_parts)

        # 1. Structured feature vector
        struct_mat = self.featurizer.transform_pairs([pos_syms], [neg_syms])

        # 2. Classical ML Ensemble probabilities
        ml_out = self.ml_ensemble.predict_component_probs([norm_text], [pos_syms], [neg_syms])
        ml_probs = ml_out["ensemble"][0]
        lr_probs = ml_out["logreg"][0]
        svm_probs = ml_out["svm"][0]
        rf_probs = ml_out["rf"][0]

        # 3. PyTorch DL (ClinicalAttentionNet) calibrated probabilities + explainability
        dl_explain = self.dl_model.predict_with_explanation(norm_text, struct_mat[0], top_k=5)
        dl_probs = dl_explain["probs"]

        # Ensure class alignment (both trained on sorted canonical diseases)
        classes = [str(c) for c in self.ml_ensemble.classes]
        assert classes == [str(c) for c in self.dl_model.classes], "ML and DL class lists must match"

        # 4. Hybrid Stacking (45% Classical ML Ensemble + 55% PyTorch DL) + Clinical Negation Consistency
        raw_hybrid = 0.45 * ml_probs + 0.55 * dl_probs
        # Temper overconfident spikes when user only provided 1 symptom
        if len(pos_syms) == 1:
            raw_hybrid = np.power(np.clip(raw_hybrid, 1e-8, 1.0), 0.55)
            raw_hybrid = raw_hybrid / float(raw_hybrid.sum())

        adjusted = raw_hybrid.copy()
        pos_set = set(pos_syms)
        neg_set = set(neg_syms)

        for idx, disease in enumerate(classes):
            d_syms = self.disease_symptoms_map.get(disease, set())
            if not d_syms:
                continue
            overlap = len(pos_set & d_syms)
            neg_conflict = len(neg_set & d_syms)
            # Balance query recall & disease symptom coverage fairly
            recall_q = overlap / max(1, len(pos_set))
            recall_d = overlap / max(1, len(d_syms))
            coverage_factor = 0.65 + 0.25 * recall_q + 0.15 * recall_d
            neg_penalty = 0.60 ** neg_conflict
            adjusted[idx] *= coverage_factor * neg_penalty

        total = float(adjusted.sum())
        hybrid_probs = adjusted / total if total > 0 else raw_hybrid

        top_indices = np.argsort(hybrid_probs)[::-1][:3]
        top_diseases = [str(classes[i]) for i in top_indices]
        best_idx = int(top_indices[0])
        best_disease = top_diseases[0]
        best_prob = round(float(hybrid_probs[best_idx]) * 100.0, 2)

        # Low-confidence / ambiguous warning check
        confidence_note = None
        if len(pos_syms) == 1:
            confidence_note = (
                f"You shared 1 symptom ({pos_syms[0]}), which can match multiple conditions. Answer the quick check questions below to narrow down your result."
            )
        elif best_prob < 30.0:
            confidence_note = (
                "Several conditions look close right now. Answer the quick follow-up questions below to help narrow it down."
            )

        # Build Top-3 Differential Diagnosis with per-model breakdown
        differential = []
        for idx in top_indices:
            d_name = classes[idx]
            d_info = self.disease_info[d_name]
            d_syms = self.disease_symptoms_map.get(d_name, set())
            matched = sorted(pos_set & d_syms)
            contradicted = sorted(neg_set & d_syms)
            differential.append({
                "disease": d_name,
                "hybrid_probability": round(float(hybrid_probs[idx]) * 100.0, 2),
                "dl_probability": round(float(dl_probs[idx]) * 100.0, 2),
                "ml_probability": round(float(ml_probs[idx]) * 100.0, 2),
                "logreg_probability": round(float(lr_probs[idx]) * 100.0, 2),
                "svm_probability": round(float(svm_probs[idx]) * 100.0, 2),
                "rf_probability": round(float(rf_probs[idx]) * 100.0, 2),
                "matched_symptoms": matched,
                "contradicted_symptoms": contradicted,
                "severity": d_info["severity_score"],
                "triage_level": d_info["triage_level"],
                "description": d_info["description"],
            })

        best_info = self.disease_info[best_disease]
        urgency, emergency_alerts = self._detect_red_flags(pos_syms, nlp_res.severity_modifiers, best_disease)
        safety_warnings, history_match = self._evaluate_safety_guardrails(best_info, user_profile)
        clarifying = self._compute_clarifying_questions(top_diseases, pos_set, neg_set)

        age = int(user_profile.get("age", 30) or 30)
        raw_dosage = best_info["child_dosage"] if age < 18 else best_info["adult_dosage"]
        dosage_guide = _humanize_dosage(raw_dosage)
        if age < 18:
            age_group_label = f"Pediatric Reference (Age {age})"
        elif age >= 65:
            age_group_label = f"Senior Adult Reference (Age {age})"
        else:
            age_group_label = f"Adult Reference (Age {age})"

        recommendations = list(emergency_alerts) + list(safety_warnings)
        if not recommendations:
            recommendations = [
                f"🩺 Prepare for clinical visit: discuss {best_info['diagnostic_tests'] or 'targeted evaluation'} with a healthcare provider.",
                f"📋 Monitor for warning signs: {best_info['emergency_signs'] or 'worsening symptoms'}.",
            ]

        nlp_dict = nlp_res.to_dict()
        nlp_dict["effective_positive_symptoms"] = pos_syms
        nlp_dict["effective_negated_symptoms"] = neg_syms

        result = {
            "disease": best_disease,
            "probability": best_prob,
            "description": best_info["description"],
            "medicine": best_info["supportive_care"],
            "dosage": dosage_guide,
            "age_group_label": age_group_label,
            "precautions": best_info["precautions"],
            "diet": best_info["diet"],
            "workout": best_info["workout"],
            "severity": best_info["severity_score"],
            "triage_urgency": urgency,
            "emergency_signs": best_info["emergency_signs"],
            "diagnostic_tests": best_info["diagnostic_tests"],
            "recovery_time": best_info["recovery_time"],
            "alternative_therapies": best_info["alternative_therapies"],
            "contraindications": best_info["contraindications"],
            "recommendations": recommendations,
            "medical_history_match": history_match,
            "confidence_note": confidence_note,
            "differential": differential,
            "clarifying_questions": clarifying,
            "nlp": nlp_dict,
            "explainability": {
                "token_attention": dl_explain["token_attention"],
                "symptom_attribution": dl_explain["symptom_attribution"],
                "model_weights": {"classical_ml_ensemble": 0.45, "pytorch_clinical_attention_net": 0.55},
            },
        }
        return result, True
