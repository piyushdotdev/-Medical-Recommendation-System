"""Comprehensive test suite covering Clinical NLP, ML/DL inference, clinical safety, and Flask routes."""

import re
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app import app, triage_engine
from ml_engine.nlp_pipeline import ClinicalNLPPipeline


def _extract_csrf(html_bytes: bytes) -> str:
    html = html_bytes.decode("utf-8")
    m = re.search(r'name="csrf_token"[^>]*value="([^"]+)"', html)
    assert m, "CSRF token not found in HTML"
    return m.group(1)


class TestMedicalTriageSystem(unittest.TestCase):
    def test_nlp_negation_and_synonyms(self):
        nlp = ClinicalNLPPipeline()
        res = nlp.extract(
            "I have had a throbbing headache, throwing up, and light sensitivity for 3 days, but no fever and without cough"
        )
        self.assertIn("headache", res.positive_symptoms)
        self.assertIn("vomiting", res.positive_symptoms)
        self.assertIn("photophobia", res.positive_symptoms)
        self.assertIn("fever", res.negated_symptoms)
        self.assertIn("cough", res.negated_symptoms)
        self.assertNotIn("fever", res.positive_symptoms)
        self.assertIn("for 3 days", res.durations)

    def test_nlp_typo_correction(self):
        nlp = ClinicalNLPPipeline()
        res = nlp.extract("Experiencing headche and fevr")
        self.assertIn("headache", res.positive_symptoms)
        self.assertIn("fever", res.positive_symptoms)
        self.assertGreaterEqual(len(res.typo_corrections), 1)

        res2 = nlp.extract("heavy breating")
        self.assertIn("shortness of breath", res2.positive_symptoms)
        self.assertGreaterEqual(len(res2.typo_corrections), 1)

        pred, ok = triage_engine.predict("heavy breating", {"age": 30, "allergies": ""})
        self.assertTrue(ok)
        self.assertEqual(pred["triage_urgency"], "urgent")
        self.assertTrue(len(pred["clarifying_questions"]) > 0)

    def test_only_negated_input_rejected_gracefully(self):
        res, ok = triage_engine.predict("no fever, no cough", {"age": 25, "allergies": ""})
        self.assertFalse(ok)
        self.assertIn("don't have", res["message"].lower())

    def test_emergency_red_flag_and_differential(self):
        res, ok = triage_engine.predict(
            "Sudden crushing chest pain, shortness of breath, and cold sweats",
            {"age": 55, "allergies": "", "medical_conditions": "", "past_medications": ""},
        )
        self.assertTrue(ok)
        self.assertEqual(res["triage_urgency"], "emergency")
        self.assertEqual(res["disease"], "Heart Attack")
        self.assertEqual(len(res["differential"]), 3)
        self.assertGreater(len(res["explainability"]["token_attention"]), 0)

    def test_allergy_cross_reactivity_and_impetigo_age_fix(self):
        res, ok = triage_engine.predict(
            "high fever, cough, shortness of breath, chest pain",
            {"age": 34, "allergies": "Penicillin", "medical_conditions": "Asthma", "past_medications": ""},
        )
        self.assertTrue(ok)
        joined_recs = " ".join(res["recommendations"]).lower()
        self.assertIn("allergy", joined_recs)

        imp_info = triage_engine.disease_info["Impetigo"]
        self.assertIn("tid", imp_info["child_dosage"].lower())
        self.assertIn("bid", imp_info["adult_dosage"].lower())

    def test_flask_routes_csrf_and_demo_flow(self):
        app.config["TESTING"] = True
        with app.test_client() as client:
            h = client.get("/health")
            self.assertEqual(h.status_code, 200)
            self.assertTrue(h.get_json()["models_ready"])

            unauth = client.post("/predict", json={"symptoms": "fever"})
            self.assertIn(unauth.status_code, (400, 401))

            idx = client.get("/")
            self.assertEqual(idx.status_code, 200)
            csrf = _extract_csrf(idx.data)

            no_csrf = client.post("/demo_login")
            self.assertEqual(no_csrf.status_code, 400)

            demo = client.post("/demo_login", headers={"X-CSRFToken": csrf})
            self.assertEqual(demo.status_code, 200)
            self.assertEqual(demo.get_json()["status"], "success")

            dash = client.get("/dashboard")
            self.assertEqual(dash.status_code, 200)
            dash_csrf = _extract_csrf(dash.data)

            pred = client.post(
                "/predict",
                json={"symptoms": "headache, nausea, photophobia, no fever"},
                headers={"X-CSRFToken": dash_csrf},
            )
            self.assertEqual(pred.status_code, 200)
            pdata = pred.get_json()
            self.assertEqual(pdata["status"], "success")
            self.assertEqual(pdata["data"]["disease"], "Migraine")
            self.assertIn("fever", pdata["data"]["nlp"]["effective_negated_symptoms"])

            # Interactive follow-up refinement test
            clarify = client.post(
                "/predict",
                json={
                    "symptoms": "headache, nausea",
                    "confirmed_symptoms": ["photophobia", "aura"],
                    "denied_symptoms": ["fever"],
                },
                headers={"X-CSRFToken": dash_csrf},
            )
            self.assertEqual(clarify.status_code, 200)
            self.assertEqual(clarify.get_json()["data"]["disease"], "Migraine")

            hist = client.get("/api/history")
            self.assertEqual(hist.status_code, 200)
            self.assertGreaterEqual(len(hist.get_json()["history"]), 1)

            fb = client.post(
                "/feedback",
                json={"rating": 5, "message": "Great NLP negation detection!"},
                headers={"X-CSRFToken": dash_csrf},
            )
            self.assertEqual(fb.status_code, 200)
            self.assertEqual(fb.get_json()["status"], "success")


if __name__ == "__main__":
    unittest.main(verbosity=2)
