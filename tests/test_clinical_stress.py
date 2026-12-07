"""
Continuous Clinical Stress-Test Suite:
Tests diverse patient ages (child, teen, adult, senior), messy everyday descriptions,
typos, negations, allergies, medical history contraindications, batch follow-up refinement,
and real SQLite + Google OAuth route verification.
"""

import re
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app import app, db, triage_engine
from models import User


def _extract_csrf(html_bytes: bytes) -> str:
    html = html_bytes.decode("utf-8")
    m = re.search(r'name="csrf_token"[^>]*value="([^"]+)"', html)
    assert m, "CSRF token not found"
    return m.group(1)


class TestContinuousClinicalScenarios(unittest.TestCase):
    def test_diverse_symptoms_and_ages(self):
        scenarios = [
            # (text, profile, expected_in_top3, expected_urgency_in, expected_rec_substr)
            (
                "heavy breating",
                {"age": 28, "allergies": "", "medical_conditions": "", "past_medications": ""},
                ["Asthma", "Heart Attack", "Pneumonia"],
                {"urgent", "emergency"},
                None,
            ),
            (
                "My chest hurts and I am sweating and dizzy",
                {"age": 58, "allergies": "", "medical_conditions": "Hypertension", "past_medications": ""},
                ["Heart Attack"],
                {"emergency"},
                "emergency",
            ),
            (
                "Child has red sores, blister, and yellow crust on skin",
                {"age": 7, "allergies": "", "medical_conditions": "", "past_medications": ""},
                ["Impetigo"],
                {"routine", "soon"},
                "pediatric",
            ),
            (
                "My 6 year old has high fever, sore throat, swollen glands, painful swallowing",
                {"age": 6, "allergies": "Penicillin", "medical_conditions": "", "past_medications": ""},
                ["Strep Throat"],
                {"soon", "urgent"},
                "allergy",
            ),
            (
                "pee burns when i go, frequent urination, cloudy urine",
                {"age": 24, "allergies": "Sulfa", "medical_conditions": "", "past_medications": ""},
                ["Urinary Tract Infection (UTI)"],
                {"soon", "urgent"},
                "allergy",
            ),
            (
                "Always tired, peeing a lot, very thirsty, and blurry vision",
                {"age": 68, "allergies": "", "medical_conditions": "Kidney disease", "past_medications": ""},
                ["Diabetes Mellitus Type 2"],
                {"urgent", "soon"},
                "senior",
            ),
            (
                "yellow skin, dark urine, yellow eyes, vomiting",
                {"age": 42, "allergies": "", "medical_conditions": "", "past_medications": ""},
                ["Hepatitis A", "Hepatitis B", "Hepatitis C", "Hepatitis D", "Chronic Cholestasis", "Jaundice"],
                {"soon", "urgent"},
                None,
            ),
            (
                "room is spinning, dizzy, nausea, vomiting, no fever",
                {"age": 50, "allergies": "", "medical_conditions": "", "past_medications": ""},
                ["(Vertigo) Paroxysmal Positional Vertigo"],
                {"routine", "soon"},
                None,
            ),
            (
                "joint pain, stiffness, swollen joints, knee pain",
                {"age": 66, "allergies": "", "medical_conditions": "Stomach ulcers", "past_medications": ""},
                ["Osteoarthritis", "Arthritis"],
                {"soon", "routine"},
                "contraindication",
            ),
            (
                "sad, hopeless, cant sleep, no energy, loss of interest",
                {"age": 31, "allergies": "", "medical_conditions": "", "past_medications": ""},
                ["Depression"],
                {"urgent", "soon"},
                None,
            ),
            (
                "painful bowel movement, blood in stool, constipation",
                {"age": 38, "allergies": "", "medical_conditions": "", "past_medications": ""},
                ["Dimorphic Hemorrhoids (Piles)"],
                {"routine", "soon", "urgent"},
                None,
            ),
            (
                "heartburn, acidity, stomach hurts after eating, no bloody stool",
                {"age": 40, "allergies": "", "medical_conditions": "", "past_medications": ""},
                ["GERD", "Peptic Ulcer Disease"],
                {"soon", "routine"},
                None,
            ),
            (
                "high fever, chills, sweating, headache, vomiting",
                {"age": 29, "allergies": "", "medical_conditions": "", "past_medications": ""},
                ["Malaria", "Typhoid", "Dengue"],
                {"urgent"},
                None,
            ),
            (
                "wheezing, tight chest, shortness of breath, cough",
                {"age": 14, "allergies": "", "medical_conditions": "Asthma", "past_medications": "Albuterol"},
                ["Asthma"],
                {"urgent"},
                "pediatric",
            ),
            (
                "one-sided weakness, sudden confusion, vomiting, headache",
                {"age": 71, "allergies": "", "medical_conditions": "Hypertension", "past_medications": ""},
                ["Paralysis (Brain Hemorrhage)"],
                {"emergency"},
                "emergency",
            ),
            (
                "itchy skin rash, blister, high fever",
                {"age": 4, "allergies": "", "medical_conditions": "", "past_medications": ""},
                ["Chicken Pox", "Impetigo", "Fungal Infection"],
                {"routine", "soon", "urgent"},
                "pediatric",
            ),
            (
                "anxious, excessive worry, cant sleep, restless",
                {"age": 22, "allergies": "", "medical_conditions": "", "past_medications": ""},
                ["Anxiety"],
                {"soon", "routine", "urgent"},
                None,
            ),
            (
                "blurred vision, dizziness, headache, chest pain",
                {"age": 60, "allergies": "", "medical_conditions": "Pregnancy", "past_medications": ""},
                ["Hypertension", "Heart Attack"],
                {"urgent", "emergency"},
                None,
            ),
            (
                "anterioi peliv tilit",
                {"age": 26, "allergies": "", "medical_conditions": "", "past_medications": ""},
                ["Anterior Pelvic Tilt"],
                {"routine", "soon"},
                None,
            ),
        ]

        for text, prof, expected_top3, expected_urg, expected_rec in scenarios:
            with self.subTest(text=text, age=prof["age"]):
                res, ok = triage_engine.predict(text, prof)
                self.assertTrue(ok, f"Failed to predict for: {text} -> {res}")
                top3_names = [d["disease"] for d in res["differential"]]
                self.assertTrue(
                    any(exp in top3_names for exp in expected_top3),
                    f"Expected one of {expected_top3} in top3 {top3_names} for '{text}'",
                )
                self.assertIn(
                    res["triage_urgency"],
                    expected_urg,
                    f"Unexpected urgency {res['triage_urgency']} for '{text}'",
                )
                if expected_rec:
                    joined = " ".join(res["recommendations"]).lower()
                    self.assertIn(
                        expected_rec,
                        joined,
                        f"Expected '{expected_rec}' in recs {joined} for '{text}'",
                    )

    def test_batch_followup_refinement_narrows_diagnosis(self):
        # 1 symptom ("heavy breathing") -> batch confirm cough + high fever + chest pain -> Pneumonia rises to #1
        res1, ok1 = triage_engine.predict("heavy breathing", {"age": 30, "allergies": ""})
        self.assertTrue(ok1)
        res2, ok2 = triage_engine.predict(
            "heavy breathing",
            {"age": 30, "allergies": ""},
            confirmed_symptoms=["cough", "high fever", "chest pain"],
            denied_symptoms=["family history"],
        )
        self.assertTrue(ok2)
        self.assertIn(res2["disease"], ["Pneumonia", "Heart Attack"])

        # Batch confirm headache + nausea + photophobia + aura, deny fever -> Migraine #1 with higher confidence
        res3, ok3 = triage_engine.predict(
            "headache",
            {"age": 25, "allergies": ""},
            confirmed_symptoms=["nausea", "photophobia", "aura"],
            denied_symptoms=["fever", "cough"],
        )
        self.assertTrue(ok3)
        self.assertEqual(res3["disease"], "Migraine")
        self.assertGreater(res3["probability"], 50.0)

    def test_real_user_registration_and_google_oauth_callback(self):
        app.config["TESTING"] = True
        with app.test_client() as client:
            idx = client.get("/")
            csrf = _extract_csrf(idx.data)

            # 1. Register real user with full_name + email
            uname = "real_test_user_99"
            with app.app_context():
                old = User.query.filter_by(username=uname).first()
                if old:
                    db.session.delete(old)
                    db.session.commit()
                g_old = User.query.filter_by(email="google.patient@example.com").first()
                if g_old:
                    db.session.delete(g_old)
                    db.session.commit()

            reg = client.post(
                "/register",
                data={
                    "full_name": "Priya Test",
                    "email": "priya.test@example.com",
                    "username": uname,
                    "password": "StrongPassword123",
                    "age": "27",
                    "height": "162",
                    "weight": "58",
                    "gender": "female",
                },
                headers={"X-CSRFToken": csrf},
            )
            self.assertEqual(reg.status_code, 200)
            self.assertEqual(reg.get_json()["status"], "success")

            # Sign in using email instead of username
            login_resp = client.post(
                "/login",
                data={"username": "priya.test@example.com", "password": "StrongPassword123"},
                headers={"X-CSRFToken": csrf},
            )
            self.assertEqual(login_resp.status_code, 200)
            self.assertEqual(login_resp.get_json()["status"], "success")

            # Verify real DB persistence
            with app.app_context():
                u = User.query.filter_by(username=uname).first()
                self.assertIsNotNone(u)
                self.assertEqual(u.full_name, "Priya Test")
                self.assertEqual(u.email, "priya.test@example.com")
                self.assertIsNotNone(u.last_login_at)

            client.get("/logout")

            # 2. Simulate Google OAuth 2.0 callback with mocked token exchange & verification
            with patch.dict(
                "os.environ",
                {"GOOGLE_CLIENT_ID": "test-client-id", "GOOGLE_CLIENT_SECRET": "test-secret"},
            ):
                g_start = client.get("/auth/google")
                self.assertEqual(g_start.status_code, 302)
                self.assertIn("accounts.google.com", g_start.location)

                with client.session_transaction() as sess:
                    state = sess["oauth_state"]

                class _FakeTokenResp:
                    def raise_for_status(self):
                        return None

                    def json(self):
                        return {"id_token": "fake.jwt.token"}

                with patch("app.http_requests.post", return_value=_FakeTokenResp()), patch(
                    "app.google_id_token.verify_oauth2_token",
                    return_value={
                        "sub": "google-sub-12345",
                        "email": "google.patient@example.com",
                        "name": "Google Patient",
                        "picture": "https://example.com/avatar.png",
                    },
                ):
                    cb = client.get(f"/auth/google/callback?code=abc123&state={state}")
                    self.assertEqual(cb.status_code, 302)
                    self.assertIn("/dashboard", cb.location)

                with app.app_context():
                    gu = User.query.filter_by(google_sub="google-sub-12345").first()
                    self.assertIsNotNone(gu)
                    self.assertEqual(gu.auth_provider, "google")
                    self.assertEqual(gu.email, "google.patient@example.com")
                    self.assertEqual(gu.full_name, "Google Patient")
                    self.assertFalse(gu.profile_completed)

                    # Clean up test accounts
                    for tu in (
                        User.query.filter_by(username=uname).first(),
                        User.query.filter_by(google_sub="google-sub-12345").first(),
                    ):
                        if tu:
                            db.session.delete(tu)
                    db.session.commit()


if __name__ == "__main__":
    unittest.main(verbosity=2)
