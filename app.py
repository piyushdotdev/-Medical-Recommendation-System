"""
MediTrack — Personal Health & Symptom Triage Web Application
Combines Clinical NLP (spaCy + NegEx + Fuzzy Ontology), Classical ML Ensemble,
and PyTorch ClinicalAttentionNet with Real Local + Google OAuth 2.0 Authentication.
"""

from datetime import datetime, timezone
from functools import wraps
import json
import logging
import os
from pathlib import Path
import secrets
import threading
from urllib.parse import urlencode

from dotenv import load_dotenv
from flask import Flask, flash, jsonify, redirect, render_template, request, session, url_for
from flask_migrate import Migrate
from flask_wtf.csrf import CSRFProtect
from google.auth.transport import requests as google_requests
from google.oauth2 import id_token as google_id_token
import pandas as pd
import requests as http_requests
from werkzeug.middleware.proxy_fix import ProxyFix

from forms import MedicalHistoryForm, ProfileUpdateForm, RegistrationForm
from ml_engine.nlp_pipeline import CANONICAL_SYMPTOMS
from models import Feedback, TriageHistory, User, db


BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def _load_or_create_secret(instance_path: str) -> str:
    env_key = os.environ.get("SECRET_KEY")
    if env_key:
        return env_key
    secret_file = Path(instance_path) / ".secret_key"
    secret_file.parent.mkdir(parents=True, exist_ok=True)
    if secret_file.exists():
        val = secret_file.read_text(encoding="utf-8").strip()
        if len(val) >= 32:
            return val
    generated = secrets.token_hex(32)
    try:
        secret_file.write_text(generated, encoding="utf-8")
    except OSError:
        pass
    return generated


app = Flask(__name__)
app.wsgi_app = ProxyFix(app.wsgi_app, x_for=1, x_proto=1, x_host=1)
try:
    os.makedirs(app.instance_path, exist_ok=True)
except OSError:
    pass

data_dir = os.environ.get("DATA_DIR") or app.instance_path
try:
    os.makedirs(data_dir, exist_ok=True)
except OSError:
    data_dir = "/tmp/meditrack_data"
    os.makedirs(data_dir, exist_ok=True)

app.secret_key = _load_or_create_secret(data_dir)
app.config["SQLALCHEMY_DATABASE_URI"] = "sqlite:///" + os.path.join(data_dir, "users.db")
app.config["SQLALCHEMY_TRACK_MODIFICATIONS"] = False
app.config["WTF_CSRF_SECRET_KEY"] = os.environ.get("CSRF_SECRET") or app.secret_key
app.config["PERMANENT_SESSION_LIFETIME"] = 3600
app.config["SESSION_COOKIE_HTTPONLY"] = True
app.config["SESSION_COOKIE_SAMESITE"] = "Lax"

db.init_app(app)
migrate = Migrate(app, db)
csrf = CSRFProtect(app)

class _LazyTriageEngine:
    """Delays heavy torch/sklearn model loading until first inference or background warmup."""

    def __init__(self) -> None:
        self._engine = None
        self._lock = threading.Lock()
        self._metrics_cache = None
        self._symptoms_cache = None

    def _get(self):
        if self._engine is None:
            with self._lock:
                if self._engine is None:
                    from ml_engine.triage_engine import ClinicalTriageEngine
                    self._engine = ClinicalTriageEngine()
        return self._engine

    @property
    def is_ready(self) -> bool:
        return self._engine is not None and self._engine.is_ready

    @property
    def disease_info(self):
        return self._get().disease_info

    @property
    def metrics(self) -> dict:
        if self._engine is not None:
            return self._engine.metrics
        if self._metrics_cache is None:
            mp = BASE_DIR / "model" / "metrics.json"
            self._metrics_cache = json.loads(mp.read_text(encoding="utf-8")) if mp.exists() else {}
        return self._metrics_cache

    def available_symptoms(self) -> list:
        if self._engine is not None:
            return self._engine.available_symptoms()
        if self._symptoms_cache is None:
            kb = BASE_DIR / "data" / "clinical_knowledge_base.csv"
            if kb.exists():
                df = pd.read_csv(kb).fillna("")
                s_set = set(CANONICAL_SYMPTOMS)
                for row_s in df["all_symptoms"]:
                    for item in str(row_s).split(";"):
                        val = " ".join(item.strip().lower().replace("_", " ").split())
                        if val:
                            s_set.add(val)
                self._symptoms_cache = sorted(s_set)
            else:
                self._symptoms_cache = list(CANONICAL_SYMPTOMS)
        return self._symptoms_cache

    def predict(self, *args, **kwargs):
        return self._get().predict(*args, **kwargs)


triage_engine = _LazyTriageEngine()


def start_background_warmup() -> None:
    t = threading.Thread(target=triage_engine._get, daemon=True)
    t.start()


def _google_creds():
    cid = (os.environ.get("GOOGLE_CLIENT_ID") or "").strip()
    csec = (os.environ.get("GOOGLE_CLIENT_SECRET") or "").strip()
    return cid, csec


def google_oauth_enabled() -> bool:
    cid, csec = _google_creds()
    return bool(cid and csec)


def _google_redirect_uri() -> str:
    uri = url_for("google_callback", _external=True)
    if request.host.endswith(".embarko.app") and uri.startswith("http://"):
        uri = "https://" + uri[len("http://"):]
    return uri


def _ensure_schema() -> None:
    try:
        with app.app_context():
            db.create_all()
            conn = db.engine.raw_connection()
            try:
                cols = {row[1] for row in conn.execute("PRAGMA table_info(user)").fetchall()}
                alter_statements = [
                    ("email", "ALTER TABLE user ADD COLUMN email VARCHAR(255)"),
                    ("full_name", "ALTER TABLE user ADD COLUMN full_name VARCHAR(150) DEFAULT ''"),
                    ("avatar_url", "ALTER TABLE user ADD COLUMN avatar_url VARCHAR(500) DEFAULT ''"),
                    ("auth_provider", "ALTER TABLE user ADD COLUMN auth_provider VARCHAR(32) DEFAULT 'local'"),
                    ("google_sub", "ALTER TABLE user ADD COLUMN google_sub VARCHAR(255)"),
                    ("profile_completed", "ALTER TABLE user ADD COLUMN profile_completed BOOLEAN DEFAULT 1"),
                    ("created_at", "ALTER TABLE user ADD COLUMN created_at DATETIME"),
                    ("last_login_at", "ALTER TABLE user ADD COLUMN last_login_at DATETIME"),
                ]
                for col_name, stmt in alter_statements:
                    if col_name not in cols:
                        conn.execute(stmt)
                conn.execute("CREATE UNIQUE INDEX IF NOT EXISTS ix_user_email ON user(email)")
                conn.execute("CREATE UNIQUE INDEX IF NOT EXISTS ix_user_google_sub ON user(google_sub)")
                conn.commit()
            finally:
                conn.close()
    except Exception as exc:
        logger.error("Schema initialization warning: %s", exc, exc_info=True)


_ensure_schema()


def login_required(f):
    @wraps(f)
    def decorated(*args, **kwargs):
        if "user_id" not in session:
            if request.is_json or request.headers.get("X-Requested-With") == "XMLHttpRequest":
                return jsonify({"status": "error", "message": "Authentication required"}), 401
            flash("Please sign in to access your health dashboard.", "warning")
            return redirect(url_for("index"))
        return f(*args, **kwargs)

    return decorated


@app.route("/")
def index():
    if "user_id" in session and db.session.get(User, session["user_id"]):
        return redirect(url_for("dashboard"))
    return render_template("index.html", google_enabled=google_oauth_enabled())


@app.route("/health")
def health():
    artifacts_present = (
        (
            (BASE_DIR / "model" / "clinical_attention_net.pt").exists()
            or (BASE_DIR / "model" / "clinical_attention_weights.npz").exists()
        )
        and (BASE_DIR / "model" / "classical_ml_ensemble.joblib").exists()
    )
    return jsonify({
        "status": "ok",
        "models_ready": triage_engine.is_ready or artifacts_present,
        "models_loaded": triage_engine.is_ready,
        "conditions_count": triage_engine.metrics.get("dataset", {}).get("canonical_conditions", 49),
        "google_oauth_configured": google_oauth_enabled(),
    })


@app.route("/auth/google")
def google_login():
    cid, _ = _google_creds()
    if not google_oauth_enabled():
        flash(
            "Google Sign-In is ready once GOOGLE_CLIENT_ID and GOOGLE_CLIENT_SECRET are added to your .env file (see .env.example).",
            "info",
        )
        return redirect(url_for("index"))

    state = secrets.token_urlsafe(24)
    session["oauth_state"] = state
    redirect_uri = _google_redirect_uri()
    params = {
        "client_id": cid,
        "redirect_uri": redirect_uri,
        "response_type": "code",
        "scope": "openid email profile",
        "state": state,
        "prompt": "select_account",
        "access_type": "online",
    }
    return redirect("https://accounts.google.com/o/oauth2/v2/auth?" + urlencode(params))


@app.route("/auth/google/callback")
def google_callback():
    cid, csec = _google_creds()
    if not google_oauth_enabled():
        flash("Google OAuth is not configured.", "warning")
        return redirect(url_for("index"))

    expected_state = session.pop("oauth_state", None)
    returned_state = request.args.get("state")
    if not expected_state or not returned_state or not secrets.compare_digest(expected_state, returned_state):
        flash("Invalid OAuth state. Please try signing in with Google again.", "danger")
        return redirect(url_for("index"))

    if request.args.get("error"):
        flash(f"Google sign-in was cancelled or denied ({request.args.get('error')}).", "warning")
        return redirect(url_for("index"))

    code = request.args.get("code")
    if not code:
        flash("Missing authorization code from Google.", "danger")
        return redirect(url_for("index"))

    try:
        token_resp = http_requests.post(
            "https://oauth2.googleapis.com/token",
            data={
                "code": code,
                "client_id": cid,
                "client_secret": csec,
                "redirect_uri": _google_redirect_uri(),
                "grant_type": "authorization_code",
            },
            timeout=10,
        )
        token_resp.raise_for_status()
        tokens = token_resp.json()
        raw_id_token = tokens.get("id_token")
        if not raw_id_token:
            flash("Google did not return an ID token.", "danger")
            return redirect(url_for("index"))

        id_info = google_id_token.verify_oauth2_token(
            raw_id_token, google_requests.Request(), cid
        )
        sub = id_info["sub"]
        email = (id_info.get("email") or "").strip().lower()
        name = (id_info.get("name") or email.split("@")[0] or "User").strip()
        picture = (id_info.get("picture") or "").strip()

        user = User.query.filter_by(google_sub=sub).first()
        if not user and email:
            user = User.query.filter_by(email=email).first()

        if not user:
            base_uname = (email.split("@")[0] if email else name).lower().replace(" ", "_")[:36] or "user"
            uname = base_uname
            suffix = 1
            while User.query.filter_by(username=uname).first():
                uname = f"{base_uname}_{suffix}"
                suffix += 1
            user = User(
                username=uname,
                email=email or None,
                full_name=name,
                avatar_url=picture,
                auth_provider="google",
                google_sub=sub,
                profile_completed=False,
                age=25,
                gender="other",
            )
            user.set_password(secrets.token_urlsafe(24))
            db.session.add(user)
        else:
            user.google_sub = sub
            user.auth_provider = "google"
            if name:
                user.full_name = name
            if picture:
                user.avatar_url = picture
            if email and not user.email:
                user.email = email

        user.last_login_at = datetime.now(timezone.utc)
        db.session.commit()

        session["user_id"] = user.id
        session.permanent = True
        if not user.profile_completed:
            flash("Welcome! Please confirm your age and allergies in My Health Profile for personalized safety checks.", "info")
        return redirect(url_for("dashboard"))
    except Exception as exc:
        db.session.rollback()
        logger.error("Google OAuth callback error: %s", exc, exc_info=True)
        flash("Could not complete Google sign-in. Please try again.", "danger")
        return redirect(url_for("index"))


@app.route("/login", methods=["POST"])
def login():
    identifier = (request.form.get("username") or "").strip()
    password = request.form.get("password") or ""

    if not identifier or not password:
        return jsonify({"status": "error", "message": "Username/email and password are required."}), 400

    user = User.query.filter(
        (User.username == identifier) | (User.email == identifier.lower())
    ).first()
    if not user or not user.check_password(password):
        return jsonify({"status": "error", "message": "Invalid credentials."}), 401

    user.last_login_at = datetime.now(timezone.utc)
    db.session.commit()
    session["user_id"] = user.id
    session.permanent = True
    return jsonify({"status": "success", "redirect": url_for("dashboard")})


@app.route("/demo_login", methods=["POST"])
def demo_login():
    """Creates/logs into a sample patient profile for 1-click evaluation."""
    demo_user = User.query.filter_by(username="demo_patient").first()
    if not demo_user:
        demo_user = User(
            username="demo_patient",
            full_name="Alex Rivera (Demo)",
            email="demo@meditrack.local",
            auth_provider="local",
            profile_completed=True,
            age=34,
            gender="female",
            weight=64.0,
            height=165.0,
            allergies="Penicillin",
            medical_conditions="Asthma",
            past_medications="Albuterol inhaler",
        )
        demo_user.set_password(secrets.token_urlsafe(16))
        db.session.add(demo_user)
    demo_user.last_login_at = datetime.now(timezone.utc)
    db.session.commit()

    session["user_id"] = demo_user.id
    session.permanent = True
    return jsonify({"status": "success", "redirect": url_for("dashboard")})


@app.route("/register", methods=["POST"])
def register():
    form = RegistrationForm(request.form)
    if not form.validate():
        errors = {field: errs[0] for field, errs in form.errors.items()}
        first_msg = next(iter(errors.values()), "Please check your registration details.")
        return jsonify({"status": "error", "message": first_msg, "errors": errors}), 400

    username = form.username.data.strip()
    email = (form.email.data or "").strip().lower() or None
    full_name = (form.full_name.data or "").strip()

    if User.query.filter_by(username=username).first():
        return jsonify({"status": "error", "message": "Username already exists."}), 400
    if email and User.query.filter_by(email=email).first():
        return jsonify({"status": "error", "message": "An account with this email already exists."}), 400

    try:
        user = User(
            username=username,
            email=email,
            full_name=full_name or username,
            auth_provider="local",
            profile_completed=True,
            age=form.age.data,
            height=form.height.data or 170.0,
            weight=form.weight.data or 70.0,
            gender=form.gender.data,
            allergies="",
            medical_conditions="",
            past_medications="",
        )
        user.set_password(form.password.data)
        db.session.add(user)
        db.session.commit()
        return jsonify({"status": "success", "message": "Account created! You can now sign in."})
    except Exception as exc:
        db.session.rollback()
        logger.error("Registration failed: %s", exc)
        return jsonify({"status": "error", "message": "Registration failed. Please try again."}), 500


@app.route("/logout")
def logout():
    session.clear()
    flash("You have been signed out safely.", "success")
    return redirect(url_for("index"))


@app.route("/dashboard")
@login_required
def dashboard():
    user = db.session.get(User, session["user_id"])
    if not user:
        session.clear()
        flash("Session expired. Please sign in again.", "warning")
        return redirect(url_for("index"))

    recent_history = (
        TriageHistory.query.filter_by(user_id=user.id)
        .order_by(TriageHistory.created_at.desc())
        .limit(15)
        .all()
    )
    return render_template(
        "dashboard.html",
        user=user,
        symptoms=triage_engine.available_symptoms(),
        metrics=triage_engine.metrics,
        history=recent_history,
    )


@app.route("/predict", methods=["POST"])
@login_required
def predict():
    try:
        user = db.session.get(User, session["user_id"])
        if not user:
            return jsonify({"status": "error", "message": "Session expired."}), 401

        if request.is_json:
            payload = request.get_json(silent=True) or {}
            symptoms = str(payload.get("symptoms", "")).strip()
            confirmed = payload.get("confirmed_symptoms") or []
            denied = payload.get("denied_symptoms") or []
        else:
            symptoms = (request.form.get("symptoms") or "").strip()
            confirmed = request.form.getlist("confirmed_symptoms")
            denied = request.form.getlist("denied_symptoms")

        if not symptoms:
            return jsonify({"status": "error", "message": "Please describe your symptoms."}), 400

        user_profile = {
            "age": user.age,
            "allergies": user.allergies or "",
            "medical_conditions": user.medical_conditions or "",
            "past_medications": user.past_medications or "",
        }

        result, success = triage_engine.predict(
            symptoms,
            user_profile=user_profile,
            confirmed_symptoms=confirmed,
            denied_symptoms=denied,
        )

        if not success:
            return jsonify({
                "status": "info",
                "message": result.get("message", "No strong matches found."),
                "nlp": result.get("nlp"),
                "data": None,
            })

        entry = TriageHistory(
            user_id=user.id,
            symptoms_input=symptoms[:1000],
            positive_symptoms=", ".join(result["nlp"]["effective_positive_symptoms"]),
            negated_symptoms=", ".join(result["nlp"]["effective_negated_symptoms"]),
            predicted_disease=result["disease"],
            probability=float(result["probability"]),
            triage_urgency=result["triage_urgency"],
            severity=int(result["severity"]),
            differential_json=json.dumps(result["differential"]),
        )
        db.session.add(entry)
        db.session.commit()

        result["history_id"] = entry.id
        return jsonify({"status": "success", "data": result})

    except Exception as exc:
        db.session.rollback()
        logger.error("Prediction error: %s", exc, exc_info=True)
        return jsonify({
            "status": "error",
            "message": "Unable to complete symptom check right now. Please try again.",
        }), 500


@app.route("/api/symptoms")
@login_required
def api_symptoms():
    return jsonify({"symptoms": triage_engine.available_symptoms()})


@app.route("/api/metrics")
@login_required
def api_metrics():
    return jsonify(triage_engine.metrics)


@app.route("/api/history")
@login_required
def api_history():
    rows = (
        TriageHistory.query.filter_by(user_id=session["user_id"])
        .order_by(TriageHistory.created_at.desc())
        .limit(20)
        .all()
    )
    return jsonify({
        "history": [
            {
                "id": r.id,
                "symptoms_input": r.symptoms_input,
                "positive_symptoms": r.positive_symptoms,
                "negated_symptoms": r.negated_symptoms,
                "predicted_disease": r.predicted_disease,
                "probability": r.probability,
                "triage_urgency": r.triage_urgency,
                "severity": r.severity,
                "created_at": r.created_at.strftime("%Y-%m-%d %H:%M UTC") if r.created_at else "",
            }
            for r in rows
        ]
    })


@app.route("/api/history/<int:entry_id>", methods=["DELETE"])
@login_required
def delete_history(entry_id: int):
    entry = TriageHistory.query.filter_by(id=entry_id, user_id=session["user_id"]).first()
    if not entry:
        return jsonify({"status": "error", "message": "History entry not found."}), 404
    db.session.delete(entry)
    db.session.commit()
    return jsonify({"status": "success"})


@app.route("/update_profile", methods=["POST"])
@login_required
def update_profile():
    user = db.session.get(User, session["user_id"])
    if not user:
        return jsonify({"status": "error", "message": "Session expired."}), 401

    form = ProfileUpdateForm(request.form)
    if not form.validate():
        first_err = next(iter(form.errors.values()))[0]
        return jsonify({"status": "error", "message": first_err}), 400

    try:
        if form.full_name.data is not None and form.full_name.data.strip():
            user.full_name = form.full_name.data.strip()
        if form.email.data is not None and form.email.data.strip():
            new_email = form.email.data.strip().lower()
            existing = User.query.filter(User.email == new_email, User.id != user.id).first()
            if existing:
                return jsonify({"status": "error", "message": "Email already used by another account."}), 400
            user.email = new_email
        user.age = form.age.data
        user.gender = form.gender.data
        if form.height.data is not None:
            user.height = form.height.data
        if form.weight.data is not None:
            user.weight = form.weight.data
        user.profile_completed = True
        db.session.commit()
        return jsonify({"status": "success", "message": "Your profile details have been saved."})
    except Exception as exc:
        db.session.rollback()
        logger.error("Profile update failed: %s", exc)
        return jsonify({"status": "error", "message": "Profile update failed."}), 500


@app.route("/update_medical_info", methods=["POST"])
@login_required
def update_medical_info():
    user = db.session.get(User, session["user_id"])
    if not user:
        return jsonify({"status": "error", "message": "Session expired."}), 401

    form = MedicalHistoryForm(request.form)
    if not form.validate():
        first_err = next(iter(form.errors.values()))[0]
        return jsonify({"status": "error", "message": first_err}), 400

    try:
        user.allergies = (form.allergies.data or "").strip()
        user.medical_conditions = (form.medical_conditions.data or "").strip()
        user.past_medications = (form.past_medications.data or "").strip()
        user.profile_completed = True
        db.session.commit()
        return jsonify({"status": "success", "message": "Your medical safety info has been saved."})
    except Exception as exc:
        db.session.rollback()
        logger.error("Medical info update failed: %s", exc)
        return jsonify({"status": "error", "message": "Medical info update failed."}), 500


@app.route("/feedback", methods=["POST"])
@login_required
def submit_feedback():
    payload = request.get_json(silent=True) or request.form
    try:
        rating = int(payload.get("rating", 0))
    except (TypeError, ValueError):
        rating = 0
    message = str(payload.get("message", "")).strip()

    if rating < 1 or rating > 5:
        return jsonify({"status": "error", "message": "Please select a rating from 1 to 5 stars."}), 400
    if not message:
        return jsonify({"status": "error", "message": "Please enter a feedback message."}), 400

    fb = Feedback(user_id=session["user_id"], rating=rating, message=message[:2000])
    db.session.add(fb)
    db.session.commit()
    return jsonify({"status": "success", "message": "Thank you! Your feedback has been saved."})


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    debug_mode = os.environ.get("FLASK_DEBUG", "0") == "1"
    default_host = "0.0.0.0" if os.environ.get("PORT") else "127.0.0.1"
    host = os.environ.get("HOST", default_host)
    app.run(debug=debug_mode, host=host, port=port, threaded=True)
