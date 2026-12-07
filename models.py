"""Database models for User profiles (local + Google OAuth), persistent Triage History, and User Feedback."""

from datetime import datetime, timezone
from flask_sqlalchemy import SQLAlchemy
from werkzeug.security import check_password_hash, generate_password_hash

db = SQLAlchemy()


class User(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    username = db.Column(db.String(150), unique=True, nullable=False)
    email = db.Column(db.String(255), unique=True, nullable=True)
    full_name = db.Column(db.String(150), default="")
    avatar_url = db.Column(db.String(500), default="")
    auth_provider = db.Column(db.String(32), default="local")
    google_sub = db.Column(db.String(255), unique=True, nullable=True)
    profile_completed = db.Column(db.Boolean, default=True)
    password = db.Column(db.String(255), nullable=False)
    age = db.Column(db.Integer, nullable=False, default=25)
    gender = db.Column(db.String(50), nullable=True, default="other")
    weight = db.Column(db.Float, nullable=True)
    height = db.Column(db.Float, nullable=True)
    allergies = db.Column(db.String(500), default="")
    medical_conditions = db.Column(db.String(500), default="")
    past_medications = db.Column(db.String(500), default="")
    created_at = db.Column(db.DateTime, default=lambda: datetime.now(timezone.utc))
    last_login_at = db.Column(db.DateTime, nullable=True)

    triage_logs = db.relationship(
        "TriageHistory", backref="user", lazy=True, cascade="all, delete-orphan"
    )
    feedbacks = db.relationship(
        "Feedback", backref="user", lazy=True, cascade="all, delete-orphan"
    )

    def set_password(self, raw_password: str) -> None:
        self.password = generate_password_hash(raw_password)

    def check_password(self, raw_password: str) -> bool:
        return check_password_hash(self.password, raw_password)

    @property
    def display_name(self) -> str:
        return self.full_name.strip() or self.username


class TriageHistory(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    user_id = db.Column(db.Integer, db.ForeignKey("user.id"), nullable=False, index=True)
    symptoms_input = db.Column(db.Text, nullable=False)
    positive_symptoms = db.Column(db.Text, default="")
    negated_symptoms = db.Column(db.Text, default="")
    predicted_disease = db.Column(db.String(200), nullable=False)
    probability = db.Column(db.Float, nullable=False)
    triage_urgency = db.Column(db.String(32), nullable=False, default="routine")
    severity = db.Column(db.Integer, nullable=False, default=5)
    differential_json = db.Column(db.Text, default="[]")
    created_at = db.Column(db.DateTime, default=lambda: datetime.now(timezone.utc))


class Feedback(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    user_id = db.Column(db.Integer, db.ForeignKey("user.id"), nullable=True, index=True)
    rating = db.Column(db.Integer, nullable=False)
    message = db.Column(db.Text, nullable=False)
    created_at = db.Column(db.DateTime, default=lambda: datetime.now(timezone.utc))
