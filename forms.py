"""WTForms definitions for user authentication and profile validation."""

from flask_wtf import FlaskForm
from wtforms import EmailField, FloatField, IntegerField, PasswordField, SelectField, StringField, TextAreaField
from wtforms.validators import DataRequired, Email, Length, NumberRange, Optional


class RegistrationForm(FlaskForm):
    full_name = StringField("Full Name", validators=[Optional(), Length(max=150)])
    email = EmailField("Email", validators=[Optional(), Email(), Length(max=255)])
    username = StringField("Username", validators=[DataRequired(), Length(min=3, max=50)])
    password = PasswordField("Password", validators=[DataRequired(), Length(min=6, max=128)])
    age = IntegerField("Age", validators=[DataRequired(), NumberRange(min=1, max=120)])
    gender = SelectField(
        "Gender",
        choices=[("male", "Male"), ("female", "Female"), ("other", "Other")],
        validators=[DataRequired()],
    )
    weight = FloatField("Weight (kg)", validators=[Optional(), NumberRange(min=1, max=350)])
    height = FloatField("Height (cm)", validators=[Optional(), NumberRange(min=30, max=260)])


class LoginForm(FlaskForm):
    username = StringField("Username or Email", validators=[DataRequired()])
    password = PasswordField("Password", validators=[DataRequired()])


class ProfileUpdateForm(FlaskForm):
    full_name = StringField("Full Name", validators=[Optional(), Length(max=150)])
    email = EmailField("Email", validators=[Optional(), Email(), Length(max=255)])
    age = IntegerField("Age", validators=[DataRequired(), NumberRange(min=1, max=120)])
    gender = SelectField(
        "Gender",
        choices=[("male", "Male"), ("female", "Female"), ("other", "Other")],
        validators=[DataRequired()],
    )
    weight = FloatField("Weight (kg)", validators=[Optional(), NumberRange(min=1, max=350)])
    height = FloatField("Height (cm)", validators=[Optional(), NumberRange(min=30, max=260)])


class MedicalHistoryForm(FlaskForm):
    allergies = TextAreaField("Allergies", validators=[Optional(), Length(max=500)])
    medical_conditions = TextAreaField("Medical Conditions", validators=[Optional(), Length(max=500)])
    past_medications = TextAreaField("Past Medications", validators=[Optional(), Length(max=500)])
