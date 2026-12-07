# MediTrack AI — Clinical NLP, ML & Deep Learning Triage System

**Live App:** [https://meditrack-triage.embarko.app](https://meditrack-triage.embarko.app)

An explainable **Clinical Triage & Differential Symptom Analyzer** built with **spaCy Clinical NLP**, a **scikit-learn Classical ML Ensemble**, and a **PyTorch Dual-Branch BiGRU-Attention Network (`ClinicalAttentionNet`, exported to Pure-NumPy inference weights)** served through a secure Flask web application with Local + Google OAuth 2.0 authentication.

> **Disclaimer:** This project is an educational AI/ML/DL engineering showcase and clinical decision-support prototype. It is **not** a medical device or a substitute for licensed medical diagnosis or emergency care.

---

## Preview

### Landing Page & Authentication
![MediTrack Home Page](docs/home-preview.png)

### Clinical Triage, Medication & Dosage Reference, and Differential Analysis
![MediTrack Triage Dashboard](docs/dashboard-preview.png)

---

## Key Capabilities

1. **Clinical NLP Pipeline (`ml_engine/nlp_pipeline.py`)**
   - Clause & sentence segmentation using `spaCy` (`en_core_web_sm`)
   - NegEx-inspired pre/post-negation scope detection (distinguishes *"no fever, without cough"* from present symptoms)
   - Lay-term & clinical synonym ontology (~220+ mappings, e.g. *"throwing up"* → `vomiting`, *"high temperature"* → `high fever`, *"light sensitivity"* → `photophobia`)
   - Fuzzy typo correction (`difflib`) + duration & severity modifier extraction
2. **Classical ML Ensemble (`ml_engine/ml_models.py`)**
   - Hybrid TF-IDF (word 1–2 n-grams + `char_wb` 3–5 n-grams) + Structured Positive/Negative Clinical Multi-Hot vectors
   - Soft-voting ensemble of **Multinomial Logistic Regression**, **Calibrated LinearSVC**, and **Balanced Random Forest**
3. **PyTorch Deep Learning Architecture (`ml_engine/dl_model.py`)**
   - **Sequence Branch:** Token Embedding (64d) → BiGRU (64d × 2) → Additive Self-Attention (produces token-level attention weights)
   - **Structured Clinical Branch:** LayerNorm + GELU MLP over canonical positive & negated symptom indicators
   - **Fusion Head & Calibration:** Residual fusion block + Label Smoothing + Validation Temperature Scaling ($T$)
   - **Explainability:** Per-token attention heatmap + Gradient × Input symptom saliency
4. **Clinical Problem-Solving & Safety (`ml_engine/triage_engine.py`)**
   - **Emergency Red-Flag Triage:** Immediate ER warnings for cardiac, stroke/neuro, severe respiratory, or GI bleed patterns
   - **Interactive Differential Refinement:** Information-gain follow-up questions to separate Top-1 vs. Top-2/Top-3 conditions
   - **Personalized Safety Guardrails:** Age-adjusted references (Adult vs. Pediatric), drug-class allergy cross-reactivity (`Penicillin` ↔ `Amoxicillin`, `Sulfa`, `NSAIDs`), and comorbidity contraindication alerts

---

## Dataset Curation & Benchmarks (`data/curate_dataset.py`, `train_models.py`)

- Unified `final_optimized_medical_dataset.csv` and `symtoms_df.csv` into **49 canonical conditions** and **136 canonical symptoms** (`data/clinical_knowledge_base.csv`), removing duplicate rows, fixing shifted-row/pediatric-dosage CSV defects, and expanding coverage for postural & clinical conditions.
- Evaluated on a **template-disjoint, lay-synonym-disjoint, typo-augmented test set** (490 unseen clinical vignettes across 49 classes):

| Model | Accuracy (%) | Macro-F1 (%) | Top-3 Accuracy (%) | Negation Stress-Test |
| :--- | :---: | :---: | :---: | :---: |
| Legacy Char-NGram Cosine Baseline | 45.10% | 41.66% | 57.76% | 80.0% |
| Random Forest (300 trees) | 70.61% | 73.46% | 86.94% | — |
| PyTorch `ClinicalAttentionNet` (DL) | 86.33% | 86.36% | 97.14% | 100.0% |
| Calibrated LinearSVC | 86.94% | 87.28% | 97.55% | — |
| Logistic Regression (TF-IDF + Clinical) | 88.37% | 88.36% | 98.16% | — |
| Classical ML Ensemble | 88.37% | 88.49% | 97.96% | 100.0% |
| **Hybrid NLP + ML + DL Stack** | **87.76%** | **87.82%** | **97.76%** | **100.0%** |

---

## Running Locally & Live

- **Live hosted app:** [https://meditrack-triage.embarko.app](https://meditrack-triage.embarko.app)

```bash
pip install -r requirements.txt
python train_models.py
python -m unittest -v tests.test_app tests.test_clinical_stress
python main.py
```

Copy `.env.example` to `.env` if you want to enable Google OAuth 2.0 locally (`GOOGLE_CLIENT_ID` and `GOOGLE_CLIENT_SECRET`), then open `http://127.0.0.1:5000` and click **Try Instant Demo →** (or register your own profile).

---

## Project Structure

- `main.py` / `app.py` — Production entrypoint & secure Flask server with CSRF protection, Google OAuth 2.0, triage API, history, feedback, and health endpoints
- `models.py` / `forms.py` — SQLAlchemy models (`User`, `TriageHistory`, `Feedback`) & WTForms validators
- `data/curate_dataset.py` — Dataset cleaning, deduplication, and unification pipeline
- `ml_engine/nlp_pipeline.py` — NegEx + lay-synonym + typo-correction NLP extractor
- `ml_engine/ml_models.py` — TF-IDF + Structured Classical ML Ensemble & Baseline
- `ml_engine/dl_model.py` — PyTorch `ClinicalAttentionNet` with temperature scaling, NumPy runtime weights & explainability
- `ml_engine/triage_engine.py` — Hybrid inference, red-flag triage, humanized dosage guidance, batch follow-up questions & safety guardrails
- `train_models.py` — Leak-free training, calibration, and benchmarking script
- `tests/test_app.py` & `tests/test_clinical_stress.py` — Automated NLP, ML/DL, safety, OAuth, and clinical stress-test suites
