# MediTrack AI — Clinical NLP, ML & Deep Learning Triage System

An explainable **Clinical Triage & Differential Symptom Analyzer** built with **spaCy Clinical NLP**, a **scikit-learn Classical ML Ensemble**, and a **PyTorch Dual-Branch BiGRU-Attention Network (`ClinicalAttentionNet`)** served through a secure Flask web application.

> **Disclaimer:** This project is an educational AI/ML/DL engineering showcase and clinical decision-support prototype. It is **not** a medical device or a substitute for licensed medical diagnosis or emergency care.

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

- Unified `final_optimized_medical_dataset.csv` and `symtoms_df.csv` into **48 canonical conditions** and **135 canonical symptoms** (`data/clinical_knowledge_base.csv`), removing 19 duplicate rows and fixing shifted-row/pediatric-dosage CSV defects.
- Evaluated on a **template-disjoint, lay-synonym-disjoint, typo-augmented test set** (480 unseen clinical vignettes across 48 classes):

| Model | Accuracy (%) | Macro-F1 (%) | Top-3 Accuracy (%) | Negation Stress-Test |
| :--- | :---: | :---: | :---: | :---: |
| Legacy Char-NGram Cosine Baseline | 42.50% | 40.15% | 55.00% | 80.0% |
| Random Forest (300 trees) | 79.79% | 79.86% | 95.83% | — |
| PyTorch `ClinicalAttentionNet` (DL) | 85.42% | 85.63% | 96.88% | 100.0% |
| Calibrated LinearSVC | 86.25% | 86.26% | 96.46% | — |
| Classical ML Ensemble | 87.29% | 87.42% | 98.12% | 100.0% |
| **Hybrid NLP + ML + DL Stack** | **86.88%** | **87.00%** | **97.71%** | **100.0%** |
| Logistic Regression (TF-IDF + Clinical) | 88.75% | 88.85% | 98.12% | — |

---

## Running Locally & Live

```bash
pip install -r requirements.txt
python -m spacy download en_core_web_sm
python train_models.py
python -m unittest -v tests.test_app
python app.py
```

Open `http://127.0.0.1:5000` and click **Try Demo Patient →** (or register your own profile).

---

## Project Structure

- `app.py` — Secure Flask server with CSRF protection, triage API, history, feedback, and health endpoints
- `models.py` / `forms.py` — SQLAlchemy models (`User`, `TriageHistory`, `Feedback`) & WTForms validators
- `data/curate_dataset.py` — Dataset cleaning, deduplication, and unification pipeline
- `ml_engine/nlp_pipeline.py` — spaCy + NegEx + lay-synonym + typo-correction NLP extractor
- `ml_engine/ml_models.py` — TF-IDF + Structured Classical ML Ensemble & Baseline
- `ml_engine/dl_model.py` — PyTorch `ClinicalAttentionNet` with temperature scaling & explainability
- `ml_engine/triage_engine.py` — Hybrid inference, red-flag triage, follow-up questions & safety guardrails
- `train_models.py` — Leak-free training, calibration, and benchmarking script
- `tests/test_app.py` — Automated NLP, ML/DL, safety, and Flask integration test suite
