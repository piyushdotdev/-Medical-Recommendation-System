"""
Training, Calibration & Honest Benchmarking Pipeline:
1. Builds a clinical vignette dataset from data/clinical_knowledge_base.csv + symtoms_df.csv.
2. Uses template-disjoint & paraphrase-disjoint Train / Validation / Test splits (no leakage!)
   to evaluate generalization to unseen natural-language phrasing, lay synonyms, typos, and negations.
3. Benchmarks 6 approaches:
   - Legacy Char-Ngram TF-IDF Cosine Baseline (what the old app.py did)
   - Multinomial Logistic Regression
   - Calibrated LinearSVC
   - Balanced Random Forest
   - Classical ML Ensemble (Soft Voting)
   - PyTorch ClinicalAttentionNet (BiGRU + Additive Self-Attention + Residual MLP + Temp Scaling)
   - Hybrid NLP + ML + DL Stack
4. Evaluates Accuracy, Macro-F1, Top-3 Accuracy, and Negation Robustness, saving models & metrics.json.
"""

from __future__ import annotations

import itertools
import json
from pathlib import Path
import random
import time
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, log_loss

from ml_engine.dl_model import DLClassifierWrapper
from ml_engine.ml_models import (
    ClassicalMLEnsemble,
    LegacyCosineBaseline,
    StructuredSymptomFeaturizer,
)
from ml_engine.nlp_pipeline import CANONICAL_SYMPTOMS, ClinicalNLPPipeline, SYNONYM_MAP


ROOT_DIR = Path(__file__).resolve().parent
KB_PATH = ROOT_DIR / "data" / "clinical_knowledge_base.csv"
SYMTOMS_PATH = ROOT_DIR / "symtoms_df.csv"
MODEL_DIR = ROOT_DIR / "model"

TRAIN_TEMPLATES = [
    "I have been having {syms}.",
    "Experiencing {syms} {dur}.",
    "Symptoms include {syms}.",
    "Patient reports {syms} {neg_clause}.",
    "My main issues are {syms}.",
    "{syms}",
    "Feeling {sev} {syms} {dur}.",
]

VAL_TEMPLATES = [
    "Lately I've noticed {syms} {neg_clause}.",
    "For the past few days I am dealing with {syms}.",
    "Doctor, I'm struggling with {syms} {dur}.",
]

TEST_TEMPLATES = [
    "Been suffering from {syms} {dur} {neg_clause}.",
    "Main complaints are {syms}, please help.",
    "Noticeable {sev} {syms} since yesterday.",
    "Could this be serious? I have {syms} {neg_clause}.",
]

DURATIONS = ["", "for 2 days", "for 3 days", "since yesterday", "for a week", "since morning"]
SEVERITIES = ["mild", "moderate", "severe", "persistent"]


def build_reverse_synonyms() -> Tuple[Dict[str, List[str]], Dict[str, List[str]]]:
    """Split lay synonyms into train-only vs test-only pools per canonical symptom to prevent memorization."""
    grouped: Dict[str, List[str]] = {}
    for phrase, canon in SYNONYM_MAP.items():
        grouped.setdefault(canon, []).append(phrase)

    train_syns: Dict[str, List[str]] = {}
    test_syns: Dict[str, List[str]] = {}
    for canon, phrases in grouped.items():
        uniq = sorted(set(phrases))
        if len(uniq) <= 1:
            train_syns[canon] = [canon]
            test_syns[canon] = [canon]
        else:
            # Always keep canonical term in train; hold out some lay phrases exclusively for test
            train_pool = [canon] + [p for p in uniq if p != canon][: max(1, len(uniq) // 2)]
            test_pool = [p for p in uniq if p not in train_pool] or [canon]
            train_syns[canon] = train_pool
            test_syns[canon] = test_pool
    return train_syns, test_syns


def _typo_corrupt(phrase: str, rng: random.Random) -> str:
    words = phrase.split()
    if not words:
        return phrase
    idx = rng.randrange(len(words))
    w = words[idx]
    if len(w) >= 5:
        pos = rng.randint(1, len(w) - 2)
        words[idx] = w[:pos] + w[pos + 1 :]
    return " ".join(words)


def _format_sym_list(syms: List[str], syn_pool: Dict[str, List[str]], rng: random.Random, add_typo: bool = False) -> str:
    rendered = []
    for s in syms:
        options = syn_pool.get(s, [s])
        choice = rng.choice(options)
        if add_typo and rng.random() < 0.20:
            choice = _typo_corrupt(choice, rng)
        rendered.append(choice)
    if len(rendered) == 1:
        return rendered[0]
    if len(rendered) == 2:
        return f"{rendered[0]} and {rendered[1]}"
    return ", ".join(rendered[:-1]) + f", and {rendered[-1]}"


def generate_splits(seed: int = 42):
    rng = random.Random(seed)
    nlp = ClinicalNLPPipeline()
    kb_df = pd.read_csv(KB_PATH).fillna("")
    train_syns, test_syns = build_reverse_synonyms()

    disease_syms: Dict[str, List[str]] = {}
    for _, row in kb_df.iterrows():
        d = str(row["disease"]).strip()
        syms = []
        for s in str(row["all_symptoms"]).split(";"):
            cs = nlp.canonicalize(s)
            if cs and cs not in syms:
                syms.append(cs)
        disease_syms[d] = syms

    all_canon = sorted({s for syms in disease_syms.values() for s in syms} | set(CANONICAL_SYMPTOMS))
    classes = sorted(disease_syms.keys())

    def make_split_records(templates, syn_pool, n_per_disease: int, typo_prob: float) -> List[Dict]:
        rows = []
        for d in classes:
            syms = disease_syms[d]
            non_disease_syms = [s for s in all_canon if s not in syms]
            # Generate diverse k-symptom subsets
            combos = []
            for k in (2, 3, 4):
                if len(syms) >= k:
                    combos.extend(list(itertools.combinations(syms, k)))
            rng.shuffle(combos)
            for i in range(n_per_disease):
                if combos:
                    sub = list(combos[i % len(combos)])
                else:
                    sub = list(syms)
                rng.shuffle(sub)
                sym_str = _format_sym_list(sub, syn_pool, rng, add_typo=(rng.random() < typo_prob))
                neg_clause = ""
                if rng.random() < 0.40 and non_disease_syms:
                    neg_pick = rng.sample(non_disease_syms, k=min(2, len(non_disease_syms)))
                    neg_clause = "but no " + " or ".join(neg_pick)
                tmpl = rng.choice(templates)
                raw_text = tmpl.format(
                    syms=sym_str,
                    dur=rng.choice(DURATIONS),
                    neg_clause=neg_clause,
                    sev=rng.choice(SEVERITIES),
                )
                raw_text = " ".join(raw_text.split()).replace(" .", ".")
                ext = nlp.extract(raw_text)
                rows.append({
                    "disease": d,
                    "raw_text": raw_text,
                    "norm_text": ext.normalized_text,
                    "pos_syms": ext.positive_symptoms,
                    "neg_syms": ext.negated_symptoms,
                })
        return rows

    train_rows = make_split_records(TRAIN_TEMPLATES, train_syns, n_per_disease=34, typo_prob=0.10)
    # Also incorporate cleaned rows from symtoms_df.csv into training
    if SYMTOMS_PATH.exists():
        from data.curate_dataset import DISEASE_CANONICAL_MAP

        df2 = pd.read_csv(SYMTOMS_PATH).fillna("")
        lower_to_canon = {c.lower(): c for c in classes}
        for _, row in df2.iterrows():
            raw_d = str(row["Disease"]).strip()
            dl = raw_d.lower()
            canon = DISEASE_CANONICAL_MAP.get(dl) or lower_to_canon.get(dl) or (raw_d.title() if raw_d.islower() else raw_d)
            if canon not in disease_syms:
                continue
            s_list = []
            for col in ("Symptom_1", "Symptom_2", "Symptom_3", "Symptom_4"):
                val = str(row.get(col, "")).strip()
                if val:
                    s_list.append(nlp.canonicalize(val))
            if s_list:
                raw_text = ", ".join(s_list)
                ext = nlp.extract(raw_text)
                train_rows.append({
                    "disease": canon,
                    "raw_text": raw_text,
                    "norm_text": ext.normalized_text,
                    "pos_syms": ext.positive_symptoms,
                    "neg_syms": ext.negated_symptoms,
                })

    val_rows = make_split_records(VAL_TEMPLATES, train_syns, n_per_disease=8, typo_prob=0.15)
    test_rows = make_split_records(TEST_TEMPLATES, test_syns, n_per_disease=10, typo_prob=0.25)

    return classes, all_canon, disease_syms, train_rows, val_rows, test_rows


def top_k_accuracy(y_true_idx: np.ndarray, probs: np.ndarray, k: int = 3) -> float:
    top_k = np.argsort(probs, axis=1)[:, -k:]
    hits = [y_true_idx[i] in top_k[i] for i in range(len(y_true_idx))]
    return float(np.mean(hits))


def evaluate_negation_robustness(
    classes: List[str],
    disease_syms: Dict[str, List[str]],
    featurizer: StructuredSymptomFeaturizer,
    ml_ens: ClassicalMLEnsemble,
    dl_model: DLClassifierWrapper,
    baseline: LegacyCosineBaseline,
) -> Dict[str, float]:
    """
    Tests pairs like:
    'fever, cough, fatigue, myalgia' vs 'no fever, no cough, headache, nausea, photophobia'
    where naive text models get tricked by negated keywords!
    """
    nlp = ClinicalNLPPipeline()
    cases = [
        ("headache, nausea, photophobia, but no fever and no cough", "Migraine", ["Influenza", "Pneumonia"]),
        ("burning urination, frequent urination, cloudy urine, no skin rash", "Urinary Tract Infection (UTI)", ["Fungal Infection", "Psoriasis"]),
        ("wheezing, shortness of breath, chest tightness, without fever or joint pain", "Asthma", ["Pneumonia", "Arthritis"]),
        ("heartburn, acidity, stomach pain, denies bloody stool or vomiting", "GERD", ["Dimorphic Hemorrhoids (Piles)", "Gastroenteritis"]),
        ("high fever, chills, sweating, headache, no chest pain and no rash", "Malaria", ["Heart Attack", "Acne"]),
    ]

    base_ok = 0
    ml_ok = 0
    dl_ok = 0
    hybrid_ok = 0

    for text, expected, traps in cases:
        ext = nlp.extract(text)
        base_pred = baseline.predict([text])[0]
        if base_pred not in traps and base_pred == expected:
            base_ok += 1

        st = featurizer.transform_pairs([ext.positive_symptoms], [ext.negated_symptoms])
        ml_p = ml_ens.predict_component_probs([ext.normalized_text], [ext.positive_symptoms], [ext.negated_symptoms])["ensemble"][0]
        dl_p = dl_model.predict_proba([ext.normalized_text], st)[0]
        hyb_p = 0.45 * ml_p + 0.55 * dl_p

        if classes[int(np.argmax(ml_p))] == expected:
            ml_ok += 1
        if classes[int(np.argmax(dl_p))] == expected:
            dl_ok += 1
        if classes[int(np.argmax(hyb_p))] == expected:
            hybrid_ok += 1

    n = len(cases)
    return {
        "legacy_baseline": round(base_ok / n * 100, 1),
        "ml_ensemble": round(ml_ok / n * 100, 1),
        "pytorch_dl": round(dl_ok / n * 100, 1),
        "hybrid_stack": round(hybrid_ok / n * 100, 1),
    }


def main():
    t0 = time.time()
    print("Generating template-disjoint & synonym-disjoint clinical datasets...")
    classes, all_canon, disease_syms, train_rows, val_rows, test_rows = generate_splits(seed=42)
    print(f"Classes: {len(classes)} | Canonical Symptoms: {len(all_canon)}")
    print(f"Train: {len(train_rows)} | Val: {len(val_rows)} | Test (unseen phrasings/synonyms/typos): {len(test_rows)}")

    class_to_idx = {c: i for i, c in enumerate(classes)}
    featurizer = StructuredSymptomFeaturizer(all_canon)

    tr_texts = [r["norm_text"] for r in train_rows]
    tr_pos = [r["pos_syms"] for r in train_rows]
    tr_neg = [r["neg_syms"] for r in train_rows]
    tr_labels = [r["disease"] for r in train_rows]
    tr_y = np.array([class_to_idx[d] for d in tr_labels], dtype=np.int64)
    tr_struct = featurizer.transform_pairs(tr_pos, tr_neg)

    va_texts = [r["norm_text"] for r in val_rows]
    va_pos = [r["pos_syms"] for r in val_rows]
    va_neg = [r["neg_syms"] for r in val_rows]
    va_y = np.array([class_to_idx[r["disease"]] for r in val_rows], dtype=np.int64)
    va_struct = featurizer.transform_pairs(va_pos, va_neg)

    te_raw_texts = [r["raw_text"] for r in test_rows]
    te_texts = [r["norm_text"] for r in test_rows]
    te_pos = [r["pos_syms"] for r in test_rows]
    te_neg = [r["neg_syms"] for r in test_rows]
    te_labels = [r["disease"] for r in test_rows]
    te_y = np.array([class_to_idx[d] for d in te_labels], dtype=np.int64)
    te_struct = featurizer.transform_pairs(te_pos, te_neg)

    # 1. Legacy Baseline (on raw text, reproducing old app.py behavior)
    print("\n[1/3] Evaluating Legacy Char-Ngram TF-IDF Cosine Baseline...")
    kb_texts = [" ".join(disease_syms[c]) for c in classes]
    baseline = LegacyCosineBaseline().fit(kb_texts, classes)
    base_preds = baseline.predict(te_raw_texts)
    base_top3 = baseline.predict_topk(te_raw_texts, k=3)
    base_acc = accuracy_score(te_labels, base_preds)
    base_f1 = f1_score(te_labels, base_preds, average="macro", zero_division=0)
    base_top3_acc = float(np.mean([te_labels[i] in base_top3[i] for i in range(len(te_labels))]))

    # 2. Classical ML Ensemble
    print("[2/3] Training Classical ML Ensemble (Logistic Regression + Calibrated LinearSVC + Random Forest)...")
    ml_ens = ClassicalMLEnsemble.fit(tr_texts, tr_pos, tr_neg, tr_labels, all_canon, random_state=42)
    ml_comp = ml_ens.predict_component_probs(te_texts, te_pos, te_neg)

    # 3. PyTorch DL Model (ClinicalAttentionNet)
    print("[3/3] Training PyTorch ClinicalAttentionNet (BiGRU + Additive Self-Attention + Residual MLP)...")
    dl_model = DLClassifierWrapper.train_model(
        train_texts=tr_texts,
        train_struct=tr_struct,
        train_labels=tr_y,
        val_texts=va_texts,
        val_struct=va_struct,
        val_labels=va_y,
        classes=classes,
        symptom_names=all_canon,
        epochs=38,
        batch_size=64,
        seed=42,
    )
    dl_probs = dl_model.predict_proba(te_texts, te_struct)
    hybrid_probs = 0.45 * ml_comp["ensemble"] + 0.55 * dl_probs

    def score_probs(name: str, probs: np.ndarray) -> Dict:
        pred_idx = np.argmax(probs, axis=1)
        return {
            "model": name,
            "accuracy": round(float(accuracy_score(te_y, pred_idx)) * 100, 2),
            "macro_f1": round(float(f1_score(te_y, pred_idx, average="macro", zero_division=0)) * 100, 2),
            "top3_accuracy": round(top_k_accuracy(te_y, probs, k=3) * 100, 2),
            "log_loss": round(float(log_loss(te_y, np.clip(probs, 1e-7, 1.0), labels=list(range(len(classes))))), 4),
        }

    benchmarks = [
        {
            "model": "Legacy Char-NGram Cosine Baseline",
            "accuracy": round(float(base_acc) * 100, 2),
            "macro_f1": round(float(base_f1) * 100, 2),
            "top3_accuracy": round(base_top3_acc * 100, 2),
            "log_loss": None,
        },
        score_probs("Logistic Regression (TF-IDF + Clinical)", ml_comp["logreg"]),
        score_probs("Calibrated LinearSVC", ml_comp["svm"]),
        score_probs("Random Forest (300 trees)", ml_comp["rf"]),
        score_probs("Classical ML Ensemble", ml_comp["ensemble"]),
        score_probs("PyTorch ClinicalAttentionNet (DL)", dl_probs),
        score_probs("Hybrid NLP + ML + DL Stack", hybrid_probs),
    ]

    neg_robust = evaluate_negation_robustness(classes, disease_syms, featurizer, ml_ens, dl_model, baseline)

    # Save artifacts
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    ml_ens.save(MODEL_DIR)
    dl_model.save(MODEL_DIR)

    metrics_payload = {
        "dataset": {
            "canonical_conditions": len(classes),
            "canonical_symptoms": len(all_canon),
            "train_samples": len(train_rows),
            "val_samples": len(val_rows),
            "test_samples": len(test_rows),
            "split_strategy": "Template-disjoint + lay-synonym-disjoint + typo-augmented test split",
        },
        "dl_architecture": {
            "name": "ClinicalAttentionNet",
            "sequence_branch": "Token Embedding (64d) -> BiGRU (64d x 2) -> Additive Self-Attention",
            "structured_branch": f"Multi-Hot Pos/Neg Clinical Encoder ({len(all_canon) * 2}d -> 128d LayerNorm-GELU MLP)",
            "classifier_head": "256d Residual Fusion Block + Label Smoothing + Validation Temperature Scaling",
            "learned_temperature": round(dl_model.temperature, 4),
            "vocab_size": len(dl_model.vocab),
        },
        "benchmarks": benchmarks,
        "negation_robustness_pct": neg_robust,
        "training_seconds": round(time.time() - t0, 2),
    }

    (MODEL_DIR / "metrics.json").write_text(json.dumps(metrics_payload, indent=2), encoding="utf-8")

    print("\n" + "=" * 78)
    print("BENCHMARK RESULTS (UNSEEN PHRASINGS + UNSEEN LAY SYNONYMS + TYPOS)")
    print("=" * 78)
    print(f"{'Model':<42} {'Acc %':>8} {'F1 %':>8} {'Top-3 %':>9} {'LogLoss':>9}")
    print("-" * 78)
    for b in benchmarks:
        ll = f"{b['log_loss']:.4f}" if b["log_loss"] is not None else "N/A"
        print(f"{b['model']:<42} {b['accuracy']:>8.2f} {b['macro_f1']:>8.2f} {b['top3_accuracy']:>9.2f} {ll:>9}")
    print("-" * 78)
    print(f"Negation Robustness (%): {neg_robust}")
    print(f"Completed & saved models to {MODEL_DIR} in {metrics_payload['training_seconds']}s")


if __name__ == "__main__":
    main()
