"""
Classical Machine Learning Models & Feature Engineering:
1. Structured Clinical Feature Builder: builds 2*|S| positive + negated multi-hot symptom vectors.
2. Hybrid TF-IDF (word 1-2 grams + char_wb 3-5 grams) + Structured Features pipeline.
3. Three diverse classical models:
   - Regularized Logistic Regression (multinomial)
   - Calibrated LinearSVC (SVM with sigmoid probability calibration)
   - Balanced Random Forest Classifier
4. Soft-Voting Classical ML Ensemble + TF-IDF Cosine Baseline for benchmarking.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List

import joblib
import numpy as np
from scipy.sparse import csr_matrix, hstack
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import LabelEncoder
from sklearn.svm import LinearSVC


class StructuredSymptomFeaturizer:
    """Encodes extracted positive & negated canonical symptoms into a fixed 2*N binary matrix."""

    def __init__(self, symptom_names: List[str]) -> None:
        self.symptom_names = sorted(set(symptom_names))
        self.sym_to_idx: Dict[str, int] = {s: i for i, s in enumerate(self.symptom_names)}

    def transform_pairs(
        self, pos_lists: List[List[str]], neg_lists: List[List[str]]
    ) -> np.ndarray:
        n = len(self.symptom_names)
        mat = np.zeros((len(pos_lists), n * 2), dtype=np.float32)
        for row_idx, (pos, neg) in enumerate(zip(pos_lists, neg_lists)):
            for s in pos:
                idx = self.sym_to_idx.get(s)
                if idx is not None:
                    mat[row_idx, idx] = 1.0
            for s in neg:
                idx = self.sym_to_idx.get(s)
                if idx is not None:
                    mat[row_idx, n + idx] = 1.0
        return mat


class LegacyCosineBaseline:
    """Reproduces the original character n-gram TF-IDF Cosine Similarity baseline for honest benchmarking."""

    def __init__(self) -> None:
        self.vectorizer = TfidfVectorizer(analyzer="char", ngram_range=(1, 2))
        self.disease_matrix = None
        self.classes: List[str] = []

    def fit(self, disease_texts: List[str], disease_names: List[str]) -> "LegacyCosineBaseline":
        self.classes = list(disease_names)
        self.disease_matrix = self.vectorizer.fit_transform(disease_texts)
        return self

    def predict(self, query_texts: List[str]) -> List[str]:
        q_mat = self.vectorizer.transform(query_texts)
        sims = cosine_similarity(q_mat, self.disease_matrix)
        best = np.argmax(sims, axis=1)
        return [self.classes[i] for i in best]

    def predict_topk(self, query_texts: List[str], k: int = 3) -> List[List[str]]:
        q_mat = self.vectorizer.transform(query_texts)
        sims = cosine_similarity(q_mat, self.disease_matrix)
        out = []
        for row in sims:
            top = np.argsort(row)[::-1][:k]
            out.append([self.classes[i] for i in top])
        return out


class ClassicalMLEnsemble:
    """Trains and ensembles Logistic Regression, Calibrated LinearSVC, and Random Forest."""

    def __init__(
        self,
        symptom_names: List[str],
        label_encoder: LabelEncoder,
        word_tfidf: TfidfVectorizer,
        char_tfidf: TfidfVectorizer,
        logreg: LogisticRegression,
        svm_cal: CalibratedClassifierCV,
        rf: RandomForestClassifier,
    ) -> None:
        self.featurizer = StructuredSymptomFeaturizer(symptom_names)
        self.label_encoder = label_encoder
        self.word_tfidf = word_tfidf
        self.char_tfidf = char_tfidf
        self.logreg = logreg
        self.svm_cal = svm_cal
        self.rf = rf
        self.classes: List[str] = list(label_encoder.classes_)

    def _build_features(
        self, texts: List[str], pos_lists: List[List[str]], neg_lists: List[List[str]]
    ):
        w_vec = self.word_tfidf.transform(texts)
        c_vec = self.char_tfidf.transform(texts)
        st_mat = self.featurizer.transform_pairs(pos_lists, neg_lists)
        # Weight structured clinical entities slightly higher than raw char n-grams
        return hstack([w_vec, c_vec * 0.5, csr_matrix(st_mat * 1.5)]).tocsr()

    @classmethod
    def fit(
        cls,
        texts: List[str],
        pos_lists: List[List[str]],
        neg_lists: List[List[str]],
        labels: List[str],
        symptom_names: List[str],
        random_state: int = 42,
    ) -> "ClassicalMLEnsemble":
        le = LabelEncoder()
        y = le.fit_transform(labels)

        featurizer = StructuredSymptomFeaturizer(symptom_names)
        word_tfidf = TfidfVectorizer(ngram_range=(1, 2), max_features=3000, sublinear_tf=True)
        char_tfidf = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), max_features=3500)

        w_vec = word_tfidf.fit_transform(texts)
        c_vec = char_tfidf.fit_transform(texts)
        st_mat = featurizer.transform_pairs(pos_lists, neg_lists)
        X = hstack([w_vec, c_vec * 0.5, csr_matrix(st_mat * 1.5)]).tocsr()

        logreg = LogisticRegression(C=3.0, max_iter=1500, class_weight="balanced")
        logreg.fit(X, y)

        base_svc = LinearSVC(C=1.2, class_weight="balanced", random_state=random_state)
        svm_cal = CalibratedClassifierCV(base_svc, cv=3, method="sigmoid")
        svm_cal.fit(X, y)

        rf = RandomForestClassifier(
            n_estimators=80,
            max_depth=18,
            min_samples_leaf=1,
            class_weight="balanced_subsample",
            random_state=random_state,
            n_jobs=1,
        )
        rf.fit(X, y)

        return cls(
            symptom_names=symptom_names,
            label_encoder=le,
            word_tfidf=word_tfidf,
            char_tfidf=char_tfidf,
            logreg=logreg,
            svm_cal=svm_cal,
            rf=rf,
        )

    def predict_component_probs(
        self, texts: List[str], pos_lists: List[List[str]], neg_lists: List[List[str]]
    ) -> Dict[str, np.ndarray]:
        X = self._build_features(texts, pos_lists, neg_lists)
        p_lr = self.logreg.predict_proba(X)
        p_svm = self.svm_cal.predict_proba(X)
        p_rf = self.rf.predict_proba(X)
        p_ens = 0.40 * p_lr + 0.35 * p_svm + 0.25 * p_rf
        return {
            "logreg": p_lr,
            "svm": p_svm,
            "rf": p_rf,
            "ensemble": p_ens,
        }

    def save(self, model_dir: Path) -> None:
        model_dir.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, model_dir / "classical_ml_ensemble.joblib", compress=3)

    @classmethod
    def load(cls, model_dir: Path) -> "ClassicalMLEnsemble":
        return joblib.load(model_dir / "classical_ml_ensemble.joblib")
