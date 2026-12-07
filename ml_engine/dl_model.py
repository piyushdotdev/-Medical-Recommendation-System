"""
PyTorch Deep Learning Model: ClinicalAttentionNet
Dual-branch neural architecture combining:
1. BiGRU + Additive Self-Attention over clinical text tokens (captures context & negation).
2. Structured Symptom MLP branch over canonical positive & negated symptom indicators.
3. Residual Fusion Classifier Head with Label Smoothing & Temperature Scaling calibration.
4. Attention + Saliency explainability, plus zero-torch Pure-NumPy inference export for fast cloud deploys.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import re
from typing import Dict, List, Tuple

import numpy as np

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from torch.utils.data import DataLoader, TensorDataset
    HAS_TORCH = True
except ImportError:
    torch = None
    nn = None
    F = None
    DataLoader = None
    TensorDataset = None
    HAS_TORCH = False


def tokenize_clinical_text(text: str) -> List[str]:
    return re.findall(r"[a-z0-9_]+", (text or "").lower())


class ClinicalVocab:
    PAD = "<pad>"
    UNK = "<unk>"

    def __init__(self, token_to_idx: Dict[str, int] | None = None) -> None:
        if token_to_idx is not None:
            self.token_to_idx = token_to_idx
        else:
            self.token_to_idx = {self.PAD: 0, self.UNK: 1}

    @classmethod
    def build(cls, texts: List[str], min_freq: int = 1) -> "ClinicalVocab":
        counts: Dict[str, int] = {}
        for t in texts:
            for tok in tokenize_clinical_text(t):
                counts[tok] = counts.get(tok, 0) + 1
        vocab = cls()
        for tok, freq in sorted(counts.items()):
            if freq >= min_freq and tok not in vocab.token_to_idx:
                vocab.token_to_idx[tok] = len(vocab.token_to_idx)
        return vocab

    def encode(self, text: str, max_len: int = 36) -> Tuple[List[int], List[str]]:
        tokens = tokenize_clinical_text(text)[:max_len]
        ids = [self.token_to_idx.get(tok, 1) for tok in tokens]
        if len(ids) < max_len:
            ids.extend([0] * (max_len - len(ids)))
        return ids, tokens

    def __len__(self) -> int:
        return len(self.token_to_idx)


if HAS_TORCH:
    class AdditiveAttention(nn.Module):
        """Learns scalar importance weight alpha_t per sequence step for interpretability."""

        def __init__(self, hidden_dim: int) -> None:
            super().__init__()
            self.proj = nn.Linear(hidden_dim, hidden_dim // 2)
            self.score = nn.Linear(hidden_dim // 2, 1, bias=False)

        def forward(self, seq_out: torch.Tensor, mask: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
            energy = torch.tanh(self.proj(seq_out))
            logits = self.score(energy).squeeze(-1)
            logits = logits.masked_fill(~mask, -1e9)
            weights = torch.softmax(logits, dim=-1)
            context = torch.bmm(weights.unsqueeze(1), seq_out).squeeze(1)
            return context, weights

    class ClinicalAttentionNet(nn.Module):
        """Dual-branch BiGRU-Attention + Structured Symptom Residual Network."""

        def __init__(
            self,
            vocab_size: int,
            struct_dim: int,
            num_classes: int,
            embed_dim: int = 64,
            gru_hidden: int = 64,
            struct_hidden: int = 128,
            dropout: float = 0.25,
        ) -> None:
            super().__init__()
            self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
            self.embed_drop = nn.Dropout(dropout * 0.6)
            self.bigru = nn.GRU(
                embed_dim,
                gru_hidden,
                num_layers=1,
                batch_first=True,
                bidirectional=True,
            )
            self.attention = AdditiveAttention(gru_hidden * 2)

            self.struct_net = nn.Sequential(
                nn.Linear(struct_dim, struct_hidden),
                nn.LayerNorm(struct_hidden),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(struct_hidden, struct_hidden),
                nn.LayerNorm(struct_hidden),
                nn.GELU(),
            )

            fused_dim = gru_hidden * 2 + struct_hidden
            self.fusion = nn.Sequential(
                nn.Linear(fused_dim, fused_dim),
                nn.LayerNorm(fused_dim),
                nn.GELU(),
                nn.Dropout(dropout),
            )
            self.classifier = nn.Linear(fused_dim, num_classes)

        def forward(
            self, token_ids: torch.Tensor, struct_vec: torch.Tensor
        ) -> Tuple[torch.Tensor, torch.Tensor]:
            mask = token_ids != 0
            has_any = mask.any(dim=1)
            if not has_any.all():
                mask = mask.clone()
                mask[~has_any, 0] = True

            emb = self.embed_drop(self.embedding(token_ids))
            seq_out, _ = self.bigru(emb)
            text_repr, attn_weights = self.attention(seq_out, mask)

            struct_repr = self.struct_net(struct_vec)
            fused = torch.cat([text_repr, struct_repr], dim=-1)
            fused = fused + self.fusion(fused)
            logits = self.classifier(fused)
            return logits, attn_weights


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -40.0, 40.0)))


def _gelu(x: np.ndarray) -> np.ndarray:
    vec_erf = np.vectorize(math.erf, otypes=[np.float32])
    return 0.5 * x * (1.0 + vec_erf(x / math.sqrt(2.0)))


def _layernorm(x: np.ndarray, w: np.ndarray, b: np.ndarray, eps: float = 1e-5) -> np.ndarray:
    mean = x.mean(axis=-1, keepdims=True)
    var = x.var(axis=-1, keepdims=True)
    return ((x - mean) / np.sqrt(var + eps)) * w + b


def _softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    shifted = x - np.max(x, axis=axis, keepdims=True)
    exp_x = np.exp(shifted)
    return exp_x / np.sum(exp_x, axis=axis, keepdims=True)


def _run_gru_direction(
    x: np.ndarray,
    w_ih: np.ndarray,
    w_hh: np.ndarray,
    b_ih: np.ndarray,
    b_hh: np.ndarray,
    reverse: bool = False,
) -> np.ndarray:
    # x: (B, L, E), hidden: H
    bsz, seq_len, _ = x.shape
    h_dim = w_hh.shape[1]
    h = np.zeros((bsz, h_dim), dtype=np.float32)
    outputs = np.zeros((bsz, seq_len, h_dim), dtype=np.float32)
    steps = range(seq_len - 1, -1, -1) if reverse else range(seq_len)

    for t in steps:
        gi = x[:, t, :] @ w_ih.T + b_ih
        gh = h @ w_hh.T + b_hh
        i_r, i_z, i_n = np.split(gi, 3, axis=-1)
        h_r, h_z, h_n = np.split(gh, 3, axis=-1)
        r_t = _sigmoid(i_r + h_r)
        z_t = _sigmoid(i_z + h_z)
        n_t = np.tanh(i_n + r_t * h_n)
        h = (1.0 - z_t) * n_t + z_t * h
        outputs[:, t, :] = h
    return outputs


class NumpyClinicalAttentionNet:
    """Exact NumPy mirror of PyTorch ClinicalAttentionNet for fast dependency-light cloud inference."""

    def __init__(self, weights: Dict[str, np.ndarray]) -> None:
        self.w = weights

    def forward(self, token_ids: np.ndarray, struct_vec: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        mask = token_ids != 0
        has_any = mask.any(axis=1)
        if not has_any.all():
            mask = mask.copy()
            mask[~has_any, 0] = True

        emb = self.w["embedding.weight"][token_ids]  # (B, L, E)
        fw = _run_gru_direction(
            emb,
            self.w["bigru.weight_ih_l0"],
            self.w["bigru.weight_hh_l0"],
            self.w["bigru.bias_ih_l0"],
            self.w["bigru.bias_hh_l0"],
            reverse=False,
        )
        bw = _run_gru_direction(
            emb,
            self.w["bigru.weight_ih_l0_reverse"],
            self.w["bigru.weight_hh_l0_reverse"],
            self.w["bigru.bias_ih_l0_reverse"],
            self.w["bigru.bias_hh_l0_reverse"],
            reverse=True,
        )
        seq_out = np.concatenate([fw, bw], axis=-1)  # (B, L, 2H)

        energy = np.tanh(seq_out @ self.w["attention.proj.weight"].T + self.w["attention.proj.bias"])
        attn_logits = (energy @ self.w["attention.score.weight"].T).squeeze(-1)
        attn_logits = np.where(mask, attn_logits, -1e9)
        attn_weights = _softmax(attn_logits, axis=-1)
        text_repr = np.einsum("bl,blh->bh", attn_weights, seq_out)

        s = struct_vec.astype(np.float32)
        s = s @ self.w["struct_net.0.weight"].T + self.w["struct_net.0.bias"]
        s = _layernorm(s, self.w["struct_net.1.weight"], self.w["struct_net.1.bias"])
        s = _gelu(s)
        s = s @ self.w["struct_net.4.weight"].T + self.w["struct_net.4.bias"]
        s = _layernorm(s, self.w["struct_net.5.weight"], self.w["struct_net.5.bias"])
        struct_repr = _gelu(s)

        fused = np.concatenate([text_repr, struct_repr], axis=-1)
        f = fused @ self.w["fusion.0.weight"].T + self.w["fusion.0.bias"]
        f = _layernorm(f, self.w["fusion.1.weight"], self.w["fusion.1.bias"])
        f = _gelu(f)
        fused = fused + f

        logits = fused @ self.w["classifier.weight"].T + self.w["classifier.bias"]
        return logits, attn_weights


class DLClassifierWrapper:
    """Training, temperature calibration, saving/loading, and explainable inference for ClinicalAttentionNet."""

    def __init__(
        self,
        model,
        vocab: ClinicalVocab,
        classes: List[str],
        symptom_names: List[str],
        max_len: int = 36,
        temperature: float = 1.0,
        numpy_net: NumpyClinicalAttentionNet | None = None,
    ) -> None:
        self.model = model
        self.numpy_net = numpy_net
        self.vocab = vocab
        self.classes = classes
        self.symptom_names = symptom_names
        self.max_len = max_len
        self.temperature = temperature
        if self.model is not None and HAS_TORCH:
            self.device = torch.device("cpu")
            self.model.to(self.device)
            self.model.eval()

    @classmethod
    def train_model(
        cls,
        train_texts: List[str],
        train_struct: np.ndarray,
        train_labels: np.ndarray,
        val_texts: List[str],
        val_struct: np.ndarray,
        val_labels: np.ndarray,
        classes: List[str],
        symptom_names: List[str],
        max_len: int = 36,
        epochs: int = 38,
        batch_size: int = 64,
        lr: float = 2.5e-3,
        seed: int = 42,
    ) -> "DLClassifierWrapper":
        if not HAS_TORCH:
            raise RuntimeError("PyTorch is required for training ClinicalAttentionNet.")
        torch.manual_seed(seed)
        np.random.seed(seed)

        vocab = ClinicalVocab.build(train_texts)
        x_train_tok = torch.tensor(
            [vocab.encode(t, max_len)[0] for t in train_texts], dtype=torch.long
        )
        x_train_st = torch.tensor(train_struct, dtype=torch.float32)
        y_train = torch.tensor(train_labels, dtype=torch.long)

        x_val_tok = torch.tensor(
            [vocab.encode(t, max_len)[0] for t in val_texts], dtype=torch.long
        )
        x_val_st = torch.tensor(val_struct, dtype=torch.float32)
        y_val = torch.tensor(val_labels, dtype=torch.long)

        model = ClinicalAttentionNet(
            vocab_size=len(vocab),
            struct_dim=train_struct.shape[1],
            num_classes=len(classes),
        )

        loader = DataLoader(
            TensorDataset(x_train_tok, x_train_st, y_train),
            batch_size=batch_size,
            shuffle=True,
        )
        optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
        criterion = nn.CrossEntropyLoss(label_smoothing=0.05)

        best_val_loss = float("inf")
        best_state = None

        for _ in range(epochs):
            model.train()
            for b_tok, b_st, b_y in loader:
                optimizer.zero_grad()
                logits, _ = model(b_tok, b_st)
                loss = criterion(logits, b_y)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                optimizer.step()
            scheduler.step()

            model.eval()
            with torch.no_grad():
                val_logits, _ = model(x_val_tok, x_val_st)
                val_loss = F.cross_entropy(val_logits, y_val).item()
                if val_loss < best_val_loss:
                    best_val_loss = val_loss
                    best_state = {k: v.clone() for k, v in model.state_dict().items()}

        if best_state is not None:
            model.load_state_dict(best_state)

        model.eval()
        with torch.no_grad():
            val_logits, _ = model(x_val_tok, x_val_st)
        log_temp = nn.Parameter(torch.zeros(1))
        temp_opt = torch.optim.LBFGS([log_temp], lr=0.05, max_iter=50)

        def _closure():
            temp_opt.zero_grad()
            t = torch.exp(log_temp).clamp(0.3, 5.0)
            loss = F.cross_entropy(val_logits / t, y_val)
            loss.backward()
            return loss

        temp_opt.step(_closure)
        temperature = float(torch.exp(log_temp).clamp(0.3, 5.0).item())
        np_weights = {k: v.detach().cpu().numpy() for k, v in model.state_dict().items()}

        return cls(
            model=model,
            vocab=vocab,
            classes=classes,
            symptom_names=symptom_names,
            max_len=max_len,
            temperature=temperature,
            numpy_net=NumpyClinicalAttentionNet(np_weights),
        )

    def predict_proba(self, texts: List[str], struct_vecs: np.ndarray) -> np.ndarray:
        if self.model is not None and HAS_TORCH:
            self.model.eval()
            tok_tensor = torch.tensor(
                [self.vocab.encode(t, self.max_len)[0] for t in texts], dtype=torch.long
            )
            st_tensor = torch.tensor(struct_vecs, dtype=torch.float32)
            with torch.no_grad():
                logits, _ = self.model(tok_tensor, st_tensor)
                probs = torch.softmax(logits / self.temperature, dim=-1)
            return probs.cpu().numpy()

        tok_arr = np.array([self.vocab.encode(t, self.max_len)[0] for t in texts], dtype=np.int64)
        logits, _ = self.numpy_net.forward(tok_arr, np.asarray(struct_vecs, dtype=np.float32))
        return _softmax(logits / self.temperature, axis=-1)

    def predict_with_explanation(
        self, text: str, struct_vec: np.ndarray, top_k: int = 3
    ) -> Dict:
        """Return calibrated probabilities, per-token attention weights, and symptom attribution."""
        ids, tokens = self.vocab.encode(text, self.max_len)
        n_sym = len(self.symptom_names)

        if self.model is not None and HAS_TORCH:
            self.model.eval()
            tok_tensor = torch.tensor([ids], dtype=torch.long)
            st_tensor = (
                torch.from_numpy(np.asarray(struct_vec, dtype=np.float32))
                .unsqueeze(0)
                .clone()
                .detach()
                .requires_grad_(True)
            )
            logits, attn = self.model(tok_tensor, st_tensor)
            probs = torch.softmax(logits / self.temperature, dim=-1).squeeze(0)
            top_idx = int(torch.argmax(probs).item())

            self.model.zero_grad()
            logits[0, top_idx].backward()
            grad = st_tensor.grad.squeeze(0).detach().numpy()
            saliency = grad * struct_vec
            attn_arr = attn.squeeze(0).detach().numpy()
            probs_np = probs.detach().numpy()
        else:
            tok_arr = np.array([ids], dtype=np.int64)
            st_arr = np.asarray(struct_vec, dtype=np.float32).reshape(1, -1)
            logits, attn = self.numpy_net.forward(tok_arr, st_arr)
            probs_np = _softmax(logits / self.temperature, axis=-1)[0]
            top_idx = int(np.argmax(probs_np))
            base_logit = float(logits[0, top_idx])
            saliency = np.zeros_like(struct_vec, dtype=np.float32)
            for idx in np.where(struct_vec > 0)[0]:
                masked = st_arr.copy()
                masked[0, idx] = 0.0
                m_logits, _ = self.numpy_net.forward(tok_arr, masked)
                saliency[idx] = base_logit - float(m_logits[0, top_idx])
            attn_arr = attn[0]

        pos_sal = saliency[:n_sym]
        neg_sal = saliency[n_sym:]
        symptom_attributions = []
        for i, sym in enumerate(self.symptom_names):
            if struct_vec[i] > 0:
                symptom_attributions.append((sym, float(pos_sal[i]), "present"))
            elif struct_vec[n_sym + i] > 0:
                symptom_attributions.append((sym, float(neg_sal[i]), "negated"))

        symptom_attributions.sort(key=lambda x: abs(x[1]), reverse=True)
        token_attentions = [
            {"token": tok, "weight": round(float(attn_arr[i]), 4)}
            for i, tok in enumerate(tokens)
        ]
        top_indices = np.argsort(probs_np)[::-1][:top_k]

        return {
            "probs": probs_np,
            "top_predictions": [
                {"disease": self.classes[i], "probability": float(probs_np[i])}
                for i in top_indices
            ],
            "token_attention": token_attentions,
            "symptom_attribution": [
                {"symptom": s, "impact": round(val, 4), "polarity": pol}
                for s, val, pol in symptom_attributions[:8]
            ],
        }

    def save(self, model_dir: Path) -> None:
        model_dir.mkdir(parents=True, exist_ok=True)
        if self.model is not None and HAS_TORCH:
            torch.save(self.model.state_dict(), model_dir / "clinical_attention_net.pt")
            np_weights = {k: v.detach().cpu().numpy() for k, v in self.model.state_dict().items()}
            np.savez_compressed(model_dir / "clinical_attention_weights.npz", **np_weights)
        elif self.numpy_net is not None:
            np.savez_compressed(model_dir / "clinical_attention_weights.npz", **self.numpy_net.w)
        meta = {
            "vocab": self.vocab.token_to_idx,
            "classes": self.classes,
            "symptom_names": self.symptom_names,
            "max_len": self.max_len,
            "temperature": self.temperature,
            "struct_dim": len(self.symptom_names) * 2,
        }
        (model_dir / "clinical_attention_meta.json").write_text(
            json.dumps(meta, indent=2), encoding="utf-8"
        )

    @classmethod
    def load(cls, model_dir: Path) -> "DLClassifierWrapper":
        meta = json.loads((model_dir / "clinical_attention_meta.json").read_text(encoding="utf-8"))
        vocab = ClinicalVocab(meta["vocab"])
        npz_path = model_dir / "clinical_attention_weights.npz"
        pt_path = model_dir / "clinical_attention_net.pt"

        numpy_net = None
        if npz_path.exists():
            with np.load(npz_path) as data:
                numpy_net = NumpyClinicalAttentionNet({k: data[k] for k in data.files})

        model = None
        if HAS_TORCH and pt_path.exists():
            torch.set_num_threads(1)
            model = ClinicalAttentionNet(
                vocab_size=len(vocab),
                struct_dim=meta["struct_dim"],
                num_classes=len(meta["classes"]),
            )
            state = torch.load(pt_path, map_location="cpu", weights_only=True)
            model.load_state_dict(state)
            if numpy_net is None:
                numpy_net = NumpyClinicalAttentionNet(
                    {k: v.detach().cpu().numpy() for k, v in state.items()}
                )

        if model is None and numpy_net is None:
            raise FileNotFoundError("No ClinicalAttentionNet weights found in model directory.")

        return cls(
            model=model,
            vocab=vocab,
            classes=meta["classes"],
            symptom_names=meta["symptom_names"],
            max_len=meta["max_len"],
            temperature=meta["temperature"],
            numpy_net=numpy_net,
        )
