"""Optional cross-encoder verifier: re-scores (new prompt, cached prompt) pairs jointly.

A bi-encoder embeds each prompt separately, so it cannot see *which* words differ between two
prompts. A cross-encoder reads both prompts together and outputs P(same question). VeraCache uses
the bi-encoder (pgvector) to retrieve candidates and the cross-encoder to decide; the decision
threshold on the verifier score is calibrated with the same Clopper-Pearson procedure.

Runs on CPU with onnxruntime + tokenizers (both already installed by fastembed); no PyTorch.
Default model: cross-encoder/quora-distilroberta-base (Apache-2.0, trained on Quora Question Pairs),
int8-quantised ONNX export (83 MB).
"""

from __future__ import annotations

import os
import threading
from collections.abc import Sequence
from pathlib import Path

import numpy as np

DEFAULT_MODEL = "cross-encoder/quora-distilroberta-base"
DEFAULT_FILE = "onnx/model_quint8_avx2.onnx"


class CrossEncoderVerifier:
    def __init__(self, model: str = DEFAULT_MODEL, onnx_file: str = DEFAULT_FILE, max_length: int = 128):
        import onnxruntime as ort
        from tokenizers import Tokenizer

        if Path(model).is_dir():
            root = Path(model)
            tok_path, onnx_path = root / "tokenizer.json", root / onnx_file
        else:
            from huggingface_hub import hf_hub_download

            tok_path = hf_hub_download(model, "tokenizer.json")
            onnx_path = hf_hub_download(model, onnx_file)
        self.model_name = f"{model}#{onnx_file}"
        self.tok = Tokenizer.from_file(str(tok_path))
        self.tok.enable_truncation(max_length)
        self.tok.enable_padding(pad_id=self.tok.token_to_id("<pad>") or 1, pad_token="<pad>")
        so = ort.SessionOptions()
        so.intra_op_num_threads = int(os.getenv("VERIFIER_THREADS", "0")) or min(4, os.cpu_count() or 1)
        self.sess = ort.InferenceSession(str(onnx_path), so, providers=["CPUExecutionProvider"])
        self._inputs = {i.name for i in self.sess.get_inputs()}
        self._lock = threading.Lock()

    def score(self, pairs: Sequence[tuple[str, str]], batch: int = 32) -> np.ndarray:
        """P(same meaning) in [0, 1] for each (a, b) pair."""
        out = []
        for i in range(0, len(pairs), batch):
            enc = self.tok.encode_batch([(a, b) for a, b in pairs[i : i + batch]])
            feed = {
                "input_ids": np.array([e.ids for e in enc], dtype=np.int64),
                "attention_mask": np.array([e.attention_mask for e in enc], dtype=np.int64),
            }
            if "token_type_ids" in self._inputs:
                feed["token_type_ids"] = np.zeros_like(feed["input_ids"])
            with self._lock:
                logits = self.sess.run(None, feed)[0].reshape(-1)
            out.append(1.0 / (1.0 + np.exp(-logits)))
        return np.concatenate(out) if out else np.zeros(0)


def make_verifier(spec: str):
    """'' or 'none' -> None; 'cross-encoder' -> default model; otherwise '<hf-repo-or-dir>[#onnx-file]'."""
    if not spec or spec.lower() in ("none", "off", "false"):
        return None
    if spec == "cross-encoder":
        return CrossEncoderVerifier()
    model, _, f = spec.partition("#")
    return CrossEncoderVerifier(model, f or DEFAULT_FILE)
