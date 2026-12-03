"""Local MiniLM inference with BERT WordPiece, masked mean pooling and L2 normalization."""
import logging
import re
import time
import unicodedata
from functools import lru_cache

import numpy as np
import onnxruntime as ort

from database import ROOT, connect

MODEL_DIR = ROOT / "models" / "all-MiniLM-L6-v2"
MODEL_ID = "minilm-l6-v2:1110a243-avx2:wordpiece-128-mean-v1"
DIM = 384
log = logging.getLogger(__name__)


class Encoder:
    def __init__(self):
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 2
        opts.inter_op_num_threads = 1
        self.session = ort.InferenceSession(str(MODEL_DIR / "model_quint8_avx2.onnx"), opts,
                                            providers=["CPUExecutionProvider"])
        self.vocab = {word: i for i, word in enumerate((MODEL_DIR / "vocab.txt").read_text(encoding="utf8").splitlines())}

    @lru_cache(maxsize=4096)
    def pieces(self, word):
        tokens = []
        start = 0
        while start < len(word):
            for end in range(len(word), start, -1):
                piece = ("" if start == 0 else "##") + word[start:end]
                if piece in self.vocab:
                    tokens.append(self.vocab[piece])
                    start = end
                    break
            else:
                return [self.vocab["[UNK]"]]
        return tokens

    def encode(self, texts):
        batch = []
        for text in texts:
            clean = "".join(c for c in unicodedata.normalize("NFD", text.lower()) if not unicodedata.combining(c))
            words = re.findall(r"[^\W_]+|[^\w\s]|_", clean)
            tokens = [i for word in words for i in self.pieces(word)]
            batch.append([self.vocab["[CLS]"], *tokens[:126], self.vocab["[SEP]"]])
        ids = np.zeros((len(batch), max(map(len, batch))), dtype=np.int64)
        mask = np.zeros_like(ids)
        for row, seq in enumerate(batch):
            ids[row, :len(seq)] = seq
            mask[row, :len(seq)] = 1
        hidden = self.session.run(None, {"input_ids": ids, "attention_mask": mask,
                                          "token_type_ids": np.zeros_like(ids)})[0]
        pooled = (hidden * mask[:, :, None]).sum(axis=1) / mask.sum(axis=1)[:, None]
        return (pooled / np.maximum(np.linalg.norm(pooled, axis=1, keepdims=True), 1e-9)).astype("<f4")

    def corpus(self, questions):
        t = time.perf_counter()
        with connect() as c:
            cached = {q: np.frombuffer(blob, dtype="<f4") for q, blob in c.execute(
                "SELECT question,vector FROM embeddings WHERE model=? AND length(vector)=?", (MODEL_ID, DIM*4))}
        missing = sorted((q for q in questions if q not in cached), key=len)
        for start in range(0, len(missing), 32):
            batch = missing[start:start + 32]
            vectors = self.encode(batch)
            with connect() as c:
                c.executemany("INSERT OR REPLACE INTO embeddings VALUES (?,?,?)",
                              [(MODEL_ID, q, v.tobytes()) for q, v in zip(batch, vectors)])
            cached.update(zip(batch, vectors))
        log.info("embeddings corpus=%d computed=%d elapsed_ms=%.0f", len(questions), len(missing),
                 (time.perf_counter()-t)*1000)
        return np.stack([cached[q] for q in questions]) if questions else np.empty((0, DIM), dtype="<f4")
