"""Index the candidate passages once. Embed queries inside each timed graph call."""

import math
import re
from collections import Counter

import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer


def tokens(text):
    return re.findall(r"\w+", text.casefold())


def rank(scores):
    return sorted(scores, key=lambda key: (-scores[key], key))


def bm25(query, docs):
    counts = {k: Counter(tokens(t)) for k, t in docs.items()}
    n = len(docs)
    avg = sum(c.total() for c in counts.values()) / n
    scores = dict.fromkeys(docs, 0.0)
    for term in sorted(set(tokens(query))):
        df = sum(term in c for c in counts.values())
        idf = math.log(1 + (n - df + 0.5) / (df + 0.5))
        for k, c in counts.items():
            tf = c[term]
            scores[k] += idf * tf * 2.5 / (tf + 1.5 * (0.25 + 0.75 * c.total() / avg))
    return scores


def inputs_for(tokenizer, texts):
    batch = tokenizer.encode_batch(texts)
    return {
        key: np.array([getattr(t, attr) for t in batch], dtype=np.int64)
        for key, attr in [("input_ids", "ids"), ("attention_mask", "attention_mask"), ("token_type_ids", "type_ids")]
    }


class Index:
    def __init__(self, models, passages):
        self.tokenizer = Tokenizer.from_file(str(models / "tokenizer.json"))
        self.tokenizer.enable_truncation(max_length=256)
        self.tokenizer.enable_padding()
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 3
        self.model = ort.InferenceSession(str(models / "model.onnx"), opts, providers=["CPUExecutionProvider"])
        self.cross_tokenizer = Tokenizer.from_file(str(models / "rerank.json"))
        self.cross_tokenizer.enable_truncation(max_length=384)
        self.cross_tokenizer.enable_padding()
        self.cross = ort.InferenceSession(str(models / "rerank.onnx"), opts, providers=["CPUExecutionProvider"])
        texts = sorted(set(passages), key=lambda t: (len(t), t))
        self.vectors = {}
        for i in range(0, len(texts), 16):
            batch = texts[i : i + 16]
            self.vectors.update(zip(batch, self.embed(batch), strict=True))

    def embed(self, texts):
        inputs = inputs_for(self.tokenizer, texts)
        hidden = self.model.run(None, inputs)[0]
        summed = (hidden * inputs["attention_mask"][:, :, None]).sum(axis=1)
        return summed / np.linalg.norm(summed, axis=1, keepdims=True)

    def __call__(self, query, docs, config):
        q = self.embed([query])[0]
        dense = rank({k: self.vectors[t] @ q for k, t in docs.items()})
        if config == "rerank":
            candidates = dense[:5]
            inputs = inputs_for(self.cross_tokenizer, [(query, docs[k]) for k in candidates])
            scores = self.cross.run(None, inputs)[0].ravel()
            return rank(dict(zip(candidates, scores, strict=True)))[:2]
        if config != "hybrid":
            return dense[:2]
        fused = dict.fromkeys(docs, 0.0)
        for order in (dense, rank(bm25(query, docs))):
            for i, key in enumerate(order, 1):
                fused[key] += 1 / (10 + i)
        return rank(fused)[:2]
