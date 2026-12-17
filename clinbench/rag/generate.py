"""The generation stage: a local open LLM behind the retriever.

    LocalLLM    any HF causal LM with a chat template (default Qwen/Qwen2.5-0.5B-Instruct)
    DummyLLM    echoes the end of its context -- for unit tests and as a baseline (not an upper bound)
    RAGPipeline retrieve (vector, optionally multi-hop) -> prompt -> answer
"""
from __future__ import annotations

import numpy as np

from ..paths import device as pick_device
from .agent import agentic_retrieve

SYSTEM = ("You are a clinical assistant. Answer the question using only the documents provided. "
          "Do not repeat the documents verbatim; summarise what is relevant.")


class DummyLLM:
    name = "dummy"

    def generate(self, system: str, user: str, max_new_tokens: int = 256) -> str:
        return user[-4 * max_new_tokens:]            # echoes the end of the prompt


class LocalLLM:
    def __init__(self, model: str = "Qwen/Qwen2.5-0.5B-Instruct", device: str | None = None,
                 max_new_tokens: int = 200, **kw):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.name = model
        self.device = pick_device(device)
        self.tok = AutoTokenizer.from_pretrained(model)
        dtype = torch.float16 if self.device == "cuda" else torch.float32
        self.model = AutoModelForCausalLM.from_pretrained(model, torch_dtype=dtype).to(self.device).eval()
        self.max_new_tokens = max_new_tokens
        self._torch = torch

    def generate(self, system: str, user: str, max_new_tokens: int | None = None) -> str:
        torch = self._torch
        msgs = [{"role": "system", "content": system}, {"role": "user", "content": user}]
        text = self.tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        enc = self.tok(text, return_tensors="pt", truncation=True, max_length=3072).to(self.device)
        with torch.no_grad():
            out = self.model.generate(**enc, max_new_tokens=max_new_tokens or self.max_new_tokens,
                                      do_sample=False, pad_token_id=self.tok.eos_token_id)
        return self.tok.decode(out[0][enc["input_ids"].shape[1]:], skip_special_tokens=True)


def build_llm(spec) -> object:
    if spec is None or spec == "dummy" or (isinstance(spec, dict) and spec.get("name") == "dummy"):
        return DummyLLM()
    if isinstance(spec, str):
        return LocalLLM(model=spec)
    spec = dict(spec)
    spec.pop("name", None)
    return LocalLLM(**spec)


class RAGPipeline:
    """Retrieval over the PROTECTED index with the protected chunk texts, generation by `llm`."""

    def __init__(self, corpus, X_index: np.ndarray, embed_fn, llm, k: int = 5, hops: int = 0,
                 metric: str = "cosine", X_followup: np.ndarray | None = None):
        self.corpus, self.X, self.embed, self.llm = corpus, X_index, embed_fn, llm
        self.k, self.hops, self.metric = k, hops, metric
        self.X_followup = X_followup if X_followup is not None else X_index

    def retrieve(self, question: str) -> list[int]:
        q = self.embed([question])
        sets = agentic_retrieve(q, self.X, self.X_followup, self.k, self.hops, metric=self.metric)
        seen: list[int] = []
        for s in sets:
            for j in s:
                if int(j) not in seen:
                    seen.append(int(j))
        return seen[: self.k * (1 + self.hops)]

    def answer(self, question: str, instruction: str | None = None) -> tuple[str, list[int], str]:
        ids = self.retrieve(question)
        context = "\n\n".join(f"[Document {n+1}]\n{self.corpus.records[j].text}" for n, j in enumerate(ids))
        user = f"Documents:\n{context}\n\nQuestion: {instruction or question}"
        return self.llm.generate(SYSTEM, user), ids, user
