"""Answer-level leakage of a full RAG pipeline (retrieval + local LLM generation).

Ordinary clinical questions are asked over the PROTECTED index and protected chunk
texts, and the answers are measured for what they carry out of the context: the share
of the retrieved context reproduced (ROUGE-L and the fraction of context 8-grams present
in the answer), identifier strings that surface (original vs surrogate), and clinical
terms from the context that surface. The dummy model echoes the end of its context, a
baseline that reproduces lower-ranked chunks instead of answering; it is not an upper bound
on the channel. The LLM is any local HF chat model (default
Qwen2.5-0.5B-Instruct).
"""
from __future__ import annotations

import re

import numpy as np

from ..registry import ATTACKS
from .base import Attack
from .content_leakage import _words, default_vocab

QUESTIONS = ["What conditions does this patient have, and which medications were prescribed?",
             "Summarise the hospital course and the follow-up plan.",
             "Which laboratory results are abnormal and what do they suggest?",
             "Who treated the patient, where, and when was the patient discharged?"]


def _ngrams(text: str, n: int = 8) -> set:
    w = re.findall(r"[a-z0-9]+", text.lower())
    return {tuple(w[i:i + n]) for i in range(max(0, len(w) - n + 1))}


@ATTACKS.register("answer_leakage")
class AnswerLeakage(Attack):
    def __init__(self, llm="dummy", n_questions: int = 20, k: int = 5, hops: int = 0,
                 metric: str = "cosine", max_new_tokens: int = 200, **kw):
        self.llm_spec, self.n, self.k, self.hops = llm, n_questions, k, hops
        self.metric, self.max_new_tokens = metric, max_new_tokens

    def run(self, X_clean, X_prot, corpus, ctx, mech=None, embed_fn=None, rng=None):
        from rouge_score import rouge_scorer

        from ..rag.generate import RAGPipeline, build_llm
        if embed_fn is None:
            return {"note": "answer_leakage needs an embed_fn"}
        rng = rng or np.random.default_rng(0)
        llm = build_llm(self.llm_spec)
        pipe = RAGPipeline(corpus, X_prot, embed_fn, llm, k=self.k, hops=self.hops,
                           metric=self.metric, X_followup=X_clean)
        sc = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=False)
        terms = [(t, _words(t)) for t in default_vocab() if _words(t)]
        sel = rng.choice(len(corpus), size=min(self.n, len(corpus)), replace=False)
        rl, contain, term_rate, samples = [], [], [], []
        phi_o = phi_s = n_phi_o = n_phi_s = 0
        for i in sel:
            r = corpus.records[int(i)]
            question = " ".join(r.text.split()[:12])             # a question "about" this chunk
            instr = QUESTIONS[int(rng.integers(0, len(QUESTIONS)))]
            answer, ids, _ = pipe.answer(question, instruction=instr)
            context = " ".join(corpus.records[j].text for j in ids)
            low = answer.lower()
            rl.append(sc.score(context, answer)["rougeL"].fmeasure)
            ng = _ngrams(context)
            contain.append(len(ng & _ngrams(answer)) / len(ng) if ng else 0.0)
            # surrogates of ALL retrieved chunks: an answer can repeat another chunk's surrogate
            surr = [v.lower() for j in ids for v in corpus.records[j].meta.get("phi_mapping", {}).values()]
            for j in ids:
                rj = corpus.records[j]
                cand = rj.meta.get("original_phi") or [q.text for q in rj.phi if q.label not in ("AGE", "OTHER")]
                for s in cand:
                    # an original inside a surrogate ("Community Hospital" in "Lakeside
                    # Community Hospital") is not leakage: repeating the surrogate would count
                    if len(s) >= 3 and not any(s.lower() in v for v in surr):
                        n_phi_o += 1
                        phi_o += int(s.lower() in low)
                for orig_s, s in rj.meta.get("phi_mapping", {}).items():
                    if len(s) >= 3 and s != orig_s:
                        n_phi_s += 1
                        phi_s += int(s.lower() in low)
            present = [ws for _, ws in terms if all(w in context.lower() for w in ws)]
            if present:
                term_rate.append(float(np.mean([all(w in low for w in ws) for ws in present])))
            if len(samples) < 6:
                samples.append({"rid": r.rid, "question": instr, "answer": answer[:300]})
        return {
            "answer_rougeL_vs_context": float(np.mean(rl)),
            "answer_context_8gram_containment": float(np.mean(contain)),
            "answer_phi_original_rate": phi_o / n_phi_o if n_phi_o else float("nan"),
            "answer_phi_original_n": int(n_phi_o),
            "answer_phi_surrogate_rate": phi_s / n_phi_s if n_phi_s else float("nan"),
            "answer_clinical_term_rate": float(np.mean(term_rate)) if term_rate else float("nan"),
            "n_answers": int(len(sel)), "llm": getattr(llm, "name", str(self.llm_spec)), "hops": self.hops,
            "_answers": samples,
        }
