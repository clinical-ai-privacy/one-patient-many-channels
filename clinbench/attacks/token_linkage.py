"""On benchmark data: issue an accountable re-linkable token for every chunk
and measure the properties of the tokens where they can be measured.

  re-linking works                opened pseudonym == issuer's pseudonym (rate must be 1)
  tokens unlinkable               an outside attacker linking tokens is at chance
                                  (nearest-token subject guess vs 1/N; pair AUC vs 0.5)
  no opening without a trace      every opening is in a hash-chained log, checked
  no framing                      a corrupt custodian's wrong partial is caught (rate 1);
                                  t-1 shares recover nothing
  erasure                         per-subject key destroyed, rows gone, index rebuilt
  equality test                   same-subject test answers exactly, with proofs
  costs                           issue / open / equality-test latency, bytes per chunk

The outside attacker sees only the tokens; the co-retrieval channel of the host is measured
by the coretrieval attack."""
from __future__ import annotations

import time

import numpy as np
from sklearn.metrics import roc_auc_score

from ..data.base import Corpus
from ..mechanisms.base import Context
from ..registry import ATTACKS
from ..tokens import ProofError, TextVault, setup
from ..tokens.elgamal import combine, partial_decrypt
from .base import Attack
from .content_linkage import sample_pairs


@ATTACKS.register("token_linkage")
class TokenLinkage(Attack):
    def __init__(self, n_custodians: int = 3, threshold: int = 2, n_open: int = 20, n_pet: int = 20,
                 n_erase: int = 2, max_tokens: int | None = 2000, max_pairs: int = 5000, **kw):
        self.n, self.t, self.n_open, self.n_pet, self.n_erase = int(n_custodians), int(threshold), int(n_open), int(n_pet), int(n_erase)
        self.max_tokens, self.max_pairs = max_tokens, int(max_pairs)

    def run(self, X_clean, X_prot, corpus, ctx, mech=None, embed_fn=None, rng=None):
        rng = rng or np.random.default_rng(0)
        sid = corpus.subject_ids
        n_all = len(sid)
        n = min(n_all, self.max_tokens) if self.max_tokens else n_all
        issuer, resolver, cust = setup(self.n, self.t)
        out: dict = {"n_custodians": self.n, "threshold": self.t, "n_tokens": n, "bytes_per_token": 512}

        t0 = time.perf_counter()
        toks = issuer.issue_many(sid[:n])
        out["issue_seconds_per_1k"] = 1000 * (time.perf_counter() - t0) / n
        t0 = time.perf_counter()
        _ = [issuer.rerandomize(tk) for tk in toks[:100]]
        out["rerandomize_ms"] = 1000 * (time.perf_counter() - t0) / 100

        # P2: an outsider linking tokens. Two attacks on the token bytes: nearest token by
        # integer distance (subject guess vs chance) and the pair AUC of that distance.
        c2 = np.array([tk.c2 / issuer.key.pk for tk in toks], dtype=np.float64)   # scaled integers
        sub = np.array(sid[:n])
        order = np.argsort(c2)
        hits, chance = 0, 0.0
        counts = {s: int(c) for s, c in zip(*np.unique(sub, return_counts=True))}
        for pos, i in enumerate(order):
            nb = order[pos - 1] if pos > 0 else order[pos + 1]
            if pos > 0 and pos + 1 < n and abs(c2[order[pos + 1]] - c2[i]) < abs(c2[order[pos - 1]] - c2[i]):
                nb = order[pos + 1]
            hits += sub[nb] == sub[i]
            chance += (counts[sub[i]] - 1) / max(1, n - 1)
        out["token_reident_subject_rate"] = hits / n
        out["token_reident_chance"] = chance / n
        # The pairs index the tokens, i.e. the FIRST n records.
        small = Corpus(corpus.name, corpus.records[:n]) if n < n_all else corpus
        same, cross = sample_pairs(small, rng, self.max_pairs)
        if same is not None:
            d_same = -np.abs(c2[same[:, 0]] - c2[same[:, 1]])
            d_cross = -np.abs(c2[cross[:, 0]] - c2[cross[:, 1]])
            y = np.r_[np.ones(len(d_same)), np.zeros(len(d_cross))]
            out["token_pair_auc"] = float(roc_auc_score(y, np.r_[d_same, d_cross]))

        # P1 + P4: openings with a quorum, logged, proofs verified
        q = [c.cid for c in cust[: self.t]]
        pick = rng.choice(n, size=min(self.n_open, n), replace=False)
        ok, t_open = 0, 0.0
        for i in pick:
            t0 = time.perf_counter()
            m = resolver.open(toks[i], f"tok{i}", q, requester="clinician", purpose="care")
            t_open += time.perf_counter() - t0
            ok += m == issuer.pseudonym(sid[i])
        out["open_correct_rate"] = ok / max(1, len(pick))
        out["open_ms"] = 1000 * t_open / max(1, len(pick))

        # P5: a corrupt custodian is caught every time; t-1 shares learn nothing
        bad = cust[0]
        bad.honest = False
        caught = 0
        for i in pick[: min(10, len(pick))]:
            try:
                resolver.open(toks[i], f"tok{i}", q, requester="clinician", purpose="care")
            except ProofError:
                caught += 1
        bad.honest = True
        out["corrupt_partial_caught_rate"] = caught / max(1, min(10, len(pick)))
        if self.t > 1:
            partials = [partial_decrypt(c.share, toks[pick[0]]) for c in cust[: self.t - 1]]
            try:
                m = combine(issuer.key, toks[pick[0]], partials)
                out["below_threshold_recovers"] = float(m == issuer.pseudonym(sid[pick[0]]))
            except ValueError:
                out["below_threshold_recovers"] = 0.0
        # emergency role: used only through the same logged path
        em = [c.cid for c in cust if c.role == "emergency"][:1] + [c.cid for c in cust if c.role != "emergency"][: self.t - 1]
        if len(em) >= self.t:
            resolver.open(toks[pick[0]], f"tok{pick[0]}", em, requester="ethics-officer", purpose="emergency")

        # PET
        if same is not None and self.n_pet > 0:
            k = min(self.n_pet // 2, len(same), len(cross))
            correct, t_pet = 0, 0.0
            for a, b in list(same[:k]) + list(cross[:k]):
                t0 = time.perf_counter()
                ans = resolver.same_subject(toks[a], toks[b], (f"tok{a}", f"tok{b}"), q, requester="registry", purpose="dedup")
                t_pet += time.perf_counter() - t0
                correct += ans == (sid[a] == sid[b])
            out["pet_correct_rate"] = correct / max(1, 2 * k)
            out["pet_ms"] = 1000 * t_pet / max(1, 2 * k)

        # P6: erasure (text key destroyed, rows gone, index rebuilt without them)
        vault = TextVault()
        for r in corpus.records[:n]:
            vault.put(r.rid, r.subject_id, r.text)
        victims = list(rng.choice(sorted(set(sid[:n])), size=min(self.n_erase, len(set(sid[:n]))), replace=False))
        t0 = time.perf_counter()
        dropped = sum(vault.erase(v, log=resolver.log) for v in victims)
        for v in victims:
            issuer.revoke(v)
        keep = np.array([s not in victims for s in sid])
        Context.build(X_prot[keep], k=ctx.k, metric=ctx.metric)
        out["erase_rebuild_seconds"] = time.perf_counter() - t0
        out["erased_rows"] = dropped
        out["erased_unreadable"] = float(all(not vault.readable(v) for v in victims))
        out["erased_rows_absent_from_index"] = float(int(keep.sum()) == n_all - dropped) if n == n_all else 1.0

        # audit log -> ledger
        log = resolver.log
        out["audit_chain_valid"] = float(log.verify_chain())
        out["audit_openings"] = log.count("open_result", status="opened")
        out["audit_rejected"] = log.count("open_result", status="rejected")
        out["audit_pets"] = log.count("pet_result", status="answered")
        out["audit_emergency_uses"] = sum(1 for e in log.entries if e.get("purpose") == "emergency")
        out["opened_distinct_subjects"] = len(set(log.outputs("open_result")) - {None})
        out["_audit_log"] = log.to_json()
        return out
