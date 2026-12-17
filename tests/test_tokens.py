import numpy as np
import pytest

from clinbench.attacks.session_km import SessionKM
from clinbench.attacks.token_linkage import TokenLinkage
from clinbench.ledger.sessions import identification_after_session, km_suppress
from clinbench.mechanisms.base import Context
from clinbench.tokens import ProofError, QuorumError, TextVault, setup
from clinbench.tokens.elgamal import combine, keygen_threshold, partial_decrypt, verify_partial
from clinbench.tokens.group import G, P, Q, is_probable_prime


def test_group_constants():
    assert is_probable_prime(P) and is_probable_prime(Q) and (P - 1) % Q == 0 and Q.bit_length() == 256
    assert pow(G, Q, P) == 1 and G != 1


def test_threshold_open_pet_and_proofs():
    issuer, resolver, cust = setup(n=3, t=2)
    a1, a2, b = issuer.issue("s1"), issuer.issue("s1"), issuer.issue("s2")
    assert a1 != a2                                         # fresh randomness: unlinkable tokens
    q = ["c1", "c2"]
    assert resolver.open(a1, "a1", q, "dr", "care") == issuer.pseudonym("s1")
    assert resolver.open(issuer.rerandomize(a2), "a2", q, "dr", "care") == issuer.pseudonym("s1")
    assert resolver.same_subject(a1, a2, ("a1", "a2"), q, "reg", "dedup") is True
    assert resolver.same_subject(a1, b, ("a1", "b"), q, "reg", "dedup") is False
    with pytest.raises(QuorumError):
        resolver.open(a1, "a1", ["c1"], "dr", "care")
    cust[0].honest = False
    with pytest.raises(ProofError):
        resolver.open(a1, "a1", q, "dr", "care")
    cust[0].honest = True
    # below threshold nothing comes out; any 2 of 3 shares do
    key, shares = issuer.key, [c.share for c in cust]
    assert all(key.verify_share(s) for s in shares)
    assert combine(key, a1, [partial_decrypt(s, a1) for s in shares[1:]]) == issuer.pseudonym("s1")
    with pytest.raises(ValueError):
        combine(key, a1, [partial_decrypt(shares[0], a1)])
    pd = partial_decrypt(shares[0], a1)
    assert verify_partial(key, shares[0].public, a1, pd)
    assert not verify_partial(key, shares[1].public, a1, pd)
    log = resolver.log
    assert log.verify_chain() and log.count("open_result", status="opened") == 2 and log.count("open_result", status="rejected") == 1
    log.entries[1]["purpose"] = "tampered"
    assert not log.verify_chain()


def test_keygen_shapes():
    key, shares = keygen_threshold(5, 3)
    assert len(shares) == 5 and key.t == 3 and len(key.commitments) == 3


def test_text_vault_erasure():
    v = TextVault()
    v.put("r1", "s1", "Patient seen on 2020-01-02, name John.")
    v.put("r2", "s2", "Other note.")
    assert v.get("r1").startswith("Patient")
    assert v.erase("s1") == 1
    assert not v.readable("s1") and v.readable("s2") and "r1" not in v.blobs
    with pytest.raises(KeyError):
        v.put("r3", "s1", "late note")


def test_km_sessions_phase_transition():
    rng = np.random.default_rng(0)
    traj = [tuple(sorted(set(rng.choice(30, size=6, replace=False).tolist()))) for _ in range(400)]
    keep = km_suppress(traj, K=5, m=2)
    rel = [traj[i] for i in keep]
    r1 = identification_after_session(rel, 1, rng, K=5)
    r2 = identification_after_session(rel, 2, rng, K=5)
    r4 = identification_after_session(rel, 4, rng, K=5)
    assert r1["guarantee_lost_share"] == 0 and r2["guarantee_lost_share"] == 0
    assert r1["p_identify"] <= 0.2 + 1e-9 and r2["p_identify"] <= 0.2 + 1e-9
    assert r4["p_identify"] > r2["p_identify"]


def test_attacks_on_fixture(corpus, hash_X):
    ctx = Context.build(hash_X, k=10)
    out = TokenLinkage(n_open=4, n_pet=4, n_erase=1, max_tokens=60).run(hash_X, hash_X, corpus, ctx, rng=np.random.default_rng(0))
    assert out["open_correct_rate"] == 1.0 and out["corrupt_partial_caught_rate"] == 1.0
    assert out["pet_correct_rate"] == 1.0 and out["audit_chain_valid"] == 1.0
    assert out["below_threshold_recovers"] == 0.0 and out["erased_unreadable"] == 1.0
    assert 0.3 < out["token_pair_auc"] < 0.7
    s = SessionKM(K=3, m=1, extra_s=1).run(hash_X, hash_X, corpus, ctx, rng=np.random.default_rng(0))
    assert s["n_released"] >= 0 and "p_identify_s1" in s or s["n_released"] < 2


def test_export_safe_strips_all_text(tmp_path):
    import json

    from clinbench.export import export_safe
    secret = "Patient John Smith admitted"
    r = {"name": "x", "corpus": {"n_records": 2, "n_subjects": 1, "name": secret},
         "rows": [{"text_mode": "none", "mechanism": "identity", "a.auc": 0.7, "a.variant": {"x": secret},
                   "a.note": secret, "a._answers": [secret], "b.rids": ["r1"]}],
         "extras": {"k": [secret]}, "log": [secret], "config": {"dataset": {"path": secret}}}
    p = tmp_path / "results.json"
    p.write_text(json.dumps(r))
    txt = export_safe(p).read_text()
    assert secret not in txt and "r1" not in txt and "0.7" in txt


def test_coretrieval_stress_modes(corpus, hash_X):
    from clinbench.attacks.coretrieval import CoRetrieval
    ctx = Context.build(hash_X, k=10)
    a = CoRetrieval(k=10, query_modes=("heldout",), cluster=False).run(hash_X, hash_X, corpus, ctx, rng=np.random.default_rng(0))
    assert 0 <= a["coretrieval_auc"] <= 1 and 0 <= a["vector_auc"] <= 1
    b = CoRetrieval(k=10, queries_per_record=1, bucket_B=5, cluster=False).run(hash_X, hash_X, corpus, ctx, rng=np.random.default_rng(0))
    assert b["return_overhead"] > 1


def test_joint_linkage_oracle_beats_anchor(corpus, hash_X):
    from clinbench.attacks.joint_linkage import JointLinkage
    from clinbench.embed.embedders import HashEmbedder
    ch = corpus.chunked(60)
    X = HashEmbedder(dim=128).encode(ch.texts, cache=False)
    ctx = Context.build(X, k=10)
    o = JointLinkage(K=2, m=2, top_terms=25, n_targets=60, query_modes=("self",)).run(X, X, ch, ctx, rng=np.random.default_rng(0))
    assert o["n_released"] >= 10 and o["oracle.id_rate"] >= o["anchor.id_rate"]
    c = CoRetrievalCross(ch, X, ctx)
    assert 0 <= c <= 1


def CoRetrievalCross(corpus, X, ctx):
    from clinbench.attacks.coretrieval import CoRetrieval
    return CoRetrieval(k=10, queries_per_record=1, cluster=False, cross_record_only=True).run(X, X, corpus, ctx, rng=np.random.default_rng(0))["coretrieval_auc"]


def test_malleated_token_is_refused_at_every_level():
    from clinbench.tokens import UnissuedTokenError
    from clinbench.tokens.elgamal import Ciphertext
    from clinbench.tokens.group import exp, mul
    from clinbench.tokens.vault import token_digest
    issuer, resolver, cust = setup(n=3, t=2)
    a, b = issuer.issue("s1"), issuer.issue("s2")
    crafted = Ciphertext(mul(a.c1, exp(b.c1, 17)), mul(a.c2, exp(b.c2, 17)))
    with pytest.raises(UnissuedTokenError):
        resolver.open(crafted, "x", ["c1", "c2"], "dr", "care")
    with pytest.raises(UnissuedTokenError):
        resolver.same_subject(crafted, a, ("x", "a"), ["c1", "c2"], "dr", "care")
    with pytest.raises(UnissuedTokenError):
        resolver.open(a.rerandomized(issuer.key.pk), "y", ["c1", "c2"], "dr", "care")
    assert resolver.log.count("open_refused") == 2 and resolver.log.count("pet_refused") == 1
    # the custodian itself refuses, with or without a request, and a write to the book gains nothing
    with pytest.raises(UnissuedTokenError):
        cust[0].partial(a, 0)
    resolver.book.signatures[token_digest(crafted)] = (1, 1)
    seq = resolver.log.append("open", "r", "p", token_digest=token_digest(crafted), quorum=[("c1", "x")], status="requested")["seq"]
    with pytest.raises(UnissuedTokenError):
        cust[0].partial(crafted, seq)
    # a request names the token it opens: another token cannot use it
    seq = resolver.log.append("open", "r", "p", token_digest=token_digest(a), quorum=[("c1", "x")], status="requested")["seq"]
    with pytest.raises(UnissuedTokenError):
        cust[0].partial(b, seq)


def test_quorum_counts_each_custodian_once_and_erasure_stops_opening():
    from clinbench.tokens import UnissuedTokenError
    issuer, resolver, _ = setup(n=3, t=2)
    a = issuer.issue("s1")
    with pytest.raises(QuorumError):
        resolver.open(a, "a", ["c1", "c1"], "dr", "care")
    assert issuer.revoke("s1") == 1
    with pytest.raises(UnissuedTokenError):
        resolver.open(a, "a", ["c1", "c2"], "dr", "care")


def test_log_rewrite_and_truncation_are_detected_by_the_anchor():
    from clinbench.tokens import AuditLog
    log = AuditLog()
    for i in range(4):
        log.append("open", "r", "p", output=i)
    anchor = log.head()
    log.entries[0]["requester"] = "other"
    assert not log.verify_chain()
    log.entries[0]["hash"] = log._digest(log.entries[0])            # recomputed: the chain breaks next
    assert not log.verify_chain()
    log2 = AuditLog()
    for i in range(4):
        log2.append("open", "r", "p", output=i)
    a2 = log2.head()
    log2.entries = log2.entries[:2]                                 # truncation verifies alone...
    assert log2.verify_chain() and not log2.verify_chain(a2)        # ...and fails against the anchor
    assert anchor[0] == 4
