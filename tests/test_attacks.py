import numpy as np

from clinbench.attacks.content_linkage import ContentLinkage
from clinbench.attacks.coretrieval import CoRetrieval
from clinbench.mechanisms.base import Context
from clinbench.metrics.retrieval import RecallAtK


def test_content_linkage_on_clean_vectors(corpus, hash_X):
    ctx = Context.build(hash_X, k=10)
    out = ContentLinkage().run(hash_X, hash_X, corpus, ctx)
    assert out["content_linkage_auc"] > 0.8


def test_coretrieval_attack_and_defences(corpus, hash_X):
    ctx = Context.build(hash_X, k=10)
    base = CoRetrieval(k=10, queries_per_record=2, cluster=False).run(hash_X, hash_X, corpus, ctx, rng=np.random.default_rng(0))
    assert base["coretrieval_auc"] > 0.8, base
    d0 = base["coretrieval_delta_cov"]
    pad = CoRetrieval(k=10, queries_per_record=2, pad_alpha=0.3, cluster=False).run(hash_X, hash_X, corpus, ctx, rng=np.random.default_rng(0))
    # padding: the covariance gap scales by (1-alpha)^2 = 0.49
    assert abs(pad["coretrieval_delta_cov"] / d0 - 0.49) < 0.12, (pad["coretrieval_delta_cov"], d0)
    drop = CoRetrieval(k=10, queries_per_record=2, drop_rho=0.5, cluster=False).run(hash_X, hash_X, corpus, ctx, rng=np.random.default_rng(0))
    assert abs(drop["coretrieval_delta_cov"] / d0 - 0.25) < 0.12
    buck = CoRetrieval(k=10, queries_per_record=2, bucket_B=5, cluster=False).run(hash_X, hash_X, corpus, ctx, rng=np.random.default_rng(0))
    # buckets: no linkage within a bucket
    assert abs(buck["coretrieval_auc_within_bucket"] - 0.5) < 0.08, buck


def test_recall_on_clean_vectors(corpus, hash_X):
    r = RecallAtK(k=10, metric="cosine").run(hash_X, hash_X, corpus)
    assert r["recall_at_k"] == 1.0 and r["self_retrieval_at_k"] == 1.0


def test_paircov_matches_dense():
    from clinbench.attacks.coretrieval import pair_cov
    rng = np.random.default_rng(3)
    n, q = 60, 200
    results = [rng.choice(n, size=rng.integers(1, 15), replace=False) for _ in range(q)]
    M = np.zeros((q, n))
    for t, S in enumerate(results):
        M[t, S] = 1.0
    mean = M.mean(0)
    C = M.T @ M / q - np.outer(mean, mean)
    pairs = rng.integers(0, n, size=(500, 2))
    vals, nq, mret, D = pair_cov(iter(results), n, pairs, dense=True, block=23, batch=37)
    assert nq == q and np.isclose(mret, M.sum(1).mean())
    assert np.allclose(vals, C[pairs[:, 0], pairs[:, 1]], atol=1e-6)
    assert np.allclose(D, C, atol=1e-6)


def test_within_bucket_auc_is_chance_with_unequal_patients():
    # patients of very different sizes: unmatched negatives would read bucket size as signal
    from clinbench.attacks.coretrieval import CoRetrieval
    from clinbench.data.base import Corpus, Record
    rng = np.random.default_rng(1)
    recs, X = [], []
    for s in range(60):
        c = 2 if s % 3 else 30
        centre = rng.normal(size=16)
        for j in range(c):
            recs.append(Record(rid=f"{s}-{j}", subject_id=str(s), text="x", phi=[], meta={}))
            X.append(centre + 0.3 * rng.normal(size=16))
    corpus = Corpus(name="t", records=recs)
    X = np.asarray(X, dtype=np.float32)
    ctx = type("C", (), {"k": 10, "metric": "cosine", "extra": {}})()
    out = CoRetrieval(k=5, queries_per_record=2, query_modes=("self",), bucket_B=6, cluster=False).run(
        X, X, corpus, ctx, rng=np.random.default_rng(0))
    assert abs(out["coretrieval_auc_within_bucket"] - 0.5) < 1e-9


def test_by_admission_splits_same_subject_pairs():
    # two admissions per patient; chunks of one admission share a centre, admissions do not
    from clinbench.attacks.coretrieval import CoRetrieval
    from clinbench.data.base import Corpus, Record
    rng = np.random.default_rng(2)
    recs, X = [], []
    for s in range(40):
        for h in range(2):
            centre = rng.normal(size=16)
            for j in range(4):
                recs.append(Record(rid=f"{s}-{h}-{j}", subject_id=str(s), text="x", phi=[],
                                   meta={"hadm_id": f"{s}-{h}"}))
                X.append(centre + 0.2 * rng.normal(size=16))
    corpus = Corpus(name="t", records=recs)
    X = np.asarray(X, dtype=np.float32)
    ctx = type("C", (), {"k": 10, "metric": "cosine", "extra": {}})()
    out = CoRetrieval(k=4, queries_per_record=2, query_modes=("self",), cluster=False, by_admission=True).run(
        X, X, corpus, ctx, rng=np.random.default_rng(0))
    assert out["n_pairs_same_admission"] + out["n_pairs_cross_admission"] == out["n_same_pairs"]
    assert out["coretrieval_auc_same_admission"] > 0.9 > 0.7 > out["coretrieval_auc_cross_admission"]
    assert 0 <= out["coretrieved_share_cross"] < out["coretrieved_share_same"] <= 1


def test_session_km_meta_vocabulary_keeps_frequent_codes():
    from clinbench.attacks.session_km import SessionKM
    from clinbench.data.base import Corpus, Record
    recs = [Record(rid=str(i), subject_id=str(i), text="x", phi=[],
                   meta={"conditions": ["common", "often", f"rare{i}"]}) for i in range(6)]
    c = Corpus(name="t", records=recs)
    assert SessionKM(source="meta")._trajectories(c)[0] == ("common", "often", "rare0")
    assert set(SessionKM(source="meta", meta_top_terms=2)._trajectories(c)) == {("common", "often")}
