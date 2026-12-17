import numpy as np

from clinbench.attacks.answer_leakage import AnswerLeakage
from clinbench.attacks.coretrieval import CoRetrieval
from clinbench.embed.embedders import HashEmbedder
from clinbench.mechanisms.base import Context
from clinbench.rag.agent import agentic_retrieve
from clinbench.rag.generate import DummyLLM, RAGPipeline
from clinbench.rag.graph import GraphIndex


def test_agentic_retrieve_multiplies_observed_sets(hash_X):
    Q = hash_X[:4]
    r0 = agentic_retrieve(Q, hash_X, hash_X, k=5, hops=0)
    r2 = agentic_retrieve(Q, hash_X, hash_X, k=5, hops=2, expansion_k=2)
    assert len(r0) == 4 and len(r2) == 4 + 4 * 2 + 4 * 2 * 2
    assert all(len(s) == 5 for s in r2)


def test_coretrieval_agentic_and_graph_modes(corpus, hash_X):
    ctx = Context.build(hash_X, k=10)
    base = CoRetrieval(k=10, queries_per_record=1, cluster=False).run(hash_X, hash_X, corpus, ctx, rng=np.random.default_rng(0))
    ag = CoRetrieval(k=10, queries_per_record=1, cluster=False, hops=1, expansion_k=2).run(hash_X, hash_X, corpus, ctx, rng=np.random.default_rng(0))
    assert ag["n_queries"] == base["n_queries"] * 3 and ag["hops"] == 1
    assert 0.0 <= ag["coretrieval_auc"] <= 1.0
    g = CoRetrieval(k=10, queries_per_record=1, cluster=False, retrieval="graph").run(hash_X, hash_X, corpus, ctx, rng=np.random.default_rng(0))
    assert g["retrieval"] == "graph" and "graph_entity_set_unique_share" in g
    assert 0.0 <= g["graph_entity_set_unique_share"] <= 1.0 and g["graph_subjects"] == 60


def test_graph_index_retrieval_and_uniqueness(corpus):
    G = GraphIndex(corpus)
    r = corpus.records[0]
    ids = G.retrieve(r.text, k=10)
    assert len(ids) > 0 and 0 in ids                       # a chunk retrieves itself through its entities
    u = G.uniqueness(drop_phi=True)
    assert u["graph_subjects"] == 60 and 0.0 <= u["graph_superset_unique_share"] <= 1.0
    u2 = G.uniqueness(drop_phi=False)
    assert u2["graph_entity_set_unique_share"] >= u["graph_entity_set_unique_share"]   # PHI nodes only add uniqueness


def test_rag_pipeline_with_dummy_llm_and_answer_leakage(corpus, hash_X):
    emb = HashEmbedder(dim=128)
    pipe = RAGPipeline(corpus, hash_X, lambda t: emb.encode(t, cache=False), DummyLLM(), k=3)
    answer, ids, prompt = pipe.answer("chest pain and shortness of breath", instruction="Summarise.")
    assert len(ids) == 3 and "Document 1" in prompt and len(answer) > 0
    ctx = Context.build(hash_X, k=10)
    out = AnswerLeakage(llm="dummy", n_questions=5, k=3).run(hash_X, hash_X, corpus, ctx,
                                                             embed_fn=lambda t: emb.encode(t, cache=False),
                                                             rng=np.random.default_rng(0))
    assert out["n_answers"] == 5 and out["answer_context_8gram_containment"] > 0.0      # the echo leaks context
    assert 0.0 <= out["answer_phi_original_rate"] <= 1.0
    assert len(out["_answers"]) == 5
