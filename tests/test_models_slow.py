"""Needs the downloaded models; run with CLINBENCH_SLOW=1 .venv/bin/pytest tests/test_models_slow.py"""
import os

import numpy as np
import pytest

slow = pytest.mark.skipif(os.environ.get("CLINBENCH_SLOW") != "1", reason="set CLINBENCH_SLOW=1")


@slow
def test_gtr_vec2text_shape():
    from clinbench.embed.embedders import GTRVec2Text
    texts = ["The patient was admitted with chest pain and shortness of breath.",
             "Discharge medications include metformin 500 mg twice daily and lisinopril.",
             "Follow-up appointment scheduled with cardiology in two weeks.",
             "Laboratory data showed elevated creatinine and mild anemia."]
    X = GTRVec2Text().encode(texts, cache=False)
    assert X.shape == (4, 768) and np.isfinite(X).all()


@slow
def test_hf_ner_detector_recall(corpus):
    from clinbench.phi.detectors import HFTokenClassifier, span_prf
    det = HFTokenClassifier()
    recs = corpus.records[:20]
    pred = [s for r in recs for s in det.detect(r.text, r)]
    gold = [s for r in recs for s in r.phi]
    m = span_prf(pred, gold)
    print({k: round(v["recall"], 3) for k, v in m.items()})
    assert m["PATIENT"]["recall"] > 0.7 and m["DATE"]["recall"] > 0.8
