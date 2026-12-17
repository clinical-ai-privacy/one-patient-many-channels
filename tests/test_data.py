
from clinbench.data.synthetic import SyntheticClinical


def test_synthetic_spans_exact(corpus):
    for r in corpus.records:
        assert r.phi, r.rid
        for s in r.phi:
            assert r.text[s.start:s.end] == s.text, (r.rid, s)
        assert 120 <= len(r.text.split()) <= 600


def test_synthetic_deterministic_and_longitudinal(corpus):
    again = SyntheticClinical(n_subjects=60, admissions=(2, 4), rare_fraction=0.15, seed=1).load()
    assert [r.text for r in again.records] == [r.text for r in corpus.records]
    s = corpus.summary()
    assert s["n_subjects"] == 60 and s["multi_admission_subjects"] == 60
    rare = sum(1 for r in corpus.records if r.meta["rare"])
    assert rare > 0
    # a subject keeps its name across admissions
    subs = corpus.subjects()
    for _sid, idxs in list(subs.items())[:10]:
        names = {next(s.text for s in corpus.records[i].phi if s.label == "PATIENT") for i in idxs}
        assert len(names) == 1


def test_subset_keeps_subjects_together(corpus):
    sub = corpus.subset(40, seed=0)
    assert len(sub) <= 40
    full = corpus.subjects()
    for sid, idxs in sub.subjects().items():
        assert len(idxs) == len(full[sid])


def test_save_load_roundtrip(corpus, tmp_path):
    from clinbench.data.base import Corpus
    p = tmp_path / "c.jsonl"
    corpus.save(p)
    c2 = Corpus.load(p)
    assert len(c2) == len(corpus) and c2[0].phi[0].text == corpus[0].phi[0].text


def test_chunking_remaps_phi_exactly(corpus):
    ch = corpus.chunked(40)
    assert len(ch) > len(corpus)
    assert {r.subject_id for r in ch} == {r.subject_id for r in corpus}
    for r in ch:
        assert 1 <= len(r.text.split()) <= 40
        for s in r.phi:
            assert r.text[s.start:s.end] == s.text, (r.rid, s)
    # every full span that lies inside a chunk survives chunking
    full = sum(len(r.phi) for r in corpus)
    kept = sum(len(r.phi) for r in ch)
    assert kept >= 0.8 * full
