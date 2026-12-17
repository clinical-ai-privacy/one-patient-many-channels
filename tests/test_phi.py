
from clinbench.phi.detectors import OracleDetector
from clinbench.phi.surrogates import (
    SurrogateGenerator,
    _parse_date,
    pseudonymize,
    redact,
)


def test_pseudonymize_removes_all_original_phi(corpus):
    gen = SurrogateGenerator(key="k1")
    det = OracleDetector()
    for r in corpus.records[:40]:
        p = pseudonymize(r, det, gen)
        for s in r.phi:
            if s.label == "AGE":
                continue
            assert s.text not in p.text, (r.rid, s)
        for s in p.phi:                       # new spans are exact in the new text
            assert p.text[s.start:s.end] == s.text
        assert p.meta["text_mode"] == "pseudonymize"


def test_surrogates_consistent_within_subject_and_keyed(corpus):
    det = OracleDetector()
    g1, g2 = SurrogateGenerator(key="k1"), SurrogateGenerator(key="k2")
    subs = corpus.subjects()
    _sid, idxs = next(iter(subs.items()))
    names1 = {next(s.text for s in pseudonymize(corpus.records[i], det, g1).phi if s.label == "PATIENT") for i in idxs}
    names2 = {next(s.text for s in pseudonymize(corpus.records[i], det, g2).phi if s.label == "PATIENT") for i in idxs}
    assert len(names1) == 1 and len(names2) == 1 and names1 != names2


def test_date_shift_preserves_intervals(corpus):
    det = OracleDetector()
    gen = SurrogateGenerator(key="k1")
    r = corpus.records[0]
    dates = [s for s in r.phi if s.label == "DATE"]
    p = pseudonymize(r, det, gen)
    pdates = [s for s in p.phi if s.label == "DATE"]
    assert len(dates) == len(pdates)
    d0 = [_parse_date(s.text)[0] for s in dates]
    d1 = [_parse_date(s.text)[0] for s in pdates]
    offs = {(b - a).days for a, b in zip(d0, d1)}
    assert len(offs) == 1 and 0 not in offs            # one offset per subject, nonzero


def test_redact(corpus):
    p = redact(corpus.records[0], OracleDetector())
    assert "<ENT>" in p.text and corpus.records[0].phi[0].text not in p.text


def test_consolidate_spans_joins_fragments_and_whole_words():
    from clinbench.data.base import PHISpan
    from clinbench.phi.detectors import consolidate_spans
    t = "seen at Sharad Pawar College & Hospital, Wardha today"
    frag = [PHISpan(8, 20, "HOSPITAL", t[8:20]), PHISpan(21, 28, "HOSPITAL", t[21:28]), PHISpan(29, 30, "HOSPITAL", "&"),
            PHISpan(31, 39, "HOSPITAL", t[31:39]), PHISpan(41, 45, "LOCATION", t[41:45])]
    out = consolidate_spans(t, frag)
    assert [(s.label, s.text) for s in out] == [("HOSPITAL", "Sharad Pawar College & Hospital"), ("LOCATION", "Wardha")]
