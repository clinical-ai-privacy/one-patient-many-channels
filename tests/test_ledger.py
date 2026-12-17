import gzip
import math

import numpy as np
import pytest

from clinbench.attacks.content_leakage import content_leakage, default_vocab
from clinbench.data.mimic4_note import MIMIC4Note
from clinbench.ledger import (
    RiskLedger,
    calibrate_sigma,
    cap_deterministic,
    cap_dp,
    cap_k_anonymity,
    cap_partition,
    cap_pseudonymized_text,
    floor_from_hit_rate,
    gaussian_loss_tail,
    report_from_results,
    table,
)


def test_caps_formulas():
    assert cap_deterministic([1, 1, 2, 3, 3, 3]) == pytest.approx(math.log2(3))
    assert cap_partition([5, 7, 9]) == pytest.approx(math.log2(3))
    assert cap_k_anonymity(6184, 5) == pytest.approx(10.272, abs=1e-3)
    assert cap_dp(1.0) == pytest.approx(1.4427, abs=1e-3)
    assert cap_pseudonymized_text(1.0, 60, 1000) == 0.0
    assert cap_pseudonymized_text(0.97, 60, 1000) > 9.0           # P_leak 0.84 -> nearly log2(N)


def test_floor_and_wilson():
    f = floor_from_hit_rate(0.0396, 1 / 1500, n_trials=1500)
    assert f["floor_bits"] == pytest.approx(math.log2(59.4), abs=0.05)
    lo, hi = f["floor_bits_ci"]
    assert lo < f["floor_bits"] < hi


def test_a_channel_that_singles_out_one_patient_is_refused():
    # Y = X for one patient, nothing otherwise: 1 bit of maximal leakage, posterior 1
    subj = [f"s{i}" for i in range(1000)]
    L = RiskLedger(subjects=subj, tau=0.09)
    L.partition("singles out s0", "host", {s: (s if s == "s0" else "rest") for s in subj})
    assert L.account()["s0"]["rho"] == 1.0 and not L.admit()


def test_an_authorized_opening_leaves_the_rule():
    L = RiskLedger(subjects=[f"s{i}" for i in range(1000)], tau=0.09)
    L.expose("token opened", "auditor", ["s0"])
    acc = L.account()
    assert acc["s0"]["rho"] == 1.0 and not acc["s0"]["admitted"]
    assert acc["s1"]["rho"] == pytest.approx(1 / 999) and acc["s1"]["admitted"]
    assert L.admit()                                  # the exposed patient leaves the rule
    assert L.summary()["exposed"] == 1 and L.summary()["max_rho"] == pytest.approx(1 / 999)


def test_opened_patients_leave_the_others_sets():
    subj = [f"s{i}" for i in range(12)]
    L = RiskLedger(subjects=subj, tau=0.09)
    L.partition("bucket", "host", {s: 0 for s in subj})
    L.expose("opened", "host", subj[:11])
    assert L.account()["s11"]["anonymity_set"] == 1 and L.account()["s11"]["rho"] == 1.0
    assert not L.admit(["host"])                      # s11 is not exposed, but alone in its bucket


def test_one_opening_in_a_bucket():
    # a bucket of 13 survives one opening (12 left); a bucket of exactly 12 does not (1/11 > tau)
    for size, admitted in ((13, True), (12, False)):
        subj = [f"s{i}" for i in range(size)]
        L = RiskLedger(subjects=subj, tau=0.09)
        L.partition("bucket", "host", {s: 0 for s in subj})
        assert L.admit(["host"])
        L.expose("opened", "host", ["s0"])
        assert L.admit(["host"]) is admitted


def test_opening_in_another_view_and_unknown_channels():
    subj = [f"s{i}" for i in range(12)]
    L = RiskLedger(subjects=subj, tau=0.09)
    L.partition("bucket", "host", {s: 0 for s in subj})
    L.expose("opened", "auditor", ["s0"])
    assert L.admit(["host"])                          # the host did not learn the opening
    L.unbounded("clear vectors", "host")
    assert not L.admit(["host"])                      # unknown risk is never admitted


def test_collusion_leaks_and_everyone_exposed():
    subj = [f"s{i}" for i in range(12)]
    L = RiskLedger(subjects=subj, tau=0.09)
    L.partition("bucket", "host", {s: 0 for s in subj})
    L.expose("opened", "auditor", ["s0"])
    assert L.admit(["host"]) and not L.admit(["host", "auditor"])   # the collusion learned the opening
    s13 = [f"s{i}" for i in range(13)]
    L2 = RiskLedger(subjects=s13, tau=0.09)
    L2.partition("bucket", "host", {s: 0 for s in s13})
    L2.expose("opened", "host", ["s0"])
    L2.leak("identifier", "host", 0.5, ["s0"])
    assert L2.admit(["host"])                                        # a leak of an exposed patient changes nothing
    L2.leak("identifier", "host", 2e-3, ["s5"])
    assert not L2.admit(["host"])                                    # delta > delta_max for a hidden patient
    L3 = RiskLedger(subjects=subj, tau=0.09)
    L3.expose("opened", "host", subj)
    assert L3.admit(["host"]) and L3.summary(["host"])["exposed"] == 12
    L3.unbounded("clear vectors", "host")
    assert not L3.admit(["host"])
    L4 = RiskLedger(subjects=[], tau=0.09)
    L4.unbounded("clear vectors", "host")
    assert not L4.admit()                                            # unknown risk refused even then


def test_partitions_meet_and_views_separate():
    subj = [f"s{i}" for i in range(24)]
    L = RiskLedger(subjects=subj, tau=0.09)
    L.partition("bucket", "host", {s: i // 12 for i, s in enumerate(subj)})
    L.partition("k^m class", "holder", {s: i % 12 for i, s in enumerate(subj)})
    assert L.account(["host"])["s0"]["anonymity_set"] == 12 and L.admit(["host"])
    assert L.admit(["holder"]) is False                         # class of 2
    assert L.account(["host", "holder"])["s0"]["anonymity_set"] == 1


def test_loss_and_unknown_channels():
    subj = [f"s{i}" for i in range(800)]
    L = RiskLedger(subjects=subj, tau=0.09)
    L.loss("vectors", "host", eps=math.log(800 * 0.09), delta=1e-7)
    a = L.account()["s0"]
    assert a["rho"] == pytest.approx(0.09) and a["admitted"] and a["delta"] == pytest.approx(799e-7)
    L.loss("again", "host", eps=0.1, delta=0.0)
    assert not L.admit()
    L2 = RiskLedger(subjects=subj, tau=0.09)
    L2.unbounded("clear vectors", "host")
    assert L2.account()["s0"]["rho"] is None and not L2.admit()


def test_gaussian_calibration_meets_its_tail():
    s = calibrate_sigma(1.0, 1e-6, 2.0)
    assert gaussian_loss_tail(1.0, 2.0, s) == pytest.approx(1e-6, rel=1e-3)
    assert s > 2.0


def test_report_from_smoke_results(tmp_path, root):
    from clinbench.cli import main
    main(["run", str(root / "configs" / "smoke_synthetic.yaml"), "--output-dir", str(tmp_path / "r"),
          "--set", "dataset.n_subjects=25", "--set", "attacks=[{name: nn_reident}]",
          "--set", "mechanisms=[{name: identity}, {name: gaussian_subject, eps: 1.0}]"])
    rows = report_from_results(tmp_path / "r" / "results.json")
    by = {(r.config.split("|")[1], r.view): r for r in rows}
    assert by[("identity", "host: vectors")].rho is None and not by[("identity", "host: vectors")].admitted
    assert by[("gaussian_subject(eps=1.0)", "host: vectors")].rho == pytest.approx(math.e / 25)
    assert "budget" in table(rows, 25, 0.09)


def test_content_leakage_metric():
    orig = ["Patient with essential hypertension on metformin 500 mg.", "No relevant terms here at all."]
    rec_good = ["patient has essential hypertension and takes metformin daily", "nothing"]
    rec_bad = ["the weather was fine", "nothing"]
    good = content_leakage(orig, rec_good, rng=np.random.default_rng(0))
    bad = content_leakage(orig, rec_bad, rng=np.random.default_rng(0))
    assert good["content_term_recall"] == 1.0 and bad["content_term_recall"] == 0.0
    assert good["n_terms_scored"] == 2 and "essential hypertension" in default_vocab()


def test_mimic4_loader_on_fake_file(tmp_path):
    p = tmp_path / "discharge.csv.gz"
    body = ("Name: ___    Unit No: ___\nAdmission Date: ___    Discharge Date: ___\nAttending: ___\n"
            "The patient " + "presented with chest pain and was treated. " * 20 + "Follow-up with Dr. ___ in clinic.")
    with gzip.open(p, "wt", encoding="utf-8", newline="") as f:
        f.write("note_id,subject_id,hadm_id,note_type,note_seq,charttime,storetime,text\n")
        for sid, hadm in [(10, 1), (10, 2), (11, 3)]:
            f.write(f'"{sid}-{hadm}",{sid},{hadm},DS,1,2150-01-0{hadm} 00:00:00,,"{body}"\n')
    c = MIMIC4Note(path=str(p), min_words=10).load()
    assert len(c) == 3 and c.summary()["n_subjects"] == 2
    r = c.records[0]
    assert "___" not in r.text and len(r.phi) == 6
    for s in r.phi:
        assert r.text[s.start:s.end] == s.text
    assert {s.label for s in r.phi} >= {"PATIENT", "ID", "DATE", "DOCTOR"}
    with pytest.raises(FileNotFoundError):
        MIMIC4Note(path=str(tmp_path / "missing.csv.gz")).download()
    icd = tmp_path / "diagnoses_icd.csv.gz"
    with gzip.open(icd, "wt", encoding="utf-8", newline="") as f:
        f.write("subject_id,hadm_id,seq_num,icd_code,icd_version\n")
        f.write("10,1,2,I10,10\n10,1,1,E1122,10\n10,2,1,4019,9\n99,7,1,Z00,10\n")
    c = MIMIC4Note(path=str(p), min_words=10, icd_path=str(icd)).load()
    by = {r.meta["hadm_id"]: r.meta["conditions"] for r in c.records}
    assert by == {"1": ["10:E1122", "10:I10"], "2": ["9:4019"], "3": []}
    c3 = MIMIC4Note(path=str(p), min_words=10, icd_path=str(icd), icd_chars=3).load()
    assert c3.records[0].meta["conditions"] == ["10:E11", "10:I10"]
    with pytest.raises(FileNotFoundError):
        MIMIC4Note(path=str(p), icd_path=str(tmp_path / "none.csv.gz")).download()


def test_attack_variants_do_not_overwrite(tmp_path, root):
    import json

    from clinbench.cli import main
    main(["run", str(root / "configs" / "smoke_synthetic.yaml"), "--output-dir", str(tmp_path / "r"),
          "--set", "dataset.n_subjects=20", "--set", "mechanisms=[{name: identity}]",
          "--set", "attacks=[{name: coretrieval, k: 5, queries_per_record: 1, cluster: false}, "
                   "{name: coretrieval, k: 5, queries_per_record: 1, cluster: false, bucket_B: 5}, {name: nn_reident}]"])
    with open(tmp_path / "r" / "results.json", encoding="utf-8") as f:
        row = json.load(f)["rows"][0]
    assert "coretrieval.coretrieval_auc" in row and "coretrieval[2].coretrieval_auc" in row
    assert row["coretrieval[2].variant"]["bucket_B"] == 5 and "coretrieval[2].coretrieval_auc_within_bucket" in row
    assert row["nn_reident.reident_subject_rate"] >= row["nn_reident.reident_rate"] == 1.0


def test_answer_channel_floor():
    from clinbench.ledger import floor_from_identifier_rate
    # p = 0 -> no gain; p = 1 -> full identification log2(N); formula matches the text cap.
    assert floor_from_identifier_rate(0.0, 200)["floor_bits"] == 0.0
    assert floor_from_identifier_rate(1.0, 200)["floor_bits"] == pytest.approx(math.log2(200))
    assert floor_from_identifier_rate(0.16, 200)["floor_bits"] == pytest.approx(math.log2(1 + 199 * 0.16))
