"""PMC-Patients (zhengyun21/PMC-Patients): 167k+ patient summaries extracted from
open-access case reports. Public, no credentialing. Real clinical narratives, already
de-identified by publication, with age and sex per patient. Several patients can come
from the same article (`PMID`), exposed as `meta["pmid"]`; `subject_id` is the patient
uid, so each subject has one record -- use the synthetic set for longitudinal
structure, this one for realistic language.

The repository is a single JSON file (`PMC-Patients-V2.json`). It is read directly
with pandas: the `datasets` library fails to convert its mixed-type `age` column.
"""
from __future__ import annotations

import json
import random

from ..registry import DATASETS
from .base import Corpus, Dataset, Record

REPO, FILE = "zhengyun21/PMC-Patients", "PMC-Patients-V2.json"


@DATASETS.register("pmc_patients")
class PMCPatients(Dataset):
    def __init__(self, max_records: int | None = 2000, min_words: int = 80, max_words: int = 600,
                 seed: int = 0, **kw):
        super().__init__(**kw)
        self.max_records, self.min_words, self.max_words, self.seed = max_records, min_words, max_words, seed

    def _path(self) -> str:
        from huggingface_hub import hf_hub_download
        return hf_hub_download(REPO, FILE, repo_type="dataset")

    def download(self) -> None:
        self._path()

    def load(self) -> Corpus:
        with open(self._path(), encoding="utf-8") as f:
            rows = json.load(f)
        rng = random.Random(self.seed)
        order = list(range(len(rows)))
        rng.shuffle(order)
        recs = []
        for i in order:
            row = rows[i]
            text = str(row.get("patient", "")).strip()
            nw = len(text.split())
            if nw < self.min_words or nw > self.max_words:
                continue
            uid = str(row.get("patient_uid", row.get("patient_id", i)))
            recs.append(Record(rid=uid, subject_id=uid, text=text,
                               meta={"pmid": str(row.get("PMID", "")), "age": row.get("age"),
                                     "sex": row.get("gender"), "title": row.get("title", "")}))
            if self.max_records and len(recs) >= self.max_records:
                break
        return Corpus("pmc_patients", recs)
