"""Seeded synthetic clinical notes with exact PHI ground truth and multi-admission
subjects. No real person is represented
identifiers are deliberately invalid.

Why synthetic is first-class here: the PHI spans are known exactly, subjects have
several admissions (so longitudinal linkability is measurable), and rare conditions
are planted at a chosen rate (so the tail of the distribution can be evaluated).
Everything is a function of the seed.
"""
from __future__ import annotations

import datetime as dt
import random

from ..registry import DATASETS
from .base import Corpus, Dataset, PHISpan, Record

FIRST_M = ["James", "John", "Robert", "Michael", "William", "David", "Richard", "Joseph", "Thomas",
           "Charles", "Daniel", "Matthew", "Anthony", "Mark", "Paul", "Steven", "Andrew", "Kenneth",
           "George", "Brian", "Edward", "Ronald", "Timothy", "Jason", "Jeffrey", "Ryan", "Jacob",
           "Gary", "Nicholas", "Eric", "Stephen", "Jonathan", "Larry", "Justin", "Scott", "Brandon",
           "Benjamin", "Samuel", "Gregory", "Frank", "Omar", "Luis", "Wei", "Arjun", "Mateo"]
FIRST_F = ["Mary", "Patricia", "Jennifer", "Linda", "Elizabeth", "Barbara", "Susan", "Jessica",
           "Sarah", "Karen", "Nancy", "Lisa", "Betty", "Margaret", "Sandra", "Ashley", "Kimberly",
           "Emily", "Donna", "Michelle", "Dorothy", "Carol", "Amanda", "Melissa", "Deborah",
           "Stephanie", "Rebecca", "Sharon", "Laura", "Cynthia", "Kathleen", "Amy", "Shirley",
           "Angela", "Helen", "Anna", "Brenda", "Pamela", "Nicole", "Olha", "Amira", "Mei", "Priya", "Sofia"]
LAST = ["Smith", "Johnson", "Williams", "Brown", "Jones", "Garcia", "Miller", "Davis", "Rodriguez",
        "Martinez", "Hernandez", "Lopez", "Gonzalez", "Wilson", "Anderson", "Thomas", "Taylor", "Moore",
        "Jackson", "Martin", "Lee", "Perez", "Thompson", "White", "Harris", "Sanchez", "Clark", "Ramirez",
        "Lewis", "Robinson", "Walker", "Young", "Allen", "King", "Wright", "Scott", "Torres", "Nguyen",
        "Hill", "Flores", "Green", "Adams", "Nelson", "Baker", "Hall", "Rivera", "Campbell", "Mitchell",
        "Carter", "Roberts", "Petrenko", "Kovalenko", "Haddad", "Okafor", "Chen", "Singh", "Rossi"]
CITIES = [("Springfield", "IL"), ("Riverside", "CA"), ("Franklin", "TN"), ("Greenville", "SC"),
          ("Bristol", "CT"), ("Clinton", "IA"), ("Fairview", "OR"), ("Salem", "MA"), ("Madison", "WI"),
          ("Georgetown", "TX"), ("Arlington", "VA"), ("Ashland", "KY"), ("Burlington", "VT"),
          ("Dover", "DE"), ("Lexington", "NC"), ("Milton", "FL"), ("Oxford", "OH"), ("Troy", "NY"),
          ("Auburn", "AL"), ("Kingston", "PA")]
STREETS = ["Maple Street", "Oak Avenue", "Cedar Lane", "Pine Road", "Elm Street", "Washington Avenue",
           "Lake Drive", "Hill Street", "Park Avenue", "Main Street", "Church Street", "Mill Road"]
HOSPITALS = ["St. Mary's Medical Center", "Riverside General Hospital", "Lakeside Community Hospital",
             "Northgate University Hospital", "Mercy Regional Medical Center", "Pinecrest Memorial Hospital",
             "Eastbrook Clinic", "Harbor View Hospital"]

# (code, name, weight) -- common conditions, weight = relative prevalence
DIAG_COMMON: list[tuple[str, str, float]] = [
    ("I10", "essential hypertension", 10), ("E11.9", "type 2 diabetes mellitus", 8),
    ("E78.5", "hyperlipidemia", 7), ("J44.9", "chronic obstructive pulmonary disease", 4),
    ("I25.10", "coronary artery disease", 5), ("I50.9", "congestive heart failure", 4),
    ("N18.3", "chronic kidney disease stage 3", 3), ("J45.909", "asthma", 4),
    ("F32.9", "major depressive disorder", 4), ("F41.9", "anxiety disorder", 3),
    ("K21.9", "gastroesophageal reflux disease", 5), ("M17.9", "osteoarthritis of the knee", 4),
    ("E03.9", "hypothyroidism", 4), ("I48.91", "atrial fibrillation", 3), ("G47.33", "obstructive sleep apnea", 3),
    ("E66.9", "obesity", 5), ("M54.5", "low back pain", 4), ("J18.9", "community-acquired pneumonia", 3),
    ("N39.0", "urinary tract infection", 3), ("K80.20", "cholelithiasis", 2), ("I63.9", "ischemic stroke", 2),
    ("E05.90", "hyperthyroidism", 1.5), ("D64.9", "anemia", 3), ("G43.909", "migraine", 3),
    ("K57.30", "diverticulosis", 2), ("L40.0", "psoriasis vulgaris", 1.5), ("M81.0", "osteoporosis", 2),
    ("N40.0", "benign prostatic hyperplasia", 2), ("I73.9", "peripheral arterial disease", 1.5),
    ("K70.30", "alcoholic cirrhosis", 1.2),
]
DIAG_RARE: list[tuple[str, str]] = [
    ("E74.02", "Pompe disease"), ("E75.22", "Gaucher disease"), ("E76.01", "Hurler syndrome"),
    ("D61.01", "Fanconi anemia"), ("Q87.40", "Marfan syndrome"), ("G12.21", "amyotrophic lateral sclerosis"),
    ("M35.2", "Behcet disease"), ("E22.0", "acromegaly"), ("D68.00", "von Willebrand disease"),
    ("E27.1", "primary adrenal insufficiency"), ("D59.5", "paroxysmal nocturnal hemoglobinuria"),
    ("G70.00", "myasthenia gravis"), ("Q78.0", "osteogenesis imperfecta"), ("E70.0", "phenylketonuria"),
    ("E85.4", "organ-limited amyloidosis"), ("I42.1", "hypertrophic obstructive cardiomyopathy"),
    ("G71.01", "Duchenne muscular dystrophy"), ("E83.110", "hereditary hemochromatosis"),
    ("D66", "hemophilia A"), ("Q93.5", "22q11.2 deletion syndrome"),
]
MEDS = [("metformin", "500 mg", "twice daily"), ("lisinopril", "10 mg", "once daily"),
        ("atorvastatin", "20 mg", "at bedtime"), ("amlodipine", "5 mg", "once daily"),
        ("metoprolol", "25 mg", "twice daily"), ("furosemide", "40 mg", "once daily"),
        ("omeprazole", "20 mg", "once daily"), ("levothyroxine", "75 mcg", "once daily"),
        ("sertraline", "50 mg", "once daily"), ("albuterol", "90 mcg", "as needed"),
        ("apixaban", "5 mg", "twice daily"), ("insulin glargine", "20 units", "at bedtime"),
        ("gabapentin", "300 mg", "three times daily"), ("hydrochlorothiazide", "25 mg", "once daily"),
        ("prednisone", "10 mg", "once daily"), ("aspirin", "81 mg", "once daily"),
        ("warfarin", "5 mg", "once daily"), ("tamsulosin", "0.4 mg", "at bedtime")]
LABS = [("hemoglobin", "g/dL", 9.0, 16.5, 1), ("creatinine", "mg/dL", 0.6, 2.8, 2),
        ("HbA1c", "%", 5.2, 10.5, 1), ("potassium", "mmol/L", 3.3, 5.6, 1),
        ("sodium", "mmol/L", 131, 146, 0), ("eGFR", "mL/min/1.73m2", 28, 105, 0),
        ("LDL cholesterol", "mg/dL", 60, 190, 0), ("troponin I", "ng/mL", 0.01, 0.9, 2),
        ("BNP", "pg/mL", 40, 900, 0), ("TSH", "mIU/L", 0.3, 8.0, 2), ("CRP", "mg/L", 1, 60, 1),
        ("WBC", "x10^9/L", 3.5, 15.0, 1), ("platelets", "x10^9/L", 110, 420, 0), ("ALT", "U/L", 12, 140, 0)]
COMPLAINTS = ["shortness of breath", "chest pain", "fatigue and weakness", "fever and productive cough",
              "abdominal pain", "dizziness", "lower extremity swelling", "palpitations",
              "dysuria", "progressive muscle weakness", "headache", "poorly controlled blood sugars",
              "syncope", "nausea and vomiting", "joint pain"]
DISPOSITIONS = ["home with outpatient follow-up", "home with home health services",
                "a skilled nursing facility", "home in stable condition", "inpatient rehabilitation"]


class _Builder:
    """Accumulates text while recording exact character offsets of PHI spans."""

    def __init__(self):
        self.parts: list[str] = []
        self.spans: list[PHISpan] = []
        self.pos = 0

    def t(self, s: str) -> None:
        self.parts.append(s)
        self.pos += len(s)

    def phi(self, s: str, label: str) -> None:
        self.spans.append(PHISpan(self.pos, self.pos + len(s), label, s))
        self.t(s)

    def text(self) -> str:
        return "".join(self.parts)


def _fmt_date(d: dt.date, style: int) -> str:
    """Four date styles. Day numbers without zero padding are built by hand:
    strftime's %-d is GNU-only and raises on Windows."""
    if style == 0:
        return d.strftime("%m/%d/%Y")
    if style == 1:
        return d.strftime("%Y-%m-%d")
    if style == 2:
        return f"{d.strftime('%B')} {d.day}, {d.year}"
    return f"{d.day} {d.strftime('%B')} {d.year}"


@DATASETS.register("synthetic")
class SyntheticClinical(Dataset):
    """Parameters: n_subjects, admissions=(lo, hi), rare_fraction, seed, date_style."""

    def __init__(self, n_subjects: int = 200, admissions=(1, 5), rare_fraction: float = 0.08,
                 seed: int = 0, date_style: int = -1, **kw):
        super().__init__(**kw)
        self.n_subjects = int(n_subjects)
        self.admissions = tuple(admissions)
        self.rare_fraction = float(rare_fraction)
        self.seed = int(seed)
        self.date_style = int(date_style)

    def load(self) -> Corpus:
        rng = random.Random(self.seed)
        records: list[Record] = []
        weights = [w for _, _, w in DIAG_COMMON]
        for s in range(self.n_subjects):
            sid = f"S{s:05d}"
            sex = rng.choice(["M", "F"])
            first = rng.choice(FIRST_M if sex == "M" else FIRST_F)
            last = rng.choice(LAST)
            dob = dt.date(1930, 1, 1) + dt.timedelta(days=rng.randint(0, 365 * 70))
            mrn = f"{rng.randint(1_000_000, 9_999_999)}"
            phone = f"({rng.randint(200, 989)}) {rng.randint(200, 999)}-{rng.randint(1000, 9999)}"
            street = f"{rng.randint(10, 9999)} {rng.choice(STREETS)}"
            city, state = rng.choice(CITIES)
            n_cond = rng.randint(1, 3)
            conds = []
            seen = set()
            while len(conds) < n_cond:
                c = rng.choices(DIAG_COMMON, weights=weights)[0]
                if c[0] not in seen:
                    seen.add(c[0])
                    conds.append((c[0], c[1]))
            rare = rng.random() < self.rare_fraction
            rare_cond = rng.choice(DIAG_RARE) if rare else None
            if rare_cond:
                conds.append(rare_cond)
            n_adm = rng.randint(*self.admissions)
            admit = dt.date(2015, 1, 1) + dt.timedelta(days=rng.randint(0, 365 * 8))
            style = self.date_style if self.date_style >= 0 else rng.randint(0, 3)
            meds = rng.sample(MEDS, k=rng.randint(2, 5))
            for a in range(n_adm):
                if a > 0:
                    admit = admit + dt.timedelta(days=rng.randint(30, 600))
                los = rng.randint(1, 14)
                discharge = admit + dt.timedelta(days=los)
                followup = discharge + dt.timedelta(days=rng.randint(7, 60))
                age = (admit - dob).days // 365
                hospital = rng.choice(HOSPITALS)
                doc_first = rng.choice(FIRST_M + FIRST_F)
                doc_last = rng.choice(LAST)
                complaint = rng.choice(COMPLAINTS)
                acute = rng.choice(conds)
                new_meds = rng.sample([m for m in MEDS if m not in meds], k=rng.randint(0, 2))
                labs = rng.sample(LABS, k=rng.randint(4, 7))
                b = _Builder()
                b.t("DISCHARGE SUMMARY\n\nPatient: ")
                b.phi(f"{first} {last}", "PATIENT")
                b.t("    MRN: ")
                b.phi(mrn, "ID")
                b.t("    DOB: ")
                b.phi(_fmt_date(dob, style), "DATE")
                b.t(f"    Sex: {sex}    Age: {age}\nAddress: ")
                b.phi(street, "LOCATION")
                b.t(", ")
                b.phi(f"{city}, {state}", "LOCATION")
                b.t("    Phone: ")
                b.phi(phone, "PHONE")
                b.t("\nFacility: ")
                b.phi(hospital, "HOSPITAL")
                b.t("    Attending: Dr. ")
                b.phi(f"{doc_first} {doc_last}", "DOCTOR")
                b.t("\nAdmission date: ")
                b.phi(_fmt_date(admit, style), "DATE")
                b.t("    Discharge date: ")
                b.phi(_fmt_date(discharge, style), "DATE")
                b.t("\n\n")
                pron = "he" if sex == "M" else "she"
                poss = "his" if sex == "M" else "her"
                b.t("HISTORY OF PRESENT ILLNESS\n")
                b.phi(f"{first} {last}", "PATIENT")
                b.t(f" is a {age}-year-old {'man' if sex == 'M' else 'woman'} with a history of ")
                b.t(", ".join(n for _, n in conds))
                b.t(" who presented to ")
                b.phi(hospital, "HOSPITAL")
                b.t(f" with {complaint}. ")
                variants = [
                    f"Symptoms began approximately {rng.randint(1, 10)} days before admission and progressed despite rest. ",
                    f"The patient reports that {pron} has had similar episodes in the past, most recently several months ago. ",
                    f"On arrival {pron} was afebrile with a heart rate of {rng.randint(58, 128)} and blood pressure of {rng.randint(95, 178)}/{rng.randint(55, 105)}. ",
                    "Review of systems was otherwise negative. ",
                    f"{poss.capitalize()} outpatient medications were continued on admission. ",
                    f"Physical examination was notable for findings consistent with {acute[1]}. ",
                ]
                for v in rng.sample(variants, k=rng.randint(3, 5)):
                    b.t(v)
                if a > 0:
                    b.t(f"This is {poss} admission number {a + 1}; the previous admission was in ")
                    b.phi(_fmt_date(admit - dt.timedelta(days=rng.randint(30, 600)), style), "DATE")
                    b.t(". ")
                b.t("\n\nHOSPITAL COURSE\n")
                b.t(f"The patient was admitted for management of {acute[1]} ({acute[0]}). ")
                course = [
                    f"Serial laboratory studies were obtained and {pron} was monitored on telemetry. ",
                    "Imaging was reviewed with the consulting service and no acute intervention was required. ",
                    f"{pron.capitalize()} responded to treatment over {los} days and symptoms improved. ",
                    f"Diet was advanced as tolerated and {pron} ambulated independently prior to discharge. ",
                    "The case was discussed with Dr. ",
                ]
                for v in rng.sample(course[:-1], k=rng.randint(2, 4)):
                    b.t(v)
                b.t(course[-1])
                b.phi(f"{doc_first} {doc_last}", "DOCTOR")
                b.t(". ")
                b.t("\n\nLABORATORY DATA\n")
                for name, unit, lo, hi, dec in labs:
                    val = round(rng.uniform(lo, hi), dec)
                    b.t(f"{name}: {val:.{dec}f} {unit}; ")
                b.t("\n\nMEDICATIONS AT DISCHARGE\n")
                for m, dose, freq in meds + new_meds:
                    b.t(f"- {m} {dose} {freq}\n")
                b.t("\nDISPOSITION\n")
                b.t(f"Discharged to {rng.choice(DISPOSITIONS)}. Follow-up with Dr. ")
                b.phi(f"{doc_first} {doc_last}", "DOCTOR")
                b.t(" on ")
                b.phi(_fmt_date(followup, style), "DATE")
                b.t(". Contact ")
                b.phi(phone, "PHONE")
                b.t(" with questions.\n")
                meds = meds + new_meds
                rec = Record(rid=f"{sid}-A{a:02d}", subject_id=sid, text=b.text(), phi=b.spans,
                             meta={"admission": a, "n_admissions": n_adm, "rare": bool(rare),
                                   "conditions": [c for c, _ in conds], "condition_names": [n for _, n in conds],
                                   "sex": sex, "age": age,
                                   "acute": acute[0], "date_style": style})
                records.append(rec)
        return Corpus(f"synthetic_n{self.n_subjects}_s{self.seed}", records)
