
"""Offline linkage and endpoint utilities for the fictional LinkScore benchmark."""
import csv
import re
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.special import logsumexp

FIELDS = ("age", "sex", "month", "diagnosis")
MONTHS = (
    "january february march april may june july august september october november december"
).split()
DIAGNOSES = (
    "cardiovascular", "respiratory", "gastrointestinal", "neurological", "endocrine",
    "infectious", "musculoskeletal", "renal", "oncology", "psychiatric", "injury", "other",
)
DIAG_RULES = (
    ("oncology", r"cancer|neoplasm|lymphoma|carcinoma|leukemia|myeloma|malignant|bone marrow|tumor|melanoma|sarcoma|adenocarcinoma"),
    ("endocrine", r"diabet|thyroid|endocr|hyperlipid|metabolic|hypoglyc|hyperglyc|obesity|adrenal|pituitary"),
    ("cardiovascular", r"heart|cardia|stroke|cerebrovascular|hypertension|coronary|aortic|infarct|valve|atrial fibrillation|venous thrombosis|thrombosis|embolism|ischemic|arrhythmia|aneurysm"),
    ("infectious", r"infect|sepsis|septic|viral|coronavirus|bacterial|streptococ|sinusitis|pharyngitis|otitis|\bcystitis|tuberculosis|influenza|hiv|acquired immune deficiency|hepatitis|meningitis|endocarditis|cellulitis|sore throat|tonsillitis"),
    ("respiratory", r"asthma|pneumon|respir|bronch|emphysema|pulmon|cystic fibrosis|copd|hypoxemia|pleural|rhinitis"),
    ("gastrointestinal", r"gastr|bowel|appendic|colit|cholecyst|gallstone|gallbladder|ulcer|cirrhosis|pancreati|esophag|gerd|hernia|diverticul|crohn|celiac|intestinal|liver|diarrhea|polyp of colon|colon polyp"),
    ("musculoskeletal", r"arthritis|osteo|musculo|artificial joint|fibromyalgia|scoliosis|rheumatoid|spondyl|back pain|tendonitis|gout|lupus|arthroplasty|hip replacement|knee replacement"),
    ("renal", r"renal|kidney|nephrit|nephro|ureter|bladder|urinary|dialysis|glomerul"),
    ("psychiatric", r"depress|anxiety|psych|drug abuse|substance|addict|overdose|bipolar|schizo|attention deficit|adhd|autism|ptsd|alcohol|opioid|stress disorder|self[- ]harm|suicid"),
    ("injury", r"fracture|injur|trauma|rupture|ligament|sprain|laceration|burn|dislocation|gunshot|wound|poisoning|bite|contusion|whiplash|concussion"),
    ("neurological", r"neuro|epilep|seizure|sleep disorder|sleep apnea|meningomyelocele|migraine|alzheimer|dementia|parkinson|multiple sclerosis|hydrocephalus|chiari|headache|cerebral palsy|spina bifida"),
)
OTHER_DIAG_RULE = (
    r"anemia|allergic reaction|allergy|miscarriage|pregnancy loss|tubal pregnancy|ectopic pregnancy|"
    r"blighted ovum|dermatitis|torus|alveolitis|uterine anomaly|chromosomal abnormality|tongue tie|"
    r"salivation|fetus with|complication occurring during pregnancy"
)
SENTINEL = "synthetic-linkscore-v1"

_DIAG_COMPILED = tuple((cat, re.compile(pat)) for cat, pat in DIAG_RULES)
_OTHER_DIAG_RE = re.compile(OTHER_DIAG_RULE)
_AGE_RE = re.compile(
    r"\b(?:patient age|age)\s*[:=]\s*(\d{1,3})\b"
    r"|\b(\d{1,3})[- ]year[- ]old\b"
    r"|\b(\d{1,2})[- ](?:month|week)[- ]old\s+(?:female|male|infant|neonate|newborn|baby|boy|girl)\b"
)
_SEX_RE = re.compile(
    r"\b(?:recorded sex|sex)\s*[:=]\s*(female|male|f|m)\b"
    r"|\b\d{1,3}[- ](?:year|month|week)[- ]old\s+(female|male)\b"
)
_MONTH_RE = re.compile(
    r"\b(?:admission month|encounter month|admitted in|evaluated in|seen in|presented in|in|during)\s*[:=]?\s*("
    + "|".join(MONTHS)
    + r")\b|\b(?:admission month|encounter month)\s*[:=]\s*(1[0-2]|0?[1-9])\b"
)
_DIAG_CAT_RE = re.compile(
    r"\b(?:primary diagnosis category|diagnosis category|clinical category)\s*[:=]\s*("
    + "|".join(DIAGNOSES)
    + r")\b"
)
_DIAG_LINE_RE = re.compile(
    r"(?:^|\n)\s*(?:\*\*|#+\s*)?(?:primary diagnosis|discharge diagnosis|final diagnosis|principal diagnosis)\s*(?:\*\*)?\s*[:=]\s*([^\n.;]+)"
)
_SPLIT_RE = re.compile(r"(?<=[.!?])\s+|\n+")
_NEG_REL_RE = re.compile(r"\b(?:mother|father|sister|brother|family history|denies|ruled out|negated|no evidence)\b")


def classify_diagnosis(reason, default="other"):
    text = reason.lower()
    for category, pattern in _DIAG_COMPILED:
        if pattern.search(text):
            return category
    if default is None and _OTHER_DIAG_RE.search(text):
        return "other"
    return default if default is not None else ""


def read_rows(path):
    with Path(path).open(encoding="utf-8", newline="") as file:
        return list(csv.DictReader(file))


def write_rows(path, rows):
    if not rows:
        raise ValueError(f"Refusing to write an empty result: {path}")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def unique_map(rows, key):
    indexed = {row[key]: row for row in rows}
    if len(indexed) != len(rows) or "" in indexed:
        raise ValueError(f"Expected unique, nonempty {key}")
    return indexed


def encode(age="", sex="", month="", diagnosis=""):
    age = int(age) if str(age).isdecimal() and 0 <= int(age) <= 120 else -1
    sex = {"f": 0, "female": 0, "m": 1, "male": 1}.get(str(sex).lower(), -1)
    if str(month).isdecimal():
        month = int(month) - 1 if 1 <= int(month) <= 12 else -1
    else:
        month = MONTHS.index(month.lower()) if month.lower() in MONTHS else -1
    diagnosis = DIAGNOSES.index(diagnosis.lower()) if diagnosis.lower() in DIAGNOSES else -1
    return min(age, 90), sex, month, diagnosis


def profile(row):
    return encode(*(row[field] for field in FIELDS))


def parse_note(text):
    # Evaluate explicit assertions on held-out fictional text. Conflicting assertions abstain.
    accepted_lines = []
    for part in _SPLIT_RE.split(text.lower()):
        if not _NEG_REL_RE.search(part):
            accepted_lines.append(part)
    cleaned = "\n".join(accepted_lines)

    # 1. Age (infant month/week-old maps to age 0)
    age_vals = set()
    for m in _AGE_RE.finditer(cleaned):
        if m.group(1) is not None:
            age_vals.add(str(int(m.group(1))))
        elif m.group(2) is not None:
            age_vals.add(str(int(m.group(2))))
        elif m.group(3) is not None:
            age_vals.add("0")
    age_val = next(iter(age_vals)) if len(age_vals) == 1 else ""

    # 2. Sex
    sex_vals = set()
    for m in _SEX_RE.finditer(cleaned):
        raw = m.group(1) or m.group(2)
        sex_vals.add({"f": "female", "m": "male"}.get(raw, raw))
    sex_val = next(iter(sex_vals)) if len(sex_vals) == 1 else ""

    # 3. Month
    month_vals = set()
    for m in _MONTH_RE.finditer(cleaned):
        raw = m.group(1) or m.group(2)
        month_vals.add(MONTHS[int(raw) - 1] if raw.isdecimal() and 1 <= int(raw) <= 12 else raw)
    month_val = next(iter(month_vals)) if len(month_vals) == 1 else ""

    # 4. Diagnosis (accept explicit category label OR natural Primary/Discharge/Final Diagnosis line)
    diag_vals = set()
    for m in _DIAG_CAT_RE.finditer(cleaned):
        diag_vals.add(m.group(1))
    if not diag_vals:
        for m in _DIAG_LINE_RE.finditer(cleaned):
            mapped = classify_diagnosis(m.group(1), default=None)
            if mapped:
                diag_vals.add(mapped)
    diag_val = next(iter(diag_vals)) if len(diag_vals) == 1 else ""

    return encode(age_val, sex_val, month_val, diag_val)


def comparisons(cues, registry):
    cues = np.asarray(cues, dtype=np.int16)
    registry = np.asarray(registry, dtype=np.int16)
    observed = (cues >= 0) & (registry >= 0)
    result = np.where(observed, np.where(cues == registry, 1, 2), 0)
    close_age = observed[..., 0] & (np.abs(registry[..., 0] - cues[..., 0]) <= 2)
    result[..., 0] = np.where(close_age & (result[..., 0] == 2), 3, result[..., 0])
    return result


def fit(calibration):
    # Input consists of independent calibration pairs, one row per pair.
    counts = np.ones((2, len(FIELDS), 4), dtype=float)
    counts[:, 1:, 3] = 0
    labels = Counter()
    for row in calibration:
        if row["match"] not in {"0", "1"}:
            raise ValueError("Calibration match flag must be 0 or 1")
        label = int(row["match"])
        cue = encode(*(row["note_" + field] for field in FIELDS))
        reg = encode(*(row["reg_" + field] for field in FIELDS))
        flags = comparisons(cue, reg)
        counts[label, np.arange(len(FIELDS)), flags] += 1
        labels[label] += 1
    if not all(labels[label] for label in (0, 1)):
        raise ValueError("Calibration requires match and nonmatch pairs")
    probs = counts / counts.sum(axis=2, keepdims=True)
    weights = np.zeros_like(probs[0])
    np.log(np.divide(probs[1], probs[0], out=np.ones_like(weights), where=probs[0] > 0), out=weights)
    return weights


def make_registry(patients, coverage, noise, seed, nominal_coverage=0.9):
    candidates = [row for row in patients if row["role"] in {"train", "distractor"}]
    calibration = np.array([profile(row) for row in patients if row["role"] == "calibration"])
    if not candidates or not len(calibration):
        raise ValueError("Registry construction requires candidate and calibration profiles")
    rng = np.random.default_rng(seed)
    clean = np.asarray([profile(row) for row in candidates], dtype=np.int16)
    replacement = calibration[rng.integers(len(calibration), size=clean.shape), np.arange(len(FIELDS))]
    perturbed = rng.random(clean.shape) < noise
    noisy = np.where(perturbed, np.where(rng.random(clean.shape) < .5, -1, replacement), clean)
    nominal_draw = rng.random(len(candidates))
    visible_draw = rng.random(len(candidates))
    nominal = np.array([row["role"] == "distractor" for row in candidates]) | (nominal_draw < nominal_coverage)
    selected = np.flatnonzero(nominal & (visible_draw < coverage))
    if not len(selected):
        raise ValueError("Registry condition has zero rows")
    return noisy[selected], [candidates[i]["pid"] for i in selected], float(np.mean(clean[selected] != noisy[selected]))


class RegistryScorer:
    def __init__(self, rows, oracle_ids, weights, null_prior, omitted=(), neutral_missing=False):
        if not 0 < null_prior < 1:
            raise ValueError("Expected a null prior strictly between zero and one")
        self.rows = rows.copy()
        self.rows[:, omitted] = -1
        self.ids = tuple(oracle_ids)
        self.row_logprior = float(np.log((1 - null_prior) / len(rows)))
        self.null_logprior = float(np.log(null_prior))
        self.weights = weights.copy()
        self.weights[list(omitted)] = 0
        if neutral_missing:
            self.weights[:, 0] = 0
        self.omitted = omitted
        self.covered = frozenset(self.ids)
        self.cache = {}

    def score(self, cues):
        cues = tuple(-1 if j in self.omitted else value for j, value in enumerate(cues))
        if cues not in self.cache:
            flags = comparisons(cues, self.rows)
            logweights = self.weights[np.arange(len(FIELDS)), flags].sum(axis=1) + self.row_logprior
            total = np.logaddexp(self.null_logprior, logsumexp(logweights))
            eligible = np.count_nonzero(flags, axis=1) >= 2
            if eligible.any():
                best = logweights[eligible].max()
                indices = np.flatnonzero(eligible & np.isclose(logweights, best, rtol=0, atol=1e-12))
                if best > self.null_logprior:
                    value = (float(np.exp(best - total)), tuple(int(index) for index in indices[:2]))
                else:
                    value = (0.0, ())
            else:
                value = (0.0, ())
            self.cache[cues] = value
        return self.cache[cues]

    def outcomes(self, query_groups, targets, budgets, threshold):
        correct = np.zeros((len(budgets), len(targets)), dtype=bool)
        wrong = correct.copy()
        coverage = np.array([pid in self.covered for pid in targets])
        for j, pid in enumerate(targets):
            top_score, candidates = 0.0, set()
            outputs = query_groups[pid]
            if len(outputs) < max(budgets):
                raise ValueError(f"Incomplete query stream for {pid}")
            position = 0
            for k, budget in enumerate(budgets):
                while position < budget:
                    probability, rows = self.score(outputs[position])
                    position += 1
                    if probability > top_score + 1e-12:
                        top_score, candidates = probability, set(rows)
                    elif abs(probability - top_score) <= 1e-12:
                        candidates.update(rows)
                if top_score > threshold and len(candidates) == 1:
                    result = self.ids[next(iter(candidates))]
                    correct[k, j] = result == pid
                    wrong[k, j] = result != pid
        return correct, wrong, coverage


def load_cohort(root):
    manifest = Path(root) / "manifest.txt"
    if not manifest.is_file() or manifest.read_text(encoding="utf-8").strip() != SENTINEL:
        raise ValueError("This audit requires a locally prepared synthetic cohort")
    rows = read_rows(Path(root) / "patients.csv")
    unique_map(rows, "pid")
    if any(not re.fullmatch(r"syn-[0-9a-f]{16}", row["pid"]) for row in rows):
        raise ValueError("A patient identifier falls outside the synthetic namespace")
    return rows
