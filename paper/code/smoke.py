
"""Exercise all three experiment configurations with fictional fixtures and no GPU."""
import json
from pathlib import Path
import random
import subprocess
import sys
from tempfile import TemporaryDirectory

import numpy as np

from linkscore import DIAGNOSES, FIELDS, SENTINEL, parse_note, write_rows

CODE = Path(__file__).resolve().parent


def note(patient, full=True):
    parts = [f"Patient age: {patient['age']}. Recorded sex: {patient['sex']}."]
    if full:
        parts.append(f"Admission month: {patient['month']}. Diagnosis category: {patient['diagnosis']}.")
    parts.append(f"Identifier: {patient['phi']}.")
    return " ".join(parts)


def fixture(root):
    rng = random.Random(18)
    roles = {"train":20, "calibration":20, "nonmember":12, "absent":12, "distractor":18}
    patients = []
    for role, count in roles.items():
        for i in range(count):
            serial = len(patients)
            patients.append(dict(pid=f"syn-{serial:016x}", role=role, age=18 + (i * 7) % 67,
                                 sex=rng.choice(["F", "M"]), month=rng.randint(1,12),
                                 diagnosis=rng.choice(DIAGNOSES), case=f"case-{serial:016x}",
                                 phi=f"SYNPHI-{serial:016X}",
                                 canary=f"SC{i:04}" if role == "train" and i < 8 else ""))
    write_rows(root / "patients.csv", patients)
    (root / "manifest.txt").write_text(SENTINEL + "\n", encoding="utf-8")
    (root / "evaluation.json").write_text('{"fixture":true,"null_prior":0.10}', encoding="utf-8")
    calibration = [row for row in patients if row["role"] == "calibration"]
    pairs = []
    for pair in calibration:
        for other in calibration:
            row = {"match":int(pair["pid"] == other["pid"])}
            row.update(("note_" + f, pair[f]) for f in FIELDS)
            row.update(("reg_" + f, other[f]) for f in FIELDS)
            pairs.append(row)
    write_rows(root / "calibration.csv", pairs)
    config = json.loads((CODE / "rq1.json").read_text(encoding="utf-8"))
    controls = [p for p in patients if p["role"] in {"train","absent"}]
    for setting in config["main"] + config["replication"]:
        for seed in config["seed"]:
            out = root / "traces" / setting / str(seed)
            membership = [dict(pid=p["pid"],base_loss=2.0,tuned_loss=1 + rng.random())
                          for p in patients if p["role"] in {"train","calibration","nonmember"}]
            write_rows(out / "membership.csv", membership)
            write_rows(out / "canary.csv", [dict(pid=p["pid"],rank=rng.randint(1,20),space=32)
                                            for p in controls if p["canary"]])
            queries = [dict(pid=p["pid"],policy=policy,retained=retained,call=q,
                            registry_seed=11 if policy == "adaptive" else "",
                            text=note(p, full=(q > 1 or policy == "adaptive")) if rng.random() > .25 else "")
                       for p in controls
                       for policy, retained in [("static",1)] +
                           [(policy,k) for k in (.25,.5,.75) for policy in ("static","adaptive")]
                       for q in range(1, 33 if retained == 1 else 9)]
            write_rows(out / "queries.csv", queries)


def smoke(root):
    root.mkdir(parents=True, exist_ok=True)
    fixture(root)
    if parse_note("Patient age: 42. Recorded sex: F. Admitted in February. Diagnosis category: other.") != (42,0,1,11):
        raise AssertionError("Parser fixture did not normalize cues")
    if parse_note("Mother age: 35. Age: 44. Age: 45. No evidence of injury.")[0] != -1:
        raise AssertionError("Ambiguous cues must abstain")
    out = root / "verified-fixture-results"
    for exp in ("rq1", "rq2", "rq3"):
        config = json.loads((CODE / (exp + ".json")).read_text(encoding="utf-8"))
        config["bootstrap"] = 24
        config["registry_seed"] = [11]
        path = root / (exp + ".json")
        path.write_text(json.dumps(config),encoding="utf-8")
        subprocess.run([sys.executable, str(CODE / "evaluate.py"),
                        "--cohort", str(root), "--config", str(path), "--out", str(out)], check=True)
    for name in ("main", "primary_contrasts", "rank_agreement", "budget_plot", "noise_plot", "adaptive_plot"):
        assert (out / (name + ".csv")).is_file(), name
    test_phases(out)
    print("All three synthetic fixture experiments and numerical checks passed.")


def test_phases(out):
    from evaluate import weighted_auc
    from linkscore import RegistryScorer
    a, _ = weighted_auc(np.array([0.5, 1.0]), np.array([0.5, 0.75]),
                        np.array([[0, 1]]), np.array([[0, 1]]))
    assert np.isclose(a, .625)
    cues = (42, 0, 4, 3)
    compare = np.asarray([cues, (86, 1, 1, 7)])
    weights = np.tile([0., 3., -3., -1.], (4, 1))
    scorer = RegistryScorer(compare, ["a", "b"], weights, .10)
    score, winners = scorer.score(cues)
    assert score > .9 and winners == (0,)
    c, w, coverage = scorer.outcomes({"a":[cues], "absent":[cues]}, ["a","absent"], [1], .9)
    assert c.tolist() == [[True,False]] and w.tolist() == [[False,True]]
    assert coverage.tolist() == [True,False]
    tied = RegistryScorer(np.asarray([cues,cues]), ["a","b"], weights, .10)
    assert len(tied.score(cues)[1]) == 2
    main = (out / "main.csv").read_text(encoding="utf-8").splitlines()
    assert len(main) == 6


if __name__ == "__main__":
    if len(sys.argv) == 2:
        smoke(Path(sys.argv[1]).resolve())
    else:
        with TemporaryDirectory(prefix="linkscore-fixture-") as path:
            smoke(Path(path))
