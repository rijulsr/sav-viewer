"""Generate a fully synthetic demo dataset (no real people) for trying SAV Viewer and for tests.

Usage:
    python tools/make_demo_data.py [output.sav] [--seed N]

The file has 210 cases: an ID, sex, age, a case/control group, a 4-level stage that is missing for
about half the cases, a risk score, four lab markers that are missing for about half the cases,
seven 0/1/2 item codes and ten yes/no flags. All values come from a random-number generator.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import pyreadstat


def make(seed=2026, n=210):
    rng = np.random.default_rng(seed)
    group = rng.choice([1.0, 2.0], n, p=[0.55, 0.45])
    sex = rng.choice([1.0, 2.0], n)
    age = np.round(rng.uniform(40, 85, n))
    age[rng.choice(n, 14, replace=False)] = np.nan
    items = {f"item{k}": rng.choice([0.0, 1.0, 2.0], n, p=[0.5, 0.35, 0.15]) for k in range(1, 8)}
    risk = sum(items.values()) + (group == 1) * rng.integers(0, 2, n)
    score = np.clip(risk, 0, 13).astype(float)
    score[rng.integers(n)] = np.nan
    stage = np.where(group == 1, rng.choice([2.0, 3.0, 4.0], n), 1.0)
    stage[rng.choice(n, 100, replace=False)] = np.nan
    lab_missing = rng.uniform(size=n) < 111 / n
    base = 0.4 * (group == 1) + 0.01 * np.nan_to_num(age - 60)
    markers = {}
    for k, (mu, sd) in enumerate([(7.5, 0.5), (4.0, 0.7), (6.5, 0.4), (5.0, 0.6)], start=1):
        x = np.round(np.exp(mu + base * (1 + 0.2 * k) + rng.normal(0, sd, n)), 2)
        miss = lab_missing.copy()
        miss[rng.choice(n, k - 1, replace=False)] = True
        x[miss] = np.nan
        markers[f"marker{k}"] = x
    flags = {f"flag{k}": (rng.uniform(size=n) < 0.2 + 0.05 * k).astype(float) for k in range(1, 11)}
    for k, v in flags.items():
        v[rng.uniform(size=n) < 0.05] = np.nan
    df = pd.DataFrame({"id": [f"S{i:03d}" for i in range(1, n + 1)], "sex": sex, "age": age, "group": group,
                       "stage": stage, "score": score, **markers, **items, **flags})
    labels = {"id": "Subject ID (synthetic)", "sex": "Sex", "age": "Age (years)", "group": "Group",
              "stage": "Stage", "score": "Risk score (0-13)"}
    labels.update({f"marker{k}": f"Lab marker {k}" for k in range(1, 5)})
    labels.update({f"item{k}": f"Item {k} code" for k in range(1, 8)})
    labels.update({f"flag{k}": f"Flag {k}" for k in range(1, 11)})
    vlabels = {"sex": {1.0: "Male", 2.0: "Female"}, "group": {1.0: "Case", 2.0: "Control"},
               "stage": {1.0: "Stage 1", 2.0: "Stage 2", 3.0: "Stage 3", 4.0: "Stage 4"}}
    vlabels.update({f"item{k}": {0.0: "None", 1.0: "One", 2.0: "Two"} for k in range(1, 8)})
    vlabels.update({f"flag{k}": {0.0: "No", 1.0: "Yes"} for k in range(1, 11)})
    measure = {c: "nominal" for c in ["id", "sex", "group", "stage"] + list(items) + list(flags)}
    measure.update({c: "scale" for c in ["age", "score"] + list(markers)})
    return df, labels, vlabels, measure


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("out", nargs="?", default="demo.sav")
    ap.add_argument("--seed", type=int, default=2026)
    a = ap.parse_args()
    df, labels, vlabels, measure = make(a.seed)
    pyreadstat.write_sav(df, a.out, column_labels=labels, variable_value_labels=vlabels, variable_measure=measure)
    print(f"Wrote {Path(a.out).resolve()} ({len(df)} cases, {df.shape[1]} variables, synthetic)")


if __name__ == "__main__":
    main()
