#!/usr/bin/env python3
"""
z3_warnings.py - false alarms, missed warnings, and how stable each warning is (with Z3).

Turns the model's PM2.5 predictions into a yes/no health warning, then:
  Part A  counts, on the test rows, how often the warning is right or wrong:
            true positive   model warns, air really was unhealthy
            false positive  model warns, air was actually fine        (false alarm)
            false negative  model says fine, air was actually unhealthy (missed warning)
            true negative   model says fine, air really was fine
  Part B  uses Z3 to ask, for each chosen test row: can a small change in the inputs (within the
          box set by --eps / --scale) FLIP the warning?
            for a CORRECT row: yes = fragile (small measurement noise could make it wrong)
                               no  = stable  (PROVED: nothing in the box changes the warning)
            for a WRONG row:   yes = near miss (small noise could explain the mistake)
                               no  = firm error (PROVED: the model is wrong for the whole box)

Warning rules (--standard)
  us     warn when PM2.5 >= 55.5 ug/m3  (US EPA "Unhealthy": affects everyone)
  india  warn when PM2.5 >  60   ug/m3  (above India's daily limit; "Moderate" or worse)
  or set your own with --threshold

Needs z3_xgboost.py in the same folder (for loading the model and data).

Usage
  python z3_warnings.py --repo .. --model xgb_6feat_clean.json --max-excess 5
  python z3_warnings.py --repo .. --model xgb_6feat_clean.json --max-excess 5 --standard india
  python z3_warnings.py --repo .. --model xgb_6feat_clean.json --max-excess 5 --eps 0.2 --scale std
  python z3_warnings.py --repo .. --model xgb_6feat_clean.json --max-excess 5 --rows near
  python z3_warnings.py --repo .. --model xgb_6feat_clean.json --max-excess 5 --row 711 6396

Writes warnings_results.csv: one line per test row with its warning, result and Z3 answer.
"""
import argparse
import time
from fractions import Fraction

import numpy as np
import pandas as pd
import xgboost as xgb
import z3

import z3_xgboost as zx

STANDARDS = {"us": (55.5, False), "india": (60.0, True)}  # threshold, strict (">" instead of ">=")
SCALE = 10**5


class Region:
    """The model restricted to a box of inputs [lo, hi], in Z3's fast true/false form
    (same encoding as step 5 of z3_xgboost.py): one Bool per 'input < threshold', one Bool per
    reachable leaf, ordering rules, prediction = constant + weighted sum of leaf Bools."""

    def __init__(self, trees, base_score, lo, hi):
        self.lo, self.hi, self.n = lo, hi, len(lo)
        self.below, self.weighted, self.rules = {}, [], []
        self.constant, self.live = zx.exact(base_score), 0
        top = Fraction(0)
        for ti, tree in enumerate(trees):
            leaves = []

            def walk(node, path):
                if tree["left_children"][node] == -1:
                    leaves.append((zx.exact(tree["split_conditions"][node]), path))
                    return
                f = tree["split_indices"][node]
                t = float(np.float32(tree["split_conditions"][node]))
                left, right = lo[f] < t, hi[f] >= t
                if left and right:
                    walk(tree["left_children"][node], path + [self._below(f, t)])
                    walk(tree["right_children"][node], path + [z3.Not(self._below(f, t))])
                else:
                    walk(tree["left_children"][node] if left else tree["right_children"][node], path)

            walk(0, [])
            smallest = min(v for v, _ in leaves)
            self.constant += smallest
            if len(leaves) == 1:
                continue
            self.live += 1
            top += max(v for v, _ in leaves) - smallest
            for li, (v, path) in enumerate(leaves):
                if v > smallest:
                    b = z3.Bool(f"t{ti}_l{li}")
                    self.rules.append(b == z3.And(path))
                    self.weighted.append((b, int(round((v - smallest) * SCALE))))
        for f in range(self.n):
            ts = sorted(t for (g, t) in self.below if g == f)
            for a, b in zip(ts, ts[1:]):
                self.rules.append(z3.Implies(self._below(f, a), self._below(f, b)))
        self.min_possible = float(self.constant)       # quick bounds, no solver needed
        self.max_possible = float(self.constant + top)

    def _below(self, f, t):
        if (f, t) not in self.below:
            self.below[(f, t)] = z3.Bool(f"x{f}<{t}")
        return self.below[(f, t)]

    def search(self, at_least=None, at_most=None, timeout_s=60, near=None):
        """Is there an input in the box with prediction >= at_least (or <= at_most)?
        Rounding is allowed for on the generous side, so 'unsat' is a proof.
        Returns (status, witness). The witness must be re-checked with XGBoost."""
        if at_least is not None and self.max_possible < at_least:
            return "unsat", None
        if at_most is not None and self.min_possible > at_most:
            return "unsat", None
        slack = Fraction(self.live, 2)
        s = z3.Solver()
        s.set("timeout", int(timeout_s * 1000))
        s.add(self.rules)
        if at_least is not None:
            k = int(np.floor(float((Fraction(at_least) - self.constant) * SCALE - slack)))
            s.add(z3.PbGe(self.weighted, max(k, 0)))
        else:
            k = int(np.ceil(float((Fraction(at_most) - self.constant) * SCALE + slack)))
            if k < 0:
                return "unsat", None
            s.add(z3.PbLe(self.weighted, k))
        r = s.check()
        return (str(r), self._witness(s.model(), near)) if r == z3.sat else (str(r), None)

    def _witness(self, model, near):
        """Turn Z3's true/false answers into real inputs: each input must lie in [a, b) set by
        the thresholds; pick the value in that interval closest to the original row."""
        w = np.empty(self.n, dtype=np.float32)
        for f in range(self.n):
            a, b, b_open = np.float32(self.lo[f]), np.float32(self.hi[f]), False
            for (g, t), var in self.below.items():
                if g != f:
                    continue
                if z3.is_true(model.eval(var, model_completion=True)):
                    if np.float32(t) <= b:
                        b, b_open = np.float32(t), True
                else:
                    a = max(a, np.float32(t))
            top = np.nextafter(b, np.float32(-np.inf)) if b_open else b
            w[f] = np.clip(np.float32(near[f]), a, top)
        return w


def main():
    p = argparse.ArgumentParser(description="False alarms, missed warnings, and warning stability.")
    p.add_argument("--repo", default=".")
    p.add_argument("--model", help="JSON model (default: Saved_models/xgb.rds)")
    p.add_argument("--max-excess", type=float, help="leave out impossible rows (use 5 for the clean model)")
    p.add_argument("--standard", choices=["us", "india"], default="us")
    p.add_argument("--threshold", type=float, help="custom warning threshold (warn when PM2.5 >= this)")
    p.add_argument("--eps", type=float, default=0.1, help="box size for Part B (default 0.1)")
    p.add_argument("--scale", choices=["range", "std"], default="std",
                   help="unit of --eps: standard deviations (default) or share of data range")
    p.add_argument("--rows", choices=["errors", "near", "all"], default="errors",
                   help="which test rows Part B checks: errors (default) = wrong rows only (~1 min); "
                        "near = wrong rows + correct rows within --margin of the threshold (~10 min); "
                        "all = every test row (~1 hour)")
    p.add_argument("--margin", type=float, default=15.0, help="for --rows near (ug/m3)")
    p.add_argument("--row", type=int, nargs="*", help="check only these rows (1-based)")
    p.add_argument("--timeout", type=float, default=60, help="seconds per Z3 question")
    p.add_argument("--out", default="warnings_results.csv")
    args = p.parse_args()

    # ---- load model and data (functions from z3_xgboost.py) ----
    if args.model:
        booster, trees, base_score, features = zx.load_model_json(args.model)
    else:
        booster, trees, base_score = zx.load_model(args.repo)
        features = zx.FEATURES
    zx.FEATURES = features
    air, is_test = zx.load_data(args.repo)
    keep = np.ones(len(air), dtype=bool)
    if args.max_excess is not None:
        keep = (air["PM25"] - air["PM10"] <= args.max_excess).values
    X = air[features].values.astype(np.float32)
    pred = booster.predict(xgb.DMatrix(X))
    truth = air["PM25"].values

    if args.threshold is not None:
        threshold, strict, rule = args.threshold, False, f"PM2.5 >= {args.threshold:g}"
    else:
        threshold, strict = STANDARDS[args.standard]
        rule = f"PM2.5 {'>' if strict else '>='} {threshold:g}  ({args.standard.upper()} standard)"

    def warns(v):
        return v > threshold if strict else v >= threshold

    # ---- Part A: confusion matrix on the test rows ----
    test = is_test & keep
    model_warn, real_warn = warns(pred), warns(truth)
    kind = np.where(model_warn & real_warn, "true positive",
           np.where(model_warn & ~real_warn, "FALSE POSITIVE",
           np.where(~model_warn & real_warn, "FALSE NEGATIVE", "true negative")))
    print(f"Warning rule: warn when {rule}")
    print(f"Test rows used: {test.sum()}" + (f" (impossible rows left out)" if args.max_excess is not None else ""))
    print("\nPart A: how often is the warning right?")
    counts = {k: int(((kind == k) & test).sum()) for k in
              ["true positive", "FALSE POSITIVE", "FALSE NEGATIVE", "true negative"]}
    tp, fp, fn, tn = counts.values()
    print(f"{'':22}{'air unhealthy':>15}{'air fine':>12}")
    print(f"{'model warns':22}{tp:>15}{fp:>12}")
    print(f"{'model says fine':22}{fn:>15}{tn:>12}")
    print(f"\n  false alarms  (false positives): {fp}  - {fp / max(fp + tn, 1):.1%} of fine-air rows got a warning")
    print(f"  missed warnings (false negatives): {fn}  - {fn / max(fn + tp, 1):.1%} of unhealthy rows got no warning")
    if tp + fp:
        print(f"  when the model warns, it is right {tp / (tp + fp):.1%} of the time")

    # ---- Part B: can a small input change flip the warning? ----
    data_min, data_max = X.min(axis=0), X.max(axis=0)
    train = ~is_test & keep
    if args.scale == "std":
        step = args.eps * air.loc[train, features].values.std(axis=0, ddof=1)
        unit = "standard deviations"
    else:
        step = args.eps * (data_max - data_min).astype(np.float64)
        unit = "x data range"

    if args.row:
        rows = list(args.row)
        for r in rows:
            if not is_test[r - 1]:
                print(f"note: row {r} is a training row, not a test row")
            elif not keep[r - 1]:
                print(f"note: row {r} is one of the left-out impossible rows")
    else:
        wrong = test & (kind != "true positive") & (kind != "true negative")
        near = test & (np.abs(pred - threshold) <= args.margin)
        chosen = {"errors": wrong, "near": wrong | near, "all": test}[args.rows]
        rows = (np.flatnonzero(chosen) + 1).tolist()

    print(f"\nPart B: can the warning flip within +/-{args.eps:g} {unit}?")
    print("  allowance per input: " + ", ".join(f"{f} +/-{d:.2f}" for f, d in zip(features, step)))
    print(f"  checking {len(rows)} test rows\n")
    print(f"{'row':>6}{'true':>8}{'pred':>8}  {'result':<15}{'Z3':<8}{'verdict':<14}{'flip example':>13}")

    out, t0 = [], time.time()
    for r in rows:
        i = r - 1
        lo = np.maximum(X[i] - step, data_min).astype(np.float32)
        hi = np.minimum(X[i] + step, data_max).astype(np.float32)
        reg = Region(trees, base_score, lo, hi)
        # If the model warns, look for an input that does NOT warn, and the other way round.
        def ask(margin):
            if model_warn[i]:  # look for a prediction below the line
                return reg.search(at_most=threshold - margin, timeout_s=args.timeout, near=X[i])
            return reg.search(at_least=threshold + margin, timeout_s=args.timeout, near=X[i])

        def flips(w):
            v = float(booster.predict(xgb.DMatrix(w[None, :]))[0])  # re-check with XGBoost
            return warns(v) != model_warn[i], v

        status, w = ask(0.0)
        flipped_pred = None
        if status == "sat":
            ok, flipped_pred = flips(w)
            if not ok:
                # Z3's input landed within rounding distance of the line. Ask again for an input
                # clearly past it; if there is none, the row sits right on the line: undecided.
                status, w = ask(0.05)
                if status == "sat":
                    ok, flipped_pred = flips(w)
                status = "sat" if status == "sat" and ok else "unclear"
        correct = kind[i] in ("true positive", "true negative")
        verdict = {("sat", True): "fragile", ("sat", False): "near miss",
                   ("unsat", True): "STABLE", ("unsat", False): "FIRM ERROR"}.get((status, correct), "undecided")
        ex = f"{flipped_pred:.2f}" if flipped_pred is not None and status == "sat" else ""
        print(f"{r:>6}{truth[i]:>8.2f}{pred[i]:>8.2f}  {kind[i]:<15}{status:<8}{verdict:<14}{ex:>13}", flush=True)
        rec = dict(row=r, true_PM25=truth[i], prediction=pred[i], result=kind[i], z3=status,
                   verdict=verdict, prediction_after_flip=flipped_pred)
        if status == "sat":
            rec.update({f"flip_{f}": float(v) for f, v in zip(features, w)})
        out.append(rec)

    res = pd.DataFrame(out)
    res.to_csv(args.out, index=False)
    print(f"\nSummary ({time.time() - t0:.0f}s):")
    for v, meaning in [("STABLE", "correct, and PROVED no input in the box changes the warning"),
                       ("fragile", "correct, but a small input change flips the warning"),
                       ("near miss", "wrong, but a small input change makes it right"),
                       ("FIRM ERROR", "wrong, and PROVED no input in the box makes it right"),
                       ("undecided", "Z3 timed out or landed on the line; try a larger --timeout")]:
        n = int((res.verdict == v).sum()) if len(res) else 0
        if n:
            print(f"  {v:<11}{n:>5}  {meaning}")
    print(f"Per-row details written to {args.out}")


if __name__ == "__main__":
    main()