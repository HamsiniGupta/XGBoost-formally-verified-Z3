#!/usr/bin/env python3
"""
counterexample_train.py - make the model more robust using Z3's counterexamples.

Idea
  Many correct warnings are FRAGILE: nudging the inputs by about the size of measurement noise
  flips the warning to the wrong answer. This script teaches the model not to do that:

  Round r:
    1. Take TRAINING rows the current model gets right, whose prediction is near the warning line.
       (Rows whose TRUE value is itself within --skip of the line are left out: for those the
       right answer really is uncertain, so we should not force the model to be confident.)
    2. For each, ask Z3: is there an input within +/- eps standard deviations where the warning
       flips to the wrong answer? If yes, that input is a COUNTEREXAMPLE (re-checked with XGBoost).
    3. Add every counterexample to the training data, labelled with the original row's true PM2.5:
       "readings this close to the real ones should give the same answer".
    4. Retrain on the original training rows + all counterexamples so far. Repeat.

  Control: the same number of extra rows, but made by adding RANDOM noise (same box size) to the
  same kind of rows, with no Z3. If the Z3 version ends up more stable than the random version,
  the counterexamples did something random noise does not.

The test rows are never used for training. Evaluate the results afterwards with z3_warnings.py,
using exactly the same settings as the baseline run (see the end of the output).

Needs, in the same folder: retrain_xgboost_6feat.py, z3_xgboost.py, z3_warnings.py

Usage
  python counterexample_train.py --repo .. --start-model xgb_6feat_clean.json
  python counterexample_train.py --repo .. --start-model xgb_6feat_clean.json --rounds 3 --jobs 4
  python counterexample_train.py --repo .. --start-model xgb_6feat_clean.json --max-rows 200   # quick try

Outputs
  xgb_6feat_cx_round1.json, xgb_6feat_cx_round2.json, ...   model after each round
  xgb_6feat_noise.json                                       random-noise control
  counterexamples.csv                                        every counterexample Z3 found
"""
import argparse
import multiprocessing as mp
import os
import time

import numpy as np
import pandas as pd
import xgboost as xgb

import retrain_xgboost_6feat as rt
import z3_xgboost as zx
import z3_warnings as zw

THRESHOLD = 55.5  # US "Unhealthy" line: warn when PM2.5 >= 55.5

# Z3 search, run in several worker processes at once (each worker loads the model once)
_W = {}


def _init_worker(model_path, data_min, data_max, step, timeout_s):
    xgb.set_config(verbosity=0)
    os.environ["OMP_NUM_THREADS"] = "1"  # one thread per worker; the workers run side by side
    booster, trees, base_score, _ = zx.load_model_json(model_path)
    _W.update(booster=booster, trees=trees, base=base_score, dmin=data_min, dmax=data_max,
              step=step, timeout=timeout_s)


def _find_counterexample(job):
    """For one training row the model gets right: is there an input in the box where the
    warning flips (so the model would be WRONG)? Returns (row index, input or None, status)."""
    i, x0, model_warns = job
    lo = np.maximum(x0 - _W["step"], _W["dmin"]).astype(np.float32)
    hi = np.minimum(x0 + _W["step"], _W["dmax"]).astype(np.float32)
    reg = zw.Region(_W["trees"], _W["base"], lo, hi)

    def ask(margin):
        if model_warns:  # model warns (correctly): look for an input where it would NOT warn
            return reg.search(at_most=THRESHOLD - margin, timeout_s=_W["timeout"], near=x0)
        return reg.search(at_least=THRESHOLD + margin, timeout_s=_W["timeout"], near=x0)

    def really_flips(w):
        v = float(_W["booster"].predict(xgb.DMatrix(w[None, :]))[0])  # re-check with XGBoost
        return (v >= THRESHOLD) != model_warns

    status, w = ask(0.0)
    if status == "sat" and not really_flips(w):
        status, w = ask(0.05)  # landed on the line through rounding: ask for a clear flip
        if status == "sat" and not really_flips(w):
            status = "unclear"
    return i, (w if status == "sat" else None), status


def find_counterexamples(model_path, rows, X, model_warns, data_min, data_max, step, args):
    jobs = [(int(i), X[i], bool(model_warns[i])) for i in rows]
    found, counts, t0 = {}, {}, time.time()
    # "spawn" starts each worker fresh (as Windows always does); copying a running process
    # ("fork", the Linux default) can freeze XGBoost's internal threads.
    with mp.get_context("spawn").Pool(args.jobs, initializer=_init_worker,
                 initargs=(model_path, data_min, data_max, step, args.timeout)) as pool:
        for n, (i, w, status) in enumerate(pool.imap_unordered(_find_counterexample, jobs), 1):
            counts[status] = counts.get(status, 0) + 1
            if w is not None:
                found[i] = w
            if n % 50 == 0 or n == len(jobs):
                print(f"    {n}/{len(jobs)} rows checked, {len(found)} counterexamples "
                      f"({time.time() - t0:.0f}s)", flush=True)
    return found, counts


def train(X, y, weight):
    d = xgb.DMatrix(X, label=y, weight=weight, feature_names=rt.INPUTS)
    return xgb.train(rt.PARAMS, d, num_boost_round=rt.NUM_TREES)


def predict(model, X):
    return model.predict(xgb.DMatrix(X, feature_names=rt.INPUTS))


def evaluate(name, model, X, y, rows):
    p, t = predict(model, X[rows]), y[rows]
    s = rt.scores(t, p)
    warn, real = p >= THRESHOLD, t >= THRESHOLD
    return dict(model=name, RMSE=s["RMSE"], R2=s["R2"],
                missed_warnings=int((~warn & real).sum()), false_alarms=int((warn & ~real).sum()))


def main():
    p = argparse.ArgumentParser(description="Counterexample training with Z3.")
    p.add_argument("--repo", default=".")
    p.add_argument("--start-model", required=True, help="baseline model, e.g. xgb_6feat_clean.json")
    p.add_argument("--max-excess", type=float, default=5.0, help="same cleaning as the baseline")
    p.add_argument("--eps", type=float, default=0.05, help="box size in standard deviations")
    p.add_argument("--rounds", type=int, default=2)
    p.add_argument("--margin", type=float, default=10.0,
                   help="check training rows whose prediction is within this of the line")
    p.add_argument("--skip", type=float, default=3.0,
                   help="leave out rows whose TRUE PM2.5 is within this of the line")
    p.add_argument("--timeout", type=float, default=30, help="seconds per Z3 question")
    p.add_argument("--max-rows", type=int, help="check at most this many rows per round (quick try)")
    p.add_argument("--cx-weight", type=float, default=1.0,
                   help="how much each counterexample row counts, relative to a real row")
    p.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 2) - 1),
                   help="Z3 searches to run at once (default: number of CPU cores - 1)")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()
    xgb.set_config(verbosity=0)
    rng = np.random.default_rng(args.seed)

    # ---- data: same rows, split and cleaning as the baseline ----
    zx.FEATURES = rt.INPUTS
    air, is_test = zx.load_data(args.repo)
    keep = (air["PM25"] - air["PM10"] <= args.max_excess).values
    train_rows, test_rows = np.flatnonzero(~is_test & keep), np.flatnonzero(is_test & keep)
    X = air[rt.INPUTS].values.astype(np.float32)
    y = air["PM25"].values.astype(np.float64)
    data_min, data_max = X.min(axis=0), X.max(axis=0)
    step = (args.eps * X[train_rows].astype(np.float64).std(axis=0, ddof=1)).astype(np.float32)
    print(f"{len(train_rows)} training rows, {len(test_rows)} test rows (test rows never used)")
    print(f"box: +/-{args.eps:g} standard deviations = " +
          ", ".join(f"{f} +/-{s:.2f}" for f, s in zip(rt.INPUTS, step)))
    print(f"using {args.jobs} worker processes for Z3\n")

    baseline = xgb.Booster()
    baseline.load_model(args.start_model)
    results = [evaluate("baseline", baseline, X, y, test_rows)]

    # ---- counterexample rounds ----
    extra_X, extra_y, extra_src, model, model_path = [], [], [], baseline, args.start_model
    for r in range(1, args.rounds + 1):
        pred = predict(model, X)
        warns = pred >= THRESHOLD
        correct = warns == (y >= THRESHOLD)
        cand = train_rows[correct[train_rows]
                          & (np.abs(pred[train_rows] - THRESHOLD) <= args.margin)
                          & (np.abs(y[train_rows] - THRESHOLD) >= args.skip)]
        if args.max_rows and len(cand) > args.max_rows:
            cand = rng.choice(cand, args.max_rows, replace=False)
        print(f"Round {r}: Z3 searches around {len(cand)} correct training rows near the line")
        found, counts = find_counterexamples(model_path, cand, X, warns, data_min, data_max, step, args)
        print(f"  Z3 answers: {counts}")
        print(f"  {len(found)} counterexamples (inputs where the warning flips to the wrong answer)")
        for i, w in found.items():
            extra_X.append(w)
            extra_y.append(y[i])
            extra_src.append((r, i + 1))
        if not extra_X:
            print("  no counterexamples so far: nothing to add")
            continue
        Xa = np.vstack([X[train_rows], np.array(extra_X)])
        ya = np.concatenate([y[train_rows], extra_y])
        wa = np.concatenate([np.ones(len(train_rows)), np.full(len(extra_X), args.cx_weight)])
        print(f"  retraining on {len(train_rows)} real rows + {len(extra_X)} counterexample rows...")
        model = train(Xa, ya, wa)
        model_path = f"xgb_6feat_cx_round{r}.json"
        model.save_model(model_path)
        fixed = np.mean([(predict(model, np.array(extra_X)) >= THRESHOLD)
                         == (np.array(extra_y) >= THRESHOLD)])
        print(f"  saved {model_path}; it now gets {fixed:.0%} of all counterexamples so far right\n")
        results.append(evaluate(f"cx round {r}", model, X, y, test_rows))

    if extra_X:
        cx = pd.DataFrame(np.array(extra_X), columns=[f"cx_{f}" for f in rt.INPUTS])
        cx.insert(0, "round", [a for a, _ in extra_src])
        cx.insert(1, "from_row", [b for _, b in extra_src])
        cx["label_PM25"] = extra_y
        cx.to_csv("counterexamples.csv", index=False)

        # ---- random-noise control: same number of extra rows, no Z3 ----
        pred0 = predict(baseline, X)
        pool_rows = train_rows[(np.abs(pred0[train_rows] - THRESHOLD) <= args.margin)
                               & (np.abs(y[train_rows] - THRESHOLD) >= args.skip)]
        pick = rng.choice(pool_rows, len(extra_X), replace=True)
        noise = rng.uniform(-1, 1, size=(len(pick), len(rt.INPUTS))) * step
        Xn = np.clip(X[pick] + noise, data_min, data_max).astype(np.float32)
        print(f"Random-noise control: {len(Xn)} noisy copies of training rows near the line")
        noise_model = train(np.vstack([X[train_rows], Xn]), np.concatenate([y[train_rows], y[pick]]),
                            np.concatenate([np.ones(len(train_rows)), np.full(len(Xn), args.cx_weight)]))
        noise_model.save_model("xgb_6feat_noise.json")
        print("  saved xgb_6feat_noise.json\n")
        results.append(evaluate("random noise", noise_model, X, y, test_rows))

    # ---- summary on the untouched test rows ----
    print("Test rows (never used in training):")
    print(f"  {'model':<15}{'RMSE':>8}{'R2':>8}{'missed warnings':>17}{'false alarms':>14}")
    for res in results:
        print(f"  {res['model']:<15}{res['RMSE']:>8.3f}{res['R2']:>8.3f}"
              f"{res['missed_warnings']:>17}{res['false_alarms']:>14}")
    print("\nNow compare STABILITY with exactly the settings of the baseline run, e.g.:")
    last = f"xgb_6feat_cx_round{args.rounds}.json"
    for m, out in [(last, "cx_near.csv"), ("xgb_6feat_noise.json", "noise_near.csv")]:
        print(f"  python z3_warnings.py --repo {args.repo} --model {m} --max-excess {args.max_excess:g} "
              f"--rows near --eps {args.eps:g} --timeout 1200 --out {out}")


if __name__ == "__main__":
    mp.freeze_support()  # needed for worker processes on Windows
    main()