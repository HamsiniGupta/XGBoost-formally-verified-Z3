#!/usr/bin/env python3
"""
repeat_experiment.py - repeat the whole counterexample-training comparison with several seeds.

Why
  A single run showed counterexample training raising the share of stable warnings from about
  62% to 65%. That is only ~9 rows, and training randomness alone moves results by a few rows.
  Repeating the experiment with different random seeds shows whether the gain is consistent.

For each seed, this script:
  1. trains a fresh BASELINE (cleaned 6-input model; the seed changes XGBoost's random sampling)
  2. runs counterexample training from that baseline (Z3 on training rows, same as
     counterexample_train.py) for --rounds rounds  -> COUNTEREXAMPLE model
  3. trains the RANDOM-NOISE control with the same number of extra rows -> NOISE model
  4. scores all three on the untouched test rows: RMSE, missed warnings, false alarms
  5. runs the Z3 stability check on each: for each test row near the warning line, can a +/- eps
     change flip the warning? All three models are checked on the SAME rows (every row that
     z3_warnings.py --rows near would pick for at least one of them), for a fair comparison.
Then it prints each seed's results and the average and range per model.

Needs, in the same folder: retrain_xgboost_6feat.py, z3_xgboost.py, z3_warnings.py,
counterexample_train.py

Usage
  python repeat_experiment.py --repo ..                      # seeds 1 2 3 (about an hour or more)
  python repeat_experiment.py --repo .. --seeds 1 2 3 4 5
  python repeat_experiment.py --repo .. --monotone --skip-cx  # baseline vs PM10-monotone baseline only
  python repeat_experiment.py --repo .. --monotone            # all four models
  python repeat_experiment.py --repo .. --train-eps 0.1       # train on +/-0.1, check stability at +/-0.05
  python repeat_experiment.py --repo .. --eps 0.1             # train and check at +/-0.1
  python repeat_experiment.py --repo .. --seeds 1 --quick    # fast trial on a few rows
                                     (checks the script runs; its numbers are not meaningful)

Writes repeat_results_weighted.csv (one line per seed and model) and keeps the models in repeat_models/.
"""
import argparse
import multiprocessing as mp
import os
import time

import numpy as np
import pandas as pd
import xgboost as xgb

import counterexample_train as ct
import retrain_xgboost_6feat as rt
import z3_xgboost as zx

THRESHOLD = ct.THRESHOLD


# Monotone constraint: one entry per input, in rt.INPUTS order. 1 = the prediction may only go UP
# (or stay the same) as that input goes up; 0 = no constraint. Only PM10 is constrained: PM10
# contains all PM2.5, so more PM10 should never mean less PM2.5.
MONOTONE = "(" + ",".join("1" if f == "PM10" else "0" for f in rt.INPUTS) + ")"


def train(X, y, weight, seed, monotone=False):
    params = dict(rt.PARAMS, seed=seed)
    if monotone:
        params["monotone_constraints"] = MONOTONE
    d = xgb.DMatrix(X, label=y, weight=weight, feature_names=rt.INPUTS)
    return xgb.train(params, d, num_boost_round=rt.NUM_TREES)


def predict(model, X):
    return model.predict(xgb.DMatrix(X, feature_names=rt.INPUTS))


def run_z3(model_path, rows, X, warns, dmin, dmax, step, jobs, timeout, label):
    """Ask Z3, for each row, whether the warning can flip inside the box (in parallel).
    Returns {row index: (status, flipped input or None)}."""
    jobs_list = [(int(i), X[i], bool(warns[i])) for i in rows]
    out, t0 = {}, time.time()
    with mp.get_context("spawn").Pool(jobs, initializer=ct._init_worker,
                                      initargs=(model_path, dmin, dmax, step, timeout)) as pool:
        for n, (i, w, status) in enumerate(pool.imap_unordered(ct._find_counterexample, jobs_list), 1):
            out[i] = (status, w)
            if n % 100 == 0 or n == len(jobs_list):
                print(f"      {label}: {n}/{len(jobs_list)} rows ({time.time() - t0:.0f}s)", flush=True)
    return out


def near_rows(model, X, y, test_rows):
    """The rows z3_warnings.py --rows near would check for this model: wrong rows, plus correct
    rows predicted within 15 of the line."""
    pred = predict(model, X)
    correct = (pred >= THRESHOLD) == (y >= THRESHOLD)
    t = test_rows
    return t[~correct[t] | (np.abs(pred[t] - THRESHOLD) <= 15)]


def stability(model, model_path, X, y, rows, dmin, dmax, step, args):
    """Z3 verdicts (as in z3_warnings.py) for this model on the given test rows."""
    pred = predict(model, X)
    warns, real = pred >= THRESHOLD, y >= THRESHOLD
    correct = warns == real
    res = run_z3(model_path, rows, X, warns, dmin, dmax, step, args.jobs, args.check_timeout, "stability")
    count = dict(stable=0, fragile=0, near_miss=0, firm_error=0, undecided=0)
    for i, (status, _) in res.items():
        if status == "sat":
            count["fragile" if correct[i] else "near_miss"] += 1
        elif status == "unsat":
            count["stable" if correct[i] else "firm_error"] += 1
        else:
            count["undecided"] += 1
    decided = count["stable"] + count["fragile"]
    count["share_stable"] = count["stable"] / decided if decided else float("nan")
    return count


def main():
    p = argparse.ArgumentParser(description="Repeat the counterexample-training comparison over seeds.")
    p.add_argument("--repo", default=".")
    p.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3])
    p.add_argument("--max-excess", type=float, default=5.0)
    p.add_argument("--eps", type=float, default=0.05,
                   help="box size in standard deviations for the stability check (and for training, "
                        "unless --train-eps is given)")
    p.add_argument("--train-eps", type=float,
                   help="box size for Z3's counterexample search and the random-noise rows during "
                        "training, e.g. 0.1 to train on a bigger box than you test with")
    p.add_argument("--rounds", type=int, default=1, help="counterexample rounds (round 1 was best)")
    p.add_argument("--margin", type=float, default=10.0)
    p.add_argument("--skip", type=float, default=3.0)
    p.add_argument("--timeout", type=float, default=30, help="seconds per Z3 question while training")
    p.add_argument("--check-timeout", type=float, default=120,
                   help="seconds per Z3 question in the stability check")
    p.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    p.add_argument("--quick", action="store_true", help="tiny trial: few rows everywhere")
    p.add_argument("--monotone", action="store_true",
                   help="also train a baseline whose prediction can only go up as PM10 goes up")
    p.add_argument("--skip-cx", action="store_true",
                   help="leave out the counterexample and random-noise models (faster)")
    args = p.parse_args()
    xgb.set_config(verbosity=0)
    os.makedirs("repeat_models", exist_ok=True)

    zx.FEATURES = rt.INPUTS
    air, is_test = zx.load_data(args.repo)
    keep = (air["PM25"] - air["PM10"] <= args.max_excess).values
    train_rows, test_rows = np.flatnonzero(~is_test & keep), np.flatnonzero(is_test & keep)
    X = air[rt.INPUTS].values.astype(np.float32)
    y = air["PM25"].values.astype(np.float64)
    dmin, dmax = X.min(axis=0), X.max(axis=0)
    sd = X[train_rows].astype(np.float64).std(axis=0, ddof=1)
    step = (args.eps * sd).astype(np.float32)                 # stability check on the test rows
    train_eps = args.train_eps if args.train_eps is not None else args.eps
    train_step = (train_eps * sd).astype(np.float32)          # counterexample search + random noise
    ones = np.ones(len(train_rows))
    print(f"{len(train_rows)} training rows, {len(test_rows)} test rows; seeds {args.seeds}; "
          f"stability box +/-{args.eps:g} standard deviations, training box +/-{train_eps:g}; "
          f"{args.jobs} worker processes\n")

    records, t_all = [], time.time()
    for seed in args.seeds:
        rng = np.random.default_rng(seed)
        print(f"=== seed {seed} ===")

        # 1. baseline
        print("  training baseline...")
        base = train(X[train_rows], y[train_rows], ones, seed)
        base_path = f"repeat_models/baseline_seed{seed}.json"
        base.save_model(base_path)
        models = {"baseline": (base, base_path)}
        if args.monotone:
            print("  training monotone baseline (prediction never falls as PM10 rises)...")
            mono = train(X[train_rows], y[train_rows], ones, seed, monotone=True)
            mono_path = f"repeat_models/monotone_seed{seed}.json"
            mono.save_model(mono_path)
            models["monotone"] = (mono, mono_path)

        # 2. counterexample rounds
        extra_X, extra_y, model, path = [], [], base, base_path
        for r in range(1, 0 if args.skip_cx else args.rounds + 1):
            pred = predict(model, X)
            warns = pred >= THRESHOLD
            correct = warns == (y >= THRESHOLD)
            cand = train_rows[correct[train_rows] & (np.abs(pred[train_rows] - THRESHOLD) <= args.margin)
                              & (np.abs(y[train_rows] - THRESHOLD) >= args.skip)]
            if args.quick:
                cand = rng.choice(cand, min(30, len(cand)), replace=False)
            print(f"  round {r}: Z3 searches around {len(cand)} training rows")
            res = run_z3(path, cand, X, warns, dmin, dmax, train_step, args.jobs, args.timeout, f"round {r}")
            for i, (status, w) in res.items():
                if w is not None:
                    extra_X.append(w)
                    extra_y.append(y[i])
            print(f"    {len(extra_X)} counterexamples so far; retraining...")
            model = train(np.vstack([X[train_rows], np.array(extra_X)]),
                          np.concatenate([y[train_rows], extra_y]),
                          np.concatenate([ones, np.ones(len(extra_X))]), seed)
            path = f"repeat_models/cx_seed{seed}.json"
            model.save_model(path)
        if not args.skip_cx:
            models["counterexample"] = (model, path)

        # 3. random-noise control (same number of extra rows)
        if not args.skip_cx:
            add_noise_model(args, base, X, y, train_rows, ones, dmin, dmax, train_step, rng, seed, extra_X, models)

        # 4 + 5. accuracy and stability on the test rows. All models are checked on the
        # SAME rows: every row that is near the line (or wrong) for at least one of them.
        rows = np.unique(np.concatenate([near_rows(m, X, y, test_rows) for m, _ in models.values()]))
        if args.quick:
            rows = rng.choice(rows, min(40, len(rows)), replace=False)
        print(f"  stability check on the same {len(rows)} test rows for all {len(models)} models")
        for name, (m, mpath) in models.items():
            p_test = predict(m, X[test_rows])
            s = rt.scores(y[test_rows], p_test)
            warn, real = p_test >= THRESHOLD, y[test_rows] >= THRESHOLD
            print(f"    stability check: {name}")
            st = stability(m, mpath, X, y, rows, dmin, dmax, step, args)
            wrong = int((warn != real).sum())
            rec = dict(seed=seed, model=name,
                       extra_rows=len(extra_X) if name in ("counterexample", "random noise") else 0,
                       RMSE=s["RMSE"], R2=s["R2"], warning_accuracy=1 - wrong / len(test_rows),
                       missed_warnings=int((~warn & real).sum()),
                       false_alarms=int((warn & ~real).sum()), **st)
            records.append(rec)
            print(f"    {name:<15} warnings right {rec['warning_accuracy']:.1%}  RMSE {rec['RMSE']:.3f}  "
                  f"missed {rec['missed_warnings']}  false alarms {rec['false_alarms']}  "
                  f"stable {rec['stable']}/{rec['stable'] + rec['fragile']} "
                  f"= {rec['share_stable']:.1%}  (undecided {rec['undecided']})", flush=True)
        pd.DataFrame(records).to_csv("repeat_results_weighted.csv", index=False)  # save as we go
        print()

    summarise(records, args, t_all)


def add_noise_model(args, base, X, y, train_rows, ones, dmin, dmax, step, rng, seed, extra_X, models):
    """Random-noise control: as many extra rows as there are counterexamples, made by nudging
    training rows near the line at random within the same box, with no Z3."""
    pred0 = predict(base, X)
    pool_rows = train_rows[(np.abs(pred0[train_rows] - THRESHOLD) <= args.margin)
                           & (np.abs(y[train_rows] - THRESHOLD) >= args.skip)]
    pick = rng.choice(pool_rows, len(extra_X), replace=True)
    Xn = np.clip(X[pick] + rng.uniform(-1, 1, (len(pick), X.shape[1])) * step, dmin, dmax).astype(np.float32)
    print(f"  training random-noise control ({len(Xn)} noisy rows)...")
    noise = train(np.vstack([X[train_rows], Xn]), np.concatenate([y[train_rows], y[pick]]),
                  np.concatenate([ones, np.ones(len(Xn))]), seed)
    noise_path = f"repeat_models/noise_seed{seed}.json"
    noise.save_model(noise_path)
    models["random noise"] = (noise, noise_path)


def summarise(records, args, t_all):
    df = pd.DataFrame(records)
    names = [n for n in ["baseline", "monotone", "counterexample", "random noise"] if n in set(df.model)]
    print(f"=== Summary over seeds {args.seeds} ({(time.time() - t_all) / 60:.0f} min) ===")
    print(f"{'model':<16}{'share stable':>22}{'warnings right':>22}{'missed warnings':>22}{'false alarms':>20}")
    for name in names:
        d = df[df.model == name]

        def cell(col, fmt):
            return f"{fmt.format(d[col].mean())} ({fmt.format(d[col].min())}-{fmt.format(d[col].max())})"
        print(f"{name:<16}{cell('share_stable', '{:.1%}'):>22}{cell('warning_accuracy', '{:.1%}'):>22}"
              f"{cell('missed_warnings', '{:.1f}'):>22}{cell('false_alarms', '{:.1f}'):>20}")
    print("  each cell: average (lowest-highest) across seeds")

    print()
    for name in names[1:]:
        for other in names:
            if other == name or (other != "baseline" and not (name == "counterexample" and other == "random noise")):
                continue
            wins, diffs = 0, []
            for seed in args.seeds:
                d = df[df.seed == seed].set_index("model")["share_stable"]
                wins += int(d[name] > d[other])
                diffs.append(d[name] - d[other])
            print(f"{name} more stable than {other} in {wins} of {len(args.seeds)} seeds "
                  f"(average difference {np.mean(diffs) * 100:+.1f} points)")
    print("Per-seed details: repeat_results_weighted.csv")


if __name__ == "__main__":
    mp.freeze_support()
    main()