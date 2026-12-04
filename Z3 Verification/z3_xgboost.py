#!/usr/bin/env python3
"""
z3_xgboost.py - check the repo's saved XGBoost model with the Z3 solver.

Repo: https://github.com/vishnuvu7/Air-Pollution-Prediction-and-Forecasting

What this script does
  Step 1  Pull the XGBoost model out of Saved_models/xgb.rds (an R file) and load it in Python.
  Step 2  Load Data/data.csv (the model's data) and work out which rows are test rows.
  Step 3  Translate all 2,200 trees of the model into one Z3 formula.
  Step 4  POINT CHECK: for chosen test rows, fix the inputs, ask Z3 what the model outputs,
          and compare with XGBoost's own prediction. They should agree.
  Step 5  REGION QUERY (only with --eps): ask Z3 whether ANY input near a test row can make the
          model predict that row's true PM2.5. Z3 either finds such an input (which is then
          re-checked with XGBoost) or proves that none exists.

Setup (once)
  pip install "xgboost==1.7.6" z3-solver numpy pandas
  xgboost must be 1.7.x: the model was saved by R xgboost 1.0 in an old binary format that
  xgboost 2.0 and later can no longer read.

Usage
  python z3_xgboost.py --repo PATH_TO_REPO                     # point check on 5 random test rows
  python z3_xgboost.py --repo PATH_TO_REPO --row 6396 156      # point check on specific rows
  python z3_xgboost.py --repo PATH_TO_REPO --random 50         # point check on 50 random test rows
  python z3_xgboost.py --repo PATH_TO_REPO --row 6396 --eps 0.01   # plus a region query
  python z3_xgboost.py --repo PATH_TO_REPO --row 6396 --eps 0.2 --scale std
        # region query where each input moves by 0.2 standard deviations instead
  python z3_xgboost.py --repo PATH_TO_REPO --model xgb_6feat.json --row 6396
        # use the retrained 6-input model from retrain_xgboost_6feat.py instead of xgb.rds
  python z3_xgboost.py --repo PATH_TO_REPO --model xgb_6feat_clean.json --max-excess 5 --row 7111
        # the cleaned model: --max-excess 5 leaves out the same impossible rows it was trained without

Row numbers are 1-based, counting data rows of Data/data.csv (row 1 = first row after the header),
the same numbering R uses.
"""
import argparse
import gzip
import json
import struct
import sys
import time
from fractions import Fraction

import numpy as np
import pandas as pd
import xgboost as xgb
import z3

# The model's 8 inputs, in the order the model expects them. These are exactly the columns of
# Data/data.csv. Note that PM25 is an INPUT here even though it is also what the model predicts.
# With --model, FEATURES is replaced by the inputs stored in that model file (see main()).
FEATURES = ["Temperature", "Wind.Speed..km.h.", "Pressure", "no2", "Rainfall", "PM10", "AQI", "PM25"]
TARGET = "PM25"
TRAINING_LOG_FINAL_RMSE = 0.237864  # last line of the training log stored inside xgb.rds


def exact(value):
    """XGBoost stores every threshold and leaf value as a 32-bit float. Convert one to the exact
    rational number it represents, so Z3 works with precisely the model's numbers, no rounding."""
    return Fraction(float(np.float32(value)))


# Step 1: load the model
def load_model(repo):
    if int(xgb.__version__.split(".")[0]) >= 2:
        sys.exit(f"xgboost {xgb.__version__} cannot read this model. Run: pip install 'xgboost==1.7.6'")
    xgb.set_config(verbosity=0)  # hide the "reg:linear is deprecated" warning

    # An .rds file is gzip-compressed R data. Inside it, R's xgboost object keeps the model as a
    # "raw vector" (a block of bytes). R writes a raw vector as a 4-byte type code ending in 0x18,
    # then a 4-byte length, then the bytes themselves. The first raw vector in the file is the model.
    data = gzip.decompress(open(f"{repo}/Saved_models/xgb.rds", "rb").read())
    start = data.find(b"\x00\x00\x00\x18")
    length = struct.unpack(">i", data[start + 4:start + 8])[0]
    model_bytes = data[start + 8:start + 8 + length]

    booster = xgb.Booster()
    booster.load_model(bytearray(model_bytes))
    assert booster.num_boosted_rounds() == 2200 and booster.num_features() == 8, "unexpected model"

    # Ask XGBoost to describe the model as JSON: every tree, every split, every leaf value.
    model = json.loads(booster.save_raw(raw_format="json"))
    trees = model["learner"]["gradient_booster"]["model"]["trees"]
    base_score = float(model["learner"]["learner_model_param"]["base_score"])
    return booster, trees, base_score


def load_model_json(path):
    """Load a model saved as JSON (e.g. xgb_6feat.json from retrain_xgboost_6feat.py)."""
    xgb.set_config(verbosity=0)
    booster = xgb.Booster()
    booster.load_model(path)
    features = booster.feature_names
    assert features, f"{path} does not record its input names"
    booster.feature_names = None  # we pass plain arrays in the order of `features`
    model = json.loads(booster.save_raw(raw_format="json"))
    trees = model["learner"]["gradient_booster"]["model"]["trees"]
    base_score = float(str(model["learner"]["learner_model_param"]["base_score"]).strip("[]"))
    return booster, trees, base_score, features


# Step 2: load the data and find the test rows
def load_data(repo):
    air = pd.read_csv(f"{repo}/Data/data.csv")
    missing = [f for f in FEATURES if f not in air.columns]
    assert not missing, f"data.csv has no column(s) {missing}"

    # The R scripts split the rows with set.seed(1234); sample(2, n, prob = c(.7, .3)).
    # Python cannot reproduce R's random numbers, but the repo ships the result of that split:
    # Data/train.csv and Data/test.csv are the train and test rows of Data/orginal.csv, in order,
    # and orginal.csv has the same rows in the same order as data.csv. So walk through orginal.csv
    # and mark each row that matches the next unmatched row of test.csv.
    orig = pd.read_csv(f"{repo}/Data/orginal.csv").values
    test = pd.read_csv(f"{repo}/Data/test.csv").values
    train = pd.read_csv(f"{repo}/Data/train.csv").values
    is_test = np.zeros(len(orig), dtype=bool)
    j = 0
    for i, row in enumerate(orig):
        if j < len(test) and np.allclose(row, test[j], equal_nan=True):
            is_test[i] = True
            j += 1
    assert j == len(test) and np.allclose(orig[~is_test], train, equal_nan=True), "split not recovered"
    return air, is_test


# Step 3: translate the trees into Z3
# How XGBoost predicts: each tree sends the input down from its root. At every split node it
# checks one feature: if x[feature] < threshold go LEFT, otherwise go RIGHT. When it reaches a
# leaf it reads off that leaf's number. The prediction is base_score + the 2,200 leaf numbers.
#
# In the JSON, a tree is a set of parallel lists indexed by node id:
#   left_children[n], right_children[n]   child node ids (-1 means n is a leaf)
#   split_indices[n]                      which feature node n tests
#   split_conditions[n]                   the threshold (or, for a leaf, the leaf's value)
# (The data has no missing values, so XGBoost's missing-value rule never applies here.)

def tree_to_z3(tree, x, node=0):
    """One tree as a Z3 expression: nested If(condition, left_subtree, right_subtree)."""
    if tree["left_children"][node] == -1:  # leaf
        return z3.RealVal(exact(tree["split_conditions"][node]))
    feature = tree["split_indices"][node]
    threshold = z3.RealVal(exact(tree["split_conditions"][node]))
    return z3.If(x[feature] < threshold,
                 tree_to_z3(tree, x, tree["left_children"][node]),
                 tree_to_z3(tree, x, tree["right_children"][node]))


def model_to_z3(trees, base_score):
    """The whole model: one Z3 Real variable per input, and an expression for the output."""
    x = [z3.Real(name) for name in FEATURES]
    output = z3.RealVal(exact(base_score)) + z3.Sum([tree_to_z3(t, x) for t in trees])
    return x, output


# Step 4: point check
def point_check(rows, air, booster, x, output):
    X = air[FEATURES].values.astype(np.float32)  # XGBoost works in 32-bit floats
    xgb_pred = booster.predict(xgb.DMatrix(X))

    solver = z3.Solver()
    y = z3.Real("model_output")
    solver.add(y == output)  # "y is what the model outputs"

    print(f"\n{'row':>6} {'true PM2.5':>11} {'XGBoost':>11} {'Z3':>11} {'difference':>11}  Z3 time")
    worst = 0.0
    for r in rows:
        values = X[r - 1]
        solver.push()  # temporary constraints for this row only
        solver.add([x[i] == z3.RealVal(exact(values[i])) for i in range(len(FEATURES))])
        t0 = time.time()
        status = solver.check()
        if status != z3.sat:
            print(f"{r:>6}  Z3 returned {status}")
            solver.pop()
            continue
        z3_value = float(solver.model().eval(y).as_fraction())
        solver.pop()
        diff = z3_value - float(xgb_pred[r - 1])
        worst = max(worst, abs(diff))
        print(f"{r:>6} {air[TARGET].iloc[r - 1]:>11.4f} {xgb_pred[r - 1]:>11.4f} {z3_value:>11.4f} "
              f"{diff:>11.1e}  {time.time() - t0:.1f}s")
    print(f"Largest |Z3 - XGBoost| = {worst:.1e}")
    print("Z3 adds the leaf values exactly; XGBoost adds them in 32-bit floats, so differences around\n"
          "1e-4 are rounding. A wrong translation would show differences of whole units.")


# Step 5: region query
# Question: inside a box around a test row, is there any input where the model's prediction
# reaches the row's true PM2.5? Every input may move up or down by its allowance, all at once:
#   --scale range (default): allowance = eps x (max - min) of that input in the data
#   --scale std:             allowance = eps x standard deviation of that input (z-score units),
#                            measured on the training rows used; less affected by outliers
# The box is always cut off at the smallest and largest values seen in the data.
#
# Encoding the trees with If(...) over real numbers, as in step 4, makes these searches very slow.
# This step uses a faster but equivalent encoding:
#   * one True/False variable per (feature, threshold) pair, meaning "x[feature] < threshold";
#   * one True/False variable per leaf, true exactly when every split on the path to it is taken;
#   * ordering rules: if x < a and a < b then x < b, so the variables stay consistent with a real x;
#   * the output as a weighted sum of leaf variables, which Z3 handles as a "pseudo-Boolean"
#     constraint (a sum of integer-weighted True/False terms compared with a number).
# Pseudo-Boolean constraints need integer weights, so leaf values are scaled by SCALE and
# rounded; the bound is loosened by the worst-case rounding error so a "no" answer stays a proof.
# Parts of trees that no input in the box can reach are dropped first, which shrinks the problem.
SCALE = 10**5


def allowances(air, train_rows, eps, scale):
    """How far each input may move: eps x range, or eps x standard deviation (z-score units)."""
    data = air[FEATURES].values.astype(np.float64)
    if scale == "std":
        return eps * data[train_rows].std(axis=0, ddof=1)
    return eps * (data.max(axis=0) - data.min(axis=0))


def region_query(trees, base_score, booster, row, air, eps, timeout_s, step, scale):
    data = air[FEATURES].values.astype(np.float32)
    x0 = data[row - 1]
    true_value = float(air[TARGET].iloc[row - 1])
    pred0 = float(booster.predict(xgb.DMatrix(x0[None, :]))[0])
    data_min, data_max = data.min(axis=0), data.max(axis=0)
    lo = np.maximum(x0 - step, data_min).astype(np.float32)
    hi = np.minimum(x0 + step, data_max).astype(np.float32)
    want_higher = true_value > pred0  # direction the prediction has to move

    below = {}  # (feature, threshold) -> Bool "x[feature] < threshold"

    def is_below(f, t):
        if (f, t) not in below:
            below[(f, t)] = z3.Bool(f"{FEATURES[f]}<{t}")
        return below[(f, t)]

    constant = exact(base_score)  # part of the output that does not depend on the input
    weighted_leaves, rules, live_trees = [], [], 0
    for ti, tree in enumerate(trees):
        leaves = []  # (leaf value, list of conditions on the path to it)

        def walk(n, path):
            if tree["left_children"][n] == -1:
                leaves.append((exact(tree["split_conditions"][n]), path))
                return
            f = tree["split_indices"][n]
            t = float(np.float32(tree["split_conditions"][n]))
            can_go_left, can_go_right = lo[f] < t, hi[f] >= t  # is each branch reachable in the box?
            if can_go_left and can_go_right:
                walk(tree["left_children"][n], path + [is_below(f, t)])
                walk(tree["right_children"][n], path + [z3.Not(is_below(f, t))])
            elif can_go_left:
                walk(tree["left_children"][n], path)
            else:
                walk(tree["right_children"][n], path)

        walk(0, [])
        if len(leaves) == 1:  # the whole box lands on one leaf: this tree is a constant here
            constant += leaves[0][0]
            continue
        live_trees += 1
        smallest = min(v for v, _ in leaves)  # count each tree as smallest leaf + extra
        constant += smallest                  # (keeps all weights >= 0)
        for li, (v, path) in enumerate(leaves):
            if v > smallest:
                leaf = z3.Bool(f"tree{ti}_leaf{li}")
                rules.append(leaf == z3.And(path))
                weighted_leaves.append((leaf, int(round((v - smallest) * SCALE))))

    for f in range(len(FEATURES)):  # ordering rules
        ts = sorted(t for (g, t) in below if g == f)
        for a, b in zip(ts, ts[1:]):
            rules.append(z3.Implies(is_below(f, a), is_below(f, b)))

    # Prediction = constant + sum(extra of the chosen leaves).  Target: reach true_value.
    slack = Fraction(live_trees, 2)  # max total rounding error, in scaled units
    goal = (Fraction(true_value) - constant) * SCALE
    solver = z3.Solver()
    solver.set("timeout", int(timeout_s * 1000))
    solver.add(rules)
    if want_higher:
        solver.add(z3.PbGe(weighted_leaves, int(np.floor(float(goal - slack)))))
    else:
        solver.add(z3.PbLe(weighted_leaves, int(np.ceil(float(goal + slack)))))

    sign = ">=" if want_higher else "<="
    print(f"\nRegion query for row {row}: true PM2.5 = {true_value:.2f}, model predicts {pred0:.2f}")
    unit = "standard deviations" if scale == "std" else "x its data range"
    print(f"Box: each input within +/-{eps:g} {unit}:")
    print(f"  {'input':<20}{'test row':>12}{'allowance':>12}{'box from':>12}{'to':>12}")
    for name, v, d, a, b in zip(FEATURES, x0, step, lo, hi):
        print(f"  {name:<20}{v:>12.3f}{'+/-' + format(d, '.3f'):>12}{a:>12.3f}{b:>12.3f}")
    print(f"{live_trees} of {len(trees)} trees can change inside the box; "
          f"{len(below)} split thresholds involved.")
    print(f"Question: is there an input in the box with prediction {sign} {true_value:.2f}?")
    t0 = time.time()
    status = solver.check()
    print(f"Z3 answer: {status}  ({time.time() - t0:.1f}s)")

    if status == z3.unsat:
        print(f"PROVED: no input in this box gets the prediction to {true_value:.2f}.")
    elif status == z3.unknown:
        print("Z3 ran out of time without an answer. Try a smaller --eps or a larger --timeout.")
    else:
        # Turn Z3's True/False answers back into actual numbers. For each feature, the input must be
        # >= every threshold marked False and < every threshold marked True; the largest False
        # threshold (or the box's lower edge) satisfies both.
        m = solver.model()
        w = lo.copy()
        for (f, t), var in below.items():
            if z3.is_false(m.eval(var, model_completion=True)):
                w[f] = max(w[f], np.float32(t))
        recheck = float(booster.predict(xgb.DMatrix(w[None, :]))[0])
        print("Z3 found an input that does it. Re-checking that input with XGBoost itself:")
        print(f"  {'input':<20}{'test row':>12}{'Z3 input':>12}")
        for name, a, b in zip(FEATURES, x0, w):
            print(f"  {name:<20}{a:>12.3f}{b:>12.3f}")
        print(f"  XGBoost prediction on Z3's input: {recheck:.3f}  (target {sign} {true_value:.2f})")
        ok = recheck >= true_value - 0.02 if want_higher else recheck <= true_value + 0.02
        print("Reran Z3 input into model, prediction matches" if ok else "  MISMATCH: Z3's input does not do what it claimed.")


# --------------------------------------------------------------------------------------------
def main():
    p = argparse.ArgumentParser(description="Run Z3 on the repo's saved XGBoost model.")
    p.add_argument("--repo", default=".", help="path to the cloned repository")
    p.add_argument("--row", type=int, nargs="*", default=[], help="row numbers (1-based) to check")
    p.add_argument("--random", type=int, default=5, help="random test rows to check if no --row")
    p.add_argument("--eps", type=float, help="also run a region query of this size (e.g. 0.01)")
    p.add_argument("--scale", choices=["range", "std"], default="range",
                   help="unit of --eps: share of each input's data range (default), or "
                        "standard deviations (z-score units)")
    p.add_argument("--timeout", type=float, default=120, help="region query time limit, seconds")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--model", help="JSON model to use instead of Saved_models/xgb.rds")
    p.add_argument("--max-excess", type=float,
                   help="leave out rows where PM2.5 is more than this above PM10, as "
                        "retrain_xgboost_6feat.py does (use 5 with xgb_6feat_clean.json)")
    args = p.parse_args()

    global FEATURES
    if args.model:
        print(f"Step 1: loading the model from {args.model}")
        booster, trees, base_score, FEATURES = load_model_json(args.model)
    else:
        print("Step 1: loading the model from Saved_models/xgb.rds")
        booster, trees, base_score = load_model(args.repo)
    print(f"  {len(trees)} trees, {booster.num_features()} inputs, base score {base_score:g}")
    print(f"  inputs: {', '.join(FEATURES)}")

    print("Step 2: loading Data/data.csv and recovering the train/test split")
    air, is_test = load_data(args.repo)
    print(f"  {(~is_test).sum()} train rows, {is_test.sum()} test rows")

    # Optional cleaning, matching retrain_xgboost_6feat.py: impossible rows (PM2.5 more than
    # max_excess above PM10) are left out of the counts, the train RMSE and the random row picks.
    keep = np.ones(len(air), dtype=bool)
    if args.max_excess is not None:
        keep = (air[TARGET] - air["PM10"] <= args.max_excess).values
        print(f"  leaving out rows where PM2.5 is more than {args.max_excess:g} above PM10: "
              f"{(~keep & ~is_test).sum()} train, {(~keep & is_test).sum()} test")
        print(f"  {(~is_test & keep).sum()} train rows, {(is_test & keep).sum()} test rows used")
    train_rows = ~is_test & keep
    train_pred = booster.predict(xgb.DMatrix(air.loc[train_rows, FEATURES].values.astype(np.float32)))
    rmse = float(np.sqrt(np.mean((train_pred - air.loc[train_rows, TARGET].values) ** 2)))
    if args.model:
        print(f"  train RMSE {rmse:.4f}")
    else:
        print(f"  train RMSE {rmse:.4f} vs {TRAINING_LOG_FINAL_RMSE} in the model's own training log")

    rows = args.row or sorted(np.random.default_rng(args.seed).choice(
        np.flatnonzero(is_test & keep) + 1, size=args.random, replace=False).tolist())
    for r in rows:
        if not 1 <= r <= len(air):
            sys.exit(f"row {r} is out of range 1..{len(air)}")
        if not is_test[r - 1]:
            print(f"  note: row {r} is a TRAINING row, not a test row")
        if not keep[r - 1]:
            print(f"  note: row {r} is one of the left-out impossible rows")

    print("Step 3: translating the trees into a Z3 formula")
    t0 = time.time()
    x, output = model_to_z3(trees, base_score)
    print(f"  done in {time.time() - t0:.1f}s")

    print("Step 4: point check (same input to XGBoost and to Z3)")
    point_check(rows, air, booster, x, output)

    if args.eps:
        print("\nStep 5: region query")
        for r in rows:
            region_query(trees, base_score, booster, r, air, args.eps, args.timeout,
                         allowances(air, train_rows, args.eps, args.scale), args.scale)


if __name__ == "__main__":
    main()