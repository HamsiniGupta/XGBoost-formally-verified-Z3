#!/usr/bin/env python3
"""
retrain_xgboost_6feat.py - retrain the repo's XGBoost model WITHOUT the leaked inputs.

The saved model (Saved_models/xgb.rds) predicts PM2.5 but was given PM2.5 and AQI as inputs.
This script trains a new model that predicts PM2.5 from the other 6 inputs only:
    Temperature, Wind speed, Pressure, NO2, Rainfall, PM10

It keeps everything else the same as the original, so the comparison is fair:
  * same data (Data/data.csv) and the same 70/30 train/test split
  * same settings as the repo's R code (2,200 trees, learning rate 0.01, depth 6, ...)

Cleaning impossible rows
  PM10 counts every particle up to 10 micrometres, which includes all of PM2.5, so PM2.5 cannot be
  larger than PM10. Small violations are normal measurement noise (two different instruments), but
  large ones are impossible readings. By default, rows where PM2.5 is more than 5 ug/m3 above PM10
  are removed from BOTH the training and the test rows. Change the cut-off with --max-excess, or
  keep every row with --keep-all.

Outputs (written to --out, default: the current folder)
  xgb_6feat_clean.json       the new model (xgb_6feat.json with --keep-all);
                             load it in the Z3 script with --model xgb_6feat_clean.json
  predictions_6feat_clean.csv  every row with its prediction and error, worst errors first,
                             and an "impossible" column marking the removed rows
  removed_rows.csv           the rows that were removed, and why

Usage
  python retrain_xgboost_6feat.py --repo PATH_TO_REPO
  python retrain_xgboost_6feat.py --repo PATH_TO_REPO --max-excess 10
  python retrain_xgboost_6feat.py --repo PATH_TO_REPO --keep-all
"""
import argparse
import os

import numpy as np
import pandas as pd
import xgboost as xgb

INPUTS = ["Temperature", "Wind.Speed..km.h.", "Pressure", "no2", "Rainfall", "PM10"]  # no AQI, no PM25
TARGET = "PM25"

# The settings stored in the original model (taken from its training call inside xgb.rds).
PARAMS = dict(
    objective="reg:squarederror",  # R's old name for this was "reg:linear"
    eval_metric="rmse",
    eta=0.01,                      # learning rate: how much each new tree corrects the previous ones
    gamma=0.0468,                  # minimum improvement needed to make a split
    max_depth=6,                   # each tree asks at most 6 questions in a row
    min_child_weight=1.7817,       # stops splits that would leave too few rows in a leaf
    subsample=0.5213,              # each tree trains on a random ~52% of the training rows
    colsample_bytree=0.4603,       # ...and a random ~46% of the inputs
    seed=123,
)
NUM_TREES = 2200


def find_test_rows(repo):
    """Recover the R split (set.seed(1234), 70/30) from Data/train.csv and Data/test.csv:
    they are the train and test rows of Data/orginal.csv in order, and orginal.csv lines up
    row by row with data.csv."""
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
    return is_test


def scores(y_true, y_pred):
    err = y_pred - y_true
    return dict(
        RMSE=np.sqrt(np.mean(err**2)),       # typical size of an error (penalises big misses)
        MAE=np.mean(np.abs(err)),            # average size of an error
        R2=1 - np.sum(err**2) / np.sum((y_true - y_true.mean()) ** 2),  # share of variation explained
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--repo", default=".", help="path to the cloned repository")
    p.add_argument("--out", default=".", help="folder to write the model and predictions to")
    p.add_argument("--max-excess", type=float, default=5.0,
                   help="remove rows where PM2.5 exceeds PM10 by more than this (ug/m3); default 5")
    p.add_argument("--keep-all", action="store_true", help="do not remove any rows")
    args = p.parse_args()
    xgb.set_config(verbosity=0)

    air = pd.read_csv(f"{args.repo}/Data/data.csv")
    is_test = find_test_rows(args.repo)

    # Mark the impossible rows: PM2.5 more than max_excess above PM10.
    excess = air[TARGET] - air["PM10"]
    impossible = np.zeros(len(air), dtype=bool) if args.keep_all else (excess > args.max_excess).values
    keep = ~impossible
    suffix = "" if args.keep_all else "_clean"
    if args.keep_all:
        print("keeping every row (no cleaning)")
    else:
        print(f"removing rows where PM2.5 is more than {args.max_excess:g} ug/m3 above PM10:")
        print(f"  {(impossible & ~is_test).sum()} of {(~is_test).sum()} training rows, "
              f"{(impossible & is_test).sum()} of {is_test.sum()} test rows")
        removed = air[impossible].copy()
        removed.insert(0, "row", np.flatnonzero(impossible) + 1)
        removed.insert(1, "split", np.where(is_test[impossible], "test", "train"))
        removed["PM25_minus_PM10"] = excess[impossible]
        removed.to_csv(os.path.join(args.out, "removed_rows.csv"), index=False)

    train = air[~is_test & keep]
    print(f"{len(train)} training rows used, {(is_test & keep).sum()} test rows used")
    print(f"inputs: {', '.join(INPUTS)}")
    print(f"predicting: {TARGET}\n")

    # Train. A DMatrix is XGBoost's table format: the inputs plus the value to learn.
    dtrain = xgb.DMatrix(train[INPUTS].values.astype(np.float32), label=train[TARGET].values,
                         feature_names=INPUTS)
    print(f"training {NUM_TREES} trees (about a minute)...")
    model = xgb.train(PARAMS, dtrain, num_boost_round=NUM_TREES)

    os.makedirs(args.out, exist_ok=True)
    model_path = os.path.join(args.out, f"xgb_6feat{suffix}.json")
    model.save_model(model_path)
    print(f"saved model to {model_path}\n")

    # Score on the training rows (seen during training) and the test rows (never seen).
    pred = model.predict(xgb.DMatrix(air[INPUTS].values.astype(np.float32), feature_names=INPUTS))
    groups = [("train (rows used)", ~is_test & keep), ("test (rows used)", is_test & keep)]
    if not args.keep_all:
        groups += [("test, all rows", is_test), ("test, removed rows only", is_test & impossible)]
    print(f"{'':25}{'rows':>6}{'RMSE':>8}{'MAE':>8}{'R2':>8}")
    for name, mask in groups:
        s = scores(air[TARGET].values[mask], pred[mask])
        print(f"{name:25}{mask.sum():>6}{s['RMSE']:>8.3f}{s['MAE']:>8.3f}{s['R2']:>8.3f}")
    print("(the original 8-input model scored test RMSE 0.663, R2 0.999, because it could see PM2.5)\n")

    # Per-row results, worst first, so you can see which data points it struggles with.
    out = air.copy()
    out.insert(0, "row", np.arange(1, len(air) + 1))  # 1-based, same numbering as the Z3 script
    out.insert(1, "split", np.where(is_test, "test", "train"))
    out["impossible"] = impossible                    # True = removed from training and testing
    out["prediction"] = pred
    out["error"] = pred - air[TARGET].values          # positive = predicted too high
    out = out.reindex(out["error"].abs().sort_values(ascending=False).index)
    csv_path = os.path.join(args.out, f"predictions_6feat{suffix}.csv")
    out.to_csv(csv_path, index=False)
    print(f"saved per-row predictions to {csv_path}")

    worst = out[(out.split == "test") & ~out.impossible].head(10)
    print("\n10 worst test rows (of the rows used):")
    print(worst[["row", "PM10", TARGET, "prediction", "error"]].round(2).to_string(index=False))


if __name__ == "__main__":
    main()