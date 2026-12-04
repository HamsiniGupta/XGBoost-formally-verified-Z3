#!/usr/bin/env python3
"""
Normal training treats every error the same: predicting 5 too low costs exactly as much as
predicting 5 too high. For health warnings that is not what we want: under-predicting unhealthy
air means people get no warning (a false negative), which is worse than a false alarm.

This script changes the training "loss" (the score XGBoost tries to make small):
  * for rows whose true PM2.5 is at or above (warning line - margin), predicting TOO LOW costs
    --under-weight times as much as normal;
  * every other error costs the normal amount.
So the trees learn to lean upwards on high-pollution rows, and fewer unhealthy rows slip below
the warning line. Everything else (data, cleaning, split, 2,200 trees, settings) is the same as
retrain_xgboost_6feat.py, so the comparison with the baseline model is fair.

Needs retrain_xgboost_6feat.py in the same folder.

Usage
  python retrain_weighted.py --repo ..                          # under-weight 3, margin 10
  python retrain_weighted.py --repo .. --under-weight 5 --margin 15
  python retrain_weighted.py --repo .. --baseline xgb_6feat_clean.json   # side-by-side table

Output: xgb_6feat_weighted.json (load it in the other scripts with --model)
"""
import argparse
import os

import numpy as np
import pandas as pd
import xgboost as xgb

import retrain_xgboost_6feat as rt  # same inputs, settings, split and scoring

THRESHOLD = 55.5  # US EPA "Unhealthy" line


def asymmetric_loss(under_weight, important):
    """Custom training loss for XGBoost.

    Normal squared error for a row is (prediction - truth)^2. XGBoost builds each tree from two
    numbers per row: the gradient (which direction and how strongly to push the prediction) and
    the hessian (how curved the loss is). For squared error these are 2*(pred - truth) and 2.
    Here, for 'important' rows that are currently predicted too low, both are multiplied by
    under_weight, so the next tree pushes those rows up harder."""
    def loss(pred, dtrain):
        truth = dtrain.get_label()
        weight = np.where(important & (pred < truth), under_weight, 1.0)
        grad = 2.0 * weight * (pred - truth)
        hess = 2.0 * weight
        return grad, hess
    return loss


def warning_counts(pred, truth, threshold=THRESHOLD):
    model_warn, real_warn = pred >= threshold, truth >= threshold
    tp = int((model_warn & real_warn).sum())
    fp = int((model_warn & ~real_warn).sum())
    fn = int((~model_warn & real_warn).sum())
    tn = int((~model_warn & ~real_warn).sum())
    return dict(TP=tp, FP=fp, FN=fn, TN=tn,
                miss_rate=fn / max(fn + tp, 1), false_alarm_rate=fp / max(fp + tn, 1),
                precision=tp / max(tp + fp, 1))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--repo", default=".")
    p.add_argument("--out", default=".")
    p.add_argument("--max-excess", type=float, default=5.0, help="same cleaning as before")
    p.add_argument("--under-weight", type=float, default=3.0,
                   help="how many times more an under-prediction costs on important rows")
    p.add_argument("--margin", type=float, default=10.0,
                   help="important rows: true PM2.5 >= warning line - margin")
    p.add_argument("--baseline", help="baseline model JSON to compare with (e.g. xgb_6feat_clean.json)")
    args = p.parse_args()
    xgb.set_config(verbosity=0)

    air = pd.read_csv(f"{args.repo}/Data/data.csv")
    is_test = rt.find_test_rows(args.repo)
    keep = (air["PM25"] - air["PM10"] <= args.max_excess).values
    train, test = ~is_test & keep, is_test & keep
    X = air[rt.INPUTS].values.astype(np.float32)
    y = air[rt.TARGET].values

    important = y[train] >= THRESHOLD - args.margin
    print(f"{train.sum()} training rows, {test.sum()} test rows (impossible rows left out)")
    print(f"important rows (true PM2.5 >= {THRESHOLD - args.margin:g}): {important.sum()} training rows")
    print(f"under-predicting an important row costs {args.under_weight:g}x as much\n")

    params = {k: v for k, v in rt.PARAMS.items() if k != "objective"}  # the custom loss replaces it
    params["base_score"] = 0.5
    dtrain = xgb.DMatrix(X[train], label=y[train], feature_names=rt.INPUTS)
    print(f"training {rt.NUM_TREES} trees (about a minute)...")
    model = xgb.train(params, dtrain, num_boost_round=rt.NUM_TREES,
                      obj=asymmetric_loss(args.under_weight, important))
    path = os.path.join(args.out, "xgb_6feat_weighted.json")
    model.save_model(path)
    print(f"saved model to {path}\n")

    models = {"weighted": model}
    if args.baseline:
        b = xgb.Booster()
        b.load_model(args.baseline)
        models = {"baseline": b, "weighted": model}

    rows = []
    for name, m in models.items():
        pred = m.predict(xgb.DMatrix(X, feature_names=rt.INPUTS))
        s = rt.scores(y[test], pred[test])
        w = warning_counts(pred[test], y[test])
        rows.append(dict(model=name, RMSE=s["RMSE"], MAE=s["MAE"], R2=s["R2"],
                         bias=float(np.mean(pred[test] - y[test])), **w))
    t = pd.DataFrame(rows).set_index("model").T
    fmt = {"RMSE": "{:.3f}", "MAE": "{:.3f}", "R2": "{:.3f}", "bias": "{:+.3f}",
           "miss_rate": "{:.1%}", "false_alarm_rate": "{:.1%}", "precision": "{:.1%}"}
    print("Test rows (US warning line 55.5):")
    print(f"  {'':<18}" + "".join(f"{c:>12}" for c in t.columns))
    for k in t.index:
        vals = [fmt.get(k, "{:.0f}").format(v) for v in t.loc[k]]
        print(f"  {k:<18}" + "".join(f"{v:>12}" for v in vals))
    print("\n  TP = correct warnings, FP = false alarms, FN = missed warnings, TN = correct all-clears")
    print("  bias = average (prediction - truth); positive means the model leans high")


if __name__ == "__main__":
    main()