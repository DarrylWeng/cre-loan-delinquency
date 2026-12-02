import json
import math
import tempfile
import warnings
from itertools import product
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.exceptions import ConvergenceWarning
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, precision_recall_curve
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from threadpoolctl import threadpool_limits
from xgboost import XGBClassifier

from scripts.prepare_data import (FEATURES, FEMA_FEATURES, HISTORY_FEATURES, LOAN_CHANGE_FEATURES,
                                  LOAN_FEATURES, PAYMENT_HISTORY_FEATURES, ROOT)

matplotlib.use("Agg")
import matplotlib.pyplot as plt

SEED = 467
NUMERIC = [name for name in FEATURES if name != "property_state"]
MODELS = {
    "logistic_loan": ("logistic", LOAN_FEATURES),
    "logistic_fema": ("logistic", LOAN_FEATURES + FEMA_FEATURES),
    "xgboost_loan": ("xgboost", LOAN_FEATURES),
    "xgboost_fema": ("xgboost", LOAN_FEATURES + FEMA_FEATURES),
    "xgboost_history": ("xgboost", LOAN_FEATURES + HISTORY_FEATURES),
    "xgboost_history_fema": ("xgboost", LOAN_FEATURES + HISTORY_FEATURES + FEMA_FEATURES),
}


def load_split(root, name, summary):
    dtype = {key: "float32" for key in NUMERIC}
    dtype.update({"loan_id": "string", "prediction_date": "string", "property_state": "category",
                  "label": "int8", "label_reason": "category"})
    frame = pd.read_csv(Path(root) / f"data/processed/{name}.csv", dtype=dtype)
    expected = summary["splits"][name]
    if len(frame) != expected["observations"] or int(frame["label"].sum()) != expected["positives"]:
        raise ValueError(f"Prepared {name} counts differ from summary.json")
    if not frame["label"].isin([0, 1]).all() or frame[["loan_id", "prediction_date", "property_state"]].isna().any().any():
        raise ValueError(f"Invalid {name} labels or metadata")
    if frame.duplicated(["loan_id", "prediction_date"]).any():
        raise ValueError(f"Duplicate {name} observations")
    return frame


def make_preprocessor(features, scale):
    numeric = [name for name in features if name != "property_state"]
    steps = [("impute", SimpleImputer(strategy="median", add_indicator=True))]
    if scale:
        steps.append(("scale", StandardScaler()))
    return ColumnTransformer([
        ("numeric", Pipeline(steps), numeric),
        ("state", OneHotEncoder(handle_unknown="ignore", sparse_output=True, dtype=np.float32), ["property_state"]),
    ], sparse_threshold=1.)


def make_model(family, params):
    if family == "logistic":
        return LogisticRegression(solver="lbfgs", penalty="l2", max_iter=1000,
                                  tol=1e-4, random_state=SEED, **params)
    if family == "xgboost":
        return XGBClassifier(objective="binary:logistic", tree_method="hist", learning_rate=.05,
                             min_child_weight=5, reg_lambda=1., subsample=1., colsample_bytree=1.,
                             n_jobs=2, random_state=SEED, eval_metric="logloss", importance_type="gain", **params)
    raise ValueError(f"Unknown model family: {family}")


def top_decile(scores, quarters):
    scores, quarters = np.asarray(scores), np.asarray(quarters)
    if scores.ndim != 1 or len(scores) != len(quarters) or not np.isfinite(scores).all():
        raise ValueError("Invalid scores or quarter array")
    flags = np.zeros(len(scores), dtype=bool)
    ties = np.random.default_rng(SEED).random(len(scores))
    groups, unique = pd.factorize(quarters, sort=True)
    for group in range(len(unique)):
        indices = np.flatnonzero(groups == group)
        ranking = np.lexsort((ties[indices], -scores[indices]))
        flags[indices[ranking[:math.ceil(.1 * len(indices))]]] = True
    return flags


def evaluate(y, scores, quarters):
    y, scores = np.asarray(y), np.asarray(scores)
    if len(y) != len(scores) or not np.isin(y, [0, 1]).all() or not np.isfinite(scores).all():
        raise ValueError("Invalid labels or scores")
    if (scores < 0).any() or (scores > 1).any():
        raise ValueError("Expected binary-classifier scores between zero and one")
    flags = top_decile(scores, quarters)
    positives, flagged = int(y.sum()), int(flags.sum())
    tp = int(y[flags].sum())
    return {
        "observations": len(y), "positives": positives,
        "average_precision": float(average_precision_score(y, scores)) if positives else None,
        "recall_top10": tp / positives if positives else None,
        "precision_top10": tp / flagged if flagged else None,
        "flagged": flagged, "true_positives_top10": tp,
        "false_positives_top10": flagged - tp, "false_negatives_top10": positives - tp,
    }


def candidate_grid(family, y_train):
    if family == "logistic":
        return [{"C": c, "class_weight": weight} for c, weight in product([.01, .1, 1.], [None, "balanced"])]
    ratio = float((len(y_train) - y_train.sum()) / y_train.sum())
    return [{"max_depth": depth, "n_estimators": trees, "scale_pos_weight": weight}
            for depth, trees, weight in product([2, 4], [100, 300], [1., ratio])]


def plot_results(path, frames, predictions):
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.8), sharey=True, layout="constrained")
    colors = ["#315b86", "#315b86", "#a34a24", "#a34a24", "#136b52", "#136b52"]
    labels = ["Logistic", "Logistic + FEMA", "XGB snapshot", "XGB snapshot + FEMA",
              "XGB history", "XGB history + FEMA"]
    for ax, split in zip(axes, ["dev", "test"]):
        y = frames[split]["label"].to_numpy()
        for i, (color, label, scores) in enumerate(zip(colors, labels, predictions[split].values())):
            precision, recall, _ = precision_recall_curve(y, scores, drop_intermediate=True)
            ax.step(recall, precision, where="post", color=color, linewidth=1.4,
                    linestyle="--" if i % 2 else "-", label=label)
        ax.axhline(y.mean(), color="0.5", linewidth=1, linestyle=":", label="Positive rate")
        ax.set(xlabel="Recall", title="Development" if split == "dev" else "Held-out test",
               xlim=(0, 1), ylim=(0, 1))
        ax.grid(alpha=.18)
    axes[0].set_ylabel("Precision")
    handles, legend_labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, legend_labels, loc="outside lower center", ncol=4, fontsize=8)
    fig.savefig(path, dpi=220)
    plt.close(fig)


def analyze_errors(path, dev, predictions, name):
    flags = top_decile(predictions[name], dev["prediction_date"])
    past_late = (dev["late_30_59_months_12m"] + dev["late_60plus_months_12m"]) > 0
    frame = dev.assign(score=predictions[name], flagged_top10=flags, past_late=past_late,
                       repaid=dev["label_reason"] == "full_repayment")
    frame["outcome"] = np.select(
        [flags & (frame["label"] == 1), flags & (frame["label"] == 0), ~flags & (frame["label"] == 1)],
        ["true_positive", "false_positive", "false_negative"], default="true_negative")
    sample = frame.sample(n=min(500, len(frame)), random_state=SEED)
    sample.to_csv(path / "private/dev_random_sample.csv", index=False)
    errors = [frame.loc[frame["outcome"] == outcome] for outcome in ["false_positive", "false_negative"]]
    pd.concat([group.sample(n=min(10, len(group)), random_state=SEED) for group in errors]).to_csv(
        path / "private/dev_error_cases.csv", index=False)

    groups = frame.groupby("outcome").agg(
        observations=("label", "size"),
        current_late_rate=("payment_30_59", "mean"),
        prior_late_rate=("past_late", "mean"),
        repayment_rate=("repaid", "mean"),
        median_dscr=("underwritten_dscr", "median"),
        median_ltv=("acquisition_ltv", "median"),
        median_term_months=("remaining_term_months", "median"),
    )
    groups.insert(0, "model", name)
    groups["random_sample_count"] = sample["outcome"].value_counts().reindex(groups.index, fill_value=0)
    groups.to_csv(path / "dev_error_groups.csv")


def recall_by_status(path, frames, predictions, name):
    recall_rows = []
    for split, frame in frames.items():
        positive = frame["label"] == 1
        past_late = (frame["late_30_59_months_12m"] + frame["late_60plus_months_12m"]) > 0
        status = np.select([frame["payment_30_59"] == 1, past_late], ["30-59 days late", "Current with prior late month"],
                           default="Current with no prior late month")
        for model in ["xgboost_loan", name]:
            review = top_decile(predictions[split][model], frame["prediction_date"])
            for group in np.unique(status):
                eligible = positive & (status == group)
                recall_rows.append({"model": model, "split": split, "payment_history": group,
                                    "positives": eligible.sum(), "flagged_positives": (eligible & review).sum()})
    pd.DataFrame(recall_rows).to_csv(path / "recall_by_status.csv", index=False)


def fit_history_ablations(train, params):
    groups = {"payment_history": PAYMENT_HISTORY_FEATURES, "balance_and_rate": LOAN_CHANGE_FEATURES,
              "full_history": HISTORY_FEATURES}
    models = {}
    for name, features in groups.items():
        model = Pipeline([("preprocess", make_preprocessor(LOAN_FEATURES + features, scale=False)),
                          ("model", make_model("xgboost", params))])
        models[name] = model.fit(train, train["label"].to_numpy())
    return models


def export_history_checks(path, frames, predictions, ablations):
    metrics, quarters = [], []
    for split, frame in frames.items():
        labels = frame["label"].to_numpy()
        dates = frame["prediction_date"]
        scores = {"late_status_rule": frame["payment_30_59"], "snapshot": predictions[split]["xgboost_loan"]}
        for name, model in ablations.items():
            scores[name] = model.predict_proba(frame)[:, 1]
        for name, ranking in scores.items():
            metrics.append({"variant": name, "split": split, **evaluate(labels, ranking, dates)})
        quarterly = pd.DataFrame({
            "prediction_date": dates, "positives": labels,
            "snapshot_hits": labels * top_decile(scores["snapshot"], dates),
            "history_hits": labels * top_decile(predictions[split]["xgboost_history"], dates),
        }).groupby("prediction_date", as_index=False).sum()
        quarters.append(quarterly.assign(split=split))
    pd.DataFrame(metrics).to_csv(path / "history_ablation.csv", index=False)
    pd.concat(quarters).to_csv(path / "recall_by_quarter.csv", index=False)


def run_experiments(root=ROOT):
    root = Path(root)
    summary_text = (root / "data/processed/summary.json").read_text()
    summary = json.loads(summary_text)
    if [summary.get(key) for key in ["loan_features", "fema_features", "history_features"]] != [
        LOAN_FEATURES, FEMA_FEATURES, HISTORY_FEATURES
    ]:
        raise ValueError("Prepared features differ. Run python -m scripts.prepare_data")
    train, dev = load_split(root, "train", summary), load_split(root, "dev", summary)
    y_train, y_dev = train["label"].to_numpy(), dev["label"].to_numpy()
    if not 0 < y_train.sum() < len(y_train) or not 0 < y_dev.sum() < len(y_dev):
        raise ValueError("Train and development splits must contain both classes")
    output = root / "results"
    output.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".run-", dir=output) as temporary, threadpool_limits(limits=2):
        staging = Path(temporary)
        (staging / "private").mkdir()
        tuning, metrics = [], []
        selected, dev_ap, predictions = {}, {}, {"dev": {}, "test": {}}
        for name, (family, features) in MODELS.items():
            processor = make_preprocessor(features, scale=family == "logistic")
            X_train, X_dev = processor.fit_transform(train), processor.transform(dev)
            best_model, best_record, best_scores = None, None, None
            for params in candidate_grid(family, y_train):
                model = make_model(family, params)
                with warnings.catch_warnings():
                    warnings.simplefilter("error", ConvergenceWarning)
                    model.fit(X_train, y_train)
                scores = model.predict_proba(X_dev)[:, 1]
                ap = float(average_precision_score(y_dev, scores))
                record = {"model": name, "dev_average_precision": ap, "selected": False, **params}
                tuning.append(record)
                if best_record is None or ap > best_record["dev_average_precision"]:
                    best_model, best_record, best_scores = model, record, scores
            best_record["selected"] = True
            dev_ap[name] = best_record["dev_average_precision"]
            selected[name] = Pipeline([("preprocess", processor), ("model", best_model)])
            predictions["dev"][name] = best_scores
            print(f"{name}: development AP {dev_ap[name]:.6f}", flush=True)
            train_scores = best_model.predict_proba(X_train)[:, 1]
            for split, frame, scores in [("train", train, train_scores), ("dev", dev, best_scores)]:
                metrics.append({"model": name, "split": split,
                                **evaluate(frame["label"], scores, frame["prediction_date"])})
            del X_train, X_dev, train_scores
        best_dev = max(dev_ap, key=dev_ap.get)
        best_history = max(["xgboost_history", "xgboost_history_fema"], key=dev_ap.get)
        snapshot_settings = selected["xgboost_loan"].named_steps["model"].get_params()
        ablation_params = {key: snapshot_settings[key] for key in ["max_depth", "n_estimators", "scale_pos_weight"]}
        ablations = fit_history_ablations(train, ablation_params)
        test = load_split(root, "test", summary)
        for name, pipeline in selected.items():
            scores = pipeline.predict_proba(test)[:, 1]
            predictions["test"][name] = scores
            metrics.append({"model": name, "split": "test",
                            **evaluate(test["label"], scores, test["prediction_date"])})
        pd.DataFrame(tuning).to_csv(staging / "tuning_results.csv", index=False)
        pd.DataFrame(metrics).to_csv(staging / "metrics.csv", index=False)
        (staging / "data_summary.json").write_text(summary_text)
        frames = {"dev": dev, "test": test}
        plot_results(staging / "precision_recall.png", frames, predictions)
        analyze_errors(staging, dev, predictions["dev"], best_history)
        recall_by_status(staging, frames, predictions, best_history)
        export_history_checks(staging, frames, predictions, ablations)
        for path in staging.rglob("*"):
            if path.is_file():
                target = output / path.relative_to(staging)
                target.parent.mkdir(parents=True, exist_ok=True)
                path.replace(target)
    print(f"Completed {len(tuning)} candidate fits; best development model: {best_dev}", flush=True)
    return metrics


if __name__ == "__main__":
    run_experiments()
