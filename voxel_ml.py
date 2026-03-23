#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Voxel ML pipeline for Compute Canada.
Parses tuple strings -> drop invalid -> train/test split -> optional PCA -> model sweep
-> learning curves -> single-file HTML.

Formulas:
Accuracy = (TP + TN) / (TP + TN + FP + FN)
Precision = TP / (TP + FP)
Recall = TP / (TP + FN)
F1 = 2 * (Precision * Recall) / (Precision + Recall)

Python 3.10. Matplotlib headless. Threads pinned via env vars.
"""

import os, io, ast, argparse, base64, time, warnings
import numpy as np, pandas as pd

# Reduce common noise; keep real errors visible
from sklearn.exceptions import UndefinedMetricWarning, ConvergenceWarning
warnings.filterwarnings("ignore", category=UndefinedMetricWarning)
warnings.filterwarnings("ignore", category=ConvergenceWarning)
warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=DeprecationWarning)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score, learning_curve
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, balanced_accuracy_score, classification_report, confusion_matrix

from sklearn.ensemble import RandomForestClassifier, AdaBoostClassifier, GradientBoostingClassifier, VotingClassifier, ExtraTreesClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import HistGradientBoostingClassifier

# XGBoost (kgboost)
try:
    from xgboost import XGBClassifier
    HAS_XGB = True
except Exception:
    HAS_XGB = False


def args_():
    p = argparse.ArgumentParser()
    p.add_argument("--csv", default="filetracker_poisoned_voxelized.csv")
    p.add_argument("--voxel-col", default="voxel")
    p.add_argument("--label-col", default="class(Benign=0/Malignant=1)")
    p.add_argument("--max-rows", type=int, default=9286)
    p.add_argument("--dim-keep", type=int, default=30)   # you asked for 30 PCA comps
    p.add_argument("--test-size", type=float, default=0.25)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--n-splits", type=int, default=5)
    p.add_argument("--n-jobs", type=int, default=int(os.environ.get("OMP_NUM_THREADS", "16")))
    p.add_argument("--report", default="report_voxel_ml.html")
    p.add_argument("--learning-curve-points", type=int, default=10)
    return p.parse_args()


def find_label(df, preferred):
    if preferred in df.columns:
        return preferred
    cands = [c for c in df.columns if "class" in c.lower()]
    if not cands:
        raise KeyError(f"Label column '{preferred}' not found. Columns: {list(df.columns)}")
    return cands[0]


def read_df(path, voxel_col):
    df = pd.read_csv(path, header=0)
    lower = {c.lower(): c for c in df.columns}
    if voxel_col.lower() in lower:
        true = lower[voxel_col.lower()]
    elif "voxel" in lower:
        true = lower["voxel"]
    else:
        raise KeyError(f"No voxel column like '{voxel_col}'. Have: {list(df.columns)}")
    df[true] = df[true].astype(str)
    return df.rename(columns={true: "voxel"})


def parse_voxels_fixedlen_drop(series):
    """
    Fixed-length tuples. Drop invalid rows.
    Returns:
      X: (n_valid, d)
      valid_idx: indices into original series
      errors: list of (row_index, bad_value, reason)
      dim: expected dimension (from first valid row)
    """
    valid_idx = []
    vectors = []
    errors = []
    dim = None

    for i, s in enumerate(series):
        try:
            if not (isinstance(s, str) and s.startswith("(") and s.endswith(")")):
                raise ValueError("Invalid format (not '(...)')")
            t = ast.literal_eval(s)
            if not isinstance(t, (list, tuple)):
                raise ValueError("Not tuple/list")
            v = np.asarray(t, dtype=np.float64)
            if v.ndim != 1:
                raise ValueError("Not 1D")

            if dim is None:
                dim = v.size
            elif v.size != dim:
                raise ValueError(f"Wrong length (got {v.size}, expected {dim})")

            vectors.append(v)
            valid_idx.append(i)

        except Exception as e:
            errors.append((i, s, str(e)))

    if not vectors:
        raise ValueError("No valid voxel tuples parsed.")

    X = np.vstack(vectors)
    return X, np.asarray(valid_idx, dtype=int), errors, dim


def build_models(n_jobs, seed):
    # Existing + tuned defaults (balanced classes)
    rf = RandomForestClassifier(
        n_estimators=800, max_depth=None,
        min_samples_split=4, min_samples_leaf=2,
        max_features="sqrt", bootstrap=True,
        random_state=seed, n_jobs=n_jobs
    )

    extra = ExtraTreesClassifier(
        n_estimators=1200, max_depth=None,
        min_samples_split=4, min_samples_leaf=1,
        max_features="sqrt",
        bootstrap=False,
        random_state=seed, n_jobs=n_jobs
    )

    svm = SVC(kernel="rbf", C=3.0, gamma="scale", probability=True, random_state=seed)

    knn = KNeighborsClassifier(n_neighbors=17, weights="distance", p=2, n_jobs=n_jobs)

    dt = DecisionTreeClassifier(max_depth=1, random_state=seed)

    ada = AdaBoostClassifier(n_estimators=500, learning_rate=0.05, random_state=seed)

    gb = GradientBoostingClassifier(
        n_estimators=800, learning_rate=0.05, max_depth=3, subsample=0.85, random_state=seed
    )

    hgb = HistGradientBoostingClassifier(
        learning_rate=0.05, max_depth=9, max_iter=1200, l2_regularization=1e-3, random_state=seed
    )

    if not HAS_XGB:
        xgb = None
    else:
        xgb = XGBClassifier(
            n_estimators=2000, learning_rate=0.03, max_depth=6,
            subsample=0.9, colsample_bytree=0.85,
            min_child_weight=2, reg_lambda=1.0, reg_alpha=0.0, gamma=0.0,
            tree_method="hist", eval_metric="logloss",
            random_state=seed, n_jobs=n_jobs
        )

    estimators = [
        ("rf", rf),
        ("extra", extra),
        ("svm", svm),
        ("knn", knn),
        ("dt", dt),
        ("ada", ada),
        ("gb", gb),
        ("hgb", hgb),
    ]
    if xgb is not None:
        estimators.append(("xgb", xgb))

    vote = VotingClassifier(estimators=estimators, voting="soft", n_jobs=n_jobs)

    models = {
        "RandomForest": rf,
        "ExtraTrees": extra,
        "SVM": svm,
        "kNN": knn,
        "DecisionTree": dt,
        "AdaBoost": ada,
        "GradientBoosting": gb,
        "HistGradientBoosting": hgb,
        "VotingClassifier": vote
    }
    if xgb is not None:
        models["XGBoost"] = xgb

    return models


def learning_curves_plot(pipes, Xtr, ytr, cv, out_png, n_jobs, points):
    plt.figure(figsize=(12, 7))
    train_sizes = np.linspace(0.1, 1.0, points)
    cmap = plt.get_cmap("tab10")
    colors = [cmap(i % 10) for i in range(len(pipes))]

    for (i, (name, pipe)) in enumerate(pipes.items()):
        ts, tr, va = learning_curve(
            pipe, Xtr, ytr, cv=cv, train_sizes=train_sizes,
            scoring="accuracy", n_jobs=n_jobs
        )
        tr_mean, tr_std = tr.mean(axis=1), tr.std(axis=1)
        va_mean, va_std = va.mean(axis=1), va.std(axis=1)

        plt.plot(ts, tr_mean, marker="o", linestyle="-", linewidth=2, color=colors[i], label=f"{name} Train")
        plt.fill_between(ts, tr_mean - tr_std, tr_mean + tr_std, color=colors[i], alpha=0.12)

        plt.plot(ts, va_mean, marker="o", linestyle="--", linewidth=2, color=colors[i], label=f"{name} Val")
        plt.fill_between(ts, va_mean - va_std, va_mean + va_std, color=colors[i], alpha=0.12)

    plt.title("Learning Curves (Accuracy)", fontsize=16, fontweight="bold")
    plt.xlabel("Training Size")
    plt.ylabel("Accuracy")
    plt.grid(True, linestyle="--", alpha=0.6)
    plt.legend(loc="upper left", fontsize=10, ncol=2, frameon=True, bbox_to_anchor=(1.0, 1.0))
    plt.tight_layout()
    plt.savefig(out_png, dpi=150)
    plt.close()


def b64img(p):
    with open(p, "rb") as f:
        return "data:image/png;base64," + base64.b64encode(f.read()).decode("ascii")


def feature_importance_plot(importances, out_png, top_k=30):
    """
    Save a horizontal bar plot of top-k feature importances to out_png.
    `importances` is a 1D array from tree-based models (feature_importances_).
    """
    imp = np.asarray(importances, dtype=float)
    if imp.ndim != 1:
        raise ValueError("Expected 1D importances array")
    k = min(top_k, imp.size)
    idx = np.argsort(imp)[-k:]  # top-k indices
    vals = imp[idx]
    # Create labels like f0, f1, ...
    labels = [f"f{int(i)}" for i in idx]
    order = np.argsort(vals)  # ascending for nicer horizontal bars
    vals = vals[order]
    labels = [labels[i] for i in order]

    plt.figure(figsize=(10, max(4, 0.3 * k + 1)))
    plt.barh(range(k), vals, color="#4C78A8")
    plt.yticks(range(k), labels)
    plt.xlabel("Feature Importance")
    plt.title("ExtraTrees: Top Feature Importances")
    plt.grid(axis="x", linestyle="--", alpha=0.4)
    plt.tight_layout()
    plt.savefig(out_png, dpi=150)
    plt.close()


def main():
    a = args_()

    if ("xgboost" in a.report.lower() or True) and (not HAS_XGB):
        # Don't fail; just warn in stdout
        print("[WARN] xgboost not available. Install with: pip install xgboost")

    df = read_df(a.csv, a.voxel_col)
    label_col = find_label(df, a.label_col)

    n_raw = min(a.max_rows, len(df))
    df = df.iloc[:n_raw].copy()

    # Parse and DROP invalid rows; keep alignment by indexing df
    X, valid_idx, errs, dim = parse_voxels_fixedlen_drop(df["voxel"])
    dfv = df.iloc[valid_idx].copy()

    # Coerce labels to int 0/1
    y = dfv[label_col].to_numpy().ravel()
    try:
        y = y.astype(int)
    except Exception:
        uniq = sorted(pd.Series(y).astype(str).unique())
        if len(uniq) != 2:
            raise ValueError(f"Expected binary labels, got {uniq}")
        mapping = {uniq[0]: 0, uniq[1]: 1}
        y = pd.Series(y).astype(str).map(mapping).to_numpy(dtype=int)

    u, c = np.unique(y, return_counts=True)
    print("[PARSE] rows_read=", n_raw, "valid=", X.shape[0], "dropped=", n_raw - X.shape[0], "dim=", dim)
    print("[CLASS_COUNTS]", dict(zip(u.tolist(), c.tolist())))

    parse_summary = (
        f"RowsRead={n_raw}  ParsedValid={X.shape[0]}  Dropped={n_raw - X.shape[0]}  "
        f"Errors={len(errs)}  Dim={X.shape[1]}"
    )

    Xtr, Xte, ytr, yte = train_test_split(
        X, y, test_size=a.test_size, stratify=y, random_state=a.seed
    )

    cv = StratifiedKFold(n_splits=a.n_splits, shuffle=True, random_state=a.seed)
    models = build_models(a.n_jobs, a.seed)

    # Tree models: NO PCA, but keep scaler (per your requirement)
    TREE_MODELS = {
        "RandomForest", "ExtraTrees", "DecisionTree",
        "AdaBoost", "GradientBoosting", "HistGradientBoosting", "XGBoost"
    }

    results = []
    best_name, best_pipe, best_acc,baseline_acc = None, None, -np.inf,-np.inf
    pipes_for_curves = {}
    extra_imp_b64 = None

    for name, clf in models.items():
        steps = [("scaler", StandardScaler())]

        if name not in TREE_MODELS:
            # Non-tree: keep PCA
            steps.append(("pca", PCA(n_components=a.dim_keep, random_state=a.seed)))

        steps.append(("clf", clf))
        pipe = Pipeline(steps)

        # CV
        t0 = time.time()
        scores = cross_val_score(pipe, Xtr, ytr, cv=cv, n_jobs=a.n_jobs, scoring="accuracy")
        cv_time = time.time() - t0

        # Fit + Test
        t1 = time.time()
        pipe.fit(Xtr, ytr)
        fit_time = time.time() - t1

        t2 = time.time()
        yhat = pipe.predict(Xte)
        pred_time = time.time() - t2

        acc = accuracy_score(yte, yhat)
        bacc = balanced_accuracy_score(yte, yhat)
        rep = classification_report(yte, yhat, digits=4, zero_division=0)
        cm  = confusion_matrix(yte, yhat)

        # Capture ExtraTrees feature importances (trees do not use PCA in this pipeline)
        if name == "ExtraTrees":
            try:
                et = pipe.named_steps.get("clf", None)
                if et is not None and hasattr(et, "feature_importances_"):
                    imp_png = "extra_trees_feature_importance.png"
                    feature_importance_plot(et.feature_importances_, imp_png, top_k=30)
                    extra_imp_b64 = b64img(imp_png)
                    try:
                        os.remove(imp_png)
                    except OSError:
                        pass
            except Exception as _e:
                # Non-fatal; continue without importance plot
                extra_imp_b64 = None

        results.append({
            "name": name,
            "uses_pca": (name not in TREE_MODELS),
            "cv_acc_mean": float(scores.mean()),
            "cv_acc_std": float(scores.std(ddof=1)) if len(scores) > 1 else 0.0,
            "cv_time_s": float(cv_time),
            "fit_time_s": float(fit_time),
            "pred_time_s": float(pred_time),
            "test_acc": float(acc),
            "test_bal_acc": float(bacc),
            "report": rep,
            "cm": cm,
        })
        pipes_for_curves[name] = pipe

        if acc > best_acc:
            best_acc, best_name, best_pipe = acc, name, pipe
        if name=="DecisionTree":
            baseline_acc=acc

    # Learning curves
    lc_png = "learning_curves.png"
    learning_curves_plot(pipes_for_curves, Xtr, ytr, cv, lc_png, a.n_jobs, a.learning_curve_points)
    lc_b64 = b64img(lc_png)

    # ---- HTML report ----
    html = io.StringIO()
    html.write("<!DOCTYPE html><html><head><meta charset='utf-8'><title>Voxel ML Report</title>")
    html.write("""
<style>
body{font-family:system-ui,Segoe UI,Arial,sans-serif;margin:24px;max-width:1100px}
pre{background:#f6f8fa;padding:12px;overflow:auto}
table{border-collapse:collapse;width:100%}
td,th{border:1px solid #ddd;padding:6px 10px;text-align:left}
.ok{color:#070;font-weight:700}
.small{color:#555;font-size:0.95em}
details{margin:10px 0}
</style></head><body>
""")
    html.write("<h1>Voxel ML Report</h1>")

    html.write("<h2>Run Config</h2><table>")
    html.write(f"<tr><th>CSV</th><td>{a.csv}</td></tr>")
    html.write(f"<tr><th>Rows read</th><td>{n_raw}</td></tr>")
    html.write(f"<tr><th>Label column</th><td>{label_col}</td></tr>")
    html.write(f"<tr><th>Voxel dim</th><td>{dim}</td></tr>")
    html.write(f"<tr><th>PCA components (non-tree only)</th><td>{a.dim_keep}</td></tr>")
    html.write(f"<tr><th>Test size</th><td>{a.test_size}</td></tr>")
    html.write(f"<tr><th>CV folds</th><td>{a.n_splits}</td></tr>")
    html.write(f"<tr><th>Threads</th><td>{a.n_jobs}</td></tr>")
    html.write("</table>")

    html.write("<h2>Parsing</h2>")
    html.write(f"<p class='small'>{parse_summary}</p>")
    if errs:
        html.write("<details><summary>Show first 200 parse errors</summary><pre>")
        for e in errs[:200]:
            html.write(f"{e}\n")
        html.write("</pre></details>")

    html.write("<h2>Model Comparison</h2>")
    html.write("<table><tr>"
               "<th>Model</th><th>Uses PCA?</th><th>CV Acc (mean±std)</th><th>Test Acc</th><th>Test Bal Acc</th>"
               "<th>CV time (s)</th><th>Fit (s)</th><th>Predict (s)</th></tr>")

    for r in sorted(results, key=lambda d: d["test_acc"], reverse=True):
        html.write(
            "<tr>"
            f"<td>{r['name']}</td>"
            f"<td>{'YES' if r['uses_pca'] else 'NO'}</td>"
            f"<td>{r['cv_acc_mean']:.4f} ± {r['cv_acc_std']:.4f}</td>"
            f"<td>{r['test_acc']:.4f}</td>"
            f"<td>{r['test_bal_acc']:.4f}</td>"
            f"<td>{r['cv_time_s']:.2f}</td>"
            f"<td>{r['fit_time_s']:.2f}</td>"
            f"<td>{r['pred_time_s']:.4f}</td>"
            "</tr>"
        )
    html.write("</table>")

    if best_name:
        html.write(f"<h3>Best Model: <span class='ok'>{best_name}</span> (Test Acc={best_acc:.4f})</h3>")

    html.write(f"<h3>Baseline Model: <span class='ok'>Stump Decision Tree</span> (Test Acc={baseline_acc:.4f})</h3>")
    
    html.write("<h2>Per-Model Reports</h2>")
    for r in results:
        html.write(f"<details><summary><b>{r['name']}</b> (Test Acc={r['test_acc']:.4f})</summary>")
        html.write(f"<h4>Classification Report</h4><pre>{r['report']}</pre>")
        html.write(f"<h4>Confusion Matrix</h4><pre>{np.array2string(r['cm'])}</pre>")
        html.write("</details>")

    html.write("<h2>Learning Curves</h2>")
    html.write(f"<img src='{lc_b64}' alt='learning curves' style='max-width:100%;border:1px solid #ddd'/>")

    # --- ExtraTrees Feature Importance Section (if available) ---
    if extra_imp_b64 is not None:
        html.write("<h2>ExtraTrees Feature Importances</h2>")
        html.write("<p class='small'>Top 30 most important features by Gini importance.</p>")
        html.write(f"<img src='{extra_imp_b64}' alt='ExtraTrees feature importance' style='max-width:100%;border:1px solid #ddd'/>")

    html.write("<h2>Metrics Formulas</h2><ul>")
    html.write("<li>Accuracy = (TP + TN) / (TP + TN + FP + FN)</li>")
    html.write("<li>Precision = TP / (TP + FP)</li>")
    html.write("<li>Recall = TP / (TP + FN)</li>")
    html.write("<li>F1 = 2 · (Precision · Recall) / (Precision + Recall)</li>")
    html.write("</ul></body></html>")

    with open(a.report, "w", encoding="utf-8") as f:
        f.write(html.getvalue())

    try:
        os.remove(lc_png)
    except OSError:
        pass

    print(f"[OK] {a.report}")
    print(f"[BEST] {best_name}  acc={best_acc:.4f}")


if __name__ == "__main__":
    os.environ.setdefault("PYTHONHASHSEED", "0")
    main()