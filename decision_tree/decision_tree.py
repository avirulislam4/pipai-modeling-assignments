"""Clinic no-shows: should the clinic overbook this slot?

Fits a classification tree that predicts no-shows, compares it to the
current "everyone shows" policy on held-out test appointments, and turns
the confusion matrices into dollars with the clinic's cost table.

Run:  python decision_tree.py   (writes results to output/)
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, precision_score, recall_score
from sklearn.model_selection import RepeatedStratifiedKFold, train_test_split
from sklearn.tree import DecisionTreeClassifier, export_text, plot_tree

HERE = Path(__file__).parent
OUT = HERE / "output"
OUT.mkdir(exist_ok=True)

SEED = 42
FEATURES = ["lead_time_days", "prior_no_shows", "age", "distance_miles",
            "sms_reminder", "new_patient", "appointment_hour"]

# Value per appointment (cost table in the assignment)
VALUE = {"TN": 0, "FP": -60, "FN": -120, "TP": 0}
#   TN: predicted show, patient came             -> $0
#   FP: predicted no-show (overbooked), came     -> -$60 overtime + refund
#   FN: predicted show (held), did not come      -> -$120 empty slot
#   TP: predicted no-show (overbooked), no-show  -> $0 second patient fills slot

# v1 settings. A missed no-show costs twice what an unneeded overbook costs
# ($120 vs $60), so no-show rows get weight 2. Depth and leaf size were
# chosen by repeated 5-fold cross-validation on the TRAINING rows only
# (see choose_settings below); the test rows were not used.
V1_PARAMS = dict(max_depth=3, min_samples_leaf=5, class_weight={0: 1, 1: 2}, random_state=SEED)

ANNUAL_VOLUME = 10_000  # assumed appointments per year (about 40 per weekday)


def counts(y_true, y_pred) -> dict:
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return {"TN": int(tn), "FP": int(fp), "FN": int(fn), "TP": int(tp)}


def dollar_value(c: dict) -> int:
    return sum(VALUE[k] * c[k] for k in VALUE)


def choose_settings(X_train, y_train) -> pd.DataFrame:
    """Cross-validated average $ value per appointment for candidate trees (training rows only)."""
    cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=20, random_state=0)
    rows = []
    for weight_name, weight in [("none", None), ("cost 2:1", {0: 1, 1: 2})]:
        for depth in [2, 3, 4, 5]:
            for leaf in [5, 10, 15, 20]:
                vals = []
                for tr, va in cv.split(X_train, y_train):
                    m = DecisionTreeClassifier(max_depth=depth, min_samples_leaf=leaf,
                                               class_weight=weight, random_state=SEED)
                    m.fit(X_train.iloc[tr], y_train.iloc[tr])
                    c = counts(y_train.iloc[va], m.predict(X_train.iloc[va]))
                    vals.append(dollar_value(c) / len(va))
                rows.append({"class_weight": weight_name, "max_depth": depth,
                             "min_samples_leaf": leaf, "cv_value_per_appt": np.mean(vals)})
    return pd.DataFrame(rows).sort_values("cv_value_per_appt", ascending=False)


def main():
    df = pd.read_csv(HERE / "data" / "clinic_appointments.csv")
    y = (df["no_show"] == "no-show").astype(int)
    X = df[FEATURES]
    print(f"Data: {len(df)} appointments, {y.sum()} no-shows ({y.mean():.1%})")

    # 1. Stratified 70/30 split
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.30, stratify=y, random_state=SEED)
    print(f"Train {len(X_tr)} ({y_tr.mean():.1%} no-show) | Test {len(X_te)} ({y_te.mean():.1%} no-show)")

    grid = choose_settings(X_tr, y_tr)
    grid.round(2).to_csv(OUT / "cv_settings_training_only.csv", index=False)
    print("\nTop settings by cross-validated $/appointment (training rows only):")
    print(grid.head(8).round(2).to_string(index=False))

    # 2. Fit v1
    v1 = DecisionTreeClassifier(**V1_PARAMS).fit(X_tr, y_tr)
    rules = export_text(v1, feature_names=FEATURES, show_weights=True)
    print("\n=== v1 tree ===\n" + rules)
    (OUT / "v1_tree_rules.txt").write_text(rules)
    imp = pd.Series(v1.feature_importances_, index=FEATURES).sort_values(ascending=False)
    print("Feature importance:\n" + imp.round(3).to_string())
    imp.round(4).to_csv(OUT / "v1_feature_importance.csv", header=["importance"])

    # Leaf-level no-show rates on the training rows (what each leaf means)
    leaf_tr = v1.apply(X_tr)
    leaf_stats = (pd.DataFrame({"leaf": leaf_tr, "no_show": y_tr.to_numpy()})
                  .groupby("leaf")["no_show"].agg(train_appts="size", train_no_show_rate="mean"))
    leaf_stats["prediction"] = ["no-show" if v1.predict(X_tr[leaf_tr == l].iloc[[0]])[0] else "show"
                                for l in leaf_stats.index]
    print("\nLeaves (training rows):\n" + leaf_stats.round(3).to_string())
    leaf_stats.round(4).to_csv(OUT / "v1_leaves.csv")

    # 3. Evaluate on test appointments: baseline vs v1
    preds = {"baseline (everyone shows)": np.zeros(len(y_te), dtype=int), "v1 tree": v1.predict(X_te)}
    rows = []
    for name, p in preds.items():
        c = counts(y_te, p)
        total = dollar_value(c)
        rows.append({
            "model": name, **c,
            "accuracy": accuracy_score(y_te, p),
            "precision_no_show": precision_score(y_te, p, zero_division=0),
            "recall_no_show": recall_score(y_te, p, zero_division=0),
            "total_value_test": total,
            "value_per_appt": total / len(y_te),
            f"value_per_year_at_{ANNUAL_VOLUME}": total / len(y_te) * ANNUAL_VOLUME,
        })
    results = pd.DataFrame(rows)
    train_acc = accuracy_score(y_tr, v1.predict(X_tr))
    print("\n=== Test appointments ===")
    print(results.round(3).to_string(index=False))
    print(f"\nv1 training accuracy {train_acc:.3f} vs test accuracy {results.loc[1, 'accuracy']:.3f}")
    results.round(4).to_csv(OUT / "test_results.csv", index=False)
    pd.DataFrame({"set": ["train", "test"],
                  "accuracy": [train_acc, results.loc[1, "accuracy"]]}).round(4).to_csv(OUT / "train_vs_test_accuracy.csv", index=False)

    # 4. Decision rule
    def overbook_decision(appt: dict) -> str:
        """Overbook the slot if v1 predicts a no-show, otherwise hold it."""
        row = pd.DataFrame([appt])[FEATURES]
        return "overbook" if v1.predict(row)[0] == 1 else "hold"

    upcoming = {
        "D": dict(lead_time_days=21, prior_no_shows=1, age=27, distance_miles=9.5,
                  sms_reminder=0, new_patient=1, appointment_hour=15),
        "E": dict(lead_time_days=3, prior_no_shows=0, age=61, distance_miles=2.0,
                  sms_reminder=1, new_patient=0, appointment_hour=9),
    }
    dec_rows = []
    for name, appt in upcoming.items():
        row = pd.DataFrame([appt])[FEATURES]
        leaf = int(v1.apply(row)[0])
        path = v1.decision_path(row).indices
        t = v1.tree_
        steps = []
        for node in path:
            if t.children_left[node] == -1:
                continue
            f, thr = FEATURES[t.feature[node]], t.threshold[node]
            steps.append(f"{f} {'<=' if appt[f] <= thr else '>'} {thr:g}")
        dec_rows.append({"appointment": name, "path": " -> ".join(steps), "leaf_id": leaf,
                         "leaf_train_no_show_rate": round(leaf_stats.loc[leaf, "train_no_show_rate"], 3),
                         "decision": overbook_decision(appt)})
    decisions = pd.DataFrame(dec_rows)
    print("\n=== Upcoming appointments ===\n" + decisions.to_string(index=False))
    decisions.to_csv(OUT / "upcoming_decisions.csv", index=False)

    # Chart: the tree
    # plot_tree would show class-weighted counts; relabel every box with the
    # real number of training appointments and their no-show rate.
    node_rows = v1.decision_path(X_tr).toarray().astype(bool)
    fig, ax = plt.subplots(figsize=(16, 7))
    boxes = plot_tree(v1, feature_names=FEATURES, class_names=["show", "no-show"], filled=True,
                      impurity=False, proportion=False, rounded=True, fontsize=9, ax=ax)
    t = v1.tree_
    boxes = [b for b in boxes if b.get_text().strip() not in ("True", "False")]
    for node, box in enumerate(boxes):
        n = int(node_rows[:, node].sum())
        ns = int(y_tr.to_numpy()[node_rows[:, node]].sum())
        pred = "OVERBOOK" if np.argmax(t.value[node][0]) == 1 else "HOLD"
        lines = []
        if t.children_left[node] != -1:
            lines.append(f"{FEATURES[t.feature[node]]} <= {t.threshold[node]:g}")
        lines += [f"{n} appts, {ns} no-shows ({ns / n:.0%})"]
        if t.children_left[node] == -1:
            lines.append(pred)
        box.set_text("\n".join(lines))
    ax.set_title("v1 tree (training appointments). Left branch = condition true, right = false", fontsize=11)
    fig.tight_layout()
    fig.savefig(OUT / "v1_tree.png", dpi=200)

    # Chart: value per appointment, baseline vs v1
    fig, ax = plt.subplots(figsize=(5, 3.2))
    vals = results["value_per_appt"].to_numpy()
    bars = ax.bar(["Hold every slot\n(today)", "Overbook when tree\npredicts no-show"], vals,
                  color=["#bbbbbb", "#1f4e79"], width=0.55)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v, f"${v:,.2f}", ha="center", va="top",
                color="white", fontsize=10, fontweight="bold")
    ax.axhline(0, color="black", lw=0.8)
    ax.set_ylabel("Value per appointment ($)")
    ax.set_title(f"Test appointments (n={len(y_te)})", fontsize=10)
    for s in ["top", "right", "bottom"]:
        ax.spines[s].set_visible(False)
    fig.tight_layout()
    fig.savefig(OUT / "value_per_appointment.png", dpi=200)
    print(f"\nSaved outputs to {OUT.relative_to(HERE.parent)}/")


if __name__ == "__main__":
    main()
