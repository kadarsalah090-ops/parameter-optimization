#!/usr/bin/env python3
"""
CICIDS2017 DDoS rule-based parameter optimization using training.csv ONLY.

The script deliberately has no argument or code path for testing.csv.
It tunes the time window and total_records threshold on training data only.
"""

from pathlib import Path
import argparse
import json

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


BASE_DIR = Path(__file__).resolve().parent
TRAINING_FILE = BASE_DIR / "training.csv"
OUTPUT_DIR = BASE_DIR / "optimization_results_training_only"

TIMESTAMP = "Timestamp"
DEST = "Destination IP"
SOURCE = "Source IP"
LABEL = "Label"

# CICIDS2017 Friday DDoS timestamps have minute-level precision.
WINDOWS = [
    ("1 minute", "1min"),
    ("2 minutes", "2min"),
    ("5 minutes", "5min"),
    ("10 minutes", "10min"),
    ("15 minutes", "15min"),
    ("30 minutes", "30min"),
]

ATTACK_PURITY = 0.90
BENIGN_PURITY = 0.10


def parse_timestamp(series):
    s = series.astype("string").str.strip()

    parsed = pd.to_datetime(
        s,
        format="%d/%m/%Y %H:%M:%S",
        errors="coerce"
    )

    missing = parsed.isna()

    if missing.any():
        parsed.loc[missing] = pd.to_datetime(
            s.loc[missing],
            format="%d/%m/%Y %H:%M",
            errors="coerce"
        )

    missing = parsed.isna()

    if missing.any():
        parsed.loc[missing] = pd.to_datetime(
            s.loc[missing],
            dayfirst=True,
            errors="coerce"
        )

    return parsed


def load_training(path):
    if not path.is_file():
        raise FileNotFoundError(
            f"Training file not found: {path}"
        )

    # Only training.csv is opened.
    df = pd.read_csv(path, low_memory=False)
    df.columns = df.columns.astype(str).str.strip()

    required = {TIMESTAMP, DEST, SOURCE, LABEL}
    missing = sorted(required - set(df.columns))

    if missing:
        raise ValueError(
            f"Missing required columns in training.csv: {missing}"
        )

    df[TIMESTAMP] = parse_timestamp(df[TIMESTAMP])
    df[DEST] = df[DEST].astype("string").str.strip()
    df[SOURCE] = df[SOURCE].astype("string").str.strip()
    df[LABEL] = (
        df[LABEL]
        .astype("string")
        .str.strip()
        .str.upper()
    )

    df = df.dropna(
        subset=[TIMESTAMP, DEST, LABEL]
    ).copy()

    df = df[
        df[LABEL].isin(["DDOS", "BENIGN"])
    ].copy()

    if df.empty:
        raise ValueError(
            "No usable DDoS/BENIGN records found in training.csv"
        )

    return df


def aggregate(df, freq):
    x = df[
        [TIMESTAMP, DEST, SOURCE, LABEL]
    ].copy()

    x["window_start"] = x[TIMESTAMP].dt.floor(freq)

    x["is_ddos"] = (
        x[LABEL].eq("DDOS").astype("int8")
    )

    # Prediction unit: destination IP + time window.
    g = x.groupby(
        ["window_start", DEST],
        dropna=False,
        sort=True
    )

    out = g.agg(
        total_records=(LABEL, "size"),
        ddos_records=("is_ddos", "sum"),
        unique_sources=(SOURCE, "nunique"),
    ).reset_index()

    out["benign_records"] = (
        out["total_records"] - out["ddos_records"]
    )

    out["ddos_ratio"] = (
        out["ddos_records"] / out["total_records"]
    )

    # Experimental ground-truth labeling.
    out["ground_truth"] = np.select(
        [
            out["ddos_ratio"] >= ATTACK_PURITY,
            out["ddos_ratio"] <= BENIGN_PURITY
        ],
        [1, 0],
        default=-1
    ).astype("int8")

    out["window_name"] = dict(
        (v, k) for k, v in WINDOWS
    )[freq]

    return out


def metric_counts(y_true, y_pred):
    tp = int(np.sum(
        (y_true == 1) & (y_pred == 1)
    ))

    fp = int(np.sum(
        (y_true == 0) & (y_pred == 1)
    ))

    tn = int(np.sum(
        (y_true == 0) & (y_pred == 0)
    ))

    fn = int(np.sum(
        (y_true == 1) & (y_pred == 0)
    ))

    precision = (
        tp / (tp + fp)
        if tp + fp else 0.0
    )

    recall = (
        tp / (tp + fn)
        if tp + fn else 0.0
    )

    specificity = (
        tn / (tn + fp)
        if tn + fp else 0.0
    )

    accuracy = (
        (tp + tn) / (tp + tn + fp + fn)
        if tp + tn + fp + fn else 0.0
    )

    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall else 0.0
    )

    fpr = (
        fp / (fp + tn)
        if fp + tn else 0.0
    )

    return {
        "TP": tp,
        "FP": fp,
        "TN": tn,
        "FN": fn,
        "precision": precision,
        "recall": recall,
        "F1": f1,
        "specificity": specificity,
        "accuracy": accuracy,
        "FPR": fpr,
    }


def sweep_window(windows, window_name, freq):
    usable = windows[
        windows["ground_truth"] >= 0
    ].copy()

    if usable.empty:
        raise ValueError(
            f"No pure ground-truth groups for {window_name}"
        )

    y = usable["ground_truth"].to_numpy(
        dtype=np.int8
    )

    # Candidate thresholds are distinct observed flow counts.
    thresholds = np.sort(
        usable["total_records"].unique()
    )

    rows = []

    for threshold in thresholds:

        pred = (
            usable["total_records"].to_numpy()
            >= int(threshold)
        ).astype(np.int8)

        m = metric_counts(y, pred)

        rows.append({
            "window_name": window_name,
            "window_span": freq,
            "threshold": int(threshold),
            "evaluated_groups": int(len(usable)),
            "excluded_mixed_groups": int(
                (windows["ground_truth"] < 0).sum()
            ),
            "attack_groups": int((y == 1).sum()),
            "benign_groups": int((y == 0).sum()),
            **m,
        })

    return pd.DataFrame(rows)


def select_best(df):
    # Priority: F1, recall, precision, specificity,
    # then lower threshold.
    return df.sort_values(
        [
            "F1",
            "recall",
            "precision",
            "specificity",
            "threshold"
        ],
        ascending=[
            False,
            False,
            False,
            False,
            True
        ],
        kind="mergesort"
    ).iloc[0]


def save_figures(
    all_results,
    best_by_window,
    selected,
    out
):

    # 01: Best training F1 for each time window.
    p = best_by_window.sort_values(
        "window_seconds"
    )

    plt.figure(figsize=(10, 5.5))

    plt.plot(
        p["window_name"],
        p["F1"],
        marker="o",
        linewidth=2
    )

    plt.xlabel("Aggregation time window")
    plt.ylabel("Training F1-score")
    plt.title("Best Training F1 by Time Window")
    plt.ylim(0, 1.02)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()

    plt.savefig(
        out / "01_performance_by_window.png",
        dpi=200
    )

    plt.close()

    # 02: Confusion counts for selected configuration.
    labels = ["TP", "FP", "TN", "FN"]

    vals = [
        int(selected[k])
        for k in labels
    ]

    plt.figure(figsize=(8, 5))

    bars = plt.bar(labels, vals)

    plt.ylabel(
        "Number of destination-IP/time-window groups"
    )

    plt.title(
        "Confusion Counts — Selected Training Configuration"
    )

    plt.grid(axis="y", alpha=0.25)

    for b, v in zip(bars, vals):
        plt.text(
            b.get_x() + b.get_width() / 2,
            b.get_height(),
            f"{v:,}",
            ha="center",
            va="bottom"
        )

    plt.tight_layout()

    plt.savefig(
        out / "02_confusion_counts.png",
        dpi=200
    )

    plt.close()

    # 03: Threshold sweep.
    plt.figure(figsize=(11, 6))

    for name, group in all_results.groupby(
        "window_name",
        sort=False
    ):

        group = group.sort_values("threshold")

        plt.plot(
            group["threshold"],
            group["F1"],
            label=name,
            alpha=0.85
        )

    plt.xlabel("Alert threshold (total_records)")
    plt.ylabel("Training F1-score")
    plt.title("Training-Only Threshold Optimization")
    plt.ylim(0, 1.02)
    plt.grid(True, alpha=0.25)
    plt.legend(title="Time window")
    plt.tight_layout()

    plt.savefig(
        out / "03_training_threshold_sweep.png",
        dpi=200
    )

    plt.close()

    # 04: F1 heatmap.
    names = list(
        best_by_window.sort_values(
            "window_seconds"
        )["window_name"]
    )

    grid = np.full(
        (len(names), 101),
        np.nan
    )

    for i, name in enumerate(names):

        grp = all_results[
            all_results["window_name"] == name
        ].sort_values("threshold")

        if len(grp):
            src_x = np.linspace(
                0, 100, len(grp)
            )

            grid[i] = np.interp(
                np.arange(101),
                src_x,
                grp["F1"].to_numpy()
            )

    plt.figure(figsize=(11, 5.5))

    im = plt.imshow(
        grid,
        aspect="auto",
        interpolation="nearest",
        vmin=0,
        vmax=1
    )

    plt.yticks(
        np.arange(len(names)),
        names
    )

    plt.xticks(
        np.linspace(0, 100, 6),
        ["0%", "20%", "40%", "60%", "80%", "100%"]
    )

    plt.xlabel(
        "Threshold percentile among observed training candidates"
    )

    plt.ylabel("Aggregation time window")
    plt.title("Training F1 Heatmap")

    plt.colorbar(
        im,
        label="F1-score"
    )

    plt.tight_layout()

    plt.savefig(
        out / "04_training_f1_heatmap.png",
        dpi=200
    )

    plt.close()


def write_splunk(window_span, threshold, out):

    spl = f'''# CICIDS2017 DDoS rule — parameters optimized using training.csv only
# Selected aggregation window: {window_span}
# Selected threshold: {threshold}
# Ground-truth Label is NOT used by this detection query.

index=cicids2017
| eval event_time=coalesce(
    strptime(Timestamp,"%d/%m/%Y %H:%M:%S"),
    strptime(Timestamp,"%d/%m/%Y %H:%M")
  )
| eval _time=event_time,
       dest_ip='Destination IP',
       src_ip='Source IP'
| where isnotnull(_time) AND isnotnull(dest_ip)
| bin _time span={window_span}
| stats count AS total_records,
        dc(src_ip) AS unique_sources
  by _time dest_ip
| where total_records>={threshold}
| eval alert="Possible DDoS"
| table _time dest_ip total_records unique_sources alert
| sort - total_records
'''

    (
        out / "final_ddos_detection.spl"
    ).write_text(
        spl,
        encoding="utf-8"
    )


def write_report(
    df,
    all_results,
    best_by_window,
    selected,
    summary,
    out
):

    lines = [
        "# CICIDS2017 DDoS Rule-Based Parameter Optimization",
        "",
        "## Data and scope",
        f"- Input: `{TRAINING_FILE.name}` only.",
        f"- Rows loaded after parsing/filtering: {summary['usable_records']:,}.",
        f"- Timestamp range: {summary['start_time']} to {summary['end_time']}.",
        f"- DDoS records: {summary['ddos_records']:,}; BENIGN records: {summary['benign_records']:,}.",
        "- The script does not open, read, modify, or evaluate the testing partition.",
        "",
        "## Detection and aggregation",
        "- Prediction unit: one destination IP within one fixed time window.",
        "- Aggregation: total_records = count of flow records; unique_sources = distinct source IP count.",
        "- Detection rule: alert when total_records >= threshold.",
        "- Label is used only to construct offline ground truth; it is not used in the generated Splunk detection query.",
        "- Since the source timestamps have minute-level precision, sub-minute windows were excluded.",
        "",
        "## Ground-truth definition",
        f"- DDoS group: at least {ATTACK_PURITY:.0%} of records in the group are labelled DDoS.",
        f"- BENIGN group: at most {BENIGN_PURITY:.0%} of records in the group are labelled DDoS.",
        "- Groups between these limits are mixed/ambiguous and excluded from metric calculations.",
        "- The 90%/10% purity rule is an experimental labeling decision, not an official CICIDS2017 standard.",
        "",
        "## Search procedure",
        "- Windows: " + ", ".join(
            name for name, _ in WINDOWS
        ) + ".",
        "- For each window, candidate thresholds are every distinct observed total_records value in the training groups.",
        "- The selected configuration maximizes F1; ties are resolved by recall, precision, specificity, then the lower threshold.",
        "- All reported optimization metrics are measured on the same training data used to choose the parameters.",
        "",
        "## Selected configuration (training only)",
        f"- Time window: **{selected['window_name']}** (`{selected['window_span']}`)",
        f"- Threshold: **{int(selected['threshold']):,}** flow records",
        "",
        "| Metric | Training result |",
        "|---|---:|",
    ]

    for k, label in [
        ("TP", "TP"),
        ("FP", "FP"),
        ("TN", "TN"),
        ("FN", "FN")
    ]:
        lines.append(
            f"| {label} | {int(selected[k]):,} |"
        )

    for k, label in [
        ("precision", "Precision"),
        ("recall", "Recall"),
        ("F1", "F1-score"),
        ("specificity", "Specificity"),
        ("accuracy", "Accuracy"),
        ("FPR", "False-positive rate")
    ]:
        lines.append(
            f"| {label} | {float(selected[k])*100:.2f}% |"
        )

    lines += [
        "",
        "## Results by time window",
        "| Window | Best threshold | Precision | Recall | F1 | Specificity | TP | FP | TN | FN |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]

    for _, r in best_by_window.sort_values(
        "window_seconds"
    ).iterrows():

        lines.append(
            f"| {r['window_name']} | "
            f"{int(r['threshold']):,} | "
            f"{r['precision']:.4f} | "
            f"{r['recall']:.4f} | "
            f"{r['F1']:.4f} | "
            f"{r['specificity']:.4f} | "
            f"{int(r['TP']):,} | "
            f"{int(r['FP']):,} | "
            f"{int(r['TN']):,} | "
            f"{int(r['FN']):,} |"
        )

    lines += [
        "",
        "## Limitations and interpretation",
        "1. These are training-set optimization results, not an unbiased estimate of generalization performance. The selected parameters are expected to be optimistic because selection and scoring use the same partition.",
        "2. The untouched testing partition must be evaluated once after the window and threshold are frozen. Do not change parameters based on test results and still describe that result as an independent test.",
        "3. The 90%/10% group-purity rule excludes mixed groups and can materially affect the metrics; report it explicitly.",
        "4. Results depend on CICIDS2017, the destination-IP/time-window grouping, timestamp precision, and the flow-record counting rule.",
        "5. A chronological training/test split from one continuous DDoS campaign does not establish generalization to independent attack campaigns.",
        "",
        "## Generated files",
        "- all_threshold_results.csv",
        "- best_threshold_by_window.csv",
        "- selected_configuration_metrics.csv",
        "- 01_performance_by_window.png",
        "- 02_confusion_counts.png",
        "- 03_training_threshold_sweep.png",
        "- 04_training_f1_heatmap.png",
        "- final_ddos_detection.spl",
    ]

    (
        out / "methodology_and_results.md"
    ).write_text(
        "\n".join(lines) + "\n",
        encoding="utf-8"
    )


def main():

    parser = argparse.ArgumentParser(
        description=(
            "Training-only CICIDS2017 DDoS parameter optimization"
        )
    )

    parser.add_argument(
        "--training",
        default=str(TRAINING_FILE),
        help="Path to training.csv only"
    )

    parser.add_argument(
        "--output",
        default=str(OUTPUT_DIR),
        help="Output directory"
    )

    args = parser.parse_args()

    out = Path(args.output).resolve()
    out.mkdir(
        parents=True,
        exist_ok=True
    )

    print(
        "CICIDS2017 DDoS PARAMETER OPTIMIZATION — TRAINING ONLY"
    )

    print(
        "Testing partition: NOT OPENED / NOT READ / NOT MODIFIED"
    )

    df = load_training(
        Path(args.training)
    )

    summary = {
        "usable_records": int(len(df)),
        "start_time": str(df[TIMESTAMP].min()),
        "end_time": str(df[TIMESTAMP].max()),
        "ddos_records": int(
            df[LABEL].eq("DDOS").sum()
        ),
        "benign_records": int(
            df[LABEL].eq("BENIGN").sum()
        ),
    }

    print(
        f"Training records: {summary['usable_records']:,}"
    )

    print(
        f"DDoS: {summary['ddos_records']:,} | "
        f"BENIGN: {summary['benign_records']:,}"
    )

    print(
        f"Time range: {summary['start_time']} "
        f"to {summary['end_time']}"
    )

    all_rows = []
    best_rows = []

    for name, freq in WINDOWS:

        grouped = aggregate(
            df,
            freq
        )

        sweep = sweep_window(
            grouped,
            name,
            freq
        )

        all_rows.append(sweep)

        best = select_best(sweep).copy()

        best["window_seconds"] = int(
            pd.Timedelta(freq).total_seconds()
        )

        best_rows.append(best)

        print(
            f"{name:>10}: "
            f"best threshold={int(best['threshold']):,}, "
            f"F1={best['F1']:.4f}, "
            f"P={best['precision']:.4f}, "
            f"R={best['recall']:.4f}"
        )

    all_results = pd.concat(
        all_rows,
        ignore_index=True
    )

    best_by_window = pd.DataFrame(
        best_rows
    )

    selected = select_best(
        all_results
    ).copy()

    selected["window_seconds"] = int(
        pd.Timedelta(
            selected["window_span"]
        ).total_seconds()
    )

    all_results.to_csv(
        out / "all_threshold_results.csv",
        index=False
    )

    best_by_window.to_csv(
        out / "best_threshold_by_window.csv",
        index=False
    )

    pd.DataFrame(
        [selected]
    ).to_csv(
        out / "selected_configuration_metrics.csv",
        index=False
    )

    save_figures(
        all_results,
        best_by_window,
        selected,
        out
    )

    write_splunk(
        str(selected["window_span"]),
        int(selected["threshold"]),
        out
    )

    write_report(
        df,
        all_results,
        best_by_window,
        selected,
        summary,
        out
    )

    (out / "run_summary.json").write_text(
        json.dumps(
            {
                "input": "training.csv only",
                "testing_partition_accessed": False,
                "summary": summary,
                "selected_window": str(
                    selected["window_name"]
                ),
                "selected_window_span": str(
                    selected["window_span"]
                ),
                "selected_threshold": int(
                    selected["threshold"]
                ),
                "training_metrics": {
                    k: (
                        int(selected[k])
                        if k in ["TP", "FP", "TN", "FN"]
                        else float(selected[k])
                    )
                    for k in [
                        "TP", "FP", "TN", "FN",
                        "precision", "recall", "F1",
                        "specificity", "accuracy", "FPR"
                    ]
                },
            },
            indent=2
        ),
        encoding="utf-8"
    )

    print("\nSELECTED TRAINING CONFIGURATION")

    print(
        f"Window: {selected['window_name']} "
        f"({selected['window_span']})"
    )

    print(
        f"Threshold: {int(selected['threshold']):,}"
    )

    print(
        f"TP={int(selected['TP']):,} "
        f"FP={int(selected['FP']):,} "
        f"TN={int(selected['TN']):,} "
        f"FN={int(selected['FN']):,}"
    )

    print(
        f"Precision={selected['precision']:.4f} "
        f"Recall={selected['recall']:.4f} "
        f"F1={selected['F1']:.4f} "
        f"Specificity={selected['specificity']:.4f} "
        f"Accuracy={selected['accuracy']:.4f}"
    )

    print(
        f"\nOutputs saved to: {out}"
    )


if __name__ == "__main__":
    main()