from pathlib import Path
from textwrap import fill
import pandas as pd
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
PLOTS = RESULTS / "plots"
PLOTS.mkdir(parents=True, exist_ok=True)

METRICS = ["roc_auc", "pr_auc", "accuracy", "precision", "recall", "f1"]
FULL_MODEL = "Set 4 Full Dynamic Model"
STATIC_BASELINE = "Set 1 Static Baseline"
STATIC_WEATHER = "Set 2 Static + Weather"
SATELLITE_MODEL = "Set 3 Static + Weather + Dynamic Satellite"
COMPACT_METRICS = ["roc_auc", "pr_auc", "recall", "f1"]


def metric_delta(row_a, row_b, metrics=METRICS):
    return {f"delta_{m}": float(row_a[m]) - float(row_b[m]) for m in metrics}


def build_temporal_model_deltas():
    df = pd.read_csv(RESULTS / "model_comparison_metrics_temporal_test.csv")
    by_model = {row["model"]: row for _, row in df.iterrows()}
    comparisons = [
        (FULL_MODEL, STATIC_BASELINE, "Full dynamic vs static baseline"),
        (FULL_MODEL, STATIC_WEATHER, "Full dynamic vs static + weather"),
        (SATELLITE_MODEL, STATIC_WEATHER, "Dynamic satellite added to static + weather"),
        (FULL_MODEL, SATELLITE_MODEL, "Non-satellite dynamic additions after Set 3"),
    ]
    records = []
    for model_a, model_b, comparison in comparisons:
        records.append({
            "validation": "future_temporal_holdout",
            "province": "All held-out future observations",
            "comparison": comparison,
            "model_a": model_a,
            "model_b": model_b,
            **metric_delta(by_model[model_a], by_model[model_b]),
        })
    return pd.DataFrame(records)


def build_province_deltas():
    df = pd.read_csv(RESULTS / "province_holdout_metrics.csv")
    comparisons = [
        (FULL_MODEL, STATIC_BASELINE, "Full dynamic vs static baseline"),
        (FULL_MODEL, STATIC_WEATHER, "Full dynamic vs static + weather"),
        (SATELLITE_MODEL, STATIC_WEATHER, "Dynamic satellite added to static + weather"),
        (FULL_MODEL, SATELLITE_MODEL, "Non-satellite dynamic additions after Set 3"),
    ]
    records = []
    for province, g in df.groupby("province", sort=False):
        by_model = {row["model"]: row for _, row in g.iterrows()}
        for model_a, model_b, comparison in comparisons:
            records.append({
                "validation": "province_holdout",
                "province": province,
                "comparison": comparison,
                "model_a": model_a,
                "model_b": model_b,
                **metric_delta(by_model[model_a], by_model[model_b]),
            })
    return pd.DataFrame(records)


def build_ablation_losses():
    df = pd.read_csv(RESULTS / "group_ablation_metrics.csv")
    full = df[df["experiment"] == "Full model"].iloc[0]
    records = []
    for _, row in df[df["experiment"] != "Full model"].iterrows():
        records.append({
            "validation": "future_temporal_holdout",
            "removed_group": row["removed_group"],
            "comparison": f"Full model minus {row['removed_group']}",
            **metric_delta(full, row),
        })
    return pd.DataFrame(records)


def format_delta(value):
    return f"{value:+.3f}"


def format_metric(value):
    return f"{value:.3f}"


def write_table(path, df):
    columns = list(df.columns)
    lines = [
        "| " + " | ".join(columns) + " |",
        "| " + " | ".join(["---"] * len(columns)) + " |",
    ]
    for _, row in df.iterrows():
        values = [str(row[col]) for col in columns]
        lines.append("| " + " | ".join(values) + " |")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_latex_table(path, df, caption, label):
    def escape_latex(value):
        text = str(value)
        replacements = {
            "\\": r"\textbackslash{}",
            "&": r"\&",
            "%": r"\%",
            "$": r"\$",
            "#": r"\#",
            "_": r"\_",
            "{": r"\{",
            "}": r"\}",
            "~": r"\textasciitilde{}",
            "^": r"\textasciicircum{}",
        }
        for old, new in replacements.items():
            text = text.replace(old, new)
        return text

    columns = list(df.columns)
    lines = [
        r"\begin{table}[htbp]",
        r"\centering",
        rf"\caption{{{escape_latex(caption)}}}",
        rf"\label{{{escape_latex(label)}}}",
        rf"\begin{{tabular}}{{{'l' * len(columns)}}}",
        r"\hline",
        " & ".join(escape_latex(col) for col in columns) + r" \\",
        r"\hline",
    ]
    for _, row in df.iterrows():
        lines.append(" & ".join(escape_latex(row[col]) for col in columns) + r" \\")
    lines.extend([
        r"\hline",
        r"\end{tabular}",
        r"\end{table}",
        "",
    ])
    path.write_text("\n".join(lines), encoding="utf-8")


def build_paper_temporal_table():
    metrics = pd.read_csv(RESULTS / "model_comparison_metrics_temporal_test.csv")
    rows = []
    for _, row in metrics.iterrows():
        rows.append({
            "Model": row["model"],
            "ROC AUC": format_metric(row["roc_auc"]),
            "PR AUC": format_metric(row["pr_auc"]),
            "Recall": format_metric(row["recall"]),
            "F1": format_metric(row["f1"]),
            "Predictors after filtering": int(row["n_after_corr"]),
        })
    return pd.DataFrame(rows)


def build_paper_temporal_delta_table(generalizability):
    keep = generalizability[
        generalizability["validation"] == "future_temporal_holdout"
    ].copy()
    return pd.DataFrame({
        "Comparison": keep["comparison"],
        "Delta ROC AUC": keep["delta_roc_auc"].map(format_delta),
        "Delta PR AUC": keep["delta_pr_auc"].map(format_delta),
        "Delta recall": keep["delta_recall"].map(format_delta),
        "Delta F1": keep["delta_f1"].map(format_delta),
    })


def build_paper_province_table(generalizability):
    keep = generalizability[
        (generalizability["validation"] == "province_holdout")
        & (generalizability["comparison"].isin([
            "Full dynamic vs static baseline",
            "Dynamic satellite added to static + weather",
            "Non-satellite dynamic additions after Set 3",
        ]))
    ].copy()
    labels = {
        "Full dynamic vs static baseline": "Full dynamic vs static",
        "Dynamic satellite added to static + weather": "Dynamic satellite added",
        "Non-satellite dynamic additions after Set 3": "Other dynamic additions",
    }
    keep["comparison"] = keep["comparison"].map(labels)
    return pd.DataFrame({
        "Held-out province": keep["province"],
        "Comparison": keep["comparison"],
        "Delta ROC AUC": keep["delta_roc_auc"].map(format_delta),
        "Delta PR AUC": keep["delta_pr_auc"].map(format_delta),
        "Delta recall": keep["delta_recall"].map(format_delta),
        "Delta F1": keep["delta_f1"].map(format_delta),
    })


def build_paper_ablation_table(ablation):
    keep = ablation.copy()
    keep["interpretation"] = keep["delta_pr_auc"].apply(
        lambda x: "Performance decreased when removed" if x > 0 else "No loss / improved when removed"
    )
    return pd.DataFrame({
        "Removed predictor group": keep["removed_group"],
        "Delta ROC AUC": keep["delta_roc_auc"].map(format_delta),
        "Delta PR AUC": keep["delta_pr_auc"].map(format_delta),
        "Delta recall": keep["delta_recall"].map(format_delta),
        "Delta F1": keep["delta_f1"].map(format_delta),
        "Interpretation": keep["interpretation"],
    })


def simplify_model_name(name):
    replacements = {
        "Set 1 Static Baseline": "Static baseline",
        "Set 2 Static + Weather": "Static + weather",
        "Set 3 Static + Weather + Dynamic Satellite": "Static + weather +\ndynamic satellite",
        "Set 4 Full Dynamic Model": "Full dynamic model",
    }
    return replacements.get(name, name)


def wrap_table_text(df, widths):
    wrapped = df.copy()
    for column, width in widths.items():
        if column in wrapped.columns:
            wrapped[column] = wrapped[column].map(lambda x: fill(str(x), width=width))
    return wrapped


def draw_table_figure(
    df,
    title,
    subtitle,
    output_name,
    figsize,
    col_widths=None,
    highlight_delta_columns=True,
    footnote=None,
):
    figure_dir = RESULTS / "table_figures"
    figure_dir.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=figsize)
    ax.axis("off")
    fig.patch.set_facecolor("white")

    ax.text(
        0.0,
        1.06,
        title,
        transform=ax.transAxes,
        fontsize=16,
        fontweight="bold",
        ha="left",
        va="bottom",
        color="#172033",
    )
    ax.text(
        0.0,
        1.01,
        subtitle,
        transform=ax.transAxes,
        fontsize=10.5,
        ha="left",
        va="bottom",
        color="#4A5568",
    )

    table = ax.table(
        cellText=df.values,
        colLabels=df.columns,
        loc="upper left",
        cellLoc="center",
        colLoc="center",
        colWidths=col_widths,
        bbox=[0, 0.05 if footnote else 0, 1, 0.94 if footnote else 0.97],
    )
    table.auto_set_font_size(False)
    table.set_fontsize(9.5)
    table.scale(1, 1.45)

    header_color = "#19324D"
    odd_row = "#F7FAFC"
    even_row = "#FFFFFF"
    positive = "#E8F5E9"
    negative = "#FDECEC"

    for (row, col), cell in table.get_celld().items():
        cell.set_edgecolor("#CBD5E0")
        cell.set_linewidth(0.6)
        if row == 0:
            cell.set_facecolor(header_color)
            cell.get_text().set_color("white")
            cell.get_text().set_fontweight("bold")
            cell.get_text().set_fontsize(9)
            continue

        cell.set_facecolor(odd_row if row % 2 else even_row)
        cell.get_text().set_color("#1A202C")

        column_name = df.columns[col]
        value = str(df.iloc[row - 1, col])
        if col in [0, 1]:
            cell.get_text().set_ha("left")

        if highlight_delta_columns and column_name.startswith("Delta"):
            if value.startswith("+"):
                cell.set_facecolor(positive)
            elif value.startswith("-"):
                cell.set_facecolor(negative)

    if footnote:
        ax.text(
            0.0,
            0.0,
            footnote,
            transform=ax.transAxes,
            fontsize=8.5,
            ha="left",
            va="bottom",
            color="#4A5568",
        )

    fig.savefig(figure_dir / f"{output_name}.png", dpi=400, bbox_inches="tight")
    fig.savefig(figure_dir / f"{output_name}.pdf", bbox_inches="tight")
    plt.close(fig)

    return figure_dir


def write_table_figures(generalizability, ablation):
    temporal = build_paper_temporal_table()
    temporal["Model"] = temporal["Model"].map(simplify_model_name)
    temporal = temporal.rename(columns={"Predictors after filtering": "Retained\npredictors"})
    temporal = wrap_table_text(temporal, {"Model": 24})

    temporal_deltas = build_paper_temporal_delta_table(generalizability)
    temporal_deltas["Comparison"] = temporal_deltas["Comparison"].replace({
        "Full dynamic vs static baseline": "Full dynamic vs\nstatic baseline",
        "Full dynamic vs static + weather": "Full dynamic vs\nstatic + weather",
        "Dynamic satellite added to static + weather": "Add dynamic satellite\nto static + weather",
        "Non-satellite dynamic additions after Set 3": "Other dynamic additions\nafter satellite model",
    })

    province = build_paper_province_table(generalizability)
    province["Held-out province"] = province["Held-out province"].replace({
        "British Columbia": "British\nColumbia",
    })
    province["Comparison"] = province["Comparison"].replace({
        "Full dynamic vs static": "Full dynamic\nvs static",
        "Dynamic satellite added": "Dynamic satellite\nadded",
        "Other dynamic additions": "Other dynamic\nadditions",
    })

    ablation_table = build_paper_ablation_table(ablation)
    ablation_table = ablation_table.drop(columns=["Interpretation"])
    ablation_table["Removed predictor group"] = ablation_table["Removed predictor group"].replace({
        "poultry density/diversity": "Poultry density\nand diversity",
        "dynamic satellite": "Dynamic satellite",
        "wild bird abundance": "Wild bird\nabundance",
        "recent outbreak distance": "Recent outbreak\ndistance",
        "road and built infrastructure": "Road and built\ninfrastructure",
    })

    draw_table_figure(
        temporal,
        "Future Generalizability by Predictor Set",
        "Performance on held-out future observations. PR AUC and F1 are emphasized for rare-event risk prediction.",
        "table_1_future_temporal_model_performance",
        figsize=(10.5, 3.2),
        col_widths=[0.38, 0.12, 0.12, 0.12, 0.10, 0.16],
        highlight_delta_columns=False,
    )
    draw_table_figure(
        temporal_deltas,
        "Incremental Value of Dynamic Predictors",
        "Positive values show improvement over the comparator model on the future temporal holdout.",
        "table_2_temporal_dynamic_predictor_gains",
        figsize=(10.8, 3.4),
        col_widths=[0.42, 0.145, 0.145, 0.145, 0.145],
        footnote="Delta = metric for the more dynamic model minus metric for the comparator model.",
    )
    draw_table_figure(
        province,
        "Spatial Transferability to Held-Out Provinces",
        "Dynamic predictor gains under leave-province-out validation. Positive values indicate better transfer to the held-out province.",
        "table_3_province_holdout_dynamic_predictor_gains",
        figsize=(11.5, 6.2),
        col_widths=[0.18, 0.25, 0.14, 0.14, 0.14, 0.15],
        footnote="The dynamic satellite block improved PR AUC in every held-out province; other dynamic additions were weaker and slightly negative in Alberta.",
    )
    figure_dir = draw_table_figure(
        ablation_table,
        "Predictor Group Ablation on Future Holdout",
        "Positive values mean the full model performed better than the model with that predictor group removed.",
        "table_4_dynamic_group_ablation_losses",
        figsize=(10.8, 4.4),
        col_widths=[0.38, 0.155, 0.155, 0.155, 0.155],
        footnote="Largest loss occurs when dynamic satellite variables are removed, supporting their role in generalization.",
    )
    return figure_dir


def write_paper_tables(generalizability, ablation):
    tables_dir = RESULTS / "tables"
    tables_dir.mkdir(parents=True, exist_ok=True)

    temporal = build_paper_temporal_table()
    temporal_deltas = build_paper_temporal_delta_table(generalizability)
    province = build_paper_province_table(generalizability)
    ablation_table = build_paper_ablation_table(ablation)

    outputs = [
        ("paper_table_temporal_model_performance", temporal,
         "Future temporal holdout performance by predictor set.",
         "tab:temporal_model_performance"),
        ("paper_table_temporal_dynamic_deltas", temporal_deltas,
         "Incremental contribution of dynamic predictors on the future temporal holdout.",
         "tab:temporal_dynamic_deltas"),
        ("paper_table_province_dynamic_deltas", province,
         "Dynamic predictor contribution under province holdout validation.",
         "tab:province_dynamic_deltas"),
        ("paper_table_group_ablation_losses", ablation_table,
         "Change in future temporal holdout performance after removing predictor groups from the full dynamic model.",
         "tab:group_ablation_losses"),
    ]

    for name, table, caption, label in outputs:
        table.to_csv(tables_dir / f"{name}.csv", index=False)
        write_table(tables_dir / f"{name}.md", table)
        write_latex_table(tables_dir / f"{name}.tex", table, caption, label)

    explanation = """Dynamic predictor generalizability summary

Across the future temporal holdout, the full dynamic model improved discrimination and event detection relative to the static baseline. The full dynamic model increased PR AUC by +0.047 and F1 by +0.104 compared with the static baseline. Compared with the static plus weather model, the full dynamic model increased PR AUC by +0.058 and F1 by +0.136. Most of this gain was obtained when dynamic satellite predictors were added to the static plus weather model, which increased PR AUC by +0.055 and F1 by +0.120. The additional non-satellite dynamic predictors added after the satellite model produced only a small further gain in the pooled future holdout (PR AUC +0.003; F1 +0.016).

Province holdout validation showed that dynamic predictors improved transferability to unseen provinces, but the magnitude varied geographically. Relative to the static baseline, the full dynamic model improved PR AUC by +0.070 in Ontario, +0.119 in Quebec, +0.025 in British Columbia, and +0.113 in Alberta. Dynamic satellite predictors were consistently beneficial across all held-out provinces. In contrast, the additional non-satellite dynamic predictors after the satellite model gave small gains in Ontario, Quebec, and British Columbia but slightly reduced Alberta performance (PR AUC -0.004; F1 -0.030).

The group ablation analysis supports the same conclusion. Removing the dynamic satellite group caused the largest performance loss on the future temporal holdout: the ablated model had PR AUC 0.057 lower and F1 0.072 lower than the full model. This indicates that temporally varying satellite-derived land-cover conditions were the strongest dynamic contributor to generalization. Other groups had smaller or mixed effects, suggesting that their contribution is more context-dependent.

Manuscript wording:
The dynamic predictor sets improved both temporal and spatial generalizability of HPAI risk prediction. On the future temporal holdout, the full dynamic model increased PR AUC from 0.940 to 0.987 and F1 from 0.828 to 0.932 relative to the static baseline. Province holdout validation showed consistent PR AUC gains for the full dynamic model across Ontario, Quebec, British Columbia, and Alberta, with the largest improvements in Quebec and Alberta. Ablation analysis identified dynamic satellite predictors as the dominant dynamic contributor: removing this group produced the largest decline in PR AUC and F1. These results indicate that temporally updated environmental conditions, particularly satellite-derived land-cover dynamics, improve model transferability beyond the locations and time periods used for training.
"""
    (tables_dir / "dynamic_generalizability_explanation.txt").write_text(
        explanation,
        encoding="utf-8",
    )

    return tables_dir


def plot_temporal_deltas(df):
    plot_df = df[df["validation"] == "future_temporal_holdout"].copy()
    labels = plot_df["comparison"].str.replace(" static ", " static\n", regex=False)
    fig, ax = plt.subplots(figsize=(9, 4.8))
    x = range(len(plot_df))
    ax.bar([i - 0.18 for i in x], plot_df["delta_pr_auc"], width=0.36, label="Delta PR AUC")
    ax.bar([i + 0.18 for i in x], plot_df["delta_f1"], width=0.36, label="Delta F1")
    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_xticks(list(x))
    ax.set_xticklabels(labels, rotation=20, ha="right")
    ax.set_ylabel("Metric gain over comparator")
    ax.set_title("Dynamic-variable contribution on future temporal holdout")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(PLOTS / "dynamic_generalizability_temporal_deltas.png", dpi=300)
    plt.close(fig)


def plot_province_deltas(df):
    plot_df = df[
        (df["validation"] == "province_holdout")
        & (df["comparison"].isin([
            "Full dynamic vs static baseline",
            "Dynamic satellite added to static + weather",
            "Non-satellite dynamic additions after Set 3",
        ]))
    ].copy()
    pivot = plot_df.pivot(index="province", columns="comparison", values="delta_pr_auc")
    fig, ax = plt.subplots(figsize=(9, 5))
    pivot.plot(kind="bar", ax=ax)
    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_ylabel("Delta PR AUC")
    ax.set_title("Dynamic-variable contribution by held-out province")
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(PLOTS / "dynamic_generalizability_province_deltas.png", dpi=300)
    plt.close(fig)


def plot_ablation_losses(df):
    plot_df = df.sort_values("delta_pr_auc", ascending=True)
    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    ax.barh(plot_df["removed_group"], plot_df["delta_pr_auc"], label="Delta PR AUC")
    ax.axvline(0, color="black", linewidth=0.8)
    ax.set_xlabel("Full model metric minus model without group")
    ax.set_title("Generalization loss when predictor groups are removed")
    fig.tight_layout()
    fig.savefig(PLOTS / "dynamic_group_ablation_delta_pr_auc.png", dpi=300)
    plt.close(fig)


def main():
    temporal = build_temporal_model_deltas()
    province = build_province_deltas()
    ablation = build_ablation_losses()

    generalizability = pd.concat([temporal, province], ignore_index=True)
    generalizability.to_csv(RESULTS / "dynamic_generalizability_deltas.csv", index=False)
    ablation.to_csv(RESULTS / "dynamic_group_ablation_losses.csv", index=False)
    tables_dir = write_paper_tables(generalizability, ablation)
    table_figures_dir = write_table_figures(generalizability, ablation)

    plot_temporal_deltas(temporal)
    plot_province_deltas(province)
    plot_ablation_losses(ablation)

    print("Wrote:")
    print(RESULTS / "dynamic_generalizability_deltas.csv")
    print(RESULTS / "dynamic_group_ablation_losses.csv")
    print(PLOTS / "dynamic_generalizability_temporal_deltas.png")
    print(PLOTS / "dynamic_generalizability_province_deltas.png")
    print(PLOTS / "dynamic_group_ablation_delta_pr_auc.png")
    print(tables_dir)
    print(table_figures_dir)


if __name__ == "__main__":
    main()
