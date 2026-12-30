"""Generate publication-grade static figures directly from calculated DataFrames."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from src.analysis import (
    compute_age_sex_matrix,
    compute_non_redundant_correlations,
    survival_summary_by_group,
)
from src.config import AGE_GROUP_ORDER, FIGURES_DIR, PALETTE


def configure_style() -> None:
    """Apply consistent archival editorial typography and muted maritime styling."""
    plt.rcParams.update(
        {
            "figure.facecolor": PALETTE["ivory"],
            "axes.facecolor": PALETTE["ivory"],
            "savefig.facecolor": PALETTE["ivory"],
            "savefig.edgecolor": "none",
            "font.family": "sans-serif",
            "font.sans-serif": ["IBM Plex Sans", "Segoe UI", "DejaVu Sans", "Arial"],
            "axes.edgecolor": PALETTE["charcoal"],
            "axes.linewidth": 0.8,
            "axes.labelcolor": PALETTE["charcoal"],
            "axes.titlecolor": PALETTE["navy"],
            "axes.titlesize": 13,
            "axes.titleweight": "bold",
            "axes.labelsize": 10,
            "xtick.color": PALETTE["charcoal"],
            "ytick.color": PALETTE["charcoal"],
            "xtick.labelsize": 9.5,
            "ytick.labelsize": 9.5,
            "text.color": PALETTE["charcoal"],
            "grid.color": PALETTE["grid"],
            "grid.linewidth": 0.7,
            "grid.linestyle": "-",
            "legend.frameon": False,
            "legend.fontsize": 9.5,
        }
    )


def _finish_figure(fig: plt.Figure, ax_note: str, output_path: Path) -> Path:
    fig.text(
        0.04,
        0.015,
        ax_note,
        fontsize=8,
        color=PALETTE["muted"],
        style="italic",
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=200, bbox_inches="tight", pad_inches=0.28)
    plt.close(fig)
    return output_path


def _clean_axes(ax: plt.Axes, grid_axis: str = "y") -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis=grid_axis, zorder=0)
    ax.set_axisbelow(True)


def plot_overall_survival(df: pd.DataFrame, out_dir: Path) -> Path:
    total = len(df)
    survived = int(df["survived"].sum())
    died = total - survived
    labels = ["Did not survive", "Survived"]
    counts = [died, survived]
    pcts = [100.0 * c / total for c in counts]
    colors = [PALETTE["crimson"], PALETTE["navy_mid"]]

    fig, ax = plt.subplots(figsize=(7.6, 4.4))
    bars = ax.barh(labels, counts, color=colors, height=0.52, edgecolor=PALETTE["navy"], linewidth=0.5, zorder=3)
    _clean_axes(ax, grid_axis="x")
    ax.set_xlim(0, max(counts) * 1.32)
    ax.set_xlabel("Number of passengers")
    ax.set_title("Overall Passenger Survival Outcome", loc="left", pad=16)
    ax.text(
        0,
        1.03,
        f"Recorded subset: n = {total} passengers (mean survival rate: {pcts[1]:.1f}%)",
        transform=ax.transAxes,
        fontsize=9.2,
        color=PALETTE["muted"],
    )

    for bar, count, pct in zip(bars, counts, pcts, strict=True):
        ax.text(
            count + total * 0.018,
            bar.get_y() + bar.get_height() / 2,
            f"{count}  ({pct:.1f}%)",
            va="center",
            fontsize=10.5,
            fontweight="bold",
            color=PALETTE["navy"],
        )

    fig.subplots_adjust(left=0.22, right=0.94, top=0.82, bottom=0.18)
    return _finish_figure(
        fig,
        "Source: seaborn-data titanic.csv (n = 891). Bars represent exact observed passenger counts.",
        out_dir / "01_overall_survival.png",
    )


def plot_survival_by_category(
    df: pd.DataFrame,
    group_col: str,
    order: tuple[str, ...],
    title: str,
    subtitle: str,
    xlabel: str,
    filename: str,
    note: str,
    out_dir: Path,
    rotate_xticks: int = 0,
    highlight_colors: list[str] | None = None,
) -> Path:
    # Filter explicitly to the requested category order so unrequested strata (e.g. n=2 Missing)
    # are not silently appended when the subtitle states they are excluded.
    filtered = df.loc[df[group_col].isin(order)].copy()
    summary = survival_summary_by_group(filtered, group_col, order=order)
    labels = [r["group"] for r in summary]
    rates = [r["survival_pct"] for r in summary]
    err_low = [max(0.0, r["survival_pct"] - r["ci_low_pct"]) for r in summary]
    err_high = [max(0.0, r["ci_high_pct"] - r["survival_pct"]) for r in summary]
    totals = [r["total"] for r in summary]
    survived_n = [r["survived"] for r in summary]

    overall_rate = 100.0 * float(df["survived"].mean())
    bar_colors = highlight_colors if highlight_colors else [PALETTE["navy_mid"]] * len(labels)

    fig, ax = plt.subplots(figsize=(8.4, 5.0))
    x = np.arange(len(labels))
    bars = ax.bar(
        x,
        rates,
        width=0.58,
        color=bar_colors,
        edgecolor=PALETTE["navy"],
        linewidth=0.6,
        zorder=3,
    )
    ax.errorbar(
        x,
        rates,
        yerr=[err_low, err_high],
        fmt="none",
        ecolor=PALETTE["charcoal"],
        elinewidth=1.35,
        capsize=4.5,
        zorder=4,
        label="95% Wilson CI",
    )
    ax.axhline(
        overall_rate,
        color=PALETTE["crimson"],
        linestyle="--",
        linewidth=1.1,
        zorder=2,
        label=f"Overall rate ({overall_rate:.1f}%)",
    )
    _clean_axes(ax, grid_axis="y")
    ax.set_ylim(0, 112)
    ax.set_ylabel("Survival rate (%)")
    ax.set_xlabel(xlabel, labelpad=6)
    ax.set_xticks(x)
    ax.set_xticklabels(
        [f"{lbl}\n(n={n})" for lbl, n in zip(labels, totals, strict=True)],
        rotation=rotate_xticks,
        ha="right" if rotate_xticks else "center",
    )
    ax.set_title(title, loc="left", pad=48)
    ax.text(0, 1.135, subtitle, transform=ax.transAxes, fontsize=9.2, color=PALETTE["muted"])
    ax.legend(loc="lower left", bbox_to_anchor=(0.0, 1.01), ncol=2, columnspacing=1.6, handletextpad=0.6)

    for bar, rate, s, n, hi in zip(bars, rates, survived_n, totals, err_high, strict=True):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            min(104, rate + hi + 2.4),
            f"{rate:.1f}%\n({s}/{n})",
            ha="center",
            va="bottom",
            fontsize=8.6,
            fontweight="bold",
            color=PALETTE["navy"],
            zorder=6,
            bbox={"facecolor": PALETTE["ivory"], "edgecolor": "none", "pad": 1.1, "alpha": 0.94},
        )

    bottom_pad = 0.25 if rotate_xticks else 0.17
    fig.subplots_adjust(left=0.10, right=0.96, top=0.77, bottom=bottom_pad)
    return _finish_figure(fig, note, out_dir / filename)


def plot_age_distribution(df: pd.DataFrame, out_dir: Path) -> Path:
    ages = df["age"].dropna()
    missing_n = int(df["age"].isna().sum())
    mean_age = float(ages.mean())
    median_age = float(ages.median())

    fig, ax = plt.subplots(figsize=(8.4, 4.8))
    bins = np.arange(0, 85, 5)
    ax.hist(
        ages,
        bins=bins,
        color=PALETTE["teal_soft"],
        edgecolor=PALETTE["navy"],
        linewidth=0.6,
        alpha=0.92,
        zorder=3,
    )
    ax.axvline(median_age, color=PALETTE["crimson"], linestyle="-", linewidth=1.6, zorder=4, label=f"Median: {median_age:.1f} yrs")
    ax.axvline(mean_age, color=PALETTE["navy"], linestyle="--", linewidth=1.5, zorder=4, label=f"Mean: {mean_age:.1f} yrs")
    _clean_axes(ax, grid_axis="y")
    ax.set_xlim(0, 82)
    ax.set_xlabel("Age (years, 5-year bins)")
    ax.set_ylabel("Number of passengers")
    ax.set_title("Recorded Passenger Age Distribution", loc="left", pad=22)
    ax.text(
        0,
        1.045,
        f"Known age: n = {len(ages)} passengers ({missing_n} records missing age, excluded from histogram)",
        transform=ax.transAxes,
        fontsize=9.2,
        color=PALETTE["muted"],
    )
    ax.legend(loc="upper right")
    fig.subplots_adjust(left=0.10, right=0.96, top=0.82, bottom=0.16)
    return _finish_figure(
        fig,
        f"Source: seaborn-data titanic.csv. Range: {ages.min():.2f} to {ages.max():.1f} years; IQR: {ages.quantile(0.25):.1f}–{ages.quantile(0.75):.1f} years.",
        out_dir / "04_age_distribution.png",
    )


def plot_fare_distribution(df: pd.DataFrame, out_dir: Path) -> Path:
    fares = df["fare"].dropna()
    median_fare = float(fares.median())
    mean_fare = float(fares.mean())
    zero_n = int((fares == 0).sum())

    fig, (ax_main, ax_box) = plt.subplots(
        1, 2, figsize=(9.4, 4.6), gridspec_kw={"width_ratios": [1.55, 1.0]}
    )
    bins = np.arange(0, 525, 15)
    ax_main.hist(
        fares,
        bins=bins,
        color=PALETTE["navy_mid"],
        edgecolor=PALETTE["navy"],
        linewidth=0.45,
        zorder=3,
    )
    ax_main.axvline(median_fare, color=PALETTE["crimson"], linewidth=1.6, label=f"Median: £{median_fare:.2f}")
    ax_main.axvline(mean_fare, color=PALETTE["ochre"], linestyle="--", linewidth=1.5, label=f"Mean: £{mean_fare:.2f}")
    _clean_axes(ax_main, grid_axis="y")
    ax_main.set_xlim(0, 520)
    ax_main.set_xlabel("Ticket fare (GBP, £15 bins)")
    ax_main.set_ylabel("Number of passengers")
    ax_main.set_title("Full Fare Distribution (Right-Skewed)", loc="left", fontsize=11.5, pad=10)
    ax_main.legend(loc="upper right")

    surv_fares = df.loc[df["survived"] == 1, "fare"].dropna()
    died_fares = df.loc[df["survived"] == 0, "fare"].dropna()
    bp = ax_box.boxplot(
        [died_fares, surv_fares],
        tick_labels=[f"Did not\nsurvive\n(n={len(died_fares)})", f"Survived\n(n={len(surv_fares)})"],
        patch_artist=True,
        showfliers=True,
        flierprops={"marker": "o", "markersize": 2.8, "alpha": 0.45, "markeredgecolor": PALETTE["muted"]},
        medianprops={"color": PALETTE["ivory"], "linewidth": 1.6},
        widths=0.52,
    )
    for patch, col in zip(bp["boxes"], [PALETTE["crimson"], PALETTE["navy_mid"]], strict=True):
        patch.set_facecolor(col)
        patch.set_edgecolor(PALETTE["navy"])
    ax_box.set_yscale("symlog", linthresh=10)
    ax_box.set_ylabel("Ticket fare (GBP, symlog scale)")
    ax_box.set_title("Fare by Survival Outcome", loc="left", fontsize=11.5, pad=10)
    _clean_axes(ax_box, grid_axis="y")

    fig.suptitle(
        "Passenger Ticket Fare Distribution and Survival Comparison",
        x=0.06,
        ha="left",
        fontsize=13,
        fontweight="bold",
        color=PALETTE["navy"],
        y=0.98,
    )
    fig.subplots_adjust(left=0.08, right=0.96, top=0.80, bottom=0.20, wspace=0.30)
    return _finish_figure(
        fig,
        f"Source: seaborn-data titanic.csv (n = {len(fares)}). Includes {zero_n} zero-fare records; symlog scale retains £0 values cleanly.",
        out_dir / "05_fare_distribution.png",
    )


def plot_age_by_survival(df: pd.DataFrame, out_dir: Path) -> Path:
    known = df.loc[df["age"].notna()].copy()
    died_ages = known.loc[known["survived"] == 0, "age"]
    surv_ages = known.loc[known["survived"] == 1, "age"]

    fig, (ax_kde, ax_box) = plt.subplots(
        1, 2, figsize=(9.4, 4.7), gridspec_kw={"width_ratios": [1.55, 1.0]}
    )
    sns.kdeplot(
        died_ages,
        ax=ax_kde,
        color=PALETTE["crimson"],
        fill=True,
        alpha=0.22,
        linewidth=2.0,
        clip=(0, 82),
        label=f"Did not survive (n={len(died_ages)}, med={died_ages.median():.1f})",
    )
    sns.kdeplot(
        surv_ages,
        ax=ax_kde,
        color=PALETTE["navy_mid"],
        fill=True,
        alpha=0.22,
        linewidth=2.0,
        clip=(0, 82),
        label=f"Survived (n={len(surv_ages)}, med={surv_ages.median():.1f})",
    )
    _clean_axes(ax_kde, grid_axis="y")
    ax_kde.set_xlim(0, 82)
    ax_kde.set_xlabel("Age (years)")
    ax_kde.set_ylabel("Density")
    ax_kde.set_title("Kernel Density Estimate", loc="left", fontsize=11.5, pad=10)
    ax_kde.legend(loc="upper right", fontsize=8.4)

    bp = ax_box.boxplot(
        [died_ages, surv_ages],
        tick_labels=["Did not\nsurvive", "Survived"],
        patch_artist=True,
        medianprops={"color": PALETTE["ivory"], "linewidth": 1.6},
        flierprops={"marker": "o", "markersize": 3, "alpha": 0.5, "markeredgecolor": PALETTE["muted"]},
        widths=0.52,
    )
    for patch, col in zip(bp["boxes"], [PALETTE["crimson"], PALETTE["navy_mid"]], strict=True):
        patch.set_facecolor(col)
        patch.set_edgecolor(PALETTE["navy"])
    _clean_axes(ax_box, grid_axis="y")
    ax_box.set_ylim(-2, 85)
    ax_box.set_ylabel("Age (years)")
    ax_box.set_title("Quartiles & Range", loc="left", fontsize=11.5, pad=10)

    fig.suptitle(
        "Age Distribution by Survival Outcome (Known Ages Only)",
        x=0.06,
        ha="left",
        fontsize=13,
        fontweight="bold",
        color=PALETTE["navy"],
        y=0.98,
    )
    fig.subplots_adjust(left=0.08, right=0.96, top=0.80, bottom=0.18, wspace=0.28)
    return _finish_figure(
        fig,
        f"Source: seaborn-data titanic.csv. Excludes {int(df['age'].isna().sum())} passengers with missing age.",
        out_dir / "06_age_by_survival.png",
    )


def plot_family_size_survival(df: pd.DataFrame, out_dir: Path) -> Path:
    exact = survival_summary_by_group(df, "family_size")
    grouped = survival_summary_by_group(df, "family_group", order=("Solo (1)", "Small (2–4)", "Large (5+)"))
    overall_rate = 100.0 * float(df["survived"].mean())

    fig, (ax_left, ax_right) = plt.subplots(
        1, 2, figsize=(9.6, 4.8), gridspec_kw={"width_ratios": [1.5, 1.0]}
    )
    x_e = np.arange(len(exact))
    rates_e = [r["survival_pct"] for r in exact]
    bars_e = ax_left.bar(
        x_e,
        rates_e,
        color=[PALETTE["teal_soft"] if r["total"] < 15 else PALETTE["navy_mid"] for r in exact],
        edgecolor=PALETTE["navy"],
        linewidth=0.6,
        width=0.62,
        zorder=3,
    )
    ax_left.axhline(overall_rate, color=PALETTE["crimson"], linestyle="--", linewidth=1.0, zorder=2)
    _clean_axes(ax_left, grid_axis="y")
    ax_left.set_ylim(0, 102)
    ax_left.set_xticks(x_e)
    ax_left.set_xticklabels([f"{r['group']}\n(n={r['total']})" for r in exact], fontsize=8.2)
    ax_left.set_xlabel("Total family size (sibsp + parch + 1)")
    ax_left.set_ylabel("Survival rate (%)")
    ax_left.set_title("Exact Family Size", loc="left", fontsize=11.5, pad=10)
    for bar, r in zip(bars_e, exact, strict=True):
        ax_left.text(
            bar.get_x() + bar.get_width() / 2,
            r["survival_pct"] + 2.2,
            f"{r['survival_pct']:.0f}%",
            ha="center",
            fontsize=8,
            fontweight="bold",
            color=PALETTE["navy"],
            zorder=6,
            bbox={"facecolor": PALETTE["ivory"], "edgecolor": "none", "pad": 1.0, "alpha": 0.94},
        )

    x_g = np.arange(len(grouped))
    rates_g = [r["survival_pct"] for r in grouped]
    err_lo = [max(0.0, r["survival_pct"] - r["ci_low_pct"]) for r in grouped]
    err_hi = [max(0.0, r["ci_high_pct"] - r["survival_pct"]) for r in grouped]
    bars_g = ax_right.bar(
        x_g,
        rates_g,
        color=[PALETTE["ochre"], PALETTE["navy_mid"], PALETTE["crimson"]],
        edgecolor=PALETTE["navy"],
        linewidth=0.6,
        width=0.56,
        zorder=3,
    )
    ax_right.errorbar(x_g, rates_g, yerr=[err_lo, err_hi], fmt="none", ecolor=PALETTE["charcoal"], capsize=4, zorder=4)
    ax_right.axhline(overall_rate, color=PALETTE["crimson"], linestyle="--", linewidth=1.0, zorder=2, label=f"Overall ({overall_rate:.1f}%)")
    _clean_axes(ax_right, grid_axis="y")
    ax_right.set_ylim(0, 102)
    ax_right.set_xticks(x_g)
    ax_right.set_xticklabels([f"{r['group']}\n(n={r['total']})" for r in grouped], fontsize=8.8)
    ax_right.set_xlabel("Grouped party size")
    ax_right.set_title("Grouped Size (95% Wilson CI)", loc="left", fontsize=11.5, pad=10)
    ax_right.legend(loc="upper right", fontsize=8.2)
    for bar, r, hi in zip(bars_g, grouped, err_hi, strict=True):
        ax_right.text(
            bar.get_x() + bar.get_width() / 2,
            r["survival_pct"] + hi + 2.4,
            f"{r['survival_pct']:.1f}%",
            ha="center",
            fontsize=8.6,
            fontweight="bold",
            color=PALETTE["navy"],
            zorder=6,
            bbox={"facecolor": PALETTE["ivory"], "edgecolor": "none", "pad": 1.1, "alpha": 0.94},
        )

    fig.suptitle(
        "Survival Rate by Family Size and Grouped Travelling Party",
        x=0.06,
        ha="left",
        fontsize=13,
        fontweight="bold",
        color=PALETTE["navy"],
        y=0.98,
    )
    fig.subplots_adjust(left=0.08, right=0.96, top=0.80, bottom=0.20, wspace=0.24)
    return _finish_figure(
        fig,
        "Lighter bars in the left panel denote small groups (n < 15) where percentages carry wide sampling uncertainty.",
        out_dir / "08_family_size_survival.png",
    )


def plot_age_sex_interaction(df: pd.DataFrame, out_dir: Path) -> Path:
    matrix = compute_age_sex_matrix(df)
    pivot_rate = pd.DataFrame(matrix).pivot(index="age_group", columns="sex", values="survival_pct")
    pivot_n = pd.DataFrame(matrix).pivot(index="age_group", columns="sex", values="total")
    pivot_surv = pd.DataFrame(matrix).pivot(index="age_group", columns="sex", values="survived")

    pivot_rate = pivot_rate.reindex(list(AGE_GROUP_ORDER))[["Female", "Male"]]
    pivot_n = pivot_n.reindex(list(AGE_GROUP_ORDER))[["Female", "Male"]]
    pivot_surv = pivot_surv.reindex(list(AGE_GROUP_ORDER))[["Female", "Male"]]

    fig, ax = plt.subplots(figsize=(7.6, 5.2))
    cmap = sns.blend_palette([PALETTE["crimson"], PALETTE["ivory_deep"], PALETTE["navy_mid"]], as_cmap=True)
    im = ax.imshow(pivot_rate.to_numpy(), cmap=cmap, vmin=0, vmax=100, aspect="auto")
    cbar = fig.colorbar(im, ax=ax, pad=0.04, fraction=0.045)
    cbar.set_label("Survival rate (%)")
    cbar.outline.set_linewidth(0.6)

    ax.set_xticks([0, 1])
    ax.set_xticklabels(["Female", "Male"], fontsize=10.5, fontweight="bold")
    ax.set_yticks(np.arange(len(AGE_GROUP_ORDER)))
    ax.set_yticklabels(list(AGE_GROUP_ORDER), fontsize=9.8)
    ax.set_title("Survival Rate by Age Group and Sex", loc="left", pad=20)
    ax.text(
        0,
        1.035,
        "Cell labels show survival rate and exact numerator/denominator (survived / total)",
        transform=ax.transAxes,
        fontsize=9,
        color=PALETTE["muted"],
    )

    for i in range(len(AGE_GROUP_ORDER)):
        for j in range(2):
            val = float(pivot_rate.iloc[i, j])
            n_val = int(pivot_n.iloc[i, j])
            s_val = int(pivot_surv.iloc[i, j])
            text_color = PALETTE["ivory"] if (val >= 66 or val <= 26) else PALETTE["navy"]
            suffix = "*" if n_val < 15 else ""
            ax.text(
                j,
                i,
                f"{val:.1f}%{suffix}\n({s_val}/{n_val})",
                ha="center",
                va="center",
                fontsize=9.5,
                fontweight="bold",
                color=text_color,
            )

    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_color(PALETTE["navy"])
        spine.set_linewidth(0.7)

    fig.subplots_adjust(left=0.28, right=0.88, top=0.83, bottom=0.14)
    return _finish_figure(
        fig,
        "* Asterisk flags small strata (n < 15); interpret those rates cautiously. Missing-age rows are displayed explicitly.",
        out_dir / "10_age_sex_interaction.png",
    )


def plot_correlation_heatmap(df: pd.DataFrame, out_dir: Path) -> Path:
    corr_data = compute_non_redundant_correlations(df)
    labels = corr_data["variables"]
    display_labels = ["survived", "pclass", "female", "age", "sibsp", "parch", "fare"]
    mat = pd.DataFrame(corr_data["spearman"]).loc[labels, labels]
    mask = np.triu(np.ones_like(mat, dtype=bool), k=1)

    fig, ax = plt.subplots(figsize=(7.6, 5.9))
    cmap = sns.blend_palette([PALETTE["crimson"], PALETTE["ivory"], PALETTE["navy_mid"]], as_cmap=True)
    sns.heatmap(
        mat,
        mask=mask,
        ax=ax,
        cmap=cmap,
        vmin=-0.7,
        vmax=0.7,
        center=0.0,
        annot=True,
        fmt=".2f",
        linewidths=0.9,
        linecolor=PALETTE["ivory"],
        square=True,
        cbar_kws={"label": "Spearman rank correlation (ρ)", "shrink": 0.82},
        annot_kws={"fontsize": 9.2, "fontweight": "bold"},
    )
    ax.set_xticklabels(display_labels, rotation=28, ha="right", fontsize=9.8)
    ax.set_yticklabels(display_labels, rotation=0, fontsize=9.8)
    ax.set_title("Spearman Correlation Matrix (Non-Redundant Variables)", loc="left", pad=22)
    ax.text(
        0,
        1.035,
        "Excludes duplicate/derived columns (alive, class, embark_town, who, adult_male, alone, family_size)",
        transform=ax.transAxes,
        fontsize=8.6,
        color=PALETTE["muted"],
    )
    fig.subplots_adjust(left=0.17, right=0.93, top=0.84, bottom=0.19)
    return _finish_figure(
        fig,
        "Pairwise complete observations (age n = 714; all other pairs n = 891). Correlation indicates association, not causation.",
        out_dir / "11_correlation_heatmap.png",
    )


def generate_all_figures(df: pd.DataFrame, out_dir: Path = FIGURES_DIR) -> list[Path]:
    """Generate all eleven analytical figures and return their output paths."""
    configure_style()
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = [
        plot_overall_survival(df, out_dir),
        plot_survival_by_category(
            df,
            group_col="sex_label",
            order=("Female", "Male"),
            title="Survival Rate by Recorded Sex",
            subtitle="Bars show observed survival percentages with 95% Wilson confidence intervals",
            xlabel="Recorded sex",
            filename="02_survival_by_sex.png",
            note="Source: seaborn-data titanic.csv (n = 891). Dashed line marks the overall survival baseline.",
            out_dir=out_dir,
            highlight_colors=[PALETTE["navy_mid"], PALETTE["crimson"]],
        ),
        plot_survival_by_category(
            df,
            group_col="pclass_label",
            order=("1st Class", "2nd Class", "3rd Class"),
            title="Survival Rate by Passenger Ticket Class",
            subtitle="Socio-economic proxy encoded in pclass (1 = highest, 3 = lowest)",
            xlabel="Passenger class",
            filename="03_survival_by_pclass.png",
            note="Source: seaborn-data titanic.csv (n = 891). Monotonic decline from 1st to 3rd class does not by itself prove causation.",
            out_dir=out_dir,
            highlight_colors=[PALETTE["navy_mid"], PALETTE["teal_soft"], PALETTE["crimson"]],
        ),
        plot_age_distribution(df, out_dir),
        plot_fare_distribution(df, out_dir),
        plot_age_by_survival(df, out_dir),
        plot_survival_by_category(
            df,
            group_col="age_group",
            order=AGE_GROUP_ORDER,
            title="Survival Rate by Life-Stage Age Group",
            subtitle="Missing ages are retained as an explicit category rather than imputed",
            xlabel="Age group",
            filename="07_survival_by_age_group.png",
            note="Source: seaborn-data titanic.csv (n = 891). Older Adult (60+) has a small sample (n = 26) and wide uncertainty interval.",
            out_dir=out_dir,
            rotate_xticks=18,
            highlight_colors=[
                PALETTE["navy_mid"],
                PALETTE["teal_soft"],
                PALETTE["navy_mid"],
                PALETTE["navy_mid"],
                PALETTE["crimson_soft"],
                PALETTE["ochre"],
            ],
        ),
        plot_family_size_survival(df, out_dir),
        plot_survival_by_category(
            df,
            group_col="embarked_label",
            order=("Cherbourg (C)", "Queenstown (Q)", "Southampton (S)"),
            title="Survival Rate by Port of Embarkation",
            subtitle="Excludes 2 passengers with missing port data (both survived, 1st class)",
            xlabel="Embarkation port",
            filename="09_embarkation_survival.png",
            note="Confounding note: Cherbourg carried a substantially higher share of 1st-class passengers than Southampton or Queenstown.",
            out_dir=out_dir,
            highlight_colors=[PALETTE["navy_mid"], PALETTE["ochre"], PALETTE["teal_soft"]],
        ),
        plot_age_sex_interaction(df, out_dir),
        plot_correlation_heatmap(df, out_dir),
    ]
    return paths
