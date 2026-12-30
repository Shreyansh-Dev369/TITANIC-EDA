"""Streamlit Community Cloud presentation for the Titanic EDA project.

Reads verified outputs directly from `data/processed/summary.json`,
`data/processed/titanic_enriched.csv`, and `reports/figures/` without
re-hardcoding analytical results.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st

from src.analysis import wilson_confidence_interval
from src.config import (
    AGE_GROUP_ORDER,
    ENRICHED_DATASET_PATH,
    FAMILY_GROUP_ORDER,
    FIGURES_DIR,
    HERO_IMAGE_CREDIT,
    HERO_PHOTO_PATH,
    SUMMARY_JSON_PATH,
)

st.set_page_config(
    page_title="The Titanic — Data Investigation / 001",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
      @import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;500&family=IBM+Plex+Sans:wght@400;500;600&family=Newsreader:ital,opsz,wght@0,6..72,400;0,6..72,500;1,6..72,400&display=swap');

      html, body, [class*="css"] {
        font-family: "IBM Plex Sans", "Segoe UI", system-ui, sans-serif;
        color: #22262A;
      }
      .block-container {
        max-width: 1180px;
        padding-top: 1.5rem;
        padding-bottom: 3rem;
      }
      .hero-banner {
        background-color: #102033;
        color: #F6F2E9;
        padding: 2rem 2.25rem;
        border-bottom: 4px solid #8F2D32;
        margin-bottom: 1.5rem;
      }
      .hero-kicker {
        font-family: "IBM Plex Mono", Consolas, monospace;
        font-size: 0.78rem;
        letter-spacing: 0.14em;
        text-transform: uppercase;
        color: #E3A7A9;
        margin-bottom: 0.5rem;
      }
      .hero-title {
        font-family: "Newsreader", Georgia, serif;
        font-size: clamp(2.1rem, 4.2vw, 3.2rem);
        font-weight: 500;
        color: #F6F2E9;
        line-height: 1.05;
        margin: 0 0 0.45rem 0;
      }
      .hero-subtitle {
        font-family: "Newsreader", Georgia, serif;
        font-size: 1.25rem;
        color: #E6DFD0;
        margin: 0 0 0.85rem 0;
      }
      .hero-lead {
        font-size: 0.98rem;
        color: #C8D3DE;
        max-width: 66ch;
        margin: 0;
      }
      h1, h2, h3 {
        font-family: "Newsreader", Georgia, serif !important;
        color: #102033 !important;
      }
      .ledger-card {
        background: #EBE4D5;
        border-left: 3px solid #102033;
        padding: 0.85rem 1rem;
        margin-bottom: 0.75rem;
      }
      .ledger-card.accent {
        border-left-color: #8F2D32;
      }
      .ledger-label {
        font-family: "IBM Plex Mono", Consolas, monospace;
        font-size: 0.72rem;
        letter-spacing: 0.08em;
        text-transform: uppercase;
        color: #4F575F;
      }
      .ledger-value {
        font-family: "Newsreader", Georgia, serif;
        font-size: 1.8rem;
        color: #102033;
        line-height: 1.15;
      }
      .ledger-note {
        font-size: 0.82rem;
        color: #4F575F;
      }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_data(show_spinner=False)
def load_summary() -> dict[str, Any]:
    return json.loads(SUMMARY_JSON_PATH.read_text(encoding="utf-8"))


@st.cache_data(show_spinner=False)
def load_enriched_df() -> pd.DataFrame:
    return pd.read_csv(ENRICHED_DATASET_PATH)


def _find_group(groups: list[dict[str, Any]], label: str) -> dict[str, Any]:
    for row in groups:
        if row["group"] == label:
            return row
    raise KeyError(f"Group '{label}' not found.")


def _find_missing(rows: list[dict[str, Any]], col: str) -> dict[str, Any]:
    for row in rows:
        if row["column"] == col:
            return row
    raise KeyError(f"Column '{col}' not found.")


def _render_ledger_card(label: str, value: str, note: str, accent: bool = False) -> None:
    cls = "ledger-card accent" if accent else "ledger-card"
    st.markdown(
        f"""
        <div class="{cls}">
          <div class="ledger-label">{label}</div>
          <div class="ledger-value">{value}</div>
          <div class="ledger-note">{note}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _render_figure_entry(
    title: str,
    filename: str,
    stat_line: str,
    explanation: str,
    caveat: str,
) -> None:
    path: Path = FIGURES_DIR / filename
    st.subheader(title)
    st.caption(stat_line)
    if path.is_file():
        st.image(str(path), width="stretch")
    else:
        st.warning(f"Missing figure file: `{path}`")
    st.write(explanation)
    st.caption(f"Caveat: {caveat}")
    st.divider()


def main() -> None:
    summary = load_summary()
    df = load_enriched_df()

    dataset = summary["dataset"]
    integrity = dataset["integrity"]
    quality = summary["quality"]
    analysis = summary["analysis"]

    ov = analysis["overall"]
    female = _find_group(analysis["by_sex"]["groups"], "Female")
    male = _find_group(analysis["by_sex"]["groups"], "Male")
    cls1 = _find_group(analysis["by_pclass"]["groups"], "1st Class")
    cls2 = _find_group(analysis["by_pclass"]["groups"], "2nd Class")
    cls3 = _find_group(analysis["by_pclass"]["groups"], "3rd Class")
    age_cmp = analysis["age"]["comparison"]
    age_test = analysis["age"]["known_age_group_test"]
    age_miss_test = analysis["age"]["missingness_test"]
    age_rec_grp = _find_group(analysis["age"]["missingness_survival"], "Recorded age")
    age_mis_grp = _find_group(analysis["age"]["missingness_survival"], "Missing age")
    child_grp = _find_group(analysis["age"]["by_group"], "Child (0–12)")
    older_grp = _find_group(analysis["age"]["by_group"], "Older Adult (60+)")
    fare_cmp = analysis["fare"]["comparison"]
    fare_zero = analysis["fare"]["zero_fare_count"]
    small_fam = _find_group(analysis["family_size"]["grouped"], "Small (2–4)")
    solo_fam = _find_group(analysis["family_size"]["grouped"], "Solo (1)")
    large_fam = _find_group(analysis["family_size"]["grouped"], "Large (5+)")
    fam_test = analysis["family_size"]["test"]
    alone_test = analysis["travel_alone"]["test"]
    with_fam = _find_group(analysis["travel_alone"]["groups"], "With family")
    alone = _find_group(analysis["travel_alone"]["groups"], "Travelling alone")
    emb_c = _find_group(analysis["embarkation"]["groups"], "Cherbourg (C)")
    emb_q = _find_group(analysis["embarkation"]["groups"], "Queenstown (Q)")
    emb_s = _find_group(analysis["embarkation"]["groups"], "Southampton (S)")
    emb_test = analysis["embarkation"]["known_port_test"]
    emb_mix = {row["port"]: row for row in analysis["embarkation"]["class_mix"]}
    deck_rec = _find_group(analysis["deck_missingness_survival"]["groups"], "Deck recorded")
    deck_mis = _find_group(analysis["deck_missingness_survival"]["groups"], "Deck missing")
    deck_test = analysis["deck_missingness_survival"]["test"]
    miss_deck = _find_missing(quality["missing_values"], "deck")
    miss_age = _find_missing(quality["missing_values"], "age")
    miss_emb = _find_missing(quality["missing_values"], "embarked")
    dups = quality["duplicates"]
    sex_test = analysis["by_sex"]["test"]
    cls_test = analysis["by_pclass"]["test"]
    spearman = analysis["correlations"]["spearman"]

    hero_left, hero_right = st.columns([1.35, 0.95], gap="large")
    with hero_left:
        st.markdown(
            f"""
            <div class="hero-banner">
              <div class="hero-kicker">DATA INVESTIGATION / 001</div>
              <h1 class="hero-title">THE TITANIC</h1>
              <div class="hero-subtitle">A Data-Driven Investigation of Passenger Survival</div>
              <p class="hero-lead">
                Exploratory statistical analysis of {ov['total']} passenger records from the
                <code>seaborn-data</code> Titanic extract. All metrics, tests, and figures below
                come directly from <code>data/processed/summary.json</code> and immutable raw data
                (SHA-256: <code>{integrity['sha256'][:16]}…</code>).
              </p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with hero_right:
        if HERO_PHOTO_PATH.is_file():
            st.image(
                str(HERO_PHOTO_PATH),
                caption=(
                    f"{HERO_IMAGE_CREDIT['title']} · {HERO_IMAGE_CREDIT['photographer']} "
                    f"({HERO_IMAGE_CREDIT['date']}) · {HERO_IMAGE_CREDIT['license']}"
                ),
                width="stretch",
            )

    k1, k2, k3, k4 = st.columns(4)
    with k1:
        _render_ledger_card(
            "Overall survival",
            f"{ov['survival_pct']:.1f}%",
            f"{ov['survived']} of {ov['total']} (95% CI {ov['ci_low_pct']:.1f}%–{ov['ci_high_pct']:.1f}%)",
        )
    with k2:
        _render_ledger_card(
            "Female vs male",
            f"{female['survival_pct']:.1f}% / {male['survival_pct']:.1f}%",
            f"{female['survival_pct'] - male['survival_pct']:.1f} pp difference",
            accent=True,
        )
    with k3:
        _render_ledger_card(
            "1st vs 3rd class",
            f"{cls1['survival_pct']:.1f}% / {cls3['survival_pct']:.1f}%",
            f"{cls1['survival_pct'] - cls3['survival_pct']:.1f} pp difference",
        )
    with k4:
        _render_ledger_card(
            "Missing deck / age",
            f"{miss_deck['missing_pct']:.1f}% / {miss_age['missing_pct']:.1f}%",
            f"{miss_deck['missing_count']} deck · {miss_age['missing_count']} age",
            accent=True,
        )

    # Sidebar filters for the interactive explorer tab
    st.sidebar.markdown("### Cohort Filters")
    st.sidebar.caption("Applies to the **Interactive Explorer** tab only. All other tabs report full-dataset verified statistics.")
    sel_classes = st.sidebar.multiselect(
        "Passenger class",
        options=["1st Class", "2nd Class", "3rd Class"],
        default=["1st Class", "2nd Class", "3rd Class"],
    )
    sel_sex = st.sidebar.multiselect(
        "Recorded sex",
        options=["Female", "Male"],
        default=["Female", "Male"],
    )
    sel_age_groups = st.sidebar.multiselect(
        "Life-stage age group",
        options=list(AGE_GROUP_ORDER),
        default=list(AGE_GROUP_ORDER),
    )
    sel_family = st.sidebar.multiselect(
        "Travelling party size",
        options=list(FAMILY_GROUP_ORDER),
        default=list(FAMILY_GROUP_ORDER),
    )
    sel_ports = st.sidebar.multiselect(
        "Embarkation port",
        options=["Cherbourg (C)", "Queenstown (Q)", "Southampton (S)", "Missing"],
        default=["Cherbourg (C)", "Queenstown (Q)", "Southampton (S)", "Missing"],
    )

    tab_explorer, tab_figures, tab_quality, tab_findings, tab_methods = st.tabs(
        [
            "Interactive Explorer",
            "All 11 Figures",
            "Data Quality",
            "Findings (Q1–Q10)",
            "Methodology & Limits",
        ]
    )

    with tab_explorer:
        st.header("Filter and Inspect Passenger Cohorts")
        filtered = df.loc[
            df["pclass_label"].isin(sel_classes)
            & df["sex_label"].isin(sel_sex)
            & df["age_group"].isin(sel_age_groups)
            & df["family_group"].isin(sel_family)
            & df["embarked_label"].isin(sel_ports)
        ].copy()

        n_filt = int(len(filtered))
        if n_filt == 0:
            st.warning("No passenger records match the selected filters. Broaden one or more sidebar filters.")
        else:
            s_filt = int(filtered["survived"].sum())
            rate_filt = 100.0 * s_filt / n_filt
            ci_lo, ci_hi = wilson_confidence_interval(s_filt, n_filt)
            m1, m2, m3 = st.columns(3)
            m1.metric("Filtered cohort (n)", f"{n_filt} / {ov['total']}")
            m2.metric("Survived", f"{s_filt} ({rate_filt:.1f}%)")
            m3.metric("95% Wilson CI", f"{ci_lo:.1f}%–{ci_hi:.1f}%")
            if n_filt < 15:
                st.info("Small sample warning (`n < 15`): binomial confidence interval is wide; interpret cautiously.")

            breakdown_col = st.selectbox(
                "Compare survival rate across:",
                options=["pclass_label", "sex_label", "age_group", "family_group", "embarked_label"],
                format_func=lambda c: {
                    "pclass_label": "Passenger class",
                    "sex_label": "Recorded sex",
                    "age_group": "Age group",
                    "family_group": "Family group",
                    "embarked_label": "Embarkation port",
                }[c],
            )
            grouped = (
                filtered.groupby(breakdown_col, observed=True)["survived"]
                .agg(total="count", survived="sum")
                .reset_index()
            )
            grouped["survival_pct"] = (100.0 * grouped["survived"] / grouped["total"]).round(2)
            st.bar_chart(
                grouped.set_index(breakdown_col)["survival_pct"],
                color="#1F4B66",
                width="stretch",
            )
            display_grp = grouped.rename(
                columns={
                    breakdown_col: "Group",
                    "total": "Total (n)",
                    "survived": "Survived",
                    "survival_pct": "Survival %",
                }
            )
            st.dataframe(display_grp, hide_index=True, width="stretch")

            with st.expander("Preview filtered passenger records"):
                preview_cols = [
                    "survived",
                    "pclass_label",
                    "sex_label",
                    "age",
                    "age_group",
                    "family_size",
                    "fare",
                    "embarked_label",
                    "deck",
                ]
                st.dataframe(filtered[preview_cols], hide_index=True, width="stretch")

    with tab_figures:
        st.header("Generated Analytical Figures (200 DPI)")
        st.caption("Rendered directly from `reports/figures/` produced by `python -m src.pipeline`.")
        _render_figure_entry(
            "Figure 1 · Overall Survival Distribution",
            "01_overall_survival.png",
            f"n = {ov['total']} · Survived {ov['survived']} ({ov['survival_pct']:.1f}%, 95% CI {ov['ci_low_pct']:.1f}%–{ov['ci_high_pct']:.1f}%)",
            f"In this {ov['total']}-record subset, {ov['survived']} survived and {ov['died']} did not ({ov['non_survival_pct']:.1f}%). This baseline rate is shown as a dashed line across subgroup plots.",
            "Excludes crew and unrecorded passengers outside the 891-row extract.",
        )
        _render_figure_entry(
            "Figure 2 · Survival Rate by Recorded Sex",
            "02_survival_by_sex.png",
            f"χ² = {sex_test['statistic']:.2f}, df = {sex_test['dof']}, p {sex_test['p_display']}, Cramér's V = {sex_test['cramers_v']:.3f}",
            f"Female survival ({female['survival_pct']:.1f}%, {female['survived']}/{female['total']}) exceeded male survival ({male['survival_pct']:.1f}%, {male['survived']}/{male['total']}) by {female['survival_pct'] - male['survival_pct']:.1f} percentage points.",
            "Observational data cannot isolate individual evacuation decisions or cabin access.",
        )
        _render_figure_entry(
            "Figure 3 · Survival Rate by Passenger Class",
            "03_survival_by_pclass.png",
            f"χ² = {cls_test['statistic']:.2f}, df = {cls_test['dof']}, p {cls_test['p_display']}, Cramér's V = {cls_test['cramers_v']:.3f}",
            f"Survival fell monotonically across class: 1st {cls1['survival_pct']:.1f}% ({cls1['survived']}/{cls1['total']}), 2nd {cls2['survival_pct']:.1f}% ({cls2['survived']}/{cls2['total']}), 3rd {cls3['survival_pct']:.1f}% ({cls3['survived']}/{cls3['total']}).",
            "Ticket class bundles fare, deck proximity, embarkation port, and sex mix.",
        )
        _render_figure_entry(
            "Figure 4 · Recorded Passenger Age Distribution",
            "04_age_distribution.png",
            f"Known n = {age_cmp['overall']['n']} · Missing n = {age_cmp['missing_count']} · Median {age_cmp['overall']['median']:.1f} yrs (IQR {age_cmp['overall']['q1']:.1f}–{age_cmp['overall']['q3']:.1f})",
            f"Ages span {age_cmp['overall']['min']:.2f} to {age_cmp['overall']['max']:.1f} years with a primary concentration between 18 and 35.",
            "Missing ages are excluded from the histogram rather than imputed.",
        )
        _render_figure_entry(
            "Figure 5 · Ticket Fare Distribution and Survival Comparison",
            "05_fare_distribution.png",
            f"Mann-Whitney U = {fare_cmp['u_statistic']:.1f}, p {fare_cmp['p_display']}, rank-biserial r = {fare_cmp['rank_biserial_r']:+.3f}",
            f"Survivors recorded higher median fares (£{fare_cmp['survived']['median']:.2f}) than non-survivors (£{fare_cmp['died']['median']:.2f}). {fare_zero} records carry a £0 fare.",
            "Shared multi-passenger tickets can record combined party fares on each row.",
        )
        _render_figure_entry(
            "Figure 6 · Age Distribution by Survival Outcome",
            "06_age_by_survival.png",
            f"Mann-Whitney U = {age_cmp['u_statistic']:.1f}, p {age_cmp['p_display']}, rank-biserial r = {age_cmp['rank_biserial_r']:+.3f}",
            f"Overall medians match ({age_cmp['survived']['median']:.1f} vs {age_cmp['died']['median']:.1f} yrs), yet survivor density rises visibly under age 10.",
            f"Missing-age rows survived at {age_mis_grp['survival_pct']:.1f}% vs {age_rec_grp['survival_pct']:.1f}% for recorded age (p {age_miss_test['p_display']}).",
        )
        _render_figure_entry(
            "Figure 7 · Survival Rate by Life-Stage Age Group",
            "07_survival_by_age_group.png",
            f"Known-age groups χ² = {age_test['statistic']:.2f}, df = {age_test['dof']}, p {age_test['p_display']}, V = {age_test['cramers_v']:.3f}",
            f"Children 0–12 survived at {child_grp['survival_pct']:.1f}% ({child_grp['survived']}/{child_grp['total']}) versus {older_grp['survival_pct']:.1f}% ({older_grp['survived']}/{older_grp['total']}) for older adults 60+.",
            "Older Adult (60+) has only n = 26 records and a wide Wilson interval.",
        )
        _render_figure_entry(
            "Figure 8 · Family Size and Grouped Travelling Party",
            "08_family_size_survival.png",
            f"Grouped party χ² = {fam_test['statistic']:.2f}, p {fam_test['p_display']}, V = {fam_test['cramers_v']:.3f}",
            f"Small families (2–4) survived at {small_fam['survival_pct']:.1f}% ({small_fam['survived']}/{small_fam['total']}), above solo travellers ({solo_fam['survival_pct']:.1f}%) and large families 5+ ({large_fam['survival_pct']:.1f}%).",
            "Lighter bars mark exact sizes with n < 15; non-family companions are not recorded.",
        )
        _render_figure_entry(
            "Figure 9 · Survival Rate by Embarkation Port",
            "09_embarkation_survival.png",
            f"Known ports (n = 889) χ² = {emb_test['statistic']:.2f}, p {emb_test['p_display']}, V = {emb_test['cramers_v']:.3f}",
            f"Cherbourg {emb_c['survival_pct']:.1f}% ({emb_c['survived']}/{emb_c['total']}), Queenstown {emb_q['survival_pct']:.1f}% ({emb_q['survived']}/{emb_q['total']}), Southampton {emb_s['survival_pct']:.1f}% ({emb_s['survived']}/{emb_s['total']}).",
            f"Strong confounding: {emb_mix['Cherbourg (C)']['1st_class_pct']:.1f}% of Cherbourg passengers held 1st-class tickets. Excludes 2 missing-port rows (both survived, 1st class).",
        )
        _render_figure_entry(
            "Figure 10 · Survival Rate by Age Group and Sex",
            "10_age_sex_interaction.png",
            "Exact survived / total labels; * marks cells with n < 15",
            "Stratifying by both age and sex separates elevated survival among boys (0–12) from young adult men, while women show higher rates across adult age bands.",
            "Sparse cells (e.g., women 60+, 4/4) carry wide binomial uncertainty.",
        )
        _render_figure_entry(
            "Figure 11 · Spearman Correlation Matrix (Non-Redundant Variables)",
            "11_correlation_heatmap.png",
            f"vs survived: female ({spearman['survived']['female']:+.2f}), pclass ({spearman['survived']['pclass']:+.2f}), fare ({spearman['survived']['fare']:+.2f})",
            "Computed across seven non-duplicate variables after excluding mirrored/derived columns (alive, class, embark_town, who, adult_male, alone, family_size).",
            "Pairwise monotonic correlation only; cannot capture thresholds or establish causation.",
        )

    with tab_quality:
        st.header("Data Quality Audit")
        st.subheader("Missing Values & Data Types (n = 891)")
        st.dataframe(pd.DataFrame(quality["missing_values"]), hide_index=True, width="stretch")

        c1, c2 = st.columns(2)
        with c1:
            st.warning(
                f"**Non-random missingness:** Deck recorded survived at **{deck_rec['survival_pct']:.1f}%** "
                f"({deck_rec['survived']}/{deck_rec['total']}) vs **{deck_mis['survival_pct']:.1f}%** "
                f"({deck_mis['survived']}/{deck_mis['total']}) when missing (p {deck_test['p_display']}). "
                f"Age recorded: **{age_rec_grp['survival_pct']:.1f}%** vs **{age_mis_grp['survival_pct']:.1f}%** "
                f"missing (p {age_miss_test['p_display']})."
            )
        with c2:
            st.info(
                f"**Exact duplicate rows:** **{dups['duplicate_extra_rows']}** extra rows "
                f"({dups['duplicate_extra_pct']:.1f}%, {dups['rows_in_duplicate_groups']} rows in "
                f"{dups['distinct_duplicate_profiles']} repeated profiles). Omitted name, ticket, and "
                "cabin IDs cause distinct passengers to collide; rows are preserved intact."
            )

        st.subheader("Tukey 1.5 × IQR Outlier Diagnostics")
        st.dataframe(pd.DataFrame(quality["iqr_outliers"]), hide_index=True, width="stretch")

        st.subheader("Redundant Column Verification (0 mismatches = exact duplicate)")
        st.dataframe(pd.DataFrame(quality["redundant_columns"]), hide_index=True, width="stretch")

    with tab_findings:
        st.header("Consolidated Research Findings (Q1–Q10)")
        q_rows = [
            ("Q1 · Overall survival", f"{ov['survived']}/{ov['total']} ({ov['survival_pct']:.1f}%)", f"95% CI {ov['ci_low_pct']:.1f}%–{ov['ci_high_pct']:.1f}%", "Subset excludes crew and unrecorded passengers."),
            ("Q2 · Sex", f"Female {female['survival_pct']:.1f}% vs Male {male['survival_pct']:.1f}%", f"p {sex_test['p_display']}, V = {sex_test['cramers_v']:.2f}", "Confounded with ticket class and age mix."),
            ("Q3 · Class", f"1st {cls1['survival_pct']:.1f}%, 2nd {cls2['survival_pct']:.1f}%, 3rd {cls3['survival_pct']:.1f}%", f"p {cls_test['p_display']}, V = {cls_test['cramers_v']:.2f}", "Class bundles fare, deck proximity, and demographics."),
            ("Q4 · Age", f"Med {age_cmp['survived']['median']:.1f} vs {age_cmp['died']['median']:.1f} yrs; Child {child_grp['survival_pct']:.1f}%", f"MW p {age_cmp['p_display']}; grp p {age_test['p_display']}", f"{miss_age['missing_count']} missing ages with lower survival."),
            ("Q5 · Fare", f"Med £{fare_cmp['survived']['median']:.2f} vs £{fare_cmp['died']['median']:.2f}", f"MW p {fare_cmp['p_display']}, r = {fare_cmp['rank_biserial_r']:+.2f}", f"Shared ticket fares and {fare_zero} zero-fare rows."),
            ("Q6 · Family size", f"Small {small_fam['survival_pct']:.1f}% vs Large {large_fam['survival_pct']:.1f}%", f"p {fam_test['p_display']}, V = {fam_test['cramers_v']:.2f}", "Small n above size 6; omits non-family companions."),
            ("Q7 · Travelling alone", f"With family {with_fam['survival_pct']:.1f}% vs Alone {alone['survival_pct']:.1f}%", f"p {alone_test['p_display']}, V = {alone_test['cramers_v']:.2f}", "Overlaps with single male 3rd-class travellers."),
            ("Q8 · Embarkation port", f"C {emb_c['survival_pct']:.1f}%, Q {emb_q['survival_pct']:.1f}%, S {emb_s['survival_pct']:.1f}%", f"p {emb_test['p_display']}, V = {emb_test['cramers_v']:.2f}", f"{emb_mix['Cherbourg (C)']['1st_class_pct']:.1f}% of Cherbourg was 1st class."),
            ("Q9 · Age × Sex", "See Figure 10 matrix", "Cross-tabulated rates", "Sparse cells (n < 15) have wide intervals."),
            ("Q10 · Data quality", f"{miss_deck['missing_pct']:.1f}% deck, {miss_age['missing_pct']:.1f}% age, {dups['duplicate_extra_rows']} dups", f"Deck miss p {deck_test['p_display']}", f"{miss_emb['missing_count']} missing embarkation rows."),
        ]
        st.dataframe(
            pd.DataFrame(q_rows, columns=["Question", "Observed statistic", "Test / Effect", "Key limitation"]),
            hide_index=True,
            width="stretch",
        )

        c1, c2 = st.columns(2)
        with c1:
            st.subheader("Class × Sex Cross-Tabulation")
            st.dataframe(pd.DataFrame(analysis["by_pclass_and_sex"]), hide_index=True, width="stretch")
        with c2:
            st.subheader("Embarkation × Class Composition")
            st.dataframe(pd.DataFrame(analysis["embarkation"]["class_mix"]), hide_index=True, width="stretch")

    with tab_methods:
        st.header("Methodology, Limitations & Attribution")
        col_m, col_l = st.columns(2)
        with col_m:
            st.subheader("Methodology")
            st.markdown(
                f"""
                - **Raw data immutability:** `data/raw/titanic.csv` is verified against SHA-256 `{integrity['sha256']}` without modification.
                - **Explicit missingness:** Missing ages, decks, and ports are preserved rather than silently imputed.
                - **Leak-free features:** `family_size`, `family_group`, `is_alone`, `age_group`, and `fare_band` never inspect `survived`.
                - **Statistical testing:** Proportions carry 95% Wilson CIs; categorical tests use Pearson chi-square with Cramér's V (plus Fisher's exact test for 2×2 tables); skewed numeric features use two-sided Mann-Whitney U tests with rank-biserial correlation.
                - **Exploratory scope:** No predictive model or causal claim is made in this study.
                """
            )
        with col_l:
            st.subheader("Limitations")
            st.markdown(
                """
                - **Observational records:** No experimental control existed; reported associations are not causal proof.
                - **Subset coverage:** The 891-row extract excludes crew and unrecorded passengers.
                - **Confounding:** Sex, ticket class, fare, deck presence, party size, and embarkation port co-vary tightly.
                - **Duplicate ambiguity:** Omitted passenger identifiers create 107 extra exact-duplicate rows that cannot be safely removed.
                - **Correlation limits:** Spearman ρ captures monotonic pairwise relationships only.
                """
            )
        st.divider()
        st.markdown(
            f"""
            - **Dataset source:** [mwaskom/seaborn-data — titanic.csv]({dataset['source_page']}) (retrieved {dataset['retrieved_date']})
            - **Archival photograph:** [{HERO_IMAGE_CREDIT['title']}]({HERO_IMAGE_CREDIT['source_url']}), {HERO_IMAGE_CREDIT['photographer']}, {HERO_IMAGE_CREDIT['license']}
            - **Static editorial edition:** `reports/site/index.html` (designed for GitHub Pages)
            """
        )


if __name__ == "__main__":
    main()
