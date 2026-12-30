"""Generate the static editorial research website from data/processed/summary.json."""

from __future__ import annotations

import html
import json
import re
from pathlib import Path
from typing import Any

from src.config import SITE_DIR, SUMMARY_JSON_PATH


def _esc(value: Any) -> str:
    return html.escape(str(value), quote=True)


def _format_inline_code(text: Any) -> str:
    """Escape text safely and turn backtick-wrapped identifiers into <code> tags."""
    escaped = _esc(text)
    return re.sub(r"`([^`]+)`", r"<code>\1</code>", escaped)


def _find_group(groups: list[dict[str, Any]], label: str) -> dict[str, Any]:
    for row in groups:
        if row["group"] == label:
            return row
    raise KeyError(f"Group '{label}' not found in summary data.")


def _find_missing(missing_rows: list[dict[str, Any]], col: str) -> dict[str, Any]:
    for row in missing_rows:
        if row["column"] == col:
            return row
    raise KeyError(f"Missing-value entry for '{col}' not found.")


def _find_outlier(outliers: list[dict[str, Any]], col: str) -> dict[str, Any]:
    for row in outliers:
        if row["column"] == col:
            return row
    raise KeyError(f"Outlier entry for '{col}' not found.")


def _fmt_pct(val: float | int) -> str:
    return f"{float(val):.1f}%"


def _fmt_ci(row: dict[str, Any]) -> str:
    return f"{row['ci_low_pct']:.1f}%–{row['ci_high_pct']:.1f}%"


def _render_figure_plate(
    *,
    plate_id: str,
    tag: str,
    title: str,
    img_filename: str,
    img_alt: str,
    caption_short: str,
    stats_pairs: list[tuple[str, str]],
    body_paragraphs: list[str],
    caveat: str,
    reversed_layout: bool = False,
) -> str:
    src = f"assets/images/figures/{img_filename}"
    rev_cls = " is-reversed" if reversed_layout else ""
    stats_html = "\n".join(
        f"<div><dt>{_esc(k)}</dt><dd>{_esc(v)}</dd></div>" for k, v in stats_pairs
    )
    paras_html = "\n".join(f"<p>{_esc(p)}</p>" for p in body_paragraphs)
    return f"""
      <article id="{_esc(plate_id)}" class="figure-plate{rev_cls}">
        <figure class="figure-media">
          <button
            type="button"
            class="figure-trigger"
            data-lightbox-src="{_esc(src)}"
            data-lightbox-alt="{_esc(img_alt)}"
            data-lightbox-title="{_esc(title)}"
            data-lightbox-caption="{_esc(caption_short)}"
            aria-label="Enlarge figure: {_esc(title)}"
          >
            <img src="{_esc(src)}" alt="{_esc(img_alt)}" loading="lazy" decoding="async" />
          </button>
          <figcaption class="figure-caption-bar">
            <span>{_esc(caption_short)}</span>
            <button
              type="button"
              class="zoom-hint"
              data-lightbox-src="{_esc(src)}"
              data-lightbox-alt="{_esc(img_alt)}"
              data-lightbox-title="{_esc(title)}"
              data-lightbox-caption="{_esc(caption_short)}"
            >Inspect full size</button>
          </figcaption>
        </figure>
        <div class="figure-copy">
          <p class="figure-tag">{_esc(tag)}</p>
          <h3>{_esc(title)}</h3>
          <dl class="stat-pair">
            {stats_html}
          </dl>
          {paras_html}
          <p class="caveat-line">{_esc(caveat)}</p>
        </div>
      </article>"""


def render_html(summary: dict[str, Any]) -> str:
    """Render the full semantic HTML5 report purely from computed summary statistics."""
    dataset = summary["dataset"]
    integrity = dataset["integrity"]
    quality = summary["quality"]
    analysis = summary["analysis"]
    hero_img = summary["hero_image"]

    ov = analysis["overall"]
    sex_groups = analysis["by_sex"]["groups"]
    sex_test = analysis["by_sex"]["test"]
    female = _find_group(sex_groups, "Female")
    male = _find_group(sex_groups, "Male")

    cls_groups = analysis["by_pclass"]["groups"]
    cls_test = analysis["by_pclass"]["test"]
    cls1 = _find_group(cls_groups, "1st Class")
    cls2 = _find_group(cls_groups, "2nd Class")
    cls3 = _find_group(cls_groups, "3rd Class")

    age_cmp = analysis["age"]["comparison"]
    age_groups = analysis["age"]["by_group"]
    age_test = analysis["age"]["known_age_group_test"]
    age_miss_surv = analysis["age"]["missingness_survival"]
    age_miss_test = analysis["age"]["missingness_test"]
    child_grp = _find_group(age_groups, "Child (0–12)")
    older_grp = _find_group(age_groups, "Older Adult (60+)")
    age_rec_grp = _find_group(age_miss_surv, "Recorded age")
    age_mis_grp = _find_group(age_miss_surv, "Missing age")

    fare_cmp = analysis["fare"]["comparison"]
    fare_zero = analysis["fare"]["zero_fare_count"]
    fare_zero_surv = analysis["fare"]["zero_fare_survived"]
    fare_bands = analysis["fare"]["by_band"]
    fare_hi_band = _find_group(fare_bands, ">£80")
    fare_lo_band = _find_group(fare_bands, ">£0–£10")

    fam_groups = analysis["family_size"]["grouped"]
    fam_test = analysis["family_size"]["test"]
    solo_fam = _find_group(fam_groups, "Solo (1)")
    small_fam = _find_group(fam_groups, "Small (2–4)")
    large_fam = _find_group(fam_groups, "Large (5+)")

    alone_groups = analysis["travel_alone"]["groups"]
    alone_test = analysis["travel_alone"]["test"]
    with_fam = _find_group(alone_groups, "With family")
    alone = _find_group(alone_groups, "Travelling alone")

    emb_groups = analysis["embarkation"]["groups"]
    emb_test = analysis["embarkation"]["known_port_test"]
    emb_c = _find_group(emb_groups, "Cherbourg (C)")
    emb_q = _find_group(emb_groups, "Queenstown (Q)")
    emb_s = _find_group(emb_groups, "Southampton (S)")
    emb_mix = {row["port"]: row for row in analysis["embarkation"]["class_mix"]}

    deck_miss_surv = analysis["deck_missingness_survival"]["groups"]
    deck_miss_test = analysis["deck_missingness_survival"]["test"]
    deck_rec = _find_group(deck_miss_surv, "Deck recorded")
    deck_mis = _find_group(deck_miss_surv, "Deck missing")

    missing_rows = quality["missing_values"]
    miss_deck = _find_missing(missing_rows, "deck")
    miss_age = _find_missing(missing_rows, "age")
    miss_emb = _find_missing(missing_rows, "embarked")
    dups = quality["duplicates"]
    fare_out = _find_outlier(quality["iqr_outliers"], "fare")
    age_out = _find_outlier(quality["iqr_outliers"], "age")

    age_sex_rows = analysis["age_sex_interaction"]
    pclass_sex_rows = analysis["by_pclass_and_sex"]
    corr = analysis["correlations"]
    spearman = corr["spearman"]

    sha_short = integrity["sha256"][:16]
    sha_full = integrity["sha256"]

    # Missing-value table rows
    missing_table_rows = []
    for row in missing_rows:
        width = min(100.0, float(row["missing_pct"]))
        missing_table_rows.append(
            f"""<tr>
              <th scope="row"><code>{_esc(row['column'])}</code></th>
              <td><code>{_esc(row['dtype'])}</code></td>
              <td class="num">{row['present_count']}</td>
              <td class="num">{row['missing_count']}</td>
              <td class="num">{row['missing_pct']:.2f}%</td>
              <td class="bar-cell">
                <div class="mini-bar" aria-hidden="true">
                  <div class="mini-bar-track"><div class="mini-bar-fill{' is-ok' if row['missing_count'] == 0 else ''}" style="width:{width:.1f}%"></div></div>
                </div>
              </td>
            </tr>"""
        )
    missing_table_html = "\n".join(missing_table_rows)

    # Outlier table rows
    outlier_table_rows = []
    for row in quality["iqr_outliers"]:
        outlier_table_rows.append(
            f"""<tr>
              <th scope="row"><code>{_esc(row['column'])}</code></th>
              <td class="num">{row['n']}</td>
              <td class="num">{row['min']:.2f}</td>
              <td class="num">{row['q1']:.2f}</td>
              <td class="num">{row['median']:.2f}</td>
              <td class="num">{row['q3']:.2f}</td>
              <td class="num">{row['max']:.2f}</td>
              <td class="num">{row['upper_fence']:.2f}</td>
              <td class="num">{row['outliers_total']} ({row['outliers_pct']:.1f}%)</td>
            </tr>"""
        )
    outlier_table_html = "\n".join(outlier_table_rows)

    # Redundant columns rows
    redundant_rows_html = "\n".join(
        f"""<tr>
          <th scope="row"><code>{_esc(item['column'])}</code></th>
          <td class="num">{item['mismatches']}</td>
          <td>{_format_inline_code(item['note'])}</td>
        </tr>"""
        for item in quality["redundant_columns"]
    )

    # Embarkation class mix rows
    mix_rows_html = "\n".join(
        f"""<tr>
          <th scope="row">{_esc(row['port'])}</th>
          <td class="num">{row['total']}</td>
          <td class="num">{row['1st_class_count']} ({row['1st_class_pct']:.1f}%)</td>
          <td class="num">{row['2nd_class_count']} ({row['2nd_class_pct']:.1f}%)</td>
          <td class="num">{row['3rd_class_count']} ({row['3rd_class_pct']:.1f}%)</td>
        </tr>"""
        for row in analysis["embarkation"]["class_mix"]
    )

    # Class x Sex cross-tab rows
    pclass_sex_html = "\n".join(
        f"""<tr>
          <th scope="row">{_esc(row['pclass'])}</th>
          <td>{_esc(row['sex'])}</td>
          <td class="num">{row['survived']} / {row['total']}</td>
          <td class="num">{row['survival_pct']:.1f}%</td>
          <td class="num">{_fmt_ci(row)}</td>
        </tr>"""
        for row in pclass_sex_rows
    )

    # Age x Sex highlight lookup
    child_f = next(r for r in age_sex_rows if r["age_group"] == "Child (0–12)" and r["sex"] == "Female")
    child_m = next(r for r in age_sex_rows if r["age_group"] == "Child (0–12)" and r["sex"] == "Male")
    ya_m = next(r for r in age_sex_rows if r["age_group"] == "Young Adult (18–35)" and r["sex"] == "Male")
    ya_f = next(r for r in age_sex_rows if r["age_group"] == "Young Adult (18–35)" and r["sex"] == "Female")

    # Correlation table top associations with survived
    corr_summary_items = [
        ("female", spearman["survived"]["female"]),
        ("pclass", spearman["survived"]["pclass"]),
        ("fare", spearman["survived"]["fare"]),
        ("parch", spearman["survived"]["parch"]),
        ("age", spearman["survived"]["age"]),
        ("sibsp", spearman["survived"]["sibsp"]),
    ]
    corr_text = ", ".join(f"{name} (ρ = {val:+.2f})" for name, val in corr_summary_items)

    # Figure plates
    plate_01 = _render_figure_plate(
        plate_id="q1-overall",
        tag="Q1 · Baseline Outcome",
        title="Overall Survival Distribution",
        img_filename="01_overall_survival.png",
        img_alt=(
            f"Horizontal bar chart showing {ov['died']} passengers ({ov['non_survival_pct']:.1f}%) "
            f"did not survive and {ov['survived']} passengers ({ov['survival_pct']:.1f}%) survived "
            f"out of {ov['total']} records."
        ),
        caption_short=f"Figure 1 · n = {ov['total']} records; 95% Wilson CI: {_fmt_ci(ov)}",
        stats_pairs=[
            ("Survived", f"{ov['survived']} / {ov['total']} ({_fmt_pct(ov['survival_pct'])})"),
            ("Did not survive", f"{ov['died']} / {ov['total']} ({_fmt_pct(ov['non_survival_pct'])})"),
        ],
        body_paragraphs=[
            (
                f"In this {ov['total']}-record subset, {ov['survived']} passengers survived "
                f"({ov['survival_pct']:.1f}%, 95% Wilson CI {_fmt_ci(ov)}) and {ov['died']} did not "
                f"({ov['non_survival_pct']:.1f}%). That baseline proportion serves as the reference line "
                "across every subsequent subgroup comparison."
            ),
            (
                "Note that this table does not cover everyone aboard the RMS Titanic: it excludes crew "
                "and unrecorded passengers outside the 891-row seaborn-data extract."
            ),
        ],
        caveat="Every percentage in this publication reports its exact numerator and denominator rather than assuming a complete ship manifest.",
    )

    plate_02 = _render_figure_plate(
        plate_id="q2-sex",
        tag="Q2 · Recorded Sex",
        title="Survival Rate by Sex",
        img_filename="02_survival_by_sex.png",
        img_alt=(
            f"Bar chart with 95% Wilson confidence intervals showing female survival of "
            f"{female['survival_pct']:.1f}% ({female['survived']}/{female['total']}) versus male survival "
            f"of {male['survival_pct']:.1f}% ({male['survived']}/{male['total']})."
        ),
        caption_short=f"Figure 2 · χ² = {sex_test['statistic']:.1f}, p {sex_test['p_display']}, Cramér's V = {sex_test['cramers_v']:.2f}",
        stats_pairs=[
            ("Female", f"{female['survived']}/{female['total']} ({_fmt_pct(female['survival_pct'])})"),
            ("Male", f"{male['survived']}/{male['total']} ({_fmt_pct(male['survival_pct'])})"),
        ],
        body_paragraphs=[
            (
                f"Recorded sex exhibits the largest single-variable gap in this dataset: "
                f"{female['survival_pct']:.1f}% of female passengers survived compared with "
                f"{male['survival_pct']:.1f}% of male passengers, a difference of "
                f"{female['survival_pct'] - male['survival_pct']:.1f} percentage points."
            ),
            (
                f"A Pearson chi-square test rejects independence (χ² = {sex_test['statistic']:.2f}, "
                f"df = {sex_test['dof']}, p {sex_test['p_display']}, Cramér's V = {sex_test['cramers_v']:.3f}). "
                f"Fisher's exact test produces p {sex_test['fisher_p_display']}. "
                "Observed patterns align with documented evacuation priority, though this observational table "
                "cannot isolate individual crew decisions or cabin access."
            ),
        ],
        caveat="Sex strongly interacts with passenger class: third-class female survival differs sharply from first-class female survival.",
        reversed_layout=True,
    )

    plate_03 = _render_figure_plate(
        plate_id="q3-class",
        tag="Q3 · Ticket Class",
        title="Survival Rate by Passenger Class",
        img_filename="03_survival_by_pclass.png",
        img_alt=(
            f"Bar chart showing survival rates falling monotonically across passenger class: "
            f"1st Class {cls1['survival_pct']:.1f}% ({cls1['survived']}/{cls1['total']}), "
            f"2nd Class {cls2['survival_pct']:.1f}% ({cls2['survived']}/{cls2['total']}), "
            f"3rd Class {cls3['survival_pct']:.1f}% ({cls3['survived']}/{cls3['total']})."
        ),
        caption_short=f"Figure 3 · χ² = {cls_test['statistic']:.1f}, p {cls_test['p_display']}, Cramér's V = {cls_test['cramers_v']:.2f}",
        stats_pairs=[
            ("1st vs 3rd gap", f"{cls1['survival_pct'] - cls3['survival_pct']:.1f} pp"),
            ("2nd Class", f"{cls2['survived']}/{cls2['total']} ({_fmt_pct(cls2['survival_pct'])})"),
        ],
        body_paragraphs=[
            (
                f"Survival declined steadily across recorded ticket class: {cls1['survival_pct']:.1f}% in "
                f"1st class ({cls1['survived']}/{cls1['total']}), {cls2['survival_pct']:.1f}% in 2nd class "
                f"({cls2['survived']}/{cls2['total']}), and {cls3['survival_pct']:.1f}% in 3rd class "
                f"({cls3['survived']}/{cls3['total']})."
            ),
            (
                f"Chi-square analysis shows strong association (χ² = {cls_test['statistic']:.2f}, "
                f"df = {cls_test['dof']}, p {cls_test['p_display']}, Cramér's V = {cls_test['cramers_v']:.3f}). "
                "Because class proxies fare, deck location, embarkation port, and sex mix simultaneously, "
                "it should not be read as an isolated causal factor."
            ),
        ],
        caveat="Third-class passengers also formed the largest share of records (n = " + str(cls3["total"]) + "), pulling the ship-wide average downward.",
    )

    plate_04 = _render_figure_plate(
        plate_id="q4-age-dist",
        tag="Q4a · Distribution",
        title="Recorded Passenger Age Distribution",
        img_filename="04_age_distribution.png",
        img_alt=(
            f"Histogram of recorded passenger ages (n = {age_cmp['overall']['n']}) with median "
            f"{age_cmp['overall']['median']:.1f} years and mean {age_cmp['overall']['mean']:.1f} years."
        ),
        caption_short=f"Figure 4 · Known age n = {age_cmp['overall']['n']}; missing n = {age_cmp['missing_count']}",
        stats_pairs=[
            ("Median / Mean", f"{age_cmp['overall']['median']:.1f} / {age_cmp['overall']['mean']:.1f} yrs"),
            ("IQR (Q1–Q3)", f"{age_cmp['overall']['q1']:.1f}–{age_cmp['overall']['q3']:.1f} yrs"),
        ],
        body_paragraphs=[
            (
                f"Recorded ages span {age_cmp['overall']['min']:.2f} to {age_cmp['overall']['max']:.1f} years "
                f"(mean {age_cmp['overall']['mean']:.1f}, median {age_cmp['overall']['median']:.1f}, "
                f"SD {age_cmp['overall']['std']:.1f}). The distribution concentrates among young adults "
                "between 18 and 35, with a smaller infant and child mode below age 10."
            ),
            (
                f"Crucially, {age_cmp['missing_count']} of {ov['total']} records "
                f"({miss_age['missing_pct']:.1f}%) have no recorded age and are omitted from this histogram "
                "rather than filled with a fabricated median."
            ),
        ],
        caveat="Fractional ages below 1.0 represent infants recorded in months; older ages show slight integer rounding in historical records.",
    )

    plate_05 = _render_figure_plate(
        plate_id="q5-fare",
        tag="Q5 · Ticket Fare",
        title="Fare Distribution and Survival Comparison",
        img_filename="05_fare_distribution.png",
        img_alt=(
            f"Two-panel figure with a right-skewed fare histogram (median £{fare_cmp['overall']['median']:.2f}, "
            f"mean £{fare_cmp['overall']['mean']:.2f}) and symlog boxplot comparing survivors (median "
            f"£{fare_cmp['survived']['median']:.2f}) with non-survivors (median £{fare_cmp['died']['median']:.2f})."
        ),
        caption_short=f"Figure 5 · Mann-Whitney p {fare_cmp['p_display']}, rank-biserial r = {fare_cmp['rank_biserial_r']:+.2f}",
        stats_pairs=[
            ("Survivor median fare", f"£{fare_cmp['survived']['median']:.2f} (IQR £{fare_cmp['survived']['iqr']:.2f})"),
            ("Non-survivor median", f"£{fare_cmp['died']['median']:.2f} (IQR £{fare_cmp['died']['iqr']:.2f})"),
        ],
        body_paragraphs=[
            (
                f"Ticket fares are heavily right-skewed (median £{fare_cmp['overall']['median']:.2f} vs "
                f"mean £{fare_cmp['overall']['mean']:.2f}, maximum £{fare_cmp['overall']['max']:.2f}), "
                f"producing {fare_out['outliers_total']} Tukey IQR outliers above £{fare_out['upper_fence']:.2f}. "
                f"Survivors recorded a higher median fare (£{fare_cmp['survived']['median']:.2f}) than "
                f"non-survivors (£{fare_cmp['died']['median']:.2f}); Mann-Whitney U = {fare_cmp['u_statistic']:.0f}, "
                f"p {fare_cmp['p_display']}, rank-biserial r = {fare_cmp['rank_biserial_r']:+.3f}."
            ),
            (
                f"By interpretable band, passengers paying over £80 survived at {fare_hi_band['survival_pct']:.1f}% "
                f"({fare_hi_band['survived']}/{fare_hi_band['total']}), compared with {fare_lo_band['survival_pct']:.1f}% "
                f"({fare_lo_band['survived']}/{fare_lo_band['total']}) in the >£0–£10 band. "
                f"Notably, {fare_zero} records list a £0 fare ({fare_zero_surv} survived), likely reflecting "
                "complimentary, staff, or transfer tickets rather than data corruption."
            ),
        ],
        caveat="In historical Titanic manifests, shared group tickets sometimes record the combined party fare on each row, inflating apparent per-person prices.",
        reversed_layout=True,
    )

    plate_06 = _render_figure_plate(
        plate_id="q4-age-survival",
        tag="Q4b · Continuous Comparison",
        title="Age Distribution by Survival Outcome",
        img_filename="06_age_by_survival.png",
        img_alt=(
            f"Kernel density and boxplot comparing recorded age for survivors (median {age_cmp['survived']['median']:.1f} yrs) "
            f"and non-survivors (median {age_cmp['died']['median']:.1f} yrs)."
        ),
        caption_short=f"Figure 6 · Known age n = {age_cmp['overall']['n']}; Mann-Whitney p {age_cmp['p_display']}",
        stats_pairs=[
            ("Survived median", f"{age_cmp['survived']['median']:.1f} yrs (n={age_cmp['survived']['n']})"),
            ("Did not survive", f"{age_cmp['died']['median']:.1f} yrs (n={age_cmp['died']['n']})"),
        ],
        body_paragraphs=[
            (
                f"Across all known-age records, overall median age is similar between outcomes: "
                f"{age_cmp['survived']['median']:.1f} years for survivors versus {age_cmp['died']['median']:.1f} "
                f"years for non-survivors. A two-sided Mann-Whitney U test gives U = {age_cmp['u_statistic']:.0f}, "
                f"p {age_cmp['p_display']}, rank-biserial r = {age_cmp['rank_biserial_r']:+.3f}."
            ),
            (
                "Summary medians mask a clear shape difference in the left tail: the survivor density rises "
                "noticeably among young children (under age 10), while the non-survivor density peaks sharply "
                "across young adult ages (roughly 20–30)."
            ),
        ],
        caveat=f"Missing-age records ({age_mis_grp['total']} rows) survived at {age_mis_grp['survival_pct']:.1f}% versus {age_rec_grp['survival_pct']:.1f}% for known-age rows (p {age_miss_test['p_display']}), confirming non-random missingness.",
    )

    plate_07 = _render_figure_plate(
        plate_id="q4-age-groups",
        tag="Q4c · Life Stages",
        title="Survival Rate by Age Group",
        img_filename="07_survival_by_age_group.png",
        img_alt=(
            f"Bar chart showing survival rates across five known age bands plus an explicit Missing age bar, "
            f"led by Child (0–12) at {child_grp['survival_pct']:.1f}% and lowest among Older Adult (60+) at "
            f"{older_grp['survival_pct']:.1f}% and Missing age at {age_mis_grp['survival_pct']:.1f}%."
        ),
        caption_short=f"Figure 7 · Known-age groups χ² = {age_test['statistic']:.1f}, p {age_test['p_display']}, V = {age_test['cramers_v']:.2f}",
        stats_pairs=[
            ("Child (0–12)", f"{child_grp['survived']}/{child_grp['total']} ({_fmt_pct(child_grp['survival_pct'])})"),
            ("Older Adult (60+)", f"{older_grp['survived']}/{older_grp['total']} ({_fmt_pct(older_grp['survival_pct'])})"),
        ],
        body_paragraphs=[
            (
                f"Grouping known ages by life stage clarifies the non-linear pattern hidden by simple averages. "
                f"Children aged 0–12 survived at {child_grp['survival_pct']:.1f}% "
                f"({child_grp['survived']}/{child_grp['total']}), whereas older adults aged 60+ survived at "
                f"{older_grp['survival_pct']:.1f}% ({older_grp['survived']}/{older_grp['total']})."
            ),
            (
                f"On the five known-age categories alone, chi-square rejects equal rates "
                f"(χ² = {age_test['statistic']:.2f}, df = {age_test['dof']}, p {age_test['p_display']}, "
                f"Cramér's V = {age_test['cramers_v']:.3f}). Displaying the {age_mis_grp['total']} missing-age "
                f"rows separately ({age_mis_grp['survival_pct']:.1f}% survived) highlights how dropping them "
                "silently shifts overall survival estimates upward."
            ),
        ],
        caveat=f"Older Adult (60+) contains only n = {older_grp['total']} records (95% Wilson CI {_fmt_ci(older_grp)}), so small-sample uncertainty is wide.",
        reversed_layout=True,
    )

    plate_08 = _render_figure_plate(
        plate_id="q6-family",
        tag="Q6 & Q7 · Travelling Party",
        title="Family Size and Travelling Alone",
        img_filename="08_family_size_survival.png",
        img_alt=(
            f"Two-panel bar chart of survival by exact family size (1 to 11) and grouped party size: "
            f"Solo (1) {solo_fam['survival_pct']:.1f}%, Small (2–4) {small_fam['survival_pct']:.1f}%, "
            f"Large (5+) {large_fam['survival_pct']:.1f}%."
        ),
        caption_short=f"Figure 8 · Grouped party χ² = {fam_test['statistic']:.1f}, p {fam_test['p_display']}, V = {fam_test['cramers_v']:.2f}",
        stats_pairs=[
            ("With family vs alone", f"{_fmt_pct(with_fam['survival_pct'])} vs {_fmt_pct(alone['survival_pct'])}"),
            ("Small (2–4) vs Large (5+)", f"{_fmt_pct(small_fam['survival_pct'])} vs {_fmt_pct(large_fam['survival_pct'])}"),
        ],
        body_paragraphs=[
            (
                f"Engineering total party size as sibsp + parch + 1 reveals a pronounced inverted-U pattern. "
                f"Small families of 2–4 survived at {small_fam['survival_pct']:.1f}% "
                f"({small_fam['survived']}/{small_fam['total']}), ahead of both solo travellers "
                f"({solo_fam['survival_pct']:.1f}%, {solo_fam['survived']}/{solo_fam['total']}) and large "
                f"families of 5 or more ({large_fam['survival_pct']:.1f}%, {large_fam['survived']}/{large_fam['total']})."
            ),
            (
                f"Comparing solo travellers directly against everyone accompanied by at least one recorded "
                f"relative (Q7): {with_fam['survival_pct']:.1f}% survived with family versus "
                f"{alone['survival_pct']:.1f}% alone (χ² = {alone_test['statistic']:.2f}, p {alone_test['p_display']}, "
                f"Cramér's V = {alone_test['cramers_v']:.3f}). Exact sizes above 6 carry very small sample counts "
                "and should not be over-interpreted."
            ),
        ],
        caveat="Family size only counts siblings, spouses, parents, and children on board; servants, friends, and unmarried partners are not recorded.",
    )

    plate_09 = _render_figure_plate(
        plate_id="q8-embarkation",
        tag="Q8 · Departure Port",
        title="Survival Rate by Embarkation Port",
        img_filename="09_embarkation_survival.png",
        img_alt=(
            f"Bar chart showing survival rates by embarkation port: Cherbourg {emb_c['survival_pct']:.1f}%, "
            f"Queenstown {emb_q['survival_pct']:.1f}%, Southampton {emb_s['survival_pct']:.1f}%."
        ),
        caption_short=f"Figure 9 · Known ports χ² = {emb_test['statistic']:.1f}, p {emb_test['p_display']}, V = {emb_test['cramers_v']:.2f}",
        stats_pairs=[
            ("Cherbourg (C)", f"{emb_c['survived']}/{emb_c['total']} ({_fmt_pct(emb_c['survival_pct'])})"),
            ("Southampton (S)", f"{emb_s['survived']}/{emb_s['total']} ({_fmt_pct(emb_s['survival_pct'])})"),
        ],
        body_paragraphs=[
            (
                f"Raw survival rates differ noticeably across embarkation ports: Cherbourg at "
                f"{emb_c['survival_pct']:.1f}% ({emb_c['survived']}/{emb_c['total']}), Queenstown at "
                f"{emb_q['survival_pct']:.1f}% ({emb_q['survived']}/{emb_q['total']}), and Southampton at "
                f"{emb_s['survival_pct']:.1f}% ({emb_s['survived']}/{emb_s['total']}). "
                f"Excluding the {analysis['embarkation']['missing_embarked_count']} missing-port records "
                "(both survived, 1st class), chi-square yields p "
                f"{emb_test['p_display']} (V = {emb_test['cramers_v']:.3f})."
            ),
            (
                f"This gap is a textbook confounding example: {emb_mix['Cherbourg (C)']['1st_class_pct']:.1f}% "
                "of Cherbourg passengers held 1st-class tickets, compared with "
                f"{emb_mix['Southampton (S)']['1st_class_pct']:.1f}% at Southampton and "
                f"{emb_mix['Queenstown (Q)']['1st_class_pct']:.1f}% at Queenstown. Boarding port reflects "
                "passenger composition, not an intrinsic survival effect of the dock."
            ),
        ],
        caveat="See the port-by-class composition table directly below for the underlying socioeconomic mix.",
        reversed_layout=True,
    )

    plate_10 = _render_figure_plate(
        plate_id="q9-interaction",
        tag="Q9 · Joint Pattern",
        title="Age Group and Sex Interaction",
        img_filename="10_age_sex_interaction.png",
        img_alt=(
            "Heatmap matrix of survival rates cross-tabulated by life-stage age group and sex, "
            "showing higher survival for females across all adult bands and elevated survival for male children."
        ),
        caption_short="Figure 10 · Cell counts report exact survived / total; * marks n < 15",
        stats_pairs=[
            ("Male Child (0–12)", f"{child_m['survived']}/{child_m['total']} ({_fmt_pct(child_m['survival_pct'])})"),
            ("Male Young Adult", f"{ya_m['survived']}/{ya_m['total']} ({_fmt_pct(ya_m['survival_pct'])})"),
        ],
        body_paragraphs=[
            (
                "Cross-tabulating age group and sex clarifies why age alone looked muted in overall medians. "
                f"Among males, boys aged 0–12 survived at {child_m['survival_pct']:.1f}% "
                f"({child_m['survived']}/{child_m['total']}), more than three times the rate of young adult "
                f"men aged 18–35 ({ya_m['survival_pct']:.1f}%, {ya_m['survived']}/{ya_m['total']})."
            ),
            (
                f"Among females, survival exceeded 70% in young adulthood ({ya_f['survival_pct']:.1f}%, "
                f"{ya_f['survived']}/{ya_f['total']}) and stayed substantially higher than males in every "
                f"adult group. Notably, girls aged 0–12 survived at {child_f['survival_pct']:.1f}% "
                f"({child_f['survived']}/{child_f['total']}), slightly below adult women, reflecting the "
                "higher share of young girls travelling in 3rd-class family parties."
            ),
        ],
        caveat="Sparse cells (asterisked, n < 15) should be interpreted cautiously due to wide binomial intervals.",
    )

    plate_11 = _render_figure_plate(
        plate_id="q10-correlation",
        tag="Q10 · Variable Structure",
        title="Spearman Correlation Matrix (Non-Redundant Features)",
        img_filename="11_correlation_heatmap.png",
        img_alt=(
            "Lower-triangle Spearman correlation heatmap across seven non-redundant variables: "
            "survived, pclass, female, age, sibsp, parch, and fare."
        ),
        caption_short="Figure 11 · Spearman ρ; pairwise complete n (age n = 714, others n = 891)",
        stats_pairs=[
            ("Strongest vs survived", f"female ({spearman['survived']['female']:+.2f}), pclass ({spearman['survived']['pclass']:+.2f})"),
            ("Excluded duplicates", "6 mirrored + family_size"),
        ],
        body_paragraphs=[
            (
                f"Rank correlations with survival on the seven non-redundant core variables are: "
                f"{corr_text}. Spearman's ρ is preferred over Pearson's r here because pclass is ordinal "
                "and fare, sibsp, and parch are heavily skewed."
            ),
            (
                "To avoid inflating collinearity or visual clutter, mirrored and deterministically derived "
                "columns present in seaborn's raw CSV (alive, class, embark_town, who, adult_male, alone) "
                "and the exact linear sum family_size are excluded from the matrix."
            ),
        ],
        caveat="Correlation captures monotonic pairwise association only. It cannot detect non-linear thresholds (such as age < 12 or family size 2–4) or establish causation.",
        reversed_layout=True,
    )

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>The Titanic — A Data-Driven Investigation of Passenger Survival</title>
  <meta
    name="description"
    content="Exploratory data analysis of 891 Titanic passenger records examining survival across sex, ticket class, age, fare, family structure, embarkation port, and data quality limits."
  />
  <link rel="preconnect" href="https://fonts.googleapis.com" />
  <link rel="preconnect" href="https://fonts.gstatic.com" crossorigin />
  <link
    href="https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;500&family=IBM+Plex+Sans:wght@400;500;600&family=Newsreader:ital,opsz,wght@0,6..72,400;0,6..72,500;0,6..72,600;1,6..72,400&display=swap"
    rel="stylesheet"
  />
  <link rel="stylesheet" href="assets/css/styles.css" />
</head>
<body>
  <a class="skip-link" href="#main-content">Skip to main content</a>

  <header class="site-header">
    <div class="container header-inner">
      <a class="brand" href="#top">
        <span class="brand-mark" aria-hidden="true"></span>
        <span>DATA INVESTIGATION / 001</span>
      </a>
      <button
        type="button"
        class="nav-toggle"
        aria-expanded="false"
        aria-controls="primary-nav"
      >Menu</button>
      <nav id="primary-nav" class="primary-nav" aria-label="Primary sections">
        <ul class="nav-list">
          <li><a href="#overview">Overview</a></li>
          <li><a href="#data-quality">Data Quality</a></li>
          <li><a href="#demographics">Sex &amp; Class</a></li>
          <li><a href="#age-fare">Age &amp; Fare</a></li>
          <li><a href="#context">Family &amp; Port</a></li>
          <li><a href="#interactions">Interactions</a></li>
          <li><a href="#findings">Findings</a></li>
          <li><a href="#methodology">Methodology</a></li>
        </ul>
      </nav>
    </div>
  </header>

  <main id="main-content">
    <section id="top" class="hero" aria-labelledby="hero-title">
      <div class="container hero-grid">
        <div>
          <p class="hero-kicker">DATA INVESTIGATION / 001</p>
          <h1 id="hero-title">THE TITANIC</h1>
          <p class="hero-subtitle">A Data-Driven Investigation of Passenger Survival</p>
          <p class="hero-lead">
            An exploratory statistical study of {ov['total']} passenger records from the curated
            seaborn Titanic table, testing how demographic traits, ticket class, fare, family
            structure, embarkation port, and missing records relate to observed survival outcomes.
          </p>
          <div class="hero-actions">
            <a class="btn btn-primary" href="#findings">Read key findings</a>
            <a class="btn btn-secondary" href="#demographics">Explore charts</a>
          </div>
          <dl class="hero-meta">
            <div>
              <dt>Observations</dt>
              <dd>{ov['total']} rows · {quality['column_count']} raw cols</dd>
            </div>
            <div>
              <dt>Dataset SHA-256</dt>
              <dd title="{_esc(sha_full)}">{_esc(sha_short)}…</dd>
            </div>
            <div>
              <dt>Retrieved</dt>
              <dd>{_esc(dataset['retrieved_date'])}</dd>
            </div>
          </dl>
        </div>
        <figure class="hero-figure">
          <div class="hero-frame">
            <img
              src="{_esc(hero_img['local_path'])}"
              alt="Historical black-and-white photograph of RMS Titanic departing Southampton on April 10, 1912."
              width="{hero_img.get('width', 1400)}"
              height="{hero_img.get('height', 1030)}"
              fetchpriority="high"
            />
          </div>
          <figcaption>
            {_esc(hero_img['title'])}. Photograph by {_esc(hero_img['photographer'])},
            {_esc(hero_img['date'])}. {_esc(hero_img['license'])}.
            <a href="{_esc(hero_img['source_url'])}" target="_blank" rel="noopener noreferrer">Wikimedia Commons</a>.
          </figcaption>
        </figure>
      </div>
    </section>

    <aside class="ledger-strip" aria-label="Headline dataset statistics">
      <div class="container">
        <dl class="ledger-grid">
          <div class="ledger-item">
            <dt>Overall survival</dt>
            <dd>{ov['survival_pct']:.1f}%</dd>
            <span class="ledger-note">{ov['survived']} of {ov['total']} passengers (95% CI {_fmt_ci(ov)})</span>
          </div>
          <div class="ledger-item is-accent">
            <dt>Female vs male survival</dt>
            <dd>{female['survival_pct']:.1f}% / {male['survival_pct']:.1f}%</dd>
            <span class="ledger-note">{female['survival_pct'] - male['survival_pct']:.1f} percentage-point difference</span>
          </div>
          <div class="ledger-item">
            <dt>1st vs 3rd class survival</dt>
            <dd>{cls1['survival_pct']:.1f}% / {cls3['survival_pct']:.1f}%</dd>
            <span class="ledger-note">{cls1['survival_pct'] - cls3['survival_pct']:.1f} percentage-point difference</span>
          </div>
          <div class="ledger-item is-accent">
            <dt>Incomplete key fields</dt>
            <dd>{miss_deck['missing_pct']:.1f}% / {miss_age['missing_pct']:.1f}%</dd>
            <span class="ledger-note">Deck missing ({miss_deck['missing_count']}) · Age missing ({miss_age['missing_count']})</span>
          </div>
        </dl>
      </div>
    </aside>

    <section id="overview" class="band" aria-labelledby="overview-title">
      <div class="container prose-columns">
        <div>
          <p class="section-id">01 · Scope &amp; Purpose</p>
          <h2 id="overview-title" class="section-title">What This Investigation Examines</h2>
          <p>
            The sinking of the RMS <em>Titanic</em> in April 1912 left behind passenger lists that
            continue to serve as a standard benchmark for exploratory statistics. Because those
            records are observational and incomplete, careless summaries often turn correlation into
            storytelling. This report takes a narrower, verifiable stance: it documents what the
            891-row <code>seaborn-data</code> extract actually contains, quantifies group survival
            rates with exact denominators and uncertainty intervals, and states where missingness or
            confounding prevents firm conclusions.
          </p>
          <p>
            The analysis is strictly exploratory. No predictive classifier or machine-learning
            pipeline is trained here; the objective is accurate description, transparent data
            cleaning, and reproducible calculation backed by automated tests and a single generated
            summary file (<code>data/processed/summary.json</code>).
          </p>
          <p>
            All raw observations come verbatim from
            <a href="{_esc(dataset['source_page'])}" target="_blank" rel="noopener noreferrer">mwaskom/seaborn-data (titanic.csv)</a>,
            comprising {ov['total']} rows and {quality['column_count']} columns
            ({len(quality['numeric_columns'])} numeric, {len(quality['boolean_columns'])} boolean,
            and {len(quality['categorical_columns'])} categorical/text columns). The raw file is
            never edited in place; derived features are saved separately under
            <code>data/processed/titanic_enriched.csv</code>.
          </p>
        </div>
        <aside class="aside-ledger" aria-label="Research questions index">
          <h3>Ten Research Questions</h3>
          <ol class="question-index">
            <li><a href="#q1-overall">What proportion of passengers survived?</a></li>
            <li><a href="#q2-sex">Did survival differ by sex?</a></li>
            <li><a href="#q3-class">Did passenger class relate to survival?</a></li>
            <li><a href="#q4-age-dist">How did age relate to survival?</a></li>
            <li><a href="#q5-fare">How did fares differ by survival outcome?</a></li>
            <li><a href="#q6-family">Did family size relate to survival?</a></li>
            <li><a href="#q6-family">Did travelling alone relate to survival?</a></li>
            <li><a href="#q8-embarkation">Did embarkation port show differences?</a></li>
            <li><a href="#q9-interaction">How did age and sex patterns interact?</a></li>
            <li><a href="#data-quality">What data quality limitations affect interpretation?</a></li>
          </ol>
        </aside>
      </div>
    </section>

    <section id="data-quality" class="band band-alt" aria-labelledby="quality-title">
      <div class="container">
        <p class="section-id">02 · Data Quality Audit</p>
        <h2 id="quality-title" class="section-title">Missingness, Apparent Duplicates, and Redundant Columns</h2>
        <p class="section-lead">
          Three structural properties of seaborn's Titanic table shape every statistic below:
          missing cabin-deck and age entries, exact duplicate rows created when identifiers were
          dropped upstream, and six columns that mirror or deterministically repeat other columns.
        </p>

        <div class="table-wrap">
          <table class="data-table">
            <caption>Table 1 · Missing values and data types across all {quality['column_count']} raw columns (n = {ov['total']})</caption>
            <thead>
              <tr>
                <th scope="col">Column</th>
                <th scope="col">Type</th>
                <th scope="col" class="num">Present</th>
                <th scope="col" class="num">Missing</th>
                <th scope="col" class="num">Missing %</th>
                <th scope="col">Completeness gap</th>
              </tr>
            </thead>
            <tbody>
              {missing_table_html}
            </tbody>
          </table>
        </div>

        <div class="split-grid">
          <div class="note-box" style="margin-block:0;">
            <span class="note-label">Non-Random Missingness</span>
            <p>
              Missingness is informative rather than uniform. Passengers with a recorded deck survived
              at <strong>{deck_rec['survival_pct']:.1f}%</strong> ({deck_rec['survived']}/{deck_rec['total']}),
              versus <strong>{deck_mis['survival_pct']:.1f}%</strong> ({deck_mis['survived']}/{deck_mis['total']})
              when deck is absent (χ² = {deck_miss_test['statistic']:.1f}, p {deck_miss_test['p_display']}).
              Likewise, passengers with recorded age survived at <strong>{age_rec_grp['survival_pct']:.1f}%</strong>
              versus <strong>{age_mis_grp['survival_pct']:.1f}%</strong> when age is missing
              (p {age_miss_test['p_display']}). Only {miss_emb['missing_count']} rows lack embarkation port.
            </p>
          </div>
          <div class="note-box" style="margin-block:0;">
            <span class="note-label">Why {dups['duplicate_extra_rows']} Duplicate Rows Exist</span>
            <p>
              Exact full-row matching flags <strong>{dups['duplicate_extra_rows']}</strong> extra rows
              ({dups['duplicate_extra_pct']:.1f}% of the table, spanning {dups['rows_in_duplicate_groups']}
              total rows across {dups['distinct_duplicate_profiles']} repeated profiles). Because this
              extract removes passenger name, ticket number, and cabin code, distinct individuals with
              identical class, sex, fare, and missing fields collide. No rows are dropped automatically.
            </p>
          </div>
        </div>

        <div class="table-wrap" style="margin-top:2rem;">
          <table class="data-table">
            <caption>Table 2 · Tukey 1.5 × IQR outlier diagnostics for numeric variables</caption>
            <thead>
              <tr>
                <th scope="col">Column</th>
                <th scope="col" class="num">n</th>
                <th scope="col" class="num">Min</th>
                <th scope="col" class="num">Q1</th>
                <th scope="col" class="num">Median</th>
                <th scope="col" class="num">Q3</th>
                <th scope="col" class="num">Max</th>
                <th scope="col" class="num">Upper Fence</th>
                <th scope="col" class="num">Outliers</th>
              </tr>
            </thead>
            <tbody>
              {outlier_table_html}
            </tbody>
          </table>
        </div>

        <p style="font-size:0.93rem;color:var(--muted);">
          Note on numeric extremes: all {age_out['outliers_total']} age outliers sit in the upper tail
          above {age_out['upper_fence']:.1f} years (plausible older adults up to {age_out['max']:.0f}), and
          {fare_out['outliers_total']} fare outliers sit above £{fare_out['upper_fence']:.2f} (reflecting
          luxury suites and shared multi-passenger tickets rather than parsing errors).
        </p>

        <div class="table-wrap" style="margin-top:1.75rem;">
          <table class="data-table">
            <caption>Table 3 · Deterministic redundant columns verified programmatically (0 mismatches = exact duplicate)</caption>
            <thead>
              <tr>
                <th scope="col">Redundant column</th>
                <th scope="col" class="num">Mismatches</th>
                <th scope="col">Relationship to core columns</th>
              </tr>
            </thead>
            <tbody>
              {redundant_rows_html}
            </tbody>
          </table>
        </div>
      </div>
    </section>

    <section id="demographics" class="band" aria-labelledby="demographics-title">
      <div class="container">
        <p class="section-id">03 · Baseline, Sex &amp; Class</p>
        <h2 id="demographics-title" class="section-title">Overall Outcome and Primary Demographic Divides</h2>
        <p class="section-lead">
          Select any figure plate to open an enlarged view with keyboard navigation (arrow keys and Escape).
        </p>
        {plate_01}
        {plate_02}
        {plate_03}

        <div class="table-wrap" style="margin-top:1.25rem;">
          <table class="data-table">
            <caption>Table 4 · Survival rate cross-tabulated by passenger class and recorded sex</caption>
            <thead>
              <tr>
                <th scope="col">Passenger class</th>
                <th scope="col">Sex</th>
                <th scope="col" class="num">Survived / Total</th>
                <th scope="col" class="num">Survival %</th>
                <th scope="col" class="num">95% Wilson CI</th>
              </tr>
            </thead>
            <tbody>
              {pclass_sex_html}
            </tbody>
          </table>
        </div>
      </div>
    </section>

    <section id="age-fare" class="band band-alt" aria-labelledby="age-fare-title">
      <div class="container">
        <p class="section-id">04 · Age &amp; Ticket Price</p>
        <h2 id="age-fare-title" class="section-title">Life Stage, Skewed Fares, and Non-Parametric Tests</h2>
        <p class="section-lead">
          Because both fare and age deviate from symmetry, comparisons use medians, interquartile ranges,
          two-sided Mann-Whitney U tests, and explicit life-stage buckets rather than relying on means alone.
        </p>
        {plate_04}
        {plate_05}
        {plate_06}
        {plate_07}
      </div>
    </section>

    <section id="context" class="band" aria-labelledby="context-title">
      <div class="container">
        <p class="section-id">05 · Party Structure &amp; Port</p>
        <h2 id="context-title" class="section-title">Family Size, Solo Travel, and Embarkation Confounding</h2>
        <p class="section-lead">
          Derived party counts expose non-linear group differences, while departure-port comparisons show
          why unadjusted subgroup rates can mislead without checking class composition.
        </p>
        {plate_08}
        {plate_09}

        <div class="table-wrap" style="margin-top:1.25rem;">
          <table class="data-table">
            <caption>Table 5 · Passenger-class composition by embarkation port (n = {ov['total'] - miss_emb['missing_count']} with known port)</caption>
            <thead>
              <tr>
                <th scope="col">Embarkation port</th>
                <th scope="col" class="num">Total</th>
                <th scope="col" class="num">1st Class</th>
                <th scope="col" class="num">2nd Class</th>
                <th scope="col" class="num">3rd Class</th>
              </tr>
            </thead>
            <tbody>
              {mix_rows_html}
            </tbody>
          </table>
        </div>
      </div>
    </section>

    <section id="interactions" class="band band-alt" aria-labelledby="interactions-title">
      <div class="container">
        <p class="section-id">06 · Interactions &amp; Correlations</p>
        <h2 id="interactions-title" class="section-title">Joint Age–Sex Patterns and Variable Structure</h2>
        <p class="section-lead">
          Pairwise correlations are computed only after removing exact duplicate and linearly redundant
          columns so relationships are not double-counted.
        </p>
        {plate_10}
        {plate_11}
      </div>
    </section>

    <section id="findings" class="band" aria-labelledby="findings-title">
      <div class="container">
        <p class="section-id">07 · Synthesis</p>
        <h2 id="findings-title" class="section-title">Summary of Verified Findings (Q1–Q10)</h2>
        <p class="section-lead">
          Every figure below traces directly to <code>data/processed/summary.json</code> and
          <code>notebooks/01_titanic_exploratory_analysis.ipynb</code>. Associations are reported
          descriptively without implying causal mechanisms.
        </p>

        <div class="table-wrap">
          <table class="data-table">
            <caption>Table 6 · Consolidated answers, supporting statistics, test results, and caveats</caption>
            <thead>
              <tr>
                <th scope="col">Question</th>
                <th scope="col">Observed statistic</th>
                <th scope="col">Test / Effect</th>
                <th scope="col">Key limitation</th>
              </tr>
            </thead>
            <tbody>
              <tr>
                <th scope="row">Q1 · Overall survival</th>
                <td>{ov['survived']}/{ov['total']} ({ov['survival_pct']:.1f}%)</td>
                <td class="mono">95% CI {_fmt_ci(ov)}</td>
                <td>Subset excludes crew and unrecorded passengers.</td>
              </tr>
              <tr>
                <th scope="row">Q2 · Sex</th>
                <td>Female {female['survival_pct']:.1f}% vs Male {male['survival_pct']:.1f}%</td>
                <td class="mono">p {sex_test['p_display']}, V = {sex_test['cramers_v']:.2f}</td>
                <td>Confounded with ticket class and age mix.</td>
              </tr>
              <tr>
                <th scope="row">Q3 · Class</th>
                <td>1st {cls1['survival_pct']:.1f}%, 2nd {cls2['survival_pct']:.1f}%, 3rd {cls3['survival_pct']:.1f}%</td>
                <td class="mono">p {cls_test['p_display']}, V = {cls_test['cramers_v']:.2f}</td>
                <td>Class bundles fare, deck proximity, and demographics.</td>
              </tr>
              <tr>
                <th scope="row">Q4 · Age</th>
                <td>Med {age_cmp['survived']['median']:.1f} vs {age_cmp['died']['median']:.1f} yrs; Child {child_grp['survival_pct']:.1f}%</td>
                <td class="mono">MW p {age_cmp['p_display']}; grp p {age_test['p_display']}</td>
                <td>{miss_age['missing_count']} missing ages ({miss_age['missing_pct']:.1f}%) with lower survival.</td>
              </tr>
              <tr>
                <th scope="row">Q5 · Fare</th>
                <td>Med £{fare_cmp['survived']['median']:.2f} vs £{fare_cmp['died']['median']:.2f}</td>
                <td class="mono">MW p {fare_cmp['p_display']}, r = {fare_cmp['rank_biserial_r']:+.2f}</td>
                <td>Shared ticket prices and {fare_zero} zero-fare rows.</td>
              </tr>
              <tr>
                <th scope="row">Q6 · Family size</th>
                <td>Small (2–4) {small_fam['survival_pct']:.1f}% vs Large (5+) {large_fam['survival_pct']:.1f}%</td>
                <td class="mono">p {fam_test['p_display']}, V = {fam_test['cramers_v']:.2f}</td>
                <td>Sizes above 6 have small n; omits non-family companions.</td>
              </tr>
              <tr>
                <th scope="row">Q7 · Travelling alone</th>
                <td>With family {with_fam['survival_pct']:.1f}% vs Alone {alone['survival_pct']:.1f}%</td>
                <td class="mono">p {alone_test['p_display']}, V = {alone_test['cramers_v']:.2f}</td>
                <td>Overlaps heavily with single male 3rd-class travellers.</td>
              </tr>
              <tr>
                <th scope="row">Q8 · Embarkation port</th>
                <td>C {emb_c['survival_pct']:.1f}%, Q {emb_q['survival_pct']:.1f}%, S {emb_s['survival_pct']:.1f}%</td>
                <td class="mono">p {emb_test['p_display']}, V = {emb_test['cramers_v']:.2f}</td>
                <td>Strong confounding: {emb_mix['Cherbourg (C)']['1st_class_pct']:.1f}% of C was 1st class.</td>
              </tr>
              <tr>
                <th scope="row">Q9 · Age × Sex</th>
                <td>Boys (0–12) {child_m['survival_pct']:.1f}% vs Men (18–35) {ya_m['survival_pct']:.1f}%</td>
                <td class="mono">Cross-tab (see Fig. 10)</td>
                <td>Several cells have n &lt; 15; wide binomial CIs.</td>
              </tr>
              <tr>
                <th scope="row">Q10 · Data quality</th>
                <td>{miss_deck['missing_pct']:.1f}% deck, {miss_age['missing_pct']:.1f}% age, {dups['duplicate_extra_rows']} dups</td>
                <td class="mono">Deck miss p {deck_miss_test['p_display']}</td>
                <td>Missing identifiers prevent exact deduplication.</td>
              </tr>
            </tbody>
          </table>
        </div>
      </div>
    </section>

    <section id="methodology" class="band band-alt" aria-labelledby="methodology-title">
      <div class="container">
        <p class="section-id">08 · Methods, Limits &amp; Attribution</p>
        <h2 id="methodology-title" class="section-title">How This Study Was Built — and What It Cannot Claim</h2>

        <div class="split-grid">
          <div>
            <h3>Methodology</h3>
            <ul class="method-list">
              <li>
                <strong>Acquisition and immutability</strong>
                <p>
                  Raw records are stored unmodified in <code>data/raw/titanic.csv</code> and verified
                  against SHA-256 checksum <code>{_esc(sha_short)}…</code> on every pipeline run.
                </p>
              </li>
              <li>
                <strong>Missing-value policy</strong>
                <p>
                  No ages, decks, or ports are imputed. Missing categories are retained explicitly so
                  readers can see how missingness differs by survival status.
                </p>
              </li>
              <li>
                <strong>Feature engineering without leakage</strong>
                <p>
                  Derived fields (<code>family_size</code>, <code>family_group</code>, <code>is_alone</code>,
                  <code>age_group</code>, <code>fare_band</code>) depend only on passenger attributes and
                  never inspect <code>survived</code>.
                </p>
              </li>
              <li>
                <strong>Statistical inference &amp; plots</strong>
                <p>
                  Group proportions carry 95% Wilson score intervals. Categorical associations use
                  Pearson chi-square with Cramér's V (plus Fisher's exact test for 2×2 tables); skewed
                  numeric variables use two-sided Mann-Whitney U tests with rank-biserial correlation.
                  Exploratory analysis is kept distinct from predictive modelling.
                </p>
              </li>
              <li>
                <strong>Reproducible reporting</strong>
                <p>
                  Running <code>python -m src.pipeline</code> regenerates the enriched CSV, all 11
                  charts, <code>data/processed/summary.json</code>, and this HTML document directly from
                  computed results.
                </p>
              </li>
            </ul>
          </div>

          <div>
            <h3>Limitations</h3>
            <ul class="method-list">
              <li>
                <strong>Observational historical data</strong>
                <p>
                  No randomization occurred during the disaster. All statistics describe recorded
                  associations and must not be cited as proof of isolated causal effects.
                </p>
              </li>
              <li>
                <strong>Incomplete passenger coverage</strong>
                <p>
                  This 891-row table omits crew members and the remainder of passengers aboard RMS
                  <em>Titanic</em>. Findings generalize only to the documented extract.
                </p>
              </li>
              <li>
                <strong>Confounding across variables</strong>
                <p>
                  Sex, class, fare, cabin deck, family size, and embarkation port co-vary tightly.
                  Unadjusted univariate bars should always be read alongside Tables 4 and 5.
                </p>
              </li>
              <li>
                <strong>Limits of correlation and binning</strong>
                <p>
                  Spearman coefficients capture monotonic association only, missing non-linear patterns.
                  Age and fare boundaries are chosen for interpretability rather than optimization.
                </p>
              </li>
            </ul>

            <h3 style="margin-top:2rem;">Attribution &amp; Technical References</h3>
            <ol class="ref-list">
              <li>
                Dataset: <a href="{_esc(dataset['source_page'])}" target="_blank" rel="noopener noreferrer">mwaskom/seaborn-data — titanic.csv</a> (retrieved {_esc(dataset['retrieved_date'])}).
              </li>
              <li>
                Archival photograph: <a href="{_esc(hero_img['source_url'])}" target="_blank" rel="noopener noreferrer">{_esc(hero_img['title'])}</a>, {_esc(hero_img['photographer'])}, {_esc(hero_img['license'])}.
              </li>
              <li>
                <a href="https://pandas.pydata.org/docs/" target="_blank" rel="noopener noreferrer">pandas documentation</a> ·
                <a href="https://docs.scipy.org/doc/scipy/" target="_blank" rel="noopener noreferrer">SciPy statistical functions</a>
              </li>
              <li>
                <a href="https://seaborn.pydata.org/" target="_blank" rel="noopener noreferrer">Seaborn documentation</a> ·
                <a href="https://matplotlib.org/stable/" target="_blank" rel="noopener noreferrer">Matplotlib documentation</a>
              </li>
              <li>
                <a href="https://jupyter.org/documentation" target="_blank" rel="noopener noreferrer">Jupyter documentation</a> ·
                <a href="https://docs.pytest.org/" target="_blank" rel="noopener noreferrer">pytest documentation</a>
              </li>
            </ol>
          </div>
        </div>
      </div>
    </section>
  </main>

  <footer class="site-footer">
    <div class="container footer-grid">
      <div>
        <p class="footer-title">The Titanic — Data Investigation / 001</p>
        <p class="footer-meta">
          InternCircle Data Science &amp; AI Internship · Project 01<br />
          Built from immutable raw data (SHA-256: {_esc(sha_full)}) via <code>python -m src.pipeline</code>.
        </p>
      </div>
      <div class="footer-meta">
        Original prose &amp; analysis scripts only; third-party dataset and public-domain archival
        photograph retain their respective sources and attributions above.
      </div>
    </div>
  </footer>

  <button type="button" class="back-to-top" aria-label="Back to top">Top</button>

  <dialog id="chart-lightbox" class="lightbox-dialog" aria-labelledby="lightbox-title">
    <div class="lightbox-header">
      <h2 id="lightbox-title" class="lightbox-title">Chart preview</h2>
      <div class="lightbox-controls">
        <button type="button" id="lightbox-prev" class="lightbox-btn" aria-label="Previous chart">Prev</button>
        <button type="button" id="lightbox-next" class="lightbox-btn" aria-label="Next chart">Next</button>
        <button type="button" id="lightbox-close" class="lightbox-btn" aria-label="Close chart preview">Close</button>
      </div>
    </div>
    <div class="lightbox-body">
      <img id="lightbox-img" src="" alt="" />
      <p id="lightbox-caption" class="lightbox-caption"></p>
    </div>
  </dialog>

  <script src="assets/js/main.js" defer></script>
</body>
</html>
"""


def build_static_site(summary_path: Path = SUMMARY_JSON_PATH, site_dir: Path = SITE_DIR) -> Path:
    """Build reports/site/index.html from summary.json."""
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    output_path = site_dir / "index.html"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(render_html(summary), encoding="utf-8")
    return output_path


if __name__ == "__main__":
    out = build_static_site()
    print(f"Generated {out}")
