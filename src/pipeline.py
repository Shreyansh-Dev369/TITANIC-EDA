"""End-to-end reproducible Titanic EDA pipeline CLI."""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any

from PIL import Image

from src.analysis import run_full_analysis
from src.config import (
    DATASET_RAW_URL,
    DATASET_RETRIEVED_DATE,
    DATASET_SOURCE_PAGE,
    ENRICHED_DATASET_PATH,
    FIGURES_DIR,
    HERO_IMAGE_CREDIT,
    HERO_PHOTO_PATH,
    RAW_DATASET_PATH,
    SITE_FIGURES_DIR,
    SUMMARY_JSON_PATH,
)
from src.data_loader import load_titanic_data, verify_dataset_integrity
from src.data_quality import run_data_quality_audit
from src.feature_engineering import engineer_features
from src.visualization import generate_all_figures


def optimize_hero_photo(photo_path: Path = HERO_PHOTO_PATH, max_width: int = 1400, quality: int = 82) -> dict[str, Any]:
    """Ensure the public-domain archival photo is reasonably sized for fast static loading."""
    if not photo_path.is_file():
        return {"exists": False}
    with Image.open(photo_path) as img:
        orig_w, orig_h = img.size
        if orig_w > max_width:
            ratio = max_width / orig_w
            new_size = (max_width, int(round(orig_h * ratio)))
            resized = img.convert("RGB").resize(new_size, Image.Resampling.LANCZOS)
            resized.save(photo_path, format="JPEG", quality=quality, optimize=True, progressive=True)
            final_w, final_h = new_size
        else:
            final_w, final_h = orig_w, orig_h
    return {
        "exists": True,
        "width": final_w,
        "height": final_h,
        "size_bytes": photo_path.stat().st_size,
    }


def copy_figures_to_site(src_dir: Path = FIGURES_DIR, dst_dir: Path = SITE_FIGURES_DIR) -> list[str]:
    """Copy generated charts into reports/site/ so Pages deployment is self-contained."""
    dst_dir.mkdir(parents=True, exist_ok=True)
    copied: list[str] = []
    for png in sorted(src_dir.glob("*.png")):
        target = dst_dir / png.name
        shutil.copy2(png, target)
        copied.append(png.name)
    return copied


def run_pipeline(verify_checksum: bool = True, build_site: bool = True) -> dict[str, Any]:
    """Execute validation, quality audit, feature engineering, analysis, charts, and report build."""
    integrity = verify_dataset_integrity(RAW_DATASET_PATH)
    raw_df = load_titanic_data(RAW_DATASET_PATH, verify_checksum=verify_checksum)
    quality = run_data_quality_audit(raw_df)
    enriched_df = engineer_features(raw_df)

    ENRICHED_DATASET_PATH.parent.mkdir(parents=True, exist_ok=True)
    enriched_df.to_csv(ENRICHED_DATASET_PATH, index=False)

    analysis = run_full_analysis(enriched_df)
    figure_paths = generate_all_figures(enriched_df, FIGURES_DIR)
    copied_figures = copy_figures_to_site(FIGURES_DIR, SITE_FIGURES_DIR)
    photo_info = optimize_hero_photo(HERO_PHOTO_PATH)

    summary: dict[str, Any] = {
        "dataset": {
            "source_page": DATASET_SOURCE_PAGE,
            "raw_url": DATASET_RAW_URL,
            "retrieved_date": DATASET_RETRIEVED_DATE,
            "integrity": integrity,
        },
        "quality": quality,
        "analysis": analysis,
        "figures": copied_figures,
        "figure_count": len(figure_paths),
        "hero_image": {**HERO_IMAGE_CREDIT, **photo_info},
    }

    SUMMARY_JSON_PATH.parent.mkdir(parents=True, exist_ok=True)
    SUMMARY_JSON_PATH.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    if build_site:
        from src.build_report import build_static_site

        build_static_site(SUMMARY_JSON_PATH)

    return summary


if __name__ == "__main__":
    result = run_pipeline(verify_checksum=True, build_site=True)
    ov = result["analysis"]["overall"]
    print(
        f"Pipeline completed: n={ov['total']}, survived={ov['survived']} "
        f"({ov['survival_pct']}%), figures={result['figure_count']}, "
        f"summary={SUMMARY_JSON_PATH.relative_to(SUMMARY_JSON_PATH.parents[2])}"
    )
