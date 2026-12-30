"""Validation tests for the generated static website and summary parity."""

from __future__ import annotations

import json
import re
from html.parser import HTMLParser
from pathlib import Path

import pytest

from src.config import SITE_DIR, SUMMARY_JSON_PATH


class _HTMLAuditParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.tags: list[str] = []
        self.imgs: list[dict[str, str]] = []
        self.links: list[str] = []
        self.scripts: list[str] = []
        self.stylesheets: list[str] = []
        self.lightbox_srcs: list[str] = []
        self.ids: set[str] = set()

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        attr_map = {k: (v or "") for k, v in attrs}
        self.tags.append(tag)
        if "id" in attr_map and attr_map["id"]:
            self.ids.add(attr_map["id"])
        if tag == "img":
            self.imgs.append(attr_map)
        elif tag == "a" and attr_map.get("href"):
            self.links.append(attr_map["href"])
        elif tag == "script" and attr_map.get("src"):
            self.scripts.append(attr_map["src"])
        elif tag == "link" and attr_map.get("rel") == "stylesheet" and attr_map.get("href"):
            self.stylesheets.append(attr_map["href"])
        if attr_map.get("data-lightbox-src"):
            self.lightbox_srcs.append(attr_map["data-lightbox-src"])


@pytest.fixture(scope="module")
def site_artifacts() -> tuple[str, _HTMLAuditParser, dict]:
    index_path = SITE_DIR / "index.html"
    assert index_path.is_file(), "Run `python -m src.pipeline` before running site tests."
    assert SUMMARY_JSON_PATH.is_file(), "Run `python -m src.pipeline` before running site tests."

    html_text = index_path.read_text(encoding="utf-8")
    parser = _HTMLAuditParser()
    parser.feed(html_text)
    summary = json.loads(SUMMARY_JSON_PATH.read_text(encoding="utf-8"))
    return html_text, parser, summary


def test_landmarks_and_heading_structure(site_artifacts: tuple[str, _HTMLAuditParser, dict]) -> None:
    html_text, parser, _ = site_artifacts
    assert parser.tags.count("h1") == 1
    for landmark in ("header", "nav", "main", "footer", "dialog"):
        assert landmark in parser.tags
    assert "skip-link" in html_text
    assert 'lang="en"' in html_text


def test_no_placeholders_or_broken_tokens(site_artifacts: tuple[str, _HTMLAuditParser, dict]) -> None:
    html_text, _, _ = site_artifacts
    lowered = html_text.lower()
    for banned in ("lorem ipsum", "todo:", "tbd", "{{", "}}", "`"):
        assert banned not in lowered


def test_all_local_assets_exist_and_use_relative_paths(
    site_artifacts: tuple[str, _HTMLAuditParser, dict],
) -> None:
    _, parser, _ = site_artifacts
    local_refs = (
        [img["src"] for img in parser.imgs if img.get("src")]
        + parser.scripts
        + parser.stylesheets
        + parser.lightbox_srcs
    )
    assert len(parser.stylesheets) >= 1
    assert len(parser.scripts) >= 1
    assert len(set(parser.lightbox_srcs)) == 11

    for ref in local_refs:
        if ref.startswith(("http://", "https://", "data:", "#")):
            continue
        assert not ref.startswith("/"), f"Root-relative path breaks GitHub Pages subpath: {ref}"
        target: Path = SITE_DIR / ref
        assert target.is_file(), f"Missing local asset: {ref}"


def test_all_content_images_have_alt_text(site_artifacts: tuple[str, _HTMLAuditParser, dict]) -> None:
    _, parser, _ = site_artifacts
    content_imgs = [img for img in parser.imgs if img.get("id") != "lightbox-img"]
    assert len(content_imgs) == 12  # 1 archival hero photograph + 11 analytical charts
    for img in content_imgs:
        assert img.get("alt", "").strip(), f"Image missing alt text: {img.get('src')}"


def test_internal_anchor_links_resolve(site_artifacts: tuple[str, _HTMLAuditParser, dict]) -> None:
    _, parser, _ = site_artifacts
    anchor_targets = [href[1:] for href in parser.links if href.startswith("#")]
    assert len(anchor_targets) > 10
    for target in anchor_targets:
        assert target in parser.ids, f"Broken internal anchor link: #{target}"


def test_report_numbers_match_summary_json(site_artifacts: tuple[str, _HTMLAuditParser, dict]) -> None:
    html_text, _, summary = site_artifacts
    ov = summary["analysis"]["overall"]
    sex = {r["group"]: r for r in summary["analysis"]["by_sex"]["groups"]}
    pclass = {r["group"]: r for r in summary["analysis"]["by_pclass"]["groups"]}
    dups = summary["quality"]["duplicates"]

    assert f"{ov['survival_pct']:.1f}%" in html_text
    assert f"{ov['survived']} of {ov['total']}" in html_text
    assert f"{sex['Female']['survival_pct']:.1f}%" in html_text
    assert f"{sex['Male']['survival_pct']:.1f}%" in html_text
    assert f"{pclass['1st Class']['survival_pct']:.1f}%" in html_text
    assert f"{pclass['3rd Class']['survival_pct']:.1f}%" in html_text
    assert str(dups["duplicate_extra_rows"]) in html_text
    assert summary["dataset"]["integrity"]["sha256"] in html_text
    # Ensure no empty figure placeholders slipped into rendered HTML
    assert not re.search(r"src=\"\s*\"(?=[^>]*class=)", html_text)
