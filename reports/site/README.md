# Static Analytical Website (`reports/site/`)

This directory holds the self-contained static HTML/CSS/JS research publication
generated from `data/processed/summary.json` and `reports/figures/` by:

```powershell
python -m src.pipeline
```

## Structure

- `index.html` — Generated editorial report with all calculated metrics injected directly from `data/processed/summary.json`.
- `assets/css/styles.css` — Responsive design system (deep navy, warm ivory, muted crimson, neutral charcoal).
- `assets/js/main.js` — Minimal vanilla JavaScript for navigation drawer, active section tracking, accessible `<dialog>` chart lightbox, and back-to-top navigation.
- `assets/images/rms-titanic-southampton-1912.jpg` — Public-domain archival photograph by Francis Godolphin Osbourne Stuart (10 April 1912), obtained from Wikimedia Commons (`https://commons.wikimedia.org/wiki/File:RMS_Titanic_3.jpg`).
- `assets/images/figures/` — Copies of the eleven PNG figures from `reports/figures/` so the site deploys cleanly under GitHub Pages without external asset paths.

## Local Preview

```powershell
python -m http.server 8000 --directory reports/site
```

Open `http://127.0.0.1:8000/` in a browser.
