"""Capture documentation screenshots of the running app via Playwright.

Usage:
    .venv/bin/python tools/capture_screenshots.py

Requires the frontend dev server (http://localhost:5173) and backend
(http://localhost:8000) to be running, plus one stored run.
"""

from __future__ import annotations

import sys
from pathlib import Path

from playwright.sync_api import sync_playwright

OUT = Path(__file__).resolve().parent.parent / "docs" / "screenshots"
FRONTEND = "http://localhost:5173"
RUN_ID = sys.argv[1] if len(sys.argv) > 1 else "run_1e90171e3ef6"
REPORT_FILE = "/tmp/report_for_shot.html"


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    with sync_playwright() as p:
        browser = p.chromium.launch()
        page = browser.new_page(viewport={"width": 1280, "height": 900}, device_scale_factor=2)

        # 1) Dashboard with a completed run.
        page.goto(f"{FRONTEND}/?run={RUN_ID}", wait_until="networkidle")
        page.wait_for_selector("table tbody tr", timeout=15000)
        page.wait_for_timeout(1200)  # let Recharts finish its grow animation
        page.screenshot(path=str(OUT / "dashboard.png"), full_page=True)
        print("wrote dashboard.png")

        # 2) Upload page with the built-in sample loaded and validated.
        page.goto(f"{FRONTEND}/upload", wait_until="networkidle")
        page.get_by_role("button", name="Load sample").click()
        page.get_by_role("button", name="Validate").click()
        page.wait_for_selector("text=cases parsed", timeout=5000)
        page.screenshot(path=str(OUT / "upload.png"), full_page=True)
        print("wrote upload.png")

        # 3) Standalone HTML report (rendered from the exported file).
        page.goto(f"file://{REPORT_FILE}", wait_until="networkidle")
        page.wait_for_timeout(300)
        page.screenshot(path=str(OUT / "html-report.png"), full_page=True)
        print("wrote html-report.png")

        browser.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
