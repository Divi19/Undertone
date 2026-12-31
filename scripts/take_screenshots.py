#!/usr/bin/env python3
"""Capture the 5 README screenshots from a running Undertone + Navidrome E2E stack.

Usage:
    python3 scripts/take_screenshots.py

Environment variables (defaults match the local Docker E2E stack):
    UNDERTONE_URL   http://localhost:7878
    NAVIDROME_URL   http://localhost:4533
    DEMO_USER       demo
    DEMO_PASS       demo1234
    OUT_DIR         docs/screenshots
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

from playwright.sync_api import Page, sync_playwright

UNDERTONE_URL = os.environ.get("UNDERTONE_URL", "http://localhost:7878").rstrip("/")
NAVIDROME_URL = os.environ.get("NAVIDROME_URL", "http://localhost:4533").rstrip("/")
DEMO_USER = os.environ.get("DEMO_USER", "demo")
DEMO_PASS = os.environ.get("DEMO_PASS", "demo1234")
OUT_DIR = Path(os.environ.get("OUT_DIR", "docs/screenshots"))

VIEWPORT = {"width": 1440, "height": 900}
MAX_BYTES = 1_000_000


def wait_for_images(page: Page, timeout_ms: int = 15_000) -> None:
    page.wait_for_load_state("networkidle")
    page.wait_for_function(
        """() => {
            const imgs = Array.from(document.querySelectorAll('img'));
            return imgs.every(img => img.complete);
        }""",
        timeout=timeout_ms,
    )
    page.wait_for_timeout(400)


def optimize_png_if_needed(path: Path) -> None:
    size = path.stat().st_size
    if size <= MAX_BYTES:
        print(f"  saved {path} ({size / 1024:.1f} KB)")
        return
    if shutil.which("oxipng"):
        subprocess.run(["oxipng", "-o", "4", "--strip", "safe", str(path)], check=True)
    else:
        try:
            from PIL import Image

            with Image.open(path) as im:
                im.save(path, format="PNG", optimize=True, compress_level=9)
        except Exception:
            pass
    new_size = path.stat().st_size
    print(f"  saved {path} ({size / 1024:.1f} KB -> {new_size / 1024:.1f} KB)")


def capture_undertone(page: Page) -> None:
    print(f"Signing in to Undertone at {UNDERTONE_URL} as {DEMO_USER}...")
    page.goto(UNDERTONE_URL, wait_until="networkidle")
    page.fill('input[type="text"]', DEMO_USER)
    page.fill('input[type="password"]', DEMO_PASS)
    page.click('button[type="submit"]')
    page.wait_for_selector("text=Promptable Playlist & Clip Search", timeout=20_000)
    wait_for_images(page)

    # 1. builder.png — search "rainy night, calm, no vocals"
    print("Capturing builder.png...")
    prompt_input = page.locator('form input[type="text"]').first
    prompt_input.fill("rainy night, calm, no vocals")
    page.locator('form button[type="submit"]').click()
    page.wait_for_selector("text=Prompt vs. My Taste", timeout=60_000)
    wait_for_images(page)
    page.wait_for_timeout(600)
    out = OUT_DIR / "builder.png"
    page.screenshot(path=str(out), full_page=False)
    optimize_png_if_needed(out)

    # 2. clusters.png — Taste Clusters tab
    print("Capturing clusters.png...")
    page.get_by_role("button", name="Taste Clusters").click()
    page.wait_for_selector("text=Taste Clusters", timeout=15_000)
    page.wait_for_function(
        "() => !document.body.innerText.includes('Loading taste clusters')",
        timeout=30_000,
    )
    wait_for_images(page)
    page.wait_for_timeout(500)
    out = OUT_DIR / "clusters.png"
    page.screenshot(path=str(out), full_page=False)
    optimize_png_if_needed(out)

    # 3. vibe-map.png — 2D Vibe Map with one point hovered so tooltip shows
    print("Capturing vibe-map.png...")
    page.get_by_role("button", name="2D Vibe Map").click()
    canvas = page.locator("canvas")
    canvas.wait_for(state="visible", timeout=20_000)
    page.wait_for_load_state("networkidle")
    page.wait_for_timeout(1500)

    # Fetch points from /api/v1/vibe-map and probe canvas coordinates until tooltip appears
    points = page.evaluate(
        "async () => (await fetch('/api/v1/vibe-map', {credentials:'include'}).then(r => r.json())).points"
    )
    box = canvas.bounding_box()
    if box and points:
        # Sort points closest to the center so they are guaranteed inside the initial WebGL view
        ordered = sorted(points, key=lambda p: p["x"] * p["x"] + p["y"] * p["y"])
        hovered = False
        # regl-scatterplot maps [-1, 1] onto the square centered inside the canvas (using height)
        cx0 = box["x"] + box["width"] / 2.0
        cy0 = box["y"] + box["height"] / 2.0
        half_h = box["height"] / 2.0
        for pt in ordered[:40]:
            for scale in (1.0, 0.9, 0.95):
                px = cx0 + pt["x"] * half_h * scale
                py = cy0 - pt["y"] * half_h * scale
                page.mouse.move(px, py)
                page.wait_for_timeout(80)
                if page.locator("div.pointer-events-none").count() > 0:
                    hovered = True
                    break
            if hovered:
                break
        if not hovered:
            # Fallback grid sweep across the canvas center
            for gx in range(8, 24):
                for gy in range(4, 16):
                    px = box["x"] + box["width"] * (gx / 32.0)
                    py = box["y"] + box["height"] * (gy / 20.0)
                    page.mouse.move(px, py)
                    page.wait_for_timeout(40)
                    if page.locator("div.pointer-events-none").count() > 0:
                        hovered = True
                        break
                if hovered:
                    break
        print(f"  vibe-map tooltip hovered={hovered} (points={len(points)})")

    page.wait_for_timeout(300)
    out = OUT_DIR / "vibe-map.png"
    page.screenshot(path=str(out), full_page=False)
    optimize_png_if_needed(out)

    # 4. doctor.png — Status & Doctor tab
    print("Capturing doctor.png...")
    page.get_by_role("button", name="Status & Doctor").click()
    page.wait_for_selector("text=Library Status & Doctor", timeout=15_000)
    page.wait_for_selector("text=Runtime Metrics", timeout=15_000)
    wait_for_images(page)
    page.wait_for_timeout(400)
    out = OUT_DIR / "doctor.png"
    page.screenshot(path=str(out), full_page=False)
    optimize_png_if_needed(out)


def capture_navidrome(page: Page) -> None:
    print(f"Signing in to Navidrome at {NAVIDROME_URL} as {DEMO_USER}...")
    page.goto(f"{NAVIDROME_URL}/app/#/login", wait_until="networkidle")
    page.wait_for_selector('input[name="username"]', timeout=20_000)
    page.fill('input[name="username"]', DEMO_USER)
    page.fill('input[name="password"]', DEMO_PASS)
    page.click('button[type="submit"]')
    page.wait_for_timeout(2000)
    page.wait_for_load_state("networkidle")

    # Open Playlists and click "Undertone Vibe Mix"
    page.goto(f"{NAVIDROME_URL}/app/#/playlist", wait_until="networkidle")
    page.wait_for_selector("text=Undertone Vibe Mix", timeout=20_000)
    page.get_by_text("Undertone Vibe Mix", exact=True).first.click()
    page.wait_for_load_state("networkidle")
    page.wait_for_timeout(1500)
    wait_for_images(page)

    print("Capturing navidrome-playlist.png...")
    out = OUT_DIR / "navidrome-playlist.png"
    page.screenshot(path=str(out), full_page=False)
    optimize_png_if_needed(out)


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        context = browser.new_context(
            viewport=VIEWPORT,
            device_scale_factor=2,
            color_scheme="dark",
        )
        page = context.new_page()
        capture_undertone(page)

        nd_context = browser.new_context(
            viewport=VIEWPORT,
            device_scale_factor=2,
            color_scheme="dark",
        )
        nd_page = nd_context.new_page()
        capture_navidrome(nd_page)

        browser.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
