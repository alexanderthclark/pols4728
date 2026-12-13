"""Manual browser review: serve docs, then run with Python Playwright installed.

python tests/what-models-learn.browser.py --base-url http://127.0.0.1:8765 \
    --output-dir /tmp/what-models-learn-review
Set BROWSER_EXECUTABLE to use an existing Chromium binary.
No browser installation, package downloads, or repository writes occur here.
"""

import argparse
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
from threading import Thread

from playwright.sync_api import sync_playwright


def settle(page):
    page.evaluate("() => new Promise(resolve => requestAnimationFrame(() => requestAnimationFrame(resolve)))")


def wheel_to(page, y):
    delta = y - page.evaluate("window.scrollY")
    if abs(delta) > 0.1:
        page.mouse.wheel(0, delta)
        page.wait_for_function("y => Math.abs(window.scrollY-y) < 2", arg=y)
        # Compositor scrolling can expose scrollY before its main-thread event.
        page.wait_for_timeout(100)
    settle(page)


def scene_y(page, chapter, index, phase):
    return page.locator(f"#{chapter}").evaluate("""(s, p) => {
      const nav = document.querySelector('.chapter-nav').getBoundingClientRect().height;
      const count = Number(s.style.getPropertyValue('--scene-count'));
      const r = s.getBoundingClientRect();
      return r.top + scrollY - nav +
        (p.index + p.phase) / count * (r.height - (innerHeight-nav));
    }""", {"index": index, "phase": phase})


def frame(page, chapter):
    return page.locator(f"#{chapter}").evaluate("""s => ({
      scene: s.dataset.sceneId,
      phase: s.dataset.phase,
      svg: s.querySelector('[data-field="diagram"]').innerHTML,
      stageTop: s.querySelector('.stage').getBoundingClientRect().top
    })""")


def review(browser, base, output, name, viewport, selected_chapters=None):
    context = browser.new_context(viewport=viewport, device_scale_factor=1)
    page = context.new_page()
    errors, failed = [], []
    page.on("pageerror", lambda error: errors.append(str(error)))
    page.on("response", lambda response: failed.append(response.url) if response.status >= 400 else None)
    page.goto(f"{base}/what-models-learn/", wait_until="networkidle")
    page.wait_for_selector("html.js")
    page.screenshot(path=str(output / f"{name}-00-title.png"))
    chapters = page.locator(".story").evaluate_all("ss => ss.map(s => ({id:s.id,count:Number(s.style.getPropertyValue('--scene-count'))}))")
    if selected_chapters:
        chapters = [chapter for chapter in chapters if chapter["id"] in selected_chapters]
    observations = []
    for chapter in chapters:
        for index in range(chapter["count"]):
            y = scene_y(page, chapter["id"], index, .82)
            wheel_to(page, y)
            current = frame(page, chapter["id"])
            assert float(current["phase"]) == 1, current
            assert page.locator(f"#{chapter['id']}").get_attribute("data-scene") == str(index)
            assert page.evaluate("document.documentElement.scrollWidth <= innerWidth+1"), f"Horizontal overflow: {name}, {current['scene']}"
            bounds = page.locator(f"#{chapter['id']}").evaluate("""s => {
              const n=s.querySelector('.narration').getBoundingClientRect();
              const f=s.querySelector('.scene-footer').getBoundingClientRect();
              const v=s.querySelector('.visual').getBoundingClientRect();
              const svg=s.querySelector('[data-field="diagram"]');
              const view=svg.viewBox.baseVal;
              const overflow=[...svg.querySelectorAll('text,foreignObject')].flatMap(e=>{
                const b=e.getBBox();
                return b.x < -2 || b.y < -2 || b.x+b.width > view.width+2 || b.y+b.height > view.height+2
                  ? [{text:e.textContent.slice(0,90),x:b.x,y:b.y,width:b.width,height:b.height}] : [];
              });
              return {narrationBottom:n.bottom,footerTop:f.top,visualHeight:v.height,overflow};
            }""")
            assert bounds["narrationBottom"] < bounds["footerTop"], (name, current["scene"], bounds)
            assert bounds["visualHeight"] >= 140, (name, current["scene"], bounds)
            observations.append({"chapter": chapter["id"], "scene": current["scene"], **bounds})
            page.screenshot(path=str(output / f"{name}-{chapter['id']}-{index+1:02d}.png"))
        # Native forward and reverse wheel input must restore the same SVG state.
        y0 = round(scene_y(page, chapter["id"], 0, .20))
        y1 = round(scene_y(page, chapter["id"], 0, .48))
        wheel_to(page, y0)
        first = frame(page, chapter["id"])
        page.screenshot(path=str(output / f"{name}-{chapter['id']}-transition.png"))
        wheel_to(page, y1)
        second = frame(page, chapter["id"])
        assert first["svg"] != second["svg"], ("No scroll geometry change", chapter["id"], first["scene"], first["phase"], second["scene"], second["phase"])
        assert abs(first["stageTop"]-second["stageTop"]) < 1, "Stage did not stay pinned"
        wheel_to(page, y0)
        assert frame(page, chapter["id"])["svg"] == first["svg"], f"Irreversible state: {chapter['id']}"
        print(f"Reviewed {name}: {chapter['id']}", flush=True)
    (output / f"{name}-geometry.json").write_text(json.dumps(observations, indent=2))
    # Keyboard navigation is the native browser scroll route.
    before = page.evaluate("scrollY")
    page.keyboard.press("PageDown")
    page.wait_for_function("y => scrollY > y + 100", arg=before)
    page.wait_for_timeout(300)
    lower = page.evaluate("scrollY")
    page.keyboard.press("PageUp")
    page.wait_for_function("y => scrollY < y - 100", arg=lower)
    # Reduced motion keeps complete states while preserving scene transitions.
    page.emulate_media(reduced_motion="reduce")
    wheel_to(page, scene_y(page, "attention", 0, .2))
    a = frame(page, "attention")
    wheel_to(page, scene_y(page, "attention", 0, .45))
    b = frame(page, "attention")
    assert a["phase"] == b["phase"] == "1.0000" and a["svg"] == b["svg"]
    wheel_to(page, scene_y(page, "attention", 1, .2))
    assert frame(page, "attention")["scene"] != a["scene"]
    # Test a real chapter anchor, then a fresh URL deep link.
    page.locator('.chapter-nav a[href="#representations"]').click()
    settle(page)
    assert abs(page.locator("#representations .stage").bounding_box()["y"] - page.locator(".chapter-nav").bounding_box()["height"]) < 3
    page.goto(f"{base}/what-models-learn/#evidence", wait_until="networkidle")
    settle(page)
    assert page.locator('.chapter-nav a[href="#evidence"]').get_attribute("aria-current") == "true"
    assert not errors, errors
    assert not failed, failed
    context.close()
    return {"viewport": viewport, "scenes": observations, "errors": errors, "failedRequests": failed}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-url", default="http://127.0.0.1:8765")
    parser.add_argument("--serve-directory", type=Path, help="Serve this docs directory within the review process")
    parser.add_argument("--viewports", nargs="+", choices=["desktop", "mobile", "small"], default=["desktop", "mobile", "small"])
    parser.add_argument("--chapters", nargs="+", help="Limit geometry review to named chapter IDs; navigation checks still run")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    server = None
    if args.serve_directory:
        class QuietHandler(SimpleHTTPRequestHandler):
            def log_message(self, *_args):
                pass
        server = ThreadingHTTPServer(("127.0.0.1", 0), partial(QuietHandler, directory=str(args.serve_directory.resolve())))
        Thread(target=server.serve_forever, daemon=True).start()
        args.base_url = f"http://127.0.0.1:{server.server_port}"
    launch = {"headless": True, "args": ["--no-sandbox", "--disable-dev-shm-usage"]}
    if os.getenv("BROWSER_EXECUTABLE"):
        launch["executable_path"] = os.environ["BROWSER_EXECUTABLE"]
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(**launch)
        result = {}
        for name, viewport in [("desktop", {"width": 1440, "height": 900}),
                               ("mobile", {"width": 390, "height": 844}),
                               ("small", {"width": 360, "height": 740})]:
            if name not in args.viewports:
                continue
            result[name] = review(browser, args.base_url.rstrip("/"), args.output_dir, name, viewport, args.chapters)
            print(f"PASS {name}: {len(result[name]['scenes'])} scenes; reversible wheel input, keyboard, reduced motion, and anchors", flush=True)
        context = browser.new_context(java_script_enabled=False)
        page = context.new_page()
        page.goto(f"{args.base_url.rstrip('/')}/what-models-learn/reading.html", wait_until="networkidle")
        assert page.locator(".reading h3").count() == 25
        assert page.locator(".katex").count() > 25
        assert page.locator("svg.reading-figure-desktop").count() == 25
        print("PASS reading view with JavaScript disabled", flush=True)
        browser.close()
    (args.output_dir / "review.json").write_text(json.dumps(result, indent=2))
    if server:
        server.shutdown()


if __name__ == "__main__":
    main()
