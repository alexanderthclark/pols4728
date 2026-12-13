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


def geometry(page, chapter):
    return page.locator(f"#{chapter}").evaluate("""s => {
      const n=s.querySelector('.narration').getBoundingClientRect();
      const f=s.querySelector('.scene-footer').getBoundingClientRect();
      const v=s.querySelector('.visual').getBoundingClientRect();
      const svg=s.querySelector('[data-field="diagram"]');
      const view=svg.viewBox.baseVal, inverse=svg.getScreenCTM().inverse();
      const visible=e=>{
        for(let p=e;p&&p!==svg.parentElement;p=p.parentElement){
          const style=getComputedStyle(p);
          if(style.display==='none'||style.visibility==='hidden'||Number(style.opacity)<=.001)return false;
        }
        return true;
      };
      const overflow=[...svg.querySelectorAll('text,foreignObject')].flatMap(e=>{
        if(!visible(e))return [];
        // Measure visible mathematical content, not its intentionally roomy box
        // or the visually hidden MathML copy. Screen coordinates include transforms.
        const content=e.querySelector('.katex-html')||e;
        const b=content.getBoundingClientRect();
        const a=new DOMPoint(b.left,b.top).matrixTransform(inverse);
        const z=new DOMPoint(b.right,b.bottom).matrixTransform(inverse);
        return a.x < -2 || a.y < -2 || z.x > view.width+2 || z.y > view.height+2
          ? [{text:content.textContent.slice(0,90),x:a.x,y:a.y,width:z.x-a.x,height:z.y-a.y}] : [];
      });
      return {narrationBottom:n.bottom,footerTop:f.top,visualHeight:v.height,overflow};
    }""")


def assert_geometry(bounds, name, scene, phase):
    assert bounds["narrationBottom"] < bounds["footerTop"], (name, scene, phase, bounds)
    assert bounds["visualHeight"] >= 140, (name, scene, phase, bounds)
    assert not bounds["overflow"], ("Visible SVG label overflow", name, scene, phase, bounds["overflow"])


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
            # Inspect moving labels too: completed frames alone can miss clipping.
            wheel_to(page, scene_y(page, chapter["id"], index, .3))
            moving = frame(page, chapter["id"])
            moving_bounds = geometry(page, chapter["id"])
            assert_geometry(moving_bounds, name, moving["scene"], moving["phase"])
            y = scene_y(page, chapter["id"], index, .82)
            wheel_to(page, y)
            current = frame(page, chapter["id"])
            assert float(current["phase"]) == 1, current
            assert page.locator(f"#{chapter['id']}").get_attribute("data-scene") == str(index)
            assert page.evaluate("document.documentElement.scrollWidth <= innerWidth+1"), f"Horizontal overflow: {name}, {current['scene']}"
            bounds = geometry(page, chapter["id"])
            assert_geometry(bounds, name, current["scene"], current["phase"])
            observations.append({"chapter": chapter["id"], "scene": current["scene"], "intermediate": moving_bounds, **bounds})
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
    page.locator('#attention [data-field="diagram"]').evaluate("svg => window.heldDiagramChild=svg.firstElementChild")
    wheel_to(page, scene_y(page, "attention", 0, .45))
    b = frame(page, "attention")
    assert a["phase"] == b["phase"] == "1.0000" and a["svg"] == b["svg"]
    assert page.locator('#attention [data-field="diagram"]').evaluate("svg => svg.firstElementChild===window.heldDiagramChild"), "Reduced-motion hold rebuilt identical SVG"
    wheel_to(page, scene_y(page, "attention", 1, .2))
    assert frame(page, "attention")["scene"] != a["scene"]
    # Test a real chapter anchor, then a fresh URL deep link.
    page.locator('.chapter-nav a[href="#representations"]').click()
    settle(page)
    assert abs(page.locator("#representations .stage").bounding_box()["y"] - page.locator(".chapter-nav").bounding_box()["height"]) < 3
    page.goto(f"{base}/what-models-learn/#evidence", wait_until="networkidle")
    settle(page)
    assert page.locator('.chapter-nav a[href="#evidence"]').get_attribute("aria-current") == "true"
    # The lecture outline reaches a specific scene, including from a fresh URL.
    first_idea = page.locator('.idea-list [data-scene-link]').first
    target = first_idea.get_attribute('data-scene-link')
    assert target
    first_idea.click()
    page.wait_for_function("id => document.querySelector('#big-ideas').dataset.sceneId === id", arg=target)
    assert frame(page, 'big-ideas')['phase'] == '1.0000'
    page.goto(f"{base}/what-models-learn/#scene-{target}", wait_until="networkidle")
    settle(page)
    assert frame(page, 'big-ideas')['scene'] == target
    assert frame(page, 'big-ideas')['phase'] == '1.0000'
    assert not errors, errors
    assert not failed, failed
    context.close()
    return {"viewport": viewport, "scenes": observations, "errors": errors, "failedRequests": failed}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-url", default="http://127.0.0.1:8765")
    parser.add_argument("--serve-directory", type=Path, help="Serve this docs directory within the review process")
    parser.add_argument("--viewports", nargs="+", choices=["desktop", "mobile", "small", "landscape"], default=["desktop", "mobile", "small"])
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
                               ("small", {"width": 360, "height": 740}),
                               ("landscape", {"width": 844, "height": 390})]:
            if name not in args.viewports:
                continue
            result[name] = review(browser, args.base_url.rstrip("/"), args.output_dir, name, viewport, args.chapters)
            print(f"PASS {name}: {len(result[name]['scenes'])} scenes; reversible wheel input, keyboard, reduced motion, and anchors", flush=True)
        context = browser.new_context(java_script_enabled=False)
        page = context.new_page()
        page.goto(f"{args.base_url.rstrip('/')}/what-models-learn/", wait_until="networkidle")
        scene_count = page.locator(".story").evaluate_all("ss => ss.reduce((n,s)=>n+Number(s.style.getPropertyValue('--scene-count')),0)")
        page.goto(f"{args.base_url.rstrip('/')}/what-models-learn/reading.html", wait_until="networkidle")
        assert scene_count > 0
        assert page.locator(".reading-scene h3").count() == scene_count
        assert page.locator(".reading .idea-list li").count() == 9
        assert page.locator(".katex").count() > scene_count
        assert page.locator("svg.reading-figure-desktop").count() == scene_count
        assert page.locator("svg.reading-figure-mobile").count() == scene_count
        print("PASS reading view with JavaScript disabled", flush=True)
        browser.close()
    (args.output_dir / "review.json").write_text(json.dumps(result, indent=2))
    if server:
        server.shutdown()


if __name__ == "__main__":
    main()
