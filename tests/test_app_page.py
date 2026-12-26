"""Loads the real page in headless Chromium (software WebGL): no console errors, a slider drives the force."""
import os
import threading

import pytest

from pusher.server import create_server

pw = pytest.importorskip("playwright.sync_api")


@pytest.fixture(scope="module")
def page_url(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("page")
    httpd, _app = create_server(0, config_path=str(tmp / "user_config.json"), exports_dir=str(tmp / "exports"))
    threading.Thread(target=httpd.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True).start()
    yield f"http://127.0.0.1:{httpd.server_address[1]}/"
    httpd.shutdown()
    httpd.server_close()


@pytest.fixture(scope="module")
def browser():
    with pw.sync_playwright() as p:
        try:
            b = p.chromium.launch(args=["--use-gl=angle", "--use-angle=swiftshader", "--enable-unsafe-swiftshader", "--ignore-gpu-blocklist"])
        except Exception as e:
            pytest.skip(f"Chromium is not installed for Playwright: {e}")
        yield b
        b.close()


def test_page_renders_and_slider_changes_force(page_url, browser):
    page = browser.new_page(viewport={"width": 1280, "height": 720})
    problems = []
    page.on("console", lambda m: problems.append(m.text) if m.type == "error" else None)
    page.on("pageerror", lambda e: problems.append(str(e)))
    page.on("requestfailed", lambda r: problems.append(f"request failed: {r.url}"))
    page.on("request", lambda r: problems.append(f"off-machine request: {r.url}") if not r.url.startswith(page_url) and not r.url.startswith("data:") else None)
    page.goto(page_url)
    page.wait_for_function('document.body.dataset.ready === "1"', timeout=90000)
    page.evaluate("window.app.viewer.stopLoop(); window.app.viewer.renderOnce()")       # single frames only: software GL is slow

    # the 3D scene has the helmet, a ribbon per arm, and a label per electrode with name, channel and force
    info = page.evaluate("""() => ({
        context: Object.keys(window.app.viewer.context),
        sites: Object.keys(window.app.viewer.sites),
        ribbons: Object.values(window.app.viewer.sites).filter((s) => s.worn.mesh.visible && s.worn.n > 2).length,
        labels: [...document.querySelectorAll('.elabel')].map((e) => e.innerText.replace(/\\s+/g, ' ').trim()),
        cards: document.querySelectorAll('.card').length,
        webgl: !!window.app.viewer.renderer.getContext(),
    })""")
    assert {"shell", "head"} <= set(info["context"])
    assert info["cards"] == 8 and len(info["sites"]) >= 7 and info["ribbons"] == len(info["sites"]) and info["webgl"]
    fz = next(t for t in info["labels"] if t.startswith("Fz"))
    assert "N7P" in fz and fz.endswith(" N")

    # drag the Fz push slider: the force read-out in the card and in the 3D label must follow
    f0 = page.evaluate("window.app.S.design.sites.Fz.force")
    card0 = page.inner_text('.card[data-site="Fz"] .fnum b')
    page.evaluate("""() => { const s = document.querySelector('.card[data-site="Fz"] .main-slider');
                             s.value = Number(s.value) + 3; s.dispatchEvent(new Event('input', {bubbles: true})); }""")
    page.wait_for_function(f"window.app.S.design.sites.Fz.force !== {f0} && !window.app.S.pending", timeout=30000)
    f1 = page.evaluate("window.app.S.design.sites.Fz.force")
    card1 = page.inner_text('.card[data-site="Fz"] .fnum b')
    label1 = page.inner_text('.elabel:has(.nm:text-is("Fz")) .fv')
    assert f1 > f0 and card1 != card0 and float(card1) == pytest.approx(f1, abs=0.006) and label1 == f"{card1} N"

    # selecting a card opens it, focuses the camera on that electrode, and the Free / Worn toggle swaps the solid arm
    cam0 = page.evaluate("window.app.viewer.camera.position.toArray()")
    page.evaluate('window.app.selectSite("O2", false); window.app.viewer.focus("O2", true); window.app.viewer.renderOnce()')
    assert page.evaluate("window.app.viewer.camera.position.toArray()") != cam0
    assert page.locator('.card[data-site="O2"].open .curve').is_visible()
    page.evaluate('window.app.setState("free"); window.app.viewer.renderOnce()')
    vis = page.evaluate("(() => { const s = window.app.viewer.sites.O2; return [s.free.mesh.visible, s.worn.mesh.visible]; })()")
    assert vis == [True, False]
    page.close()
    assert not problems, problems
