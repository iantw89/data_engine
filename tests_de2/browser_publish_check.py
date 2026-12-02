"""On-demand browser check of the Publish page (docs/REDESIGN.md 17) against a server on a SCRATCH copy:

    python -m de2 serve --data-root <scratch root> --port 8625 --dev        (yourself, then stop it)
    <autoviz venv python> tests_de2/browser_publish_check.py http://127.0.0.1:8625/r/<recording> OUT_DIR

Checks: people rows drawn, of interest first, each with its why text, a heatmap (floor canvas or image map) and lazily
loaded images; the long tail is one folded line that opens to a page of rows; N / I on the row under the pointer set
"not of interest" / "of interest" as a person's statement (the row then says who set it); the confirmation lists the
four set names, its Publish button stays disabled until the version is typed and nothing blocks (never pressed here);
at 420 px the page does not overflow. Screenshots into OUT_DIR, results in OUT_DIR/publish_check.json; exit 1 on a
failed check. The I / N answers are written into the scratch copy's state."""
import json
import sys
from pathlib import Path

from playwright.sync_api import sync_playwright

BASE, OUT = sys.argv[1], Path(sys.argv[2])
OUT.mkdir(parents=True, exist_ok=True)
res, console = {}, []

with sync_playwright() as p:
    b = p.chromium.launch()
    page = b.new_context(viewport={"width": 1400, "height": 1000}).new_page()
    page.on("pageerror", lambda e: console.append(str(e)))
    page.goto(f"{BASE}/publish")
    page.wait_for_selector(".person-row", timeout=120000)
    page.wait_for_timeout(2500)
    rows = page.locator(".people-list > .person-row")
    res["rows"] = rows.count()
    flags = page.evaluate("[...document.querySelectorAll('.people-list > .person-row')].map(r => r.classList.contains('interest'))")
    res["interest_first"] = flags == sorted(flags, reverse=True)
    res["why_on_every_row"] = page.evaluate("[...document.querySelectorAll('.people-list > .person-row .who .small-text')].length >= %d" % res["rows"])
    res["heatmaps"] = page.locator(".people-list > .person-row .heat").count()
    res["images_loaded"] = page.evaluate("[...document.querySelectorAll('.people-list .thumbs img')].length")
    page.screenshot(path=str(OUT / "publish_people.png"), full_page=False)
    tail = page.locator("details.tail summary")
    res["tail_line"] = tail.inner_text() if tail.count() else None
    if tail.count():
        tail.click()
        page.wait_for_selector("details.tail .person-row", timeout=60000)
        res["tail_rows"] = page.locator("details.tail .person-row").count()
        page.locator("details.tail").screenshot(path=str(OUT / "publish_tail.png"))
        tail.click()
    # N then I on the first row (under the pointer)
    first = rows.first
    first.locator(".who").hover()
    page.keyboard.press("n")
    page.wait_for_timeout(2500)
    first = page.locator(".people-list > .person-row").last  # of interest first: the person moved down
    res["after_n"] = page.evaluate("[...document.querySelectorAll('.people-list > .person-row')].some(r => !r.classList.contains('interest') && r.innerText.includes('Set by'))")
    target = page.locator(".people-list > .person-row", has_text="Set by").first
    target.locator(".who").hover()
    page.keyboard.press("i")
    page.wait_for_timeout(2500)
    res["after_i"] = page.evaluate("[...document.querySelectorAll('.people-list > .person-row')].some(r => r.classList.contains('interest') && r.innerText.includes('Set by'))")
    # the confirmation
    page.wait_for_selector("section.confirm .set-names", timeout=60000)
    res["set_names"] = page.locator("section.confirm .set-names li").all_inner_texts()
    # the scope (17.10), impossible to miss: who is exported and who is left out
    res["scope_line"] = page.locator("section.confirm .scope-line").inner_text() if page.locator(
        "section.confirm .scope-line").count() else page.locator("section.confirm > p.muted").first.inner_text()
    res["toggle_label"] = page.locator(".people-list > .person-row .toggle").first.inner_text()
    res["tail_says"] = res.get("tail_line")
    go = page.locator("section.confirm button.danger")
    res["go_disabled_before"] = go.is_disabled()
    tag = page.locator("section.confirm .type-to-confirm input").get_attribute("placeholder")
    page.locator("section.confirm .type-to-confirm input").fill(tag)
    page.wait_for_timeout(300)
    blocked = page.locator("section.confirm .gate li").count()
    res["blockers_shown"] = page.locator("section.confirm .gate li").all_inner_texts()
    res["go_disabled_while_blocked"] = go.is_disabled() if blocked else None
    page.locator("section.confirm").screenshot(path=str(OUT / "publish_confirm.png"))
    page.set_viewport_size({"width": 420, "height": 900})
    page.wait_for_timeout(1000)
    res["narrow_no_overflow"] = page.evaluate("document.documentElement.scrollWidth <= document.documentElement.clientWidth + 1")
    page.screenshot(path=str(OUT / "publish_narrow.png"))
    b.close()
res["page_errors"] = console
(OUT / "publish_check.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
print(json.dumps(res, indent=1))
ok = (res["rows"] > 0 and res["interest_first"] and res["why_on_every_row"] and res["heatmaps"] == res["rows"]
      and res["images_loaded"] > 0 and res.get("after_n") and res.get("after_i") and len(res["set_names"]) == 4
      and res["go_disabled_before"] and res["go_disabled_while_blocked"] in (True, None) and res["narrow_no_overflow"]
      and not console)
sys.exit(0 if ok else 1)
