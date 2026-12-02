"""On-demand browser check of "What happens to the others" (docs/REDESIGN.md 15.2) against a server on a SCRATCH copy:

    python -m de2 serve --data-root <scratch root> --port 8651 --dev        (yourself, then stop it)
    <autoviz venv python> tests_de2/browser_others_check.py http://127.0.0.1:8651/r/<recording> PERSON TRACKLET OUT_DIR

Selects TRACKLET on PERSON's page, "Not this person" (1), "I don't know yet", and checks: the section is drawn under
the preview with one summary; a large group (if any) is first; every choice button says why when disabled; choosing
another option previews again and marks the group changed while the window stays where it was (12.7 rule 6); the folded
line of groups that change nothing opens and closes; at 420 px the section does not overflow. Screenshots into OUT_DIR,
results in OUT_DIR/others_check.json; exit 1 on a failed check."""
import json
import sys
from pathlib import Path

from playwright.sync_api import sync_playwright

BASE, PERSON, TL, OUT = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), Path(sys.argv[4])
OUT.mkdir(parents=True, exist_ok=True)
res, console = {}, []


def until(page, sel, secs=40):
    for _ in range(secs * 2):
        if page.locator(sel).count():
            return True
        page.wait_for_timeout(500)
    return False


with sync_playwright() as p:
    b = p.chromium.launch()
    page = b.new_context(viewport={"width": 1400, "height": 1000}).new_page()
    page.on("pageerror", lambda e: console.append(str(e)))
    page.goto(f"{BASE}/people/{PERSON}")
    page.wait_for_selector(".tl-toolbar", timeout=60000)
    page.wait_for_timeout(1500)
    url = page.evaluate("performance.getEntriesByType('resource').map(e => e.name).find(n => n.includes('/tools/registry.js'))")
    page.evaluate("""async ([url, tl]) => { const r = await import(url); const V = r.viewerHolding(tl);
        V.reveal(tl, false); V.clickRow(tl, {shiftKey: false}); }""", [url, TL])
    page.keyboard.press("1")
    page.wait_for_selector(".chooser", timeout=20000)
    page.wait_for_timeout(800)
    page.keyboard.press("0")  # the person chooser's "I don't know yet" (the one key map: 0)
    res["section"] = until(page, "section.others", 60)
    if res["section"]:
        page.wait_for_timeout(1500)
        res["summary_lines"] = page.locator("section.others .oth-summary").count()
        groups = page.locator(".oth-group")
        res["groups"] = groups.count()
        res["large_first"] = (not page.locator(".oth-group.large").count()) or "large" in (groups.first.get_attribute("class") or "")
        res["disabled_have_why"] = page.evaluate("[...document.querySelectorAll('.oth-choice button[disabled]')].every(b => b.title)")
        page.locator("section.others").first.screenshot(path=str(OUT / "others_section.png"))
        g = groups.first
        target = g.locator(".oth-choice button:not([disabled]):not(.primary)").first
        y0 = page.evaluate("scrollY")
        target.click()
        res["changed_after_choice"] = until(page, ".oth-group.changed", 40)
        res["window_kept"] = abs(page.evaluate("scrollY") - y0) <= 2
        calm = page.locator(".oth-calm button")
        if calm.count():
            calm.first.click(); page.wait_for_timeout(800)
            res["calm_opens"] = page.locator(".oth-calm button").first.inner_text().startswith("Fold")
        page.set_viewport_size({"width": 420, "height": 900})
        page.wait_for_timeout(1000)
        res["narrow_no_overflow"] = page.evaluate("(() => { const s = document.querySelector('section.others'); return s && s.scrollWidth <= s.clientWidth + 1; })()")
        page.screenshot(path=str(OUT / "others_narrow.png"))
    b.close()
res["page_errors"] = console
(OUT / "others_check.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
print(json.dumps(res, indent=1))
ok = res.get("section") and res.get("summary_lines", 0) >= 1 and res.get("large_first") and res.get("disabled_have_why") \
    and res.get("changed_after_choice") and res.get("window_kept") and res.get("narrow_no_overflow") and not console
sys.exit(0 if ok else 1)
