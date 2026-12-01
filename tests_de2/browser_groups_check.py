"""The browser side of tests_de2/test_groups_browser.py (run by it in an interpreter that has Playwright):
browser_groups_check.py BASE_URL_OF_A_RECORDING OUT_DIR -> OUT_DIR/groups.json and screenshots. It COMMITS one group
answer and undoes it: only ever against a scratch copy."""
import json
import sys
from pathlib import Path

from playwright.sync_api import sync_playwright

BASE = sys.argv[1].rstrip("/")
OUT = Path(sys.argv[2])
OUT.mkdir(parents=True, exist_ok=True)
res, console = {}, []

FIRST = """(max) => { for (const s of document.querySelectorAll('.entry-slot.entry-group')) {
  const n = s.querySelectorAll('.grp-member').length, all = s.querySelector('.grp-all input');
  if (s.querySelector('.grp-accept') && n && n <= max && !s.querySelector('.grp-more')) return s.dataset.entry; } return null; }"""
TOP = """(k) => { const s = document.querySelector(`.entry-slot[data-entry="${k}"]`); return s ? Math.round(s.getBoundingClientRect().top) : null; }"""
NEXT = """(k) => { const s = [...document.querySelectorAll('.entry-slot[data-entry]')]; const i = s.findIndex(x => x.dataset.entry === k);
  return i >= 0 && s[i + 1] ? s[i + 1].dataset.entry : null; }"""

with sync_playwright() as p:
    b = p.chromium.launch()
    page = b.new_context(viewport={"width": 1400, "height": 900}).new_page()
    page.on("console", lambda m: console.append(f"{m.type}: {m.text}") if m.type == "error" else None)
    page.on("pageerror", lambda e: console.append(f"pageerror: {e}"))
    page.goto(f"{BASE}/people?view=unassigned")
    page.wait_for_selector(".entry-slot", timeout=60000)
    page.wait_for_timeout(1500)
    page.screenshot(path=str(OUT / "collapsed.png"))
    key = page.evaluate(FIRST, 24)
    res["group_found"] = {"ok": bool(key), "key": key}
    if key:
        nxt = page.evaluate(NEXT, key)
        page.evaluate("(k) => { document.querySelector(`.entry-slot[data-entry=\"${k}\"]`).scrollIntoView({block: 'start'}); scrollBy(0, -50); }", key)
        page.wait_for_timeout(500)
        top = page.evaluate(TOP, key)
        next_top = page.evaluate(TOP, nxt) if nxt else None
        page.hover(f'.entry-slot[data-entry="{key}"] .grp-head')
        page.keyboard.press("y")  # Y: these are the suggested person -> the bar's pending edit, its preview
        page.wait_for_selector(".people-dock .pv-commit:not([disabled])", timeout=30000)
        n_sel = page.evaluate("document.querySelectorAll('.grp-frame.on .grp-member.on').length")
        res["accept_selects_the_group"] = {"ok": n_sel > 0, "selected": n_sel}
        page.screenshot(path=str(OUT / "preview.png"))
        sent = []
        page.on("request", lambda r: sent.append(r.post_data) if r.method == "POST" and r.url.endswith("/edit/commit") else None)
        page.keyboard.press("Enter")  # the scope's Enter: Do it
        page.wait_for_timeout(4000)
        body = json.loads(sent[0]) if sent and sent[0] else {}
        reqs = body.get("requests") or []
        # one statement per chosen box (12.11): one identity same_as per member, each with ONE target, in one answer
        res["commit_is_per_member"] = {"ok": len(sent) == 1 and len(reqs) == n_sel and all(
            r.get("action") == "same_as" and len(r.get("targets") or []) == 1 for r in reqs), "commits": len(sent),
            "requests": len(reqs), "selected": n_sel}
        gone = page.evaluate(TOP, key) is None
        after = page.evaluate(TOP, nxt) if nxt else None
        cur = page.evaluate("document.querySelector('.grp-frame.current, .frag-card.current')?.closest('.entry-slot')?.dataset.entry || null")
        # rule 6: what else was in view stays at its pixel (the next entry where it was); with nothing else in view the next
        # entry takes the group's place
        res["after_commit"] = {"ok": gone and (after is None or abs(after - top) <= 3 or (next_top is not None and abs(after - next_top) <= 3)) and cur == nxt, "gone": gone,
                               "group_top": top, "next_top_before": next_top, "next_top_after": after, "current": cur, "next": nxt}
        page.screenshot(path=str(OUT / "after_commit.png"))
        page.mouse.move(2, 2)
        page.keyboard.press("z")  # undo: the group comes back as it was (the same key)
        page.wait_for_timeout(4000)
        res["undo_brings_it_back"] = {"ok": page.evaluate("(k) => Boolean(document.querySelector(`.entry-slot[data-entry=\"${k}\"]`))", key)}
        # N moves the current entry; X starts "Not <person>" on it; Esc drops it
        page.keyboard.press("n")
        page.wait_for_timeout(300)
        cur2 = page.evaluate("document.querySelector('.grp-frame.current, .frag-card.current')?.closest('.entry-slot')?.dataset.entry || null")
        res["n_moves"] = {"ok": cur2 is not None and cur2 != cur, "current": cur2}
        has = page.evaluate("(k) => Boolean(document.querySelector(`.entry-slot[data-entry=\"${k}\"] .grp-apart`))", cur2)
        if has:
            page.keyboard.press("x")
            page.wait_for_timeout(1500)
            line = page.evaluate("document.querySelector('.people-dock .group-line')?.innerText || ''")
            res["x_starts_apart"] = {"ok": line.startswith("≠"), "line": line}
            page.screenshot(path=str(OUT / "apart.png"))
            page.keyboard.press("Escape")
            page.keyboard.press("Escape")
    page.set_viewport_size({"width": 700, "height": 900})
    page.wait_for_timeout(800)
    sw = page.evaluate("[document.documentElement.scrollWidth, document.documentElement.clientWidth]")
    res["narrow_no_sideways_scroll"] = {"ok": sw[0] <= sw[1] + 1, "widths": sw}
    page.screenshot(path=str(OUT / "narrow.png"))
    res["console"] = console
    (OUT / "groups.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    b.close()
