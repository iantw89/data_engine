"""The browser side of tests_de2/test_scroll_browser.py (run by it in an interpreter that has Playwright):
browser_scroll_check.py BASE_URL_OF_A_RECORDING OUT_DIR -> OUT_DIR/scroll.json and screenshots."""
import json
import sys
from pathlib import Path

from playwright.sync_api import sync_playwright

BASE = sys.argv[1].rstrip("/")
import urllib.request  # noqa: E402
_api = BASE.replace("/r/", "/api/r/", 1)
BIG = json.loads(urllib.request.urlopen(urllib.request.Request(f"{_api}/people?limit=1", headers={"X-Requested-With": "de2"})).read())["people"][0]["id"]
OUT = Path(sys.argv[2])
OUT.mkdir(parents=True, exist_ok=True)
res, console = {}, []

STATE = """(sel) => { const s = document.querySelector(sel); if (!s) return null;
  const r = s.getBoundingClientRect();
  const cells = [...s.querySelectorAll('[data-slot]')].filter(c => { const b = c.getBoundingClientRect(); return b.left >= r.left - 1 && b.right <= r.right + 1; });
  const a = cells[1] || cells[0];
  return { stripTop: Math.round(r.top), left: s.scrollLeft, top: s.scrollTop, max: s.scrollWidth - s.clientWidth, y: scrollY,
           anchor: a ? (a.dataset.slot || a.dataset.det) : null, ax: a ? Math.round(a.getBoundingClientRect().left - r.left) : null,
           seen: cells.map(c => [c.dataset.slot, Math.round(c.getBoundingClientRect().left - r.left)]),
           focus: document.activeElement ? (document.activeElement.closest('[data-slot]')?.dataset.slot || document.activeElement.className) : null }; }"""
AT = """([sel, seen]) => { const s = document.querySelector(sel); const r = s.getBoundingClientRect();
  for (const [key, x] of seen) { const c = s.querySelector(`[data-slot="${key}"]`); if (c) return [key, x, Math.round(c.getBoundingClientRect().left - r.left)]; }
  const [k0, x0] = seen[0] || []; if (!k0) return null; const i0 = Number(k0.split(':')[1]); let best = null;
  for (const c of s.querySelectorAll('[data-slot]')) { const i = Number(c.dataset.slot.split(':')[1]); if (!best || Math.abs(i - i0) < best.d) best = { c, d: Math.abs(i - i0) }; }
  return best ? ['nearest ' + best.c.dataset.slot, x0, Math.round(best.c.getBoundingClientRect().left - r.left)] : null; }"""


SEEN = """([sel, items]) => { const s = document.querySelector(sel); if (!s) return null; const r = s.getBoundingClientRect();
  const keyOf = (c) => c.dataset.slot || c.dataset.det;
  const seen = [...s.querySelectorAll(items)].filter(c => { const b = c.getBoundingClientRect(); return b.width > 0 && b.left >= r.left - 1 && b.right <= r.right + 1; })
    .map(c => [keyOf(c), Math.round(c.getBoundingClientRect().left - r.left)]);
  return { left: s.scrollLeft, max: s.scrollWidth - s.clientWidth, top: Math.round(r.top), seen }; }"""
WHERE = """([sel, items, seen]) => { const s = document.querySelector(sel); if (!s) return null; const r = s.getBoundingClientRect();
  const all = [...s.querySelectorAll(items)];
  for (const [k, x] of seen) { const c = all.find(c => (c.dataset.slot || c.dataset.det) === k); if (c) return [k, x, Math.round(c.getBoundingClientRect().left - r.left)]; }
  return null; }"""


def check_generic(page, sel, items, act, name):
    """act(page, before) causes the redraw; the first image that was in view (still there) must stay at its pixel, the
    scroller at its place on the page (or, the content being shorter, at its end)."""
    before = page.evaluate(SEEN, [sel, items])
    act(page, before)
    page.wait_for_timeout(2000)
    after = page.evaluate(SEEN, [sel, items])
    got = page.evaluate(WHERE, [sel, items, before["seen"]]) if after else None
    ok = bool(after and got and abs(got[1] - got[2]) <= 1 and abs(after["top"] - before["top"]) <= 2)
    clamped = bool(after and got and not ok and after["left"] >= after["max"] - 1 and got[2] < got[1])
    n = name
    while n in res:
        n += "'"
    res[n] = {"ok": ok, "clamped_at_end": clamped, "before": before, "after": after, "first_kept": got}


def check(page, sel, key, name):
    before = page.evaluate(STATE, sel)
    cell = page.locator(f'{sel} [data-slot="{before["anchor"]}"] .img-cell').first
    cell.hover()
    page.keyboard.press(key)
    page.wait_for_timeout(1800)
    after = page.evaluate(STATE, sel)
    got = page.evaluate(AT, [sel, before["seen"]])  # the first image that was in view and still is: at the same place
    x_after = got
    ok = after is not None and got is not None and abs(got[1] - got[2]) <= 1 and abs(after["stripTop"] - before["stripTop"]) <= 2
    clamped = after is not None and got is not None and not ok and after["left"] >= after["max"] - 1 and (got[2] < got[1])
    n = f"{name} {key}"
    while n in res:
        n += "'"
    res[n] = {"clamped_at_end": clamped, "ok": ok, "before": before, "anchor_x_after": x_after, "scrollLeft_after": after and after["left"], "page_y_after": after and after["y"]}
    page.mouse.move(2, 2)


with sync_playwright() as p:
    b = p.chromium.launch()
    page = b.new_context(viewport={"width": 1000, "height": 900}).new_page()
    page.on("console", lambda m: console.append(f"{m.type}: {m.text}") if m.type == "error" else None)
    page.on("pageerror", lambda e: console.append(f"pageerror: {e}"))
    # ---- the split session strip on the Person page
    page.goto(f"{BASE}/people/{BIG}")
    page.wait_for_selector(".tl-toolbar")
    page.wait_for_timeout(1500)
    page.locator(".fold-all button").first.click()  # open all tracks
    page.wait_for_timeout(1500)
    for _ in range(6):  # unfold camera lanes until tracklet rows show
        if page.locator(".trk-row:visible").count():
            break
        heads = page.locator(".lane-row .fold-btn:visible")
        if heads.count():
            heads.first.click()
        page.wait_for_timeout(800)
    big = page.locator(".trk-row:visible").first
    big.scroll_into_view_if_needed()
    big.click(position={"x": 8, "y": 8})
    page.keyboard.press("3")
    page.wait_for_selector(".ss-strip .img-cell", timeout=20000)
    page.wait_for_timeout(2500)
    sel = ".strip-panel.session .ss-strip"
    page.evaluate("(sel) => { const s = document.querySelector(sel); s.scrollLeft = s.scrollWidth; }", sel)
    page.wait_for_timeout(300)
    page.locator(sel).scroll_into_view_if_needed()
    page.screenshot(path=str(OUT / "s1_session_scrolled.png"))
    for key in ["k", "c", "l", "p", "p", "m", "m", "u", "u", "b", "b", "f"]:
        check(page, sel, key, "session strip")
    page.screenshot(path=str(OUT / "s2_session_after_keys.png"))
    # zoom inside the strip (expand) keeps the page where it is
    y0 = page.evaluate("scrollY")
    z = page.locator(f"{sel} .zoom").first
    if z.count():
        z.click()
        page.wait_for_timeout(1500)
        res["session zoom: page y kept"] = {"ok": page.evaluate("scrollY") == y0, "before": y0, "after": page.evaluate("scrollY")}
        # zoom out comes back to where the wider strip was (owner, 2026-12-03: it went back to the tracklet's start)
        page.locator(".strip-panel.session .nav button").first.click()
        page.wait_for_timeout(3500)  # (the strip is put back for 3 s unless the person moves it: a script's scroll is not theirs)
        page.evaluate("(sel) => { const s = document.querySelector(sel); s.scrollLeft = s.scrollWidth; }", sel)
        page.wait_for_timeout(600)
        before = page.evaluate(SEEN, [sel, "[data-slot]"])
        vis = page.locator(f"{sel} .zoom").all()
        zs = [b for b in vis if page.evaluate("([b, sel]) => { const r = document.querySelector(sel).getBoundingClientRect(); const x = b.getBoundingClientRect(); return x.left >= r.left && x.right <= r.right; }", [b.element_handle(), sel])]
        if zs and before and before["left"] > 0:
            zs[-1].click()
            page.wait_for_timeout(1500)
            page.evaluate("(sel) => { const s = document.querySelector(sel); s.scrollLeft = 0; }", sel)
            page.wait_for_timeout(400)
            page.locator(".strip-panel.session .nav button").first.click()
            page.wait_for_timeout(2500)
            got = page.evaluate(WHERE, [sel, "[data-slot]", before["seen"]])
            res["session zoom out: back where it was"] = {"ok": bool(got) and abs(got[1] - got[2]) <= 2 and page.evaluate("(sel) => document.querySelector(sel).scrollLeft", sel) > 0,
                                                        "before": before["left"], "found": got}
        else:
            res["session zoom out: back where it was"] = {"ok": False, "skipped": True, "zooms_in_view": len(zs), "strip": before and {k: before[k] for k in ("left", "max")}}
    page.keyboard.press("Escape")
    page.wait_for_timeout(500)
    page.keyboard.press("d")  # discard if asked
    page.wait_for_timeout(500)
    # ---- the viewer's "Over time" strip of a tracklet (T): a verdict key commits, the viewer reads itself again
    page.goto(f"{BASE}/people/{BIG}")
    page.wait_for_selector(".tl-toolbar")
    page.wait_for_timeout(1500)
    page.locator(".fold-all button").first.click()
    page.wait_for_timeout(1500)
    for _ in range(6):
        if page.locator(".trk-row:visible").count():
            break
        page.locator(".lane-row .fold-btn:visible").first.click()
        page.wait_for_timeout(800)
    row = page.locator(".trk-row:visible").nth(1)
    row.scroll_into_view_if_needed()
    row.locator("button.linkish", has=page.locator("kbd", has_text="T")).first.click()
    page.wait_for_selector(".strip-panel .ss-strip .img-cell", timeout=20000)
    page.wait_for_timeout(2500)
    sel2 = ".tl-list .strip-panel .ss-strip, .tools .strip-panel:not(.session) .ss-strip"
    sel2 = page.evaluate("() => { const s = document.querySelector('.strip-panel:not(.session) .ss-strip'); return s ? `.ss-strip[data-scroll='${s.dataset.scroll}']` : null; }") or sel2
    res["over-time strip selector"] = sel2
    page.evaluate("(sel) => { const s = document.querySelector(sel); s.scrollLeft = s.scrollWidth; }", sel2)
    page.wait_for_timeout(300)
    page.locator(sel2).scroll_into_view_if_needed()
    page.screenshot(path=str(OUT / "s4_overtime_scrolled.png"))
    for key in ["b", "f", "k", "c", "c", "l", "l"]:
        check(page, sel2, key, "over-time strip")
    page.screenshot(path=str(OUT / "s5_overtime_after_keys.png"))
    # ---- the Work page's neighbour strip of an image (work?det=): a verdict key commits, the view is read again
    det = json.loads(urllib.request.urlopen(urllib.request.Request(f"{_api}/edit/thumbs?identities={BIG}&k=3", headers={"X-Requested-With": "de2"})).read())["people"][str(BIG)]["thumbs"][1]
    page.set_viewport_size({"width": 760, "height": 900})
    page.goto(f"{BASE}/suggested?det={det}")
    page.wait_for_selector(".ring-strip .img-cell", timeout=30000)
    page.wait_for_timeout(1500)
    if page.locator("dialog.guide[open]").count():  # the first visit's "How Work goes"
        page.locator("dialog.guide[open] button").last.click()
    page.wait_for_timeout(1000)
    ring = ".ring-strip"
    res["ring strip overflows"] = page.evaluate("(sel) => { const s = document.querySelector(sel); return s.scrollWidth > s.clientWidth; }", ring)
    page.evaluate("(sel) => { const s = document.querySelector(sel); s.scrollLeft = s.scrollWidth; }", ring)
    page.wait_for_timeout(500)

    def key_over(k):
        def act(pg, before):
            pg.locator(f'{ring} .img-cell[data-det="{before["seen"][0][0]}"]').first.hover()
            pg.keyboard.press(k)
        return act
    for k in ["b", "f", "k", "c", "c", "k"]:
        check_generic(page, ring, ".img-cell[data-det]", key_over(k), f"ring strip {k}")
        page.mouse.move(2, 2)
    page.screenshot(path=str(OUT / "s6_ring_strip.png"))
    # ---- the track split's camera lanes (a whole track selected, Split): moving the moment redraws the lanes
    page.set_viewport_size({"width": 1000, "height": 900})
    page.goto(f"{BASE}/people/{BIG}")
    page.wait_for_selector(".tl-toolbar")
    page.wait_for_timeout(2000)
    page.locator(".track-head").first.click(position={"x": 160, "y": 10})  # (selects the track: its tracklets)
    page.wait_for_timeout(500)
    page.keyboard.press("3")
    page.wait_for_selector(".ts-thumbs img", timeout=30000)
    page.wait_for_timeout(2500)
    lane = page.evaluate("() => { const s = [...document.querySelectorAll('.ts-thumbs')].find(x => x.scrollWidth > x.clientWidth + 50); return s ? `.ts-thumbs[data-scroll='${s.dataset.scroll}']` : null; }")
    res["track lane overflows"] = lane is not None
    if lane:
        page.evaluate("(sel) => { const s = document.querySelector(sel); s.scrollLeft = s.scrollWidth / 2; }", lane)
        page.locator(lane).scroll_into_view_if_needed()
        page.wait_for_timeout(1500)
        for label, act in [("nudge ▶", lambda pg, b: pg.locator(".ts-controls button").nth(2).click()),
                           ("nudge ◀◀ 1 s", lambda pg, b: pg.locator(".ts-controls button").nth(0).click()),
                           ("K", lambda pg, b: pg.keyboard.press("k")), ("K again", lambda pg, b: pg.keyboard.press("k"))]:
            check_generic(page, lane, "img.thumb-img[data-det]", act, f"track lane {label}")
        page.screenshot(path=str(OUT / "s7_track_lanes.png"))
    # ---- the Recent answers panel keeps its scroll when it repaints (an undo-preview answer)
    page.set_viewport_size({"width": 1400, "height": 500})
    page.wait_for_timeout(800)
    page.goto(f"{BASE}/people/{BIG}")  # (fresh) - the panel repaints when its previews arrive
    page.wait_for_selector(".recent .rc-row")
    page.evaluate("() => { const s = document.querySelector('.recent'); s.scrollTop = 120; }")
    t0 = page.evaluate("() => document.querySelector('.recent').scrollTop")
    page.wait_for_timeout(2500)  # the undo previews arrive and the panel is painted again
    t1 = page.evaluate("() => document.querySelector('.recent').scrollTop")
    res["recent panel repaint"] = {"ok": t0 == t1 and t0 > 0, "before": t0, "after": t1}
    # ---- Unassigned: expanding a box above keeps the box being looked at in place
    page.set_viewport_size({"width": 1400, "height": 900})
    page.goto(f"{BASE}/people?view=unassigned")
    page.wait_for_selector(".frag-card")
    page.wait_for_timeout(2000)
    page.mouse.wheel(0, 600)
    page.wait_for_timeout(800)
    look = page.evaluate("() => { const c = [...document.querySelectorAll('.frag-card')].find(c => c.getBoundingClientRect().top > 150); return c && c.dataset.identity; }")
    pos = "(id) => document.querySelector(`.frag-card[data-identity='${id}']`).getBoundingClientRect().top"
    top0 = page.evaluate(pos, look)
    y0 = page.evaluate("scrollY")
    page.locator(f".frag-card[data-identity='{look}'] .frag-more-btn").click()
    page.wait_for_timeout(3000)
    res["unassigned expand (the box clicked stays)"] = {"ok": abs(page.evaluate(pos, look) - top0) < 2 and page.evaluate("scrollY") == y0,
                                                        "box": look, "top_before": top0, "top_after": page.evaluate(pos, look)}
    page.locator(f".frag-card[data-identity='{look}'] .frag-more-btn").click()
    page.wait_for_timeout(500)
    res["unassigned collapse (the box clicked stays)"] = {"ok": abs(page.evaluate(pos, look) - top0) < 2, "top_after": page.evaluate(pos, look)}
    first = page.locator(".frag-card").first
    page.screenshot(path=str(OUT / "s3_unassigned_expand_above.png"))
    b.close()
res["console"] = console
(OUT / "scroll.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
print(json.dumps({k: ((v["ok"] or ("clamped" if v.get("clamped_at_end") else False)) if isinstance(v, dict) else v) for k, v in res.items()}, indent=1))
