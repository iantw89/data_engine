"""Rule 6 of docs/REDESIGN.md 12.7: a redraw never moves what the person is looking at. The mechanism is ONE place
(static/tools/kit.js: scrollers marked data-scroll keep their place across any redraw, fill keeps the keyboard cursor,
keepView keeps everything while the aids K C L change every image), so these checks keep every page inside it:
every class that scrolls is created with data-scroll, no page or tool replaces a part of the page except through fill,
and the aids run inside keepView. The browser check of the same rule per container (scroll a strip to the right, press
each detection key, the image looked at stays at the same pixel) is test_scroll_browser.py, run on demand."""
from __future__ import annotations

import re

from de2.web.app import STATIC

CSS = (STATIC / "tools" / "tools.css").read_text(encoding="utf-8") + (STATIC / "style.css").read_text(encoding="utf-8")
JS = {p.relative_to(STATIC).as_posix(): p.read_text(encoding="utf-8")
      for p in list((STATIC / "tools").glob("*.js")) + list((STATIC / "pages").glob("*.js"))}
# scrollers never redrawn themselves: an admin's command line, a dialog box (what is inside it redraws, it stays), a
# wide table of the guide (made by the server's renderer, guide.py; the Guide page is drawn once and never redrawn), the
# header's view-as dropdown (viewas.js, not a page part: its keyboard cursor scrolls the chosen account into view)
NOT_TOOLS = {"command", "panel-dialog", "guide-table", "view-as-list"}


def scrolling_classes() -> set[str]:
    out = set()
    css = re.sub(r"/\*.*?\*/", "", CSS, flags=re.S)
    for rule in re.finditer(r"([^{}]+)\{([^}]*)\}", css):
        if re.search(r"overflow(-[xy])?\s*:\s*(auto|scroll)", rule.group(2)):
            for sel in rule.group(1).split(","):
                m = re.fullmatch(r"\s*\.([a-z][a-z0-9-]*)\s*", sel)
                if m:
                    out.add(m.group(1))
    return out


def test_every_scroller_is_marked():
    classes = scrolling_classes() - NOT_TOOLS
    assert {"ss-strip", "ts-thumbs", "ring-strip", "recent"} <= classes, classes
    for cls in sorted(classes):
        made = [line for src in JS.values() for line in src.splitlines()
                if re.search(rf"class: [`'][^`']*(?<![\w-]){re.escape(cls)}(?![\w-])", line)]
        assert made, f"{cls}: no element is created with this class"
        for line in made:
            assert "data-scroll" in line, f"{cls} is created without data-scroll: {line.strip()[:160]}"


def test_parts_of_a_page_are_redrawn_only_through_fill():
    allowed = {"tools/kit.js", "pages/admin.js", "pages/publish.js"}  # fill itself; admin pages: no scrollers, no images
    for name, src in JS.items():
        if name in allowed:
            continue
        for line in src.splitlines():
            if ".replaceChildren(" in line or "innerHTML" in line:
                # emptying a list, or a filmstrip's clipped crops (overflow: hidden, no scroll)
                assert ".replaceChildren()" in line or "box.replaceChildren(...node._crops())" in line, f"{name}: {line.strip()[:160]}"


def test_the_one_mechanism_is_in_kit_and_the_aids_use_it():
    kit = JS["tools/kit.js"]
    assert "new MutationObserver" in kit and "data-scroll" in kit and "export function keepView" in kit
    assert "export function fill" in kit and "noteFocus(node)" in kit
    keys = JS["tools/keys.js"]
    for key in ("K", "C", "L"):
        line = next(x for x in keys.splitlines() if f"keys: ['{key}']" in x)
        assert "keepView(" in line, line
    # no ad-hoc scroll restoring elsewhere (window placement stays kit.keepPlace's)
    for name, src in JS.items():
        if name != "tools/kit.js":
            assert "scrollLeft =" not in src and "scrollLeft=" not in src, name
