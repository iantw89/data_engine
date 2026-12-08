"""The labelers' guide inside the application: the Guide page (``static/pages/guide.js``) and ``guide-publish``.

The guide's text is owned by the guide writer and lives in the repository at ``docs/labeler_guide/`` (``guia.md``, the
Spanish master; ``guide.en.md``; ``images/``). The server does not read it there: it reads ``<data root>/_guide/``
at request time, so a corrected guide reaches the labelers without a release (a release rebuilds the image from the
``live`` checkout; the data root is mounted, not baked in). ``python -m de2 guide-publish`` copies the repository's
guide into ``_guide`` (``publish``): a complete new folder written beside it, then swapped in.

Routes (behind sign-in; every role, ``auth.LABELER_API``):

* ``GET /api/guide?lang=en|es`` -> ``{available: false}`` when there is no guide, else ``{available: true, lang,
  asked, title, html, toc: [{level, id, text}]}``. ``lang`` is the language served: the asked one, or the other one
  when only that file exists. ``html`` is the Markdown rendered to safe HTML (``render``).
* ``GET /api/guide/images/{name}``: a file of ``_guide/images`` (only a plain file name of an image type; nothing
  else of the data root is reachable).

Neither opens a recording or takes any lock.

The renderer is small on purpose (no Markdown package is in both the shared venv and the container image): ATX
headings (with ``g-`` anchors), paragraphs, ordered and bulleted lists (nested, tight or loose), pipe tables,
block quotes, fenced code, horizontal rules; inline code, bold, italic, links, images, autolinks, backslash escapes
and hard breaks. Raw HTML in the source is escaped, never passed through. A link keeps only an http, https or
mailto scheme (or none: a relative link or an anchor); any other (``javascript:``, ``data:``...) is shown as its
text without a link. An image is shown only from ``images/<name>`` (rewritten to the images route); any other is
shown as its alternative text. Not supported (shown as plain paragraphs): setext headings, indented code blocks,
reference links, footnotes, HTML entities (shown literally).
"""
from __future__ import annotations

import html
import os
import re
import shutil
import string
import time
import unicodedata
from pathlib import Path

from fastapi import APIRouter, Query, Request
from fastapi.responses import FileResponse

from .errors import AppError

FOLDER = "_guide"                                  # under the data root
FILES = {"es": "guia.md", "en": "guide.en.md"}     # the interface's language -> the guide's file
IMAGES = "images"
IMAGE_TYPES = {".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".gif": "image/gif",
               ".webp": "image/webp"}               # no SVG: it can carry script
IMAGE_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")
IMAGE_ROUTE = "/api/guide/images/"


# =========================================================================== the renderer
_PUNCT = string.punctuation
_ESCAPED = re.compile(r"\\([" + re.escape(_PUNCT) + r"])")
_HEADING = re.compile(r"^ {0,3}(#{1,6})(?:[ \t]+(.*?))?(?:[ \t]+#+)?[ \t]*$")
_HR = re.compile(r"^ {0,3}([-*_])(?:[ \t]*\1){2,}[ \t]*$")
_FENCE = re.compile(r"^( {0,3})(`{3,}|~{3,})(.*)$")
_QUOTE = re.compile(r"^ {0,3}> ?(.*)$")
_ITEM = re.compile(r"^( {0,3})([-*+]|\d{1,9}[.)])([ \t]+|$)(.*)$")
_TABLE_DELIM = re.compile(r"^[ \t]*\|?[ \t]*:?-+:?[ \t]*(\|[ \t]*:?-+:?[ \t]*)*\|?[ \t]*$")
_SCHEME = re.compile(r"^([A-Za-z][A-Za-z0-9+.\-]*):")
_SAFE_SCHEMES = ("http", "https", "mailto")
_IMAGE_SRC = re.compile(r"^(?:\./)?images/([^/\\?#]+)$")
_TAG = re.compile(r"<[^>]*>")


def _esc(text: str) -> str:
    return html.escape(text, quote=True)


def _blank(line: str) -> bool:
    return not line.strip()


def _indent(line: str) -> int:
    return len(line) - len(line.lstrip(" "))


def _starts_block(line: str) -> bool:
    """Whether ``line`` begins a block that ends a paragraph (CommonMark: an ordered list interrupts a paragraph only
    when it starts at 1)."""
    if _HEADING.match(line) or _HR.match(line) or _FENCE.match(line) or _QUOTE.match(line):
        return True
    m = _ITEM.match(line)
    if m and m.group(4).strip():
        marker = m.group(2)
        return not marker[0].isdigit() or int(marker[:-1]) == 1
    return False


def slug(text: str, taken: set) -> str:
    """The anchor of a heading: ``g-`` + the anchor GitHub gives it (lower case, punctuation dropped, each space a
    hyphen, accents kept; a repeated one gets -1, -2...), so a link written for the Markdown preview (``#paso-5``)
    works here too (``_Inline.link`` adds the prefix). The prefix keeps anchors clear of the application's own ids."""
    base = re.sub(r"[^\w\- ]", "", unicodedata.normalize("NFC", text).strip().lower()).replace(" ", "-") or "section"
    out, k = f"g-{base}", 1
    while out in taken:
        out, k = f"g-{base}-{k}", k + 1
    taken.add(out)
    return out


def safe_url(url: str) -> str | None:
    """The link target, or None when it must not be a link: only http, https, mailto or no scheme (relative, anchor).
    Browsers ignore control characters and spaces inside a scheme, so they are dropped before it is read."""
    target = _ESCAPED.sub(r"\1", url.strip())
    m = _SCHEME.match(re.sub(r"[\x00-\x20\x7f]", "", target))
    if m and m.group(1).lower() not in _SAFE_SCHEMES:
        return None
    return target


def image_src(url: str) -> str | None:
    """``images/<name>`` -> the images route; anything else (another folder, a remote address) -> None."""
    m = _IMAGE_SRC.match(_ESCAPED.sub(r"\1", url.strip()))
    if not m or not IMAGE_NAME.match(m.group(1)) or Path(m.group(1)).suffix.lower() not in IMAGE_TYPES:
        return None
    return IMAGE_ROUTE + m.group(1)


class _Inline:
    """Inline Markdown -> HTML. Code spans, links, images, autolinks and escapes become placeholders first; the rest is
    escaped, then emphasis is read from it, then the placeholders are put back."""

    def __init__(self) -> None:
        self.held: list[str] = []

    def hold(self, piece: str) -> str:
        self.held.append(piece)
        return f"\ue000{len(self.held) - 1}\ue001"

    def render(self, text: str) -> str:
        out, i, n = [], 0, len(text)
        plain = []

        def flush():
            if plain:
                out.append(_esc("".join(plain)))
                plain.clear()

        while i < n:
            c = text[i]
            if c == "\\" and i + 1 < n and text[i + 1] in _PUNCT:
                flush()
                out.append(self.hold(_esc(text[i + 1])))
                i += 2
                continue
            if c == "\\" and i + 1 < n and text[i + 1] == "\n":
                flush()
                out.append(self.hold("<br>"))
                i += 2
                continue
            if c == "`":
                run = len(text[i:]) - len(text[i:].lstrip("`"))
                fence = "`" * run
                end = text.find(fence, i + run)
                while end != -1 and end + run < n and text[end + run] == "`":
                    end = text.find(fence, end + run + 1)
                if end != -1:
                    code = text[i + run:end].replace("\n", " ")
                    if code.startswith(" ") and code.endswith(" ") and code.strip():
                        code = code[1:-1]
                    flush()
                    out.append(self.hold(f"<code>{_esc(code)}</code>"))
                    i = end + run
                    continue
                plain.append(fence)
                i += run
                continue
            if c == "<":
                m = re.match(r"<((?:https?://|mailto:)[^\s<>]+)>", text[i:])
                if m:
                    flush()
                    out.append(self.hold(self.link(m.group(1), _esc(m.group(1)))))
                    i += m.end()
                    continue
            if c == "!" and text.startswith("![", i):
                found = self.bracket(text, i + 1)
                if found:
                    label, url, end = found
                    src = image_src(url)
                    flush()
                    alt = _esc(_TAG.sub("", _Inline().render(label)))
                    out.append(self.hold(f'<img src="{_esc(src)}" alt="{alt}" loading="lazy">' if src
                                         else f'<span class="guide-noimage">[{alt}]</span>'))
                    i = end
                    continue
            if c == "[":
                found = self.bracket(text, i)
                if found:
                    label, url, end = found
                    flush()
                    out.append(self.hold(self.link(url, _Inline().render(label))))
                    i = end
                    continue
            plain.append(c)
            i += 1
        flush()
        body = "".join(out)
        body = re.sub(r" {2,}\n", "<br>\n", body)
        body = re.sub(r"(?<![\w*])\*\*(?=\S)(.+?)(?<=\S)\*\*(?![\w*])|(?<!\w)__(?=\S)(.+?)(?<=\S)__(?!\w)",
                      lambda m: f"<strong>{m.group(1) or m.group(2)}</strong>", body, flags=re.S)
        body = re.sub(r"(?<![\w*])\*(?=[^\s*])(.+?)(?<=[^\s*])\*(?![\w*])|(?<!\w)_(?=[^\s_])(.+?)(?<=[^\s_])_(?!\w)",
                      lambda m: f"<em>{m.group(1) or m.group(2)}</em>", body, flags=re.S)
        count = 1
        while count:  # a held piece may hold others (a link's label)
            body, count = re.subn(r"\ue000(\d+)\ue001", lambda m: self.held[int(m.group(1))], body)
        return body

    @staticmethod
    def bracket(text: str, i: int):
        """``[label](url "title")`` starting at ``text[i] == '['`` -> (label, url, end) or None."""
        depth, j = 0, i
        while j < len(text):
            if text[j] == "\\":
                j += 2
                continue
            if text[j] == "[":
                depth += 1
            elif text[j] == "]":
                depth -= 1
                if depth == 0:
                    break
            j += 1
        if j >= len(text) or not text.startswith("(", j + 1):
            return None
        m = re.match(r"\(\s*(<[^<>\n]*>|[^\s()]*(?:\([^\s()]*\)[^\s()]*)*)(?:\s+(?:\"[^\"]*\"|'[^']*'))?\s*\)", text[j + 1:])
        if not m:
            return None
        url = m.group(1)
        if url.startswith("<") and url.endswith(">"):
            url = url[1:-1]
        return text[i + 1:j], url, j + 1 + m.end()

    @staticmethod
    def link(url: str, label_html: str) -> str:
        target = safe_url(url)
        if target is None:
            return f'<span class="guide-nolink">{label_html}</span>'
        if target.startswith("#"):
            target = "#g-" + target[1:]  # an anchor of this guide (slug)
        external = bool(_SCHEME.match(target)) or target.startswith("//")
        extra = ' target="_blank" rel="noopener noreferrer"' if external else ""
        return f'<a href="{_esc(target)}"{extra}>{label_html}</a>'


def _inline(text: str) -> str:
    return _Inline().render(text.strip().replace("\ue000", "").replace("\ue001", ""))


def _cells(line: str) -> list[str]:
    row = line.strip()
    if row.startswith("|"):
        row = row[1:]
    if row.endswith("|") and not row.endswith("\\|"):
        row = row[:-1]
    cells, cur, i = [], [], 0
    while i < len(row):
        if row[i] == "\\" and i + 1 < len(row) and row[i + 1] == "|":
            cur.append("|")
            i += 2
            continue
        if row[i] == "|":
            cells.append("".join(cur))
            cur = []
        else:
            cur.append(row[i])
        i += 1
    cells.append("".join(cur))
    return [c.strip() for c in cells]


class _Blocks:
    def __init__(self) -> None:
        self.taken: set = set()
        self.toc: list[dict] = []
        self.title = ""

    def parse(self, lines: list[str]) -> list[tuple[str, str]]:
        """Blocks of ``lines`` -> [(kind, html)]; kind 'p' marks a paragraph (unwrapped in a tight list)."""
        out: list[tuple[str, str]] = []
        i, n = 0, len(lines)
        while i < n:
            line = lines[i]
            if _blank(line):
                i += 1
                continue
            m = _FENCE.match(line)
            if m:
                pad, fence = len(m.group(1)), m.group(2)
                body = []
                i += 1
                while i < n and not re.match(rf"^ {{0,3}}{re.escape(fence[0])}{{{len(fence)},}}[ \t]*$", lines[i]):
                    body.append(lines[i][min(pad, _indent(lines[i])):])
                    i += 1
                i += 1
                out.append(("pre", f"<pre><code>{_esc(chr(10).join(body))}</code></pre>"))
                continue
            m = _HEADING.match(line)
            if m:
                level, text = len(m.group(1)), (m.group(2) or "").strip()
                inner = _inline(text)
                plain = html.unescape(_TAG.sub("", inner)).strip()
                anchor = slug(plain, self.taken)
                if level == 1 and not self.title:
                    self.title = plain
                if level in (2, 3):
                    self.toc.append({"level": level, "id": anchor, "text": plain})
                out.append(("h", f'<h{level} id="{anchor}">{inner}</h{level}>'))
                i += 1
                continue
            if _HR.match(line):
                out.append(("hr", "<hr>"))
                i += 1
                continue
            if _QUOTE.match(line):
                body = []
                while i < n and not _blank(lines[i]):
                    q = _QUOTE.match(lines[i])
                    if q:
                        body.append(q.group(1))
                    elif body and not _starts_block(lines[i]):
                        body.append(lines[i])  # a lazy continuation of the quoted paragraph
                    else:
                        break
                    i += 1
                inner = "".join(h for _k, h in self.parse(body))
                out.append(("quote", f"<blockquote>{inner}</blockquote>"))
                continue
            m = _ITEM.match(line)
            if m:
                i = self.list_(lines, i, out)
                continue
            if "|" in line and i + 1 < n and _TABLE_DELIM.match(lines[i + 1]) and "|" in lines[i + 1] + line:
                i = self.table(lines, i, out)
                continue
            para = [line.lstrip()]  # trailing spaces kept: two make a hard break
            i += 1
            while i < n and not _blank(lines[i]) and not _starts_block(lines[i]):
                if "|" in lines[i] and i + 1 < n and _TABLE_DELIM.match(lines[i + 1]):
                    break
                para.append(lines[i].lstrip())
                i += 1
            out.append(("p", f"<p>{_inline(chr(10).join(para))}</p>"))
        return out

    def list_(self, lines: list[str], i: int, out: list) -> int:
        first = _ITEM.match(lines[i])
        ordered = first.group(2)[0].isdigit()
        kind = first.group(2)[-1]  # the bullet character, or the delimiter after the number
        start = int(first.group(2)[:-1]) if ordered else 1
        items: list[list[str]] = []
        loose = False
        n = len(lines)
        while i < n:
            m = _ITEM.match(lines[i])
            if not m or m.group(2)[0].isdigit() != ordered or m.group(2)[-1] != kind:
                break
            spaces = len(m.group(3).expandtabs(4))
            content = m.group(4)
            if not content.strip() or spaces > 4:
                width = len(m.group(1)) + len(m.group(2)) + 1
                body = [(" " * (spaces - 1) if spaces > 4 else "") + content]
            else:
                width = len(m.group(1)) + len(m.group(2)) + spaces
                body = [content]
            i += 1
            while i < n:
                line = lines[i]
                if _blank(line):
                    body.append("")
                    i += 1
                    continue
                if _indent(line) >= width:
                    body.append(line[width:])
                    i += 1
                    continue
                if body[-1] == "" or _starts_block(line) or _ITEM.match(line):
                    break
                body.append(line.strip())  # a lazy continuation of the item's paragraph
                i += 1
            trailing = 0
            while body and body[-1] == "":
                body.pop()
                trailing += 1
            if "" in body:
                loose = True
            items.append(body)
            if trailing and i < n:
                nxt = _ITEM.match(lines[i])
                if nxt and nxt.group(2)[0].isdigit() == ordered and nxt.group(2)[-1] == kind:
                    loose = True
        rendered = []
        for body in items:
            blocks = self.parse(body)
            if not loose:
                parts = [re.sub(r"^<p>(.*)</p>$", r"\1", h, flags=re.S) if k == "p" else h for k, h in blocks]
            else:
                parts = [h for _k, h in blocks]
            rendered.append(f"<li>{''.join(parts)}</li>")
        tag = "ol" if ordered else "ul"
        attr = f' start="{start}"' if ordered and start != 1 else ""
        out.append(("list", f"<{tag}{attr}>{''.join(rendered)}</{tag}>"))
        return i

    def table(self, lines: list[str], i: int, out: list) -> int:
        head = _cells(lines[i])
        aligns = []
        for cell in _cells(lines[i + 1]):
            left, right = cell.startswith(":"), cell.endswith(":")
            aligns.append("center" if left and right else "right" if right else "left" if left else "")
        i += 2
        rows = []
        while i < len(lines) and not _blank(lines[i]) and "|" in lines[i] and not _starts_block(lines[i]):
            rows.append(_cells(lines[i]))
            i += 1

        def cell(tag: str, k: int, text: str) -> str:
            align = aligns[k] if k < len(aligns) else ""
            cls = f' class="al-{align}"' if align else ""
            return f"<{tag}{cls}>{_inline(text)}</{tag}>"

        width = len(head)
        thead = "<tr>" + "".join(cell("th", k, c) for k, c in enumerate(head)) + "</tr>"
        body = "".join("<tr>" + "".join(cell("td", k, (r + [""] * width)[k]) for k in range(width)) + "</tr>"
                       for r in rows)
        out.append(("table", f'<div class="guide-table"><table><thead>{thead}</thead><tbody>{body}</tbody></table></div>'))
        return i


def render(text: str) -> dict:
    """Markdown -> ``{title, html, toc}``: safe HTML (raw HTML escaped), the first level-1 heading as the title, and
    the level-2 and level-3 headings for the table of contents."""
    lines = text.replace("\r\n", "\n").replace("\r", "\n").expandtabs(4).split("\n")
    blocks = _Blocks()
    body = "\n".join(h for _k, h in blocks.parse(lines))
    return {"title": blocks.title, "html": body, "toc": blocks.toc}


# =========================================================================== reading _guide
def folder(data_root: Path) -> Path:
    return Path(data_root) / FOLDER


def read(data_root: Path, lang: str) -> dict:
    """The guide in ``lang`` (the other language when only that file exists), rendered; ``{available: False}`` when
    ``_guide`` holds neither. Read and rendered at every request (a few milliseconds): nothing is kept."""
    base = folder(data_root)
    for served in (lang, *[x for x in FILES if x != lang]):
        try:
            text = (base / FILES[served]).read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError):
            continue  # absent, or being swapped in by guide-publish: try the other language, else "not available"
        return {"available": True, "lang": served, "asked": lang, **render(text)}
    return {"available": False, "asked": lang}


def image_path(data_root: Path, name: str) -> Path | None:
    """The image ``name`` of ``_guide/images``, or None: only a plain file name of an image type, resolved inside
    that folder (no traversal, no link out of it)."""
    if not IMAGE_NAME.match(name) or Path(name).suffix.lower() not in IMAGE_TYPES:
        return None
    images = (folder(data_root) / IMAGES).resolve()
    path = (images / name).resolve()
    if path.parent != images or not path.is_file():
        return None
    return path


router = APIRouter()


@router.get("/api/guide")
def guide(request: Request, lang: str = Query("en", pattern="^(en|es)$")) -> dict:
    return read(request.app.state.data_root, lang)


@router.get("/api/guide/images/{name}")
def guide_image(request: Request, name: str) -> FileResponse:
    path = image_path(request.app.state.data_root, name)
    if path is None:
        raise AppError(404, "error.not_found")
    return FileResponse(path, media_type=IMAGE_TYPES[path.suffix.lower()], headers={"Cache-Control": "no-cache"})


# =========================================================================== guide-publish
class Refused(ValueError):
    """The source folder holds something that is not the guide (``publish`` copies nothing)."""


def check_source(source: Path) -> tuple[list[Path], list[Path]]:
    """The files to copy from ``source``: ``.md`` files at its top level and image files in ``images/``. Hidden files
    (``.gitkeep``) are skipped. Anything else (another folder, another type, a link) refuses the whole copy."""
    source = Path(source)
    if not source.is_dir():
        raise Refused(f"no folder {source}")
    texts, images, bad = [], [], []
    for path in sorted(source.iterdir()):
        if path.name.startswith("."):
            continue
        if path.is_symlink():
            bad.append(path)
        elif path.is_dir() and path.name == IMAGES:
            for image in sorted(path.iterdir()):
                if image.name.startswith("."):
                    continue
                if (image.is_symlink() or not image.is_file() or not IMAGE_NAME.match(image.name)
                        or image.suffix.lower() not in IMAGE_TYPES):
                    bad.append(image)
                else:
                    images.append(image)
        elif path.is_file() and path.suffix.lower() == ".md":
            texts.append(path)
        else:
            bad.append(path)
    if bad:
        raise Refused("not a guide file (only .md here and images in images/): " + ", ".join(str(p) for p in bad))
    if not any(p.name in FILES.values() for p in texts):
        raise Refused(f"neither {' nor '.join(FILES.values())} in {source}")
    return texts, images


def _retry(action, *args, tries: int = 50, wait: float = 0.1):
    """A rename on Windows fails while a reader has a file of the folder open (the server reads for milliseconds)."""
    for attempt in range(tries):
        try:
            return action(*args)
        except PermissionError:
            if attempt == tries - 1:
                raise
            time.sleep(wait)
    return None


def publish(source: Path, data_root: Path) -> dict:
    """Copy the guide at ``source`` into ``<data_root>/_guide``: checked first (``check_source``), written whole to a
    new folder beside it, then swapped in (the old folder renamed aside, the new one renamed into place, the old one
    deleted). Writes nothing else of the data root."""
    texts, images = check_source(source)
    root = Path(data_root)
    if not root.is_dir():
        raise Refused(f"no data root {root}")
    stamp = f"{time.strftime('%Y%m%d-%H%M%S')}-{os.getpid()}"
    target = root / FOLDER
    fresh, old = root / f"{FOLDER}.new-{stamp}", root / f"{FOLDER}.old-{stamp}"
    try:
        (fresh / IMAGES).mkdir(parents=True)
        for path in texts:
            shutil.copyfile(path, fresh / path.name)
        for path in images:
            shutil.copyfile(path, fresh / IMAGES / path.name)
        if target.exists():
            _retry(os.replace, target, old)
        _retry(os.replace, fresh, target)
    except BaseException:
        if old.exists() and not target.exists():
            os.replace(old, target)  # put the previous guide back
        shutil.rmtree(fresh, ignore_errors=True)
        raise
    shutil.rmtree(old, ignore_errors=True)
    return {"guide": str(target), "texts": [p.name for p in texts], "images": [p.name for p in images]}
