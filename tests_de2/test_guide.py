"""The labelers' guide (de2.web.guide): the Markdown renderer (safe HTML only), the routes for every role and for
nobody signed in, images only from the guide's own folder, the missing-guide state, and guide-publish.

Everything runs in a temporary data root; the real guide (docs/labeler_guide) is only read."""
from __future__ import annotations

import re
import sqlite3
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from accounts import accounts, login
from de2 import cli
from de2.web import guide
from de2.web.app import STATIC, create_app

REPO_GUIDE = Path(__file__).resolve().parents[1] / "docs" / "labeler_guide"
PNG = (b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00\x00\x01\x00\x00\x00\x01\x08\x06\x00\x00\x00\x1f\x15\xc4\x89"
       b"\x00\x00\x00\rIDATx\x9cc\xf8\x0f\x00\x00\x01\x01\x00\x05\x18\xd8N\x00\x00\x00\x00IEND\xaeB`\x82")


def html(md: str) -> str:
    return guide.render(md)["html"]


# --------------------------------------------------------------------------- the renderer
def test_blocks_render():
    out = guide.render("""# Title *one*

Intro with **bold**, *italic*, _also_, __strong__ and `code <b>`.

## 1. First part

1. one
2. two
   - nested a
   - nested b
3. three

- tight
- list

> a quote
> on two lines

| Key | Does |
|:---|---:|
| **Y** | yes \\| no |
| N |

---

```
<raw> & code
```

### Sub part
""")
    h = out["html"]
    assert out["title"] == "Title one"
    assert '<h1 id="g-title-one">Title <em>one</em></h1>' in h
    assert "<strong>bold</strong>" in h and "<em>italic</em>" in h and "<em>also</em>" in h and "<strong>strong</strong>" in h
    assert "<code>code &lt;b&gt;</code>" in h
    assert "<ol><li>one</li><li>two<ul><li>nested a</li><li>nested b</li></ul></li><li>three</li></ol>" in h
    assert "<ul><li>tight</li><li>list</li></ul>" in h
    assert "<blockquote><p>a quote\non two lines</p></blockquote>" in h
    assert '<th class="al-left">Key</th><th class="al-right">Does</th>' in h
    assert '<td class="al-left"><strong>Y</strong></td><td class="al-right">yes | no</td>' in h
    assert '<td class="al-left">N</td><td class="al-right"></td>' in h  # a short row is filled
    assert "<hr>" in h
    assert "<pre><code>&lt;raw&gt; &amp; code</code></pre>" in h
    assert out["toc"] == [{"level": 2, "id": "g-1-first-part", "text": "1. First part"},
                          {"level": 3, "id": "g-sub-part", "text": "Sub part"}]


def test_loose_list_items_keep_paragraphs_and_numbering_starts_where_written():
    h = html("3. first\n\n   more of first\n\n4. second\n")
    assert h == '<ol start="3"><li><p>first</p><p>more of first</p></li><li><p>second</p></li></ol>'
    lazy = html("- an item\ncontinued lazily\n- next\n")
    assert lazy == "<ul><li>an item\ncontinued lazily</li><li>next</li></ul>"


def test_headings_get_unique_prefixed_anchors_and_anchor_links_follow():
    h = html("## Paso 2. Conocer a la gente (5 minutos)\n\n## Paso 2. Conocer a la gente (5 minutos)\n\n"
             "## Progress\n\nSee [step 2](#paso-2-conocer-a-la-gente-5-minutos).\n")
    assert 'id="g-paso-2-conocer-a-la-gente-5-minutos"' in h and 'id="g-paso-2-conocer-a-la-gente-5-minutos-1"' in h
    assert 'id="g-progress"' in h  # never the application's own ids (the header's #progress)
    assert '<a href="#g-paso-2-conocer-a-la-gente-5-minutos">step 2</a>' in h


def test_raw_html_is_escaped_never_passed_through():
    h = html('<script>alert(1)</script>\n\nText <img src=x onerror=alert(1)> and <b>bold</b>.\n\n'
             '| <i>cell</i> |\n|---|\n| <iframe src=x> |\n\n# <svg onload=alert(1)>\n')
    assert "<script" not in h and "<img" not in h and "<b>" not in h and "<i>" not in h and "<iframe" not in h
    assert "<svg" not in h
    assert "&lt;script&gt;alert(1)&lt;/script&gt;" in h and "&lt;b&gt;bold&lt;/b&gt;" in h
    assert "onerror=alert(1)&gt;" in h  # shown as text
    # whatever the source, the only tags are the renderer's own
    tags = set(re.findall(r"<(/?[a-z0-9]+)", h))
    assert tags <= {"p", "/p", "table", "/table", "thead", "/thead", "tbody", "/tbody", "tr", "/tr", "th", "/th",
                    "td", "/td", "div", "/div", "h1", "/h1"}, tags


@pytest.mark.parametrize("url", ["javascript:alert(1)", "JaVaScRiPt:alert(1)", " javascript:alert(1)",
                                 "java\tscript:alert(1)", "java\\:script:alert(1)", "javascript&#58;alert(1)",
                                 "data:text/html,<script>alert(1)</script>", "vbscript:msgbox", "file:///C:/x"])
def test_dangerous_links_are_not_links(url):
    h = html(f"[click]({url}) and <{url}>")
    if "&#58;" in url:  # not decoded: a harmless relative address, the entity shown literally
        assert 'href="javascript&amp;#58;alert(1)"' in h
        return
    assert "<a " not in h, h  # its text, never a link (a space or tab in it: not even read as a link)


def test_safe_links_keep_their_target_and_external_ones_open_apart():
    h = html("[a](https://example.com/x?y=1&z=2) [b](mailto:x@example.com) [c](/r/rec/work) [d](images/x.png) "
             '[e](https://example.com "a title") <https://example.org>')
    assert '<a href="https://example.com/x?y=1&amp;z=2" target="_blank" rel="noopener noreferrer">a</a>' in h
    assert '<a href="mailto:x@example.com" target="_blank" rel="noopener noreferrer">b</a>' in h
    assert '<a href="/r/rec/work">c</a>' in h and '<a href="images/x.png">d</a>' in h
    assert '<a href="https://example.com" target="_blank" rel="noopener noreferrer">e</a>' in h
    assert '<a href="https://example.org" target="_blank" rel="noopener noreferrer">https://example.org</a>' in h


def test_images_only_from_the_guide_images_folder():
    h = html('![The **Work** page](images/work_1.png) ![x](./images/b.jpg) ![remote](https://evil.example/x.png) '
             '![up](images/../signin.toml) ![svg](images/a.svg) ![deep](images/sub/a.png) ![q](images/a.png" onerror="x)')
    assert '<img src="/api/guide/images/work_1.png" alt="The Work page" loading="lazy">' in h
    assert '<img src="/api/guide/images/b.jpg" alt="x" loading="lazy">' in h
    assert h.count("<img") == 2
    for alt in ("remote", "up", "svg", "deep"):
        assert f'<span class="guide-noimage">[{alt}]</span>' in h
    assert all("onerror" not in tag for tag in re.findall(r"<img[^>]*>", h))


def test_escapes_breaks_and_brackets_that_are_not_links():
    h = html("\\*not em\\* and \\<b\\> and [hora] a [hora]: fine  \nnext line\\\nthird")
    assert "*not em*" in h and "&lt;b&gt;" in h and "[hora] a [hora]: fine<br>\nnext line<br>third" in h


def test_the_real_guide_renders_in_both_languages():
    for lang, name in guide.FILES.items():
        out = guide.render((REPO_GUIDE / name).read_text(encoding="utf-8"))
        assert out["title"] and len(out["toc"]) >= 8, lang
        assert "<table>" in out["html"] and "<ol>" in out["html"] and "<strong>" in out["html"]
        assert "**" not in re.sub(r"<code>.*?</code>", "", out["html"]), lang  # every bold was read
        assert len({x["id"] for x in out["toc"]}) == len(out["toc"])


# --------------------------------------------------------------------------- routes
@pytest.fixture()
def root(tmp_path: Path) -> Path:
    data = tmp_path / "data"
    data.mkdir()
    with accounts(data) as book:
        book.add_user("boss", role="admin")
        book.add_user("ana", role="labeler", language="es")
        book.add_user("ben", role="labeler")
        book.add_user("mia", role="manager")
        rec = data / "rec_a"
        (rec / "arrays").mkdir(parents=True)
        sqlite3.connect(rec / "state.sqlite3").close()
        book.assign("rec_a", "ana")
    (data / "secret.txt").write_text("not for anyone", encoding="utf-8")
    return data


def publish_test_guide(data: Path, tmp_path: Path) -> None:
    src = tmp_path / "src_guide"
    (src / "images").mkdir(parents=True)
    (src / "guia.md").write_text("# Guía\n\n## Paso 1\n\n![Trabajo](images/work.png)\n", encoding="utf-8")
    (src / "guide.en.md").write_text("# Guide\n\n## Step 1\n\n<script>x</script>\n", encoding="utf-8")
    (src / "images" / "work.png").write_bytes(PNG)
    guide.publish(src, data)


def client(data: Path, who: str | None = None) -> TestClient:
    c = TestClient(create_app(data, warm=False), follow_redirects=False)
    if who:
        login(c, who)
    return c


@pytest.mark.parametrize("who", ["ana", "ben", "mia", "boss"])  # a labeler with and without a recording
def test_every_role_reads_the_guide_in_its_language(root, tmp_path, who):
    publish_test_guide(root, tmp_path)
    c = client(root, who)
    es = c.get("/api/guide?lang=es").json()
    assert es["available"] and es["lang"] == "es" and es["title"] == "Guía"
    assert es["toc"] == [{"level": 2, "id": "g-paso-1", "text": "Paso 1"}]
    assert '<img src="/api/guide/images/work.png"' in es["html"]
    en = c.get("/api/guide?lang=en").json()
    assert en["lang"] == "en" and "&lt;script&gt;" in en["html"] and "<script" not in en["html"]
    image = c.get("/api/guide/images/work.png")
    assert image.status_code == 200 and image.content == PNG and image.headers["content-type"] == "image/png"
    for page in ("/guide", "/r/rec_a/guide", "/help"):
        r = c.get(page)
        assert r.status_code == 200 and "app.js" in r.text, page


def test_nobody_signed_in_reads_nothing(root, tmp_path):
    publish_test_guide(root, tmp_path)
    c = client(root)
    for path in ("/api/guide?lang=es", "/api/guide/images/work.png"):
        r = c.get(path)
        assert r.status_code == 401 and r.json()["code"] == "auth.required", path
    assert c.get("/guide").headers["location"] == "/login?next=/guide"
    assert c.get("/r/rec_a/guide").headers["location"] == "/login?next=/r/rec_a/guide"


@pytest.mark.parametrize("name", ["..%2Fguia.md", "..%2F..%2Fsecret.txt", "..%5C..%5Csecret.txt", "guia.md",
                                  "%2E%2E", ".hidden.png", "work.png%00.txt", "work.svg", "nothing.png",
                                  "..%2F..%2Fsignin.toml", "C:%5Cdata%5Csecret.png"])
def test_images_never_leave_the_images_folder(root, tmp_path, name):
    publish_test_guide(root, tmp_path)
    (root / "_guide" / "evil.png").write_bytes(PNG)  # beside images/, not in it
    c = client(root, "ana")
    r = c.get(f"/api/guide/images/{name}")
    assert r.status_code in (403, 404, 422), (name, r.status_code)  # 403: a path with a slash is no image route
    assert b"not for anyone" not in r.content and b"admin_emails" not in r.content
    assert c.get("/api/guide/images/..%2Fevil.png").status_code in (403, 404)
    assert client(root, "boss").get("/api/guide/images/..%2Fevil.png").status_code == 404  # the admin passes the gate
    assert guide.image_path(root, "../evil.png") is None and guide.image_path(root, "..\\evil.png") is None


def test_an_image_link_out_of_the_folder_is_not_served(root, tmp_path):
    publish_test_guide(root, tmp_path)
    link = root / "_guide" / "images" / "out.png"
    try:
        link.symlink_to(root / "secret.txt")
    except OSError:
        pytest.skip("this account may not create symbolic links")
    assert guide.image_path(root, "out.png") is None


def test_the_missing_guide_is_said_not_failed(root):
    c = client(root, "ana")
    assert c.get("/api/guide?lang=es").json() == {"available": False, "asked": "es"}
    assert c.get("/api/guide/images/work.png").status_code == 404
    assert c.get("/api/guide?lang=fr").status_code == 422


def test_one_language_missing_serves_the_other_and_says_so(root, tmp_path):
    src = tmp_path / "only_es"
    src.mkdir()
    (src / "guia.md").write_text("# Guía\n", encoding="utf-8")
    guide.publish(src, root)
    got = client(root, "ben").get("/api/guide?lang=en").json()
    assert got["available"] and got["lang"] == "es" and got["asked"] == "en"


def test_a_republished_guide_shows_at_the_next_request(root, tmp_path):
    publish_test_guide(root, tmp_path)
    c = client(root, "ana")
    assert c.get("/api/guide?lang=es").json()["title"] == "Guía"
    src = tmp_path / "v2"
    src.mkdir()
    (src / "guia.md").write_text("# Guía corregida\n", encoding="utf-8")
    guide.publish(src, root)
    assert c.get("/api/guide?lang=es").json()["title"] == "Guía corregida"
    assert c.get("/api/guide/images/work.png").status_code == 404  # the old images went with the old guide


def test_the_guide_takes_nothing_of_a_recording(root, tmp_path, monkeypatch):
    """No route of the guide opens a recording's state (the page reads no recording)."""
    publish_test_guide(root, tmp_path)
    from de2.web import app as app_module

    def refuse(_ws):
        raise AssertionError("the guide opened a recording")
    monkeypatch.setattr(app_module, "state_of", refuse)
    c = client(root, "ana")
    assert c.get("/api/guide?lang=es").status_code == 200 and c.get("/api/guide/images/work.png").status_code == 200


# --------------------------------------------------------------------------- guide-publish
def test_publish_copies_only_guide_files_and_swaps_whole(root, tmp_path):
    src = tmp_path / "g"
    (src / "images").mkdir(parents=True)
    (src / "guia.md").write_text("# a\n", encoding="utf-8")
    (src / "guide.en.md").write_text("# b\n", encoding="utf-8")
    (src / "questions.md").write_text("q\n", encoding="utf-8")
    (src / "images" / "a.png").write_bytes(PNG)
    (src / "images" / ".gitkeep").write_text("", encoding="utf-8")
    (src / ".hidden").write_text("", encoding="utf-8")
    out = guide.publish(src, root)
    assert sorted(p.name for p in (root / "_guide").iterdir()) == ["guia.md", "guide.en.md", "images", "questions.md"]
    assert [p.name for p in (root / "_guide" / "images").iterdir()] == ["a.png"]
    assert out["images"] == ["a.png"]
    before = sorted(p.name for p in root.iterdir())
    guide.publish(src, root)
    assert sorted(p.name for p in root.iterdir()) == before  # nothing left beside it (no .new / .old folder)


@pytest.mark.parametrize("bad", ["script.js", "page.html", "images/x.svg", "images/notes.md", "other/a.png",
                                 "images/sub/a.png"])
def test_publish_refuses_anything_else_and_changes_nothing(root, tmp_path, bad):
    publish_test_guide(root, tmp_path)
    kept = (root / "_guide" / "guia.md").read_bytes()
    src = tmp_path / "bad"
    (src / "images").mkdir(parents=True)
    (src / "guia.md").write_text("# new\n", encoding="utf-8")
    target = src / bad
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text("x", encoding="utf-8")
    with pytest.raises(guide.Refused):
        guide.publish(src, root)
    assert (root / "_guide" / "guia.md").read_bytes() == kept
    assert sorted(p.name for p in root.iterdir() if p.name.startswith("_guide")) == ["_guide"]


def test_publish_needs_a_guide_file(root, tmp_path):
    src = tmp_path / "empty"
    src.mkdir()
    (src / "notes.md").write_text("x", encoding="utf-8")
    with pytest.raises(guide.Refused):
        guide.publish(src, root)
    assert not (root / "_guide").exists()


def test_cli_guide_publish_writes_only_the_guide_folder(root, tmp_path, capsys):
    before = {p.name: p.stat().st_mtime_ns for p in root.rglob("*") if "_guide" not in p.parts}
    assert cli.main(["guide-publish", "--data-root", str(root), "--from", str(REPO_GUIDE)]) == 0
    assert "published guia.md" in capsys.readouterr().out
    assert (root / "_guide" / "guia.md").read_bytes() == (REPO_GUIDE / "guia.md").read_bytes()
    assert (root / "_guide" / "guide.en.md").read_bytes() == (REPO_GUIDE / "guide.en.md").read_bytes()
    assert {p.name: p.stat().st_mtime_ns for p in root.rglob("*") if "_guide" not in p.parts} == before
    assert cli.main(["guide-publish", "--data-root", str(root), "--from", str(tmp_path / "missing")]) == 1
    assert "nothing published" in capsys.readouterr().err
    assert cli.GUIDE_SOURCE == REPO_GUIDE


def test_no_guide_content_in_static():
    """The guide is served from the data root, never packaged with the pages."""
    for path in STATIC.rglob("*"):
        assert path.suffix != ".md", path
        if path.is_file() and path.suffix in (".js", ".json", ".html"):
            assert "Paso 1. Abrir la grabación" not in path.read_text(encoding="utf-8"), path
