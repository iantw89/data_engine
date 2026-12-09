"""Time spent (web README "Time spent", web/timespent.py, static/presence.js).

Principles: the total is exactly the definition (pauses shorter than the idle threshold between consecutive moments,
longer pauses count nothing); an open tab nobody uses accrues nothing (the page sends only on the person's own input,
only while visible, at most once per 30 s per tab); polling, prefetch and every other request write nothing; two tabs
never count twice; while an admin views as a user nothing is recorded for anyone; a signed-out page writes nothing;
only an admin reads the table; past days without the page signal say "answers only"."""
from __future__ import annotations

import json
import shutil
import sqlite3
import subprocess
from datetime import datetime, timezone

import pytest

from test_web_shell import POST, client, root  # noqa: F401  (fixture)

from de2 import config
from de2.web import timespent
from de2.web.app import STATIC
from de2.web.auth import Book

NODE = shutil.which("node")


def rows(data):
    with Book(data) as book:
        return book.activity_rows()


def signal(c, recording="rec_a", page="people", **extra):
    return c.post("/api/presence", json={"recording": recording, "page": page, **extra}, headers=POST)


# --------------------------------------------------------------------------- the definition
def test_the_total_is_the_sum_of_the_short_pauses_and_a_long_pause_counts_nothing():
    idle = 300
    t = [1000.0, 1060.0, 1120.0, 1120.0, 1419.9, 2000.0, 2299.9, 2600.0, 2900.0]
    # 60 + 60 + 0 + 299.9 | 580.1 dropped | 299.9 | 300.1 dropped | 300 (not shorter than idle: dropped)
    assert timespent.active_seconds(t, idle) == pytest.approx(60 + 60 + 299.9 + 299.9)
    assert timespent.active_seconds(list(reversed(t)), idle) == pytest.approx(timespent.active_seconds(t, idle))
    assert timespent.active_seconds([5.0], idle) == 0  # one moment alone counts nothing
    assert timespent.active_seconds([], idle) == 0
    assert timespent.counted([0, 100, 1000], idle) == [(0, 100), (1000, 1000)]


def test_two_tabs_or_devices_are_one_timeline_never_counted_twice():
    tab_a = [0, 30, 60, 90, 120]
    tab_b = [15, 45, 75, 105]
    assert timespent.active_seconds(tab_a + tab_b, 300) == timespent.active_seconds(tab_a, 300) == 120


def test_a_stretch_over_midnight_is_split_between_the_two_days_in_the_admins_zone():
    tz, name = timespent.zone("America/Los_Angeles")
    assert name == "America/Los_Angeles"
    midnight = datetime(2026, 12, 8, 0, 0, tzinfo=tz).timestamp()
    days = timespent.by_day([(midnight - 120, midnight + 60)], tz)
    assert days == {"2026-12-07": pytest.approx(120), "2026-12-08": pytest.approx(60)}
    assert timespent.zone("Not/AZone")[1] == "UTC" and timespent.zone(None)[1] == "UTC"


def test_the_table_merges_answers_and_page_activity_and_marks_answers_only_days():
    iso = lambda s: datetime.fromtimestamp(s, timezone.utc).isoformat(timespec="milliseconds")  # noqa: E731
    day1, day2 = 1796688000.0, 1796688000.0 + 86400  # 2026-12-08 00:00 UTC, the next day
    ev = [("ana@x", day1 + 0, "member", 1), ("ana@x", day1 + 100, "member", 1), ("ana@x", day1 + 200, "undo", 2),
          ("ana@x", day2 + 0, "verdict", 3), ("ana@x", day2 + 240, "verdict", 4)]
    asked = [("ana@x", day1 + 250, None), ("decide", day1 + 260, None)]  # the decide stage's row is no person
    pages = [("ana@x", "rec", "person", day2 + 120), ("ana@x", "rec", "guide", day2 + 400),
             ("ana@x", "", "recordings", day2 + 500)]
    accounts = [{"id": 1, "name": "ana@x", "role": "labeler"}]
    out = timespent.table(accounts, pages, {"rec": (ev, asked)}, "UTC", idle=300)
    assert out["idle_s"] == 300 and out["tz"] == "UTC" and out["signal_since"] == day2 + 120
    rec = next(r for r in out["rows"] if r["dataset"] == "rec")
    outside = next(r for r in out["rows"] if r["dataset"] == "")
    assert rec["active_s"] == 250 + 400  # day 1: 0..250; day 2: 0, 120, 240, 400
    assert rec["answers_only_s"] == 250 + 240
    assert (rec["answers"], rec["undos"], rec["set_aside"], rec["page_events"]) == (3, 1, 1, 2)
    assert [(d["day"], d["active_s"], d["page_signal"]) for d in rec["days"]] == [
        ("2026-12-08", 250, False), ("2026-12-09", 400, True)]
    assert outside["active_s"] == 0 and outside["page_events"] == 1  # never added to the recording
    assert all(r["user"] != "decide" for r in out["rows"])
    assert iso(day1).startswith("2026-12-08")


# --------------------------------------------------------------------------- the signal on the server
def test_a_signal_is_kept_with_the_real_user_recording_and_page_only(root):  # noqa: F811
    c = client(root, "ana")
    with Book(root) as book:
        book.assign("rec_a", "ana@example.com", by="boss@example.com")
    r = signal(c, ago_ms=5000, text="secret", x=10, y=20)
    assert r.status_code == 200 and r.json() == {"recorded": True}
    (user, dataset, page, ts), = rows(root)
    assert (user, dataset, page) == ("ana@example.com", "rec_a", "people")
    with sqlite3.connect(root / "app.sqlite3") as conn:
        cols = [r[1] for r in conn.execute("PRAGMA table_info(user_activity)")]
    assert cols == ["id", "user", "dataset", "page", "ts"]  # nothing about the page's content, no coordinates


def test_signals_closer_than_the_coalescing_interval_keep_one_row(root):  # noqa: F811
    c = client(root, "boss")
    for _ in range(5):  # two tabs, a page that misbehaves
        signal(c, page="person")
    assert len(rows(root)) == 1
    assert signal(c, recording=None, page="recordings").json() == {"recorded": True}  # outside a recording: its own
    assert len(rows(root)) == 2


def test_refused_when_signed_out_from_another_site_for_another_recording_or_an_unknown_page(root):  # noqa: F811
    assert signal(client(root)).status_code == 401
    assert client(root, "ana").post("/api/presence", json={"recording": "rec_a", "page": "people"}).status_code == 403
    assert signal(client(root, "ana"), recording="rec_b").status_code == 404  # not her recording
    assert signal(client(root, "boss"), page="anything").status_code == 422
    assert rows(root) == []


def test_dev_mode_records_nothing(root):  # noqa: F811
    assert signal(client(root, dev=True)).json() == {"recorded": False}
    assert rows(root) == []


def test_while_an_admin_views_as_a_user_nothing_is_recorded(root):  # noqa: F811
    from starlette.requests import Request

    def request(**state):
        req = Request({"type": "http", "headers": [], "method": "POST", "path": "/api/presence"})
        for k, v in state.items():
            setattr(req.state, k, v)
        return req
    ana, boss = {"id": 2, "name": "ana@example.com"}, {"id": 1, "name": "boss@example.com"}
    assert timespent.viewing_as(request(user=ana, real_user=boss))
    assert timespent.viewing_as(request(user=ana, real_user=boss, view=ana))
    assert not timespent.viewing_as(request(user=boss, real_user=boss, view=None))
    assert not timespent.viewing_as(request(user=ana))
    # through the route, with the real mode where it exists (main 7cb634b: POST /api/view-as {id}); its gate refuses
    # the signal, and the hook would refuse it too: either way no row, for the viewed user or the admin
    c = client(root, "boss")
    if not any(getattr(r, "path", "") == "/api/view-as" for r in c.app.routes):
        pytest.skip("the view-as mode is not in this checkout")
    with Book(root) as book:
        with Book(root) as b2:
            ana_id = b2.account("ana@example.com")["id"]
        book.assign("rec_a", "ana@example.com", by="boss@example.com")
    assert c.post("/api/view-as", json={"id": ana_id}, headers=POST).status_code == 200
    r = signal(c)
    assert r.status_code == 403 or r.json() == {"recorded": False}
    assert rows(root) == []


def test_reads_polling_and_prefetch_write_nothing(root):  # noqa: F811
    c = client(root, "boss")
    for path in ("/api/me", "/api/recordings", "/api/r/rec_a/summary", "/api/r/rec_a/activity", "/api/guide"):
        c.get(path)
    c.post("/api/r/rec_a/prefetch", json={"scope": "x", "images": []}, headers=POST)
    assert rows(root) == []


def test_only_an_admin_reads_the_table(root):  # noqa: F811
    signal(client(root, "boss"))
    for who in ("ana", "mia"):
        assert client(root, who).get("/api/time-spent").status_code == 403
    assert client(root).get("/api/time-spent").status_code == 401
    r = client(root, "boss").get("/api/time-spent", params={"tz": "Europe/Madrid"})
    assert r.status_code == 200
    body = r.json()
    assert body["idle_s"] == config.ACTIVITY_IDLE_S and body["tz"] == "Europe/Madrid"
    assert [(x["user"], x["dataset"], x["page_events"]) for x in body["rows"]] == [("boss@example.com", "rec_a", 1)]


# --------------------------------------------------------------------------- the signal in the page
PAGE = r"""
const c = JSON.parse(process.argv[1]);
let now = 0; const timers = []; const sent = []; const listeners = {};
globalThis.performance = { now: () => now };
globalThis.setTimeout = (fn, ms) => { timers.push({ at: now + ms, fn }); return timers.length; };
globalThis.document = { visibilityState: 'visible' };
globalThis.location = { pathname: '/r/rec_a/people/12' };
globalThis.window = { addEventListener: (type, fn) => { (listeners[type] ||= []).push(fn); } };
globalThis.fetch = (url, opts) => { sent.push({ at: now, url, body: JSON.parse(opts.body) }); return Promise.resolve(); };
const mod = await import(%s);
const run = (until) => {
  while (true) {
    timers.sort((a, b) => a.at - b.at);
    if (!timers.length || timers[0].at > until) break;
    const tm = timers.shift(); now = tm.at; tm.fn();
  }
  now = until;
};
for (const [at, kind, extra] of c.events) {
  run(at);
  if (kind === 'hide') document.visibilityState = 'hidden';
  else if (kind === 'show') document.visibilityState = 'visible';
  else if (kind === 'goto') location.pathname = extra;
  else for (const fn of listeners[kind] || []) fn({ isTrusted: extra !== 'script' });
}
run(c.end);
console.log(JSON.stringify({ sent, where: c.paths.map((p) => mod.where(p)), types: Object.keys(listeners).sort() }));
"""


def page(events, end, paths=()):
    script = PAGE % json.dumps((STATIC / "presence.js").as_uri())
    r = subprocess.run([NODE, "--input-type=module", "-e", script,
                        json.dumps({"events": events, "end": end, "paths": list(paths)})],
                       capture_output=True, text=True, timeout=60, check=True)
    return json.loads(r.stdout)


@pytest.mark.skipif(NODE is None, reason="node is not installed")
def test_an_open_tab_nobody_uses_sends_nothing_and_input_sends_at_most_once_per_window():
    assert page([], 3_600_000)["sent"] == []  # an hour with the page open and untouched
    moves = [[t, "pointermove", None] for t in range(0, 95_000, 500)]  # 95 s of pointer movement
    got = page(moves, 200_000)["sent"]
    assert [s["at"] for s in got] == [0, 30_000, 60_000, 90_000, 120_000]  # leading, then once per window
    assert got[-1]["body"]["ago_ms"] == 120_000 - 94_500  # the window's end says how long ago the input was
    assert {json.dumps({k: v for k, v in s["body"].items() if k != "ago_ms"}) for s in got} == {
        json.dumps({"recording": "rec_a", "page": "person"})}


@pytest.mark.skipif(NODE is None, reason="node is not installed")
def test_hidden_tabs_script_events_and_unknown_addresses_send_nothing():
    got = page([[0, "hide", None], [1000, "keydown", None], [2000, "scroll", None], [40_000, "show", None],
                [41_000, "click", None], [42_000, "keydown", "script"], [50_000, "goto", "/static/x"],
                [51_000, "keydown", None]], 200_000)
    assert got["sent"] == []  # click is not listened to (pointerdown is); the rest: hidden, a script, no page
    assert "pointermove" in got["types"] and "keydown" in got["types"] and "click" not in got["types"]


@pytest.mark.skipif(NODE is None, reason="node is not installed")
def test_the_page_kind_and_recording_come_from_the_address():
    got = page([], 0, ["/", "/guide", "/help", "/users", "/r/rec%20a/people", "/r/x/people/7", "/r/x/work",
                       "/r/x/suggested", "/r/x/log", "/r/x/guide", "/r/x/help", "/r/x/publish", "/r/x/admin",
                       "/r/x/log/3", "/login"])["where"]
    assert got == [
        {"recording": None, "page": "recordings"}, {"recording": None, "page": "guide"},
        {"recording": None, "page": "help"}, {"recording": None, "page": "users"},
        {"recording": "rec a", "page": "people"}, {"recording": "x", "page": "person"},
        {"recording": "x", "page": "suggested"}, {"recording": "x", "page": "suggested"},
        {"recording": "x", "page": "log"}, {"recording": "x", "page": "guide"}, {"recording": "x", "page": "help"},
        {"recording": "x", "page": "admin"}, {"recording": "x", "page": "admin"}, None, None]
    assert {g["page"] for g in got if g} <= set(config.ACTIVITY_PAGES)


def test_every_text_of_the_section_exists_in_both_languages():
    catalog = json.loads((STATIC / "i18n.json").read_text(encoding="utf-8"))
    text = (STATIC / "pages" / "users.js").read_text(encoding="utf-8")
    import re
    keys = set(re.findall(r"t\('(time\.[a-z_.]+)'", text)) | {f"time.col.{k}" for k in (
        "user", "recording", "active", "answers", "from_answers", "first", "last", "days")}
    assert keys and all(k in catalog and catalog[k]["en"] and catalog[k]["es"] for k in keys), keys - set(catalog)
