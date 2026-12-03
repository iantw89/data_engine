"""Browser-side errors reach the server's error log (docs/REDESIGN.md 9, "Errors"): POST /api/client-error appends a
report marked CLIENT to <data root>/_logs/errors.log. Owner's report (twice): after Done the page said "Something went
wrong on the server" when the server had saved the answer and the PAGE had failed; such failures were invisible."""
from __future__ import annotations

import json

from test_web_shell import PASSWORD, POST, client, root  # noqa: F401  (fixture)

from de2.web import errors

REPORT = {"where": "work.draw compare", "message": "TypeError: x is undefined", "stack": "at draw (work.js:133:7)",
          "route": "/r/rec_a/work", "recording": "rec_a", "prompt": "compare:1,2;3", "saved": True}


def log_text(root):  # noqa: F811
    p = root / "_logs" / "errors.log"
    return p.read_text(encoding="utf-8") if p.exists() else ""


def test_a_labeler_may_report_and_it_is_written_with_the_client_marker(root):  # noqa: F811
    c = client(root, "ana")
    r = c.post("/api/client-error", json={**REPORT, "password": PASSWORD, "cookie": "secret"}, headers=POST)
    assert r.status_code == 200 and r.json() == {"written": True}
    text = log_text(root)
    assert "CLIENT work.draw compare user=ana@example.com route=/r/rec_a/work recording=rec_a prompt=compare:1,2;3" in text
    assert "answer_saved_just_before=yes" in text and "TypeError: x is undefined" in text and "work.js:133:7" in text
    assert PASSWORD not in text and "secret" not in text  # only the known fields are kept


def test_signed_out_or_without_the_header_it_is_refused(root):  # noqa: F811
    assert client(root).post("/api/client-error", json=REPORT, headers=POST).status_code == 401
    assert client(root, "ana").post("/api/client-error", json=REPORT).status_code == 403  # another site's page
    assert log_text(root) == ""


def test_size_and_rate_are_limited(root, monkeypatch):  # noqa: F811
    c = client(root, "ben")
    r = c.post("/api/client-error", content=json.dumps({**REPORT, "stack": "x" * (errors.CLIENT_MAX_BYTES + 1)}),
               headers={**POST, "Content-Type": "application/json"})
    assert r.status_code == 413 and r.json() == {"code": "error.invalid", "values": {"field": "size"}}
    assert c.post("/api/client-error", content="not json", headers={**POST, "Content-Type": "application/json"}).status_code == 422
    # each field clipped
    c.post("/api/client-error", json={**REPORT, "message": "m" * 5000}, headers=POST)
    assert "m" * errors.CLIENT_FIELDS["message"] in log_text(root) and "m" * (errors.CLIENT_FIELDS["message"] + 1) not in log_text(root)
    monkeypatch.setattr(errors, "CLIENT_PER_MINUTE", 3)
    errors._client_sent.clear()
    codes = [c.post("/api/client-error", json=REPORT, headers=POST).status_code for _ in range(5)]
    assert codes == [200, 200, 200, 429, 429]
