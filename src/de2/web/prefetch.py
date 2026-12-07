"""Images made ahead of time for what the person is likely to open next (owner, 2026-12-07: "pre-cache signals that
load a cache based on predictive interaction ... in the background so page load doesn't depend on it").

An image no one has asked for yet costs a video seek and decode when it is first shown (about 1-2 s on felix); once
made it is a cache hit (``images.py``: memory and ``cache/crops/``). So each page, as soon as it knows what the person
will probably look at next (the suspect tracklets of a person, the next question, the images around the one being
stepped, the lens and enlargement of the image under the pointer...), sends a HINT: ``POST /api/r/{dataset}/prefetch``
``{scope, items: [{det, kind: crop|room, size}], ...}`` (static/prefetch.js; the page owns the list because only it
knows the image sizes it shows). The server answers at once; this module makes the images in the background.

The rules, each answering a way this could go wrong:

* **It never takes what a person's request needs.** ``WORKERS`` threads each make one image at a time on video readers
  of their own (``images.WARM_READERS``: a warm-up never holds a reader a request waits for), and only while fewer
  than ``FOREGROUND_ROOM`` image requests are being answered (``Images.foreground``): one page asks for at most 4
  images at a time (static/crop.js LOAD_MAX) and the server has cores to spare beside them (32 on the 4090), so the
  warm-ups run beside one person's browsing and stand back when several people's requests fill the server. A request
  for an image a warm-up is making waits for that one image instead of making it again.
* **It never opens or keeps open a recording.** ``Images.warm`` refuses a recording whose image source is not open
  (``release_recording`` then also drops its queued hints: ``forget``), so the pipeline's rebuild and a server that was
  told not to touch a recording are unaffected.
* **Newest intent first, stale intent dropped.** A hint replaces the earlier hint of the same scope (one person's one
  page area, e.g. ``person:12/flagged``), and the newest scope is served first: leaving a page or moving on makes its
  remaining items worthless, so they never hold up what is wanted now. Items are taken in the order the page listed
  them (most likely first). At most ``PENDING`` items wait in all; the oldest scopes go first.
* **One worker per stretch of video.** A worker takes the next item together with the scope's next few items of the
  same camera close in time (a tracklet's samples: ``RUN_LOOKAHEAD``, ``RUN_FRAMES``) and makes them in frame order,
  so one reader decodes forward through them instead of several workers seeking one reader back and forth.
* **It stores nothing of its own.** The images land in the caches every request uses, under the same keys (detection
  id, size, generation), so their lifecycle is the image caches' (``images.py``), and a hint for an image already
  cached costs one dictionary lookup or file check.
* **It says what it did.** ``status()`` (``GET /api/r/{dataset}/prefetch``) counts queued, made and already-cached
  images, for checking that a hint is useful.
"""
from __future__ import annotations

import logging
import threading
import time
from collections import OrderedDict

log = logging.getLogger("de2.web.prefetch")

PENDING = 1500          # queued images, all recordings and people together
PER_HINT = 400          # items one hint may name
QUIET_WAIT_S = 0.5      # how long a worker waits for image requests to finish before looking again
WORKERS = 3             # images made side by side (one is ~5 a second on felix: a person's flagged lanes took ~40 s)
FOREGROUND_ROOM = 4     # warm-ups stand back while this many image requests are being answered
RUN_LOOKAHEAD = 48      # items of a scope looked through for a worker's run
RUN_FRAMES = 600        # frames from the run's first that still belong to it (images.READER_SPAN x 2)
KINDS = ("crop", "room")


class Prefetcher:
    """The background maker of hinted images (one per app, over ``images``: an ``images.Images``)."""

    def __init__(self, images):
        self.images = images
        self._cv = threading.Condition()
        self._scopes: OrderedDict[tuple, list] = OrderedDict()  # (dataset, who, scope) -> items, newest last
        self._counts: dict[str, dict] = {}
        self._stop = False
        self._threads: list[threading.Thread] = []

    # ------------------------------------------------------------------ hints
    def hint(self, dataset: str, who: str, scope: str, items: list[tuple]) -> dict:
        """Queue ``items`` ((kind, det, size, pad) tuples, most likely first) for ``scope``, replacing what that scope
        still had queued; an empty list just cancels the scope. Returns what is queued now."""
        key = (dataset, str(who), str(scope)[:120])
        items = list(dict.fromkeys(items))[:PER_HINT]
        with self._cv:
            if self._stop:  # the app is shutting down
                return {"queued": 0}
            self._scopes.pop(key, None)
            if items:
                self._scopes[key] = items
            total = sum(len(v) for v in self._scopes.values())
            while total > PENDING and len(self._scopes) > 1:
                _k, dropped = self._scopes.popitem(last=False)
                total -= len(dropped)
            if total > PENDING:  # one scope alone over the limit
                k, v = next(reversed(self._scopes.items()))
                self._scopes[k] = v[:PENDING]
            self._count(dataset, "hinted", len(items))
            self._start()
            self._cv.notify_all()
            return {"queued": len(items)}

    def forget(self, dataset: str) -> None:
        """Drop every hint of a recording (it is being released: nothing may reopen it)."""
        with self._cv:
            for key in [k for k in self._scopes if k[0] == dataset]:
                del self._scopes[key]

    def status(self, dataset: str) -> dict:
        with self._cv:
            queued = sum(len(v) for k, v in self._scopes.items() if k[0] == dataset)
            return {"queued": queued, **self._counts.get(dataset, {})}

    def close(self) -> None:
        with self._cv:
            self._stop = True
            self._scopes.clear()
            self._cv.notify_all()
        for th in self._threads:
            th.join(timeout=5)

    # ------------------------------------------------------------------ the worker
    def _count(self, dataset: str, what: str, n: int = 1) -> None:
        c = self._counts.setdefault(dataset, {"hinted": 0, "made": 0, "cached": 0})
        c[what] = c.get(what, 0) + n

    def _start(self) -> None:
        self._threads = [th for th in self._threads if th.is_alive()]
        while len(self._threads) < WORKERS:
            th = threading.Thread(target=self._run, name=f"de2-prefetch-{len(self._threads)}", daemon=True)
            th.start()
            self._threads.append(th)

    def _next(self):
        """The next run of the newest scope: its first item and the next items of the same camera within RUN_FRAMES,
        in frame order (None when stopping); waits for one."""
        with self._cv:
            while not self._stop and not self._scopes:
                self._cv.wait()
            if self._stop:
                return None
            key, items = next(reversed(self._scopes.items()))
            dataset = key[0]
            first = items.pop(0)
            run = [(self.images.place(dataset, first[1]), first)]
            at = run[0][0]
            if at is not None:
                keep = []
                for it in items[:RUN_LOOKAHEAD]:
                    p = self.images.place(dataset, it[1])
                    if p is not None and p[0] == at[0] and abs(p[1] - at[1]) <= RUN_FRAMES:
                        run.append((p, it))
                    else:
                        keep.append(it)
                items[:RUN_LOOKAHEAD] = keep
            if not items:
                del self._scopes[key]
            run.sort(key=lambda x: x[0][1] if x[0] is not None else 0)
            return dataset, [it for _p, it in run]

    def _run(self) -> None:
        while True:
            got = self._next()
            if got is None:
                return
            dataset, run = got
            for kind, det, size, pad in run:
                while not self.images.wait_quiet(QUIET_WAIT_S, FOREGROUND_ROOM):  # the server is busy with requests
                    with self._cv:
                        if self._stop:
                            return
                try:
                    made = self.images.warm(dataset, kind, det, size, pad)
                except Exception:  # never let the worker die
                    log.exception("prefetch of %s %s %d failed", dataset, kind, det)
                    made = False
                with self._cv:
                    self._count(dataset, "made" if made else "cached")
                    if self._stop:
                        return


def parse_items(body: dict, n_det: int, pad_default: float) -> list[tuple]:
    """The items of a hint body, checked: [{det, kind?: crop|room, size}] -> [(kind, det, size, pad)]. Raises
    ValueError on anything malformed (the route answers 422)."""
    from .images import MAX_W, MIN_W
    raw = body.get("items")
    if not isinstance(raw, list) or len(raw) > PER_HINT:
        raise ValueError("items")
    out = []
    for it in raw:
        if not isinstance(it, dict):
            raise ValueError("items")
        kind = str(it.get("kind", "crop"))
        det, size = int(it["det"]), int(it["size"])
        pad = round(float(it.get("pad", pad_default)), 2)
        if kind not in KINDS or not 0 <= det < n_det or not MIN_W <= size <= MAX_W or not 0 <= pad <= 1:
            raise ValueError("items")
        out.append((kind, det, size, pad))
    return out
