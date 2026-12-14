# tests_de2: the test suite

The suite runs on the CPU, with no GPU and no models. Back to the [root README](../README.md). How changes are verified
beyond the suite (on screen, before/after grouping): [AGENTS.md](../AGENTS.md#how-a-change-is-made).

## Running

From the checkout root, with the shared interpreter:

```powershell
$env:PYTHONPATH = "src"; $env:CUDA_VISIBLE_DEVICES = ""
C:\Users\iantw\git\data_engine\.venv\Scripts\python.exe -m pytest tests_de2 -q -p no:cacheprovider
```

The whole suite takes about 4 to 7 minutes. Give it a deadline, and stop it if it hangs: a hung suite once stalled an
agent all night. A single file: `... -m pytest tests_de2/test_state_edits.py -q -p no:cacheprovider`.

`conftest.py` isolates every test:
- `DE2_DATA_ROOT` points at a temporary folder, so nothing touches the real data root;
- `DE2_PUBLISH_FORBID_REAL` is set, so no test can open data_management's real label store;
- registered state checks are reset, and every opened state is closed.

Most tests build a synthetic recording (`synthetic.py`, `cache_world.py`).

**Skipped when their inputs are absent** (a skip is not a pass; say so in reports):
- tests that read golden @refix or another real workspace (read only);
- tests that need data_management's interpreter;
- tests that need `torch`, `av`, an H.264 encoder or fast-reid weights;
- tests that need `node` (the chain layout, the key routing).

## On demand, never in the normal run

These point at a **scratch copy** of a recording and a dev server you start and stop yourself. Never point them at the
owner's workspaces or server.

| File | Checks | Needs |
|---|---|---|
| `test_cache_fuzz_real.py` | The long differential cache test on a real workspace copy | `DE2_FUZZ_WORKSPACE` (a path containing `_scratch`), `DE2_FUZZ_STEPS` |
| `test_groups_browser.py`, `test_scroll_browser.py` | Suggested groups; scroll stability (REDESIGN 12.7 rule 6) in a real browser | Playwright, `DE2_BROWSER_URL` |
| `browser_groups_check.py`, `browser_others_check.py`, `browser_publish_check.py`, `browser_scroll_check.py` | Scripted screen checks with screenshots | A dev server on a scratch copy; see each file's docstring |

## What the suite enforces

Tests enforce the principle, not the instance. Examples:

- every action has exactly one server implementation;
- preview never changes state;
- commit then undo restores the identical state;
- every image a warning shows belongs to the person it is shown for;
- only what a person asserted is recorded: the split session pre-chooses no label (`test_web_edit.py`);
- every cached read equals a fresh computation, with reader threads running, after random previews, commits, undos,
  verdicts and machine attaches (`test_cache_discipline.py`). The events it does not simulate (detection and
  calibration changes, restarts with on-disk caches) have targeted tests. A change that adds a kind of copy or event
  extends one of them ([derived state](../src/de2/README.md#derived-state-and-caches));
- the Person page's camera rows follow their definitions, a camera's far range stops where its own floor points stop,
  and a person's rows are exact after an answer, an undo, a detection change and a calibration change
  (`test_sight.py`);
- the Person page's 3D row counts exactly the cameras the export triangulates with, names a whole wrong tracklet as
  needing action and never a brief mismatch, follows its kinds' definitions, and stays exact after an answer, an undo, a
  rolled-back attempt, a verdict, a split, a detection change, a calibration change and a restart, recomputing only the
  instants whose members changed (`test_quality.py`; the 3D row is also in the cache-discipline comparison); a
  too-few-cameras stretch offers the view another person holds there - measured at the person's place by the one
  geometric check, nothing measured elsewhere - and taking it is previewed with what it opposes (`test_quality.py`);
- a click on the 3D row opens exactly the stretch drawn there (nothing on green), the tracklet list's time filter follows
  the design's state table, the gap panel reaches the gaps on both sides of a stretch, every text is in both languages
  and the Person page says while the row is worked out and lists no totals (`test_quality_page.py`, node);
- on Suggested, every act that replaces the prompt (Skip, Not sure, Next question, an undo's prompt) goes through one gate
  that asks about an unsaved edit first (an edit bar's, or a compare's card marks before Done); the recording in view is the router's alone, Z undoes only where Recent
  answers is on the page, and Ctrl+Z is routed as Z (`test_web_edit.py`, `test_keys_route.py`);
- no override of a warning ("Same person anyway" over a same-time conflict, other geometry, "they look different") is
  bound to Enter or the primary button, from every way in: preview.js itself run in node on every warning kind, and the
  page sources checked to decide Enter through the one rule (`test_enter_never_overrides.py`);
- a link the person marked wrong in a chain is sent with every preview and the commit, from every way in, through the
  one place (`preview.asked`): the button never stays grey on a preview that did not get the choice
  (`test_pending_choices_sent.py`, node + page sources);
- an answer speaks for a tracklet through the images it saw there: flagged out by a verdict it is silent (not
  replaced), unflagged it speaks again and is asked about, at verdicts, cuts, undo, and for answers given before the
  rule; an answer's verdicts are applied before its joins (`test_answer_speaks_by_images.py`);
- no data path of data_management in de2 or the old-engine code it runs (`test_dm_boundary.py`);
- a short look is asked, never used on its own; a person's yes makes it a look everywhere (up to LOOKS_MAX_SAID, a
  jacket, a sweater, a shirt), a no keeps the machine from that change, each change is answered on its own (one
  answered "same clothes" never hides another), and the cards, suggestions, "look at these
  first", the link ranking's rows and the question follow the answer and its undo (`test_looks_said.py`);
- the valid area read from data_management enforces nothing unless a person approved that version and the calibration is
  in its world frame: a draft, a site without a version, a dataset of no site, a calibration in a different or unknown
  frame and an unreachable data_management (an error, never "no area") all discard nothing; the version's document is
  used only as a copy verified by its sha256. Every answer is checked on the fake and on data_management's own code on
  temporary stores, so the fake cannot drift from it (`test_dm_valid_area.py`);
- a detection marked outside the valid area is absent: the state and the pages of a recording with detections marked
  equal those of a recording made without them (the oracle), a person's range never covers one, and a recording
  without the statement reads as before; no person can give the reason `outside`; nothing is marked without the
  approved area, the calibration in its frame, the site setting and a plan; a detection a person named is never
  marked, also when named between plan and apply; apply is one backed-up machine statement with its pins, undo gives
  the state's meaning back, restore is never marked again; a measured 3D position (an identity's) never marks; apply
  holds the recording to the area version the plan pins; a re-detection, a recalibration and a pipeline change are
  refused while an application is in force; no page is given an image of a marked detection (`edits.dets_info`, the
  "why here" links); every gate of the rule and every guard is tested on hand-made evidence, the floor estimate
  (both cues, the one cue further out, the more inside cue wins, never through an opening the box cannot pass, never
  on an inside-only ray) and the stretch vote (carries cue-less rows, never one whose own estimate is inside);
  data_management's own geometry runs once through the adapter on a temporary store
  (`test_valid_area.py`);
- the real label store is never opened, and a confirmed publication cannot be undone (`test_publish.py`,
  `test_export*.py`);
- a backup restores to the same evidence and identities (`test_backup.py`);
- a reset to the pristine state (`test_reset.py`): the pristine backup is the one marked, and a backup of another
  recording, of other inputs, from before the last pipeline step or that does not verify cannot be marked; every
  refusal leaves the data root byte for byte as it was; a failure at any step, a crash before or after the commit
  point and a crash inside the rollback leave either the state as before or the pristine state, never a mix; an
  answer saved during the reset stops it and is kept; a server (the application with the state open, its release
  watcher running) lets go for a reset run in another process and serves the pristine state without a restart, with
  another version token; working time is the same after a reset;
- the state at the scale of a real recording: 2 million detections, 26 thousand tracklets (`test_state_scale.py`);
- the labelers' guide renders to safe HTML only (raw HTML escaped, no `javascript:` link, images only from its own
  folder), every role and nobody else reads it, and `guide-publish` copies only guide files (`test_guide.py`);
- viewing as someone: only a real admin starts it and a non-admin is granted nothing; every route that is not a read
  (scanned, included routers too) is refused while viewing and nothing is recorded; reads return exactly what the
  person's own session gets; another labeler's recording stays refused; Exit restores the admin; a removed account
  ends the mode; no session of the person is created; it survives a restart and reaches every tab (`test_view_as.py`).
  The route scans of `test_web_shell.py` and `test_view_as.py` walk included routers as well (FastAPI keeps their
  routes behind an `_IncludedRouter`; before 2026-12-08 the shell's scan saw only the 34 routes of `app.py` and
  `auth.py`).

The suite does not read the READMEs or `docs/`, except that `test_guide.py` renders the real `docs/labeler_guide/`. It does read `src/de2/**/*.py` and `src/de2/web/static/**`.

## Known issues

- No automated test covers the pages end to end in a browser in the normal run; the browser checks above are on
  demand.
</content>
