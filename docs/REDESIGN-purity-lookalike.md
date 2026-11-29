# 12.7 Suggested selections: neighbours, look-alikes, purity (proposal for approval - not built)

Status: PROPOSAL, revised 2026-11-29 to the owner's decided design. Once approved, this becomes section 12.7 of
docs/REDESIGN.md. Nothing below is built.

* **Mock-up:** clickable, real data, nothing is saved, at `/static/mock/index.html?r=<recording>`. Screenshots are
  in `src/de2/web/static/mock/shots/`.
* **Measurements:** the builder's scratchpad `measure/`:
  * `studyA_*`, `studyB_*`, `build_mock.py`;
  * `neighbours.py`, `neigh_cases.py`, `neigh_cases2.py`.

## 0. The principle: one human flag, generalised by the machine, inside the tool already open

A person flags ONE thing:

* one image ("two people in one pose", "not a person", "unusable");
* one tracklet ("not this person");
* or the machine points at one part of a person (purity).

The machine pre-selects the other things that look the same. It does so **inside the tool that is already open**:
the split view, the tracklet list, the person view. The person confirms or trims. There is no new interface, no
editor that opens another editor, and nothing new to learn.

One behaviour, the **suggested selection**, is shared by all three:

* the pre-selected set (marked as suggested);
* the listed set (shown, not selected);
* one reason line in plain words;
* caps;
* "untick all";
* the ordinary preview line, which counts everything selected and says what would fall off;
* one confirm = ONE answer with ONE undo.

The suggestion is never stored and never evidence. Only what the person confirms is evidence ("a machine join is
never feedback").

**Server shape:** `looks.neighbours`, `looks.lookalikes` and `looks.purity` each return
`{pre, listed, reason, values, caps}`.

**Page side:**

* the split view takes initial marks and paints;
* the viewer takes pre-ticked and listed rows and draws one line in the edit bar.

### Decisions the owner has taken (2026-11-29)

* **Mixed:** "two people in one pose" pre-selects the suggested stretch.
* **"Not a person":** suggested by look-alike neighbours (same box position and size, same pose, same appearance
  where a vector exists). It is not "the whole tracklet" by default, and not "standing still".
* **Long stretches:** never pre-select a stretch longer than 300 images; offer it, unselected.
* **Range verdicts:** a stretch is ONE statement however long. There is no 500-image limit and no cut needed.
* **Inside the split view:** a verdict paint flags the stretch and does NOT cut; a person paint cuts and assigns.
  The split view is the one place for everything inside a tracklet.
* **Look-alikes:** triggered when a TRACKLET is selected with "Not this person". That happens directly, after an
  image flag on a short tracklet (a long one opens the splitter, as today), or for a part cut off by a split.
* **Purity:**
  * an ordinary prompt that opens the PERSON VIEW with the suspect tracklets unfolded and pre-selected;
  * a freshly generated recording should contain no suspect at all, because appearance is being folded into the
    machine's join decision (measured separately, not designed here).

### Still open

1. The thresholds below. They are measured on golden only, mostly on injected mixtures.
2. The absolute cap on pre-ticked look-alikes. Proposed: 30 tracklets and 5,000 detections.
3. Whether "They are all <name>" records a statement (proposed) or only remembers the answer.
4. Whether the neighbours rule for "mixed" may run beyond ±3 s. The mock runs it without a time window; its stretches
   end where the box changes.

---------------------------------------------------------------------------------------------------------------------

## C. Neighbours check: inside the split view

### C.1 What happens

**A neighbour looks the same:** a detection verdict on one image opens the split view on that image's tracklet.

* The suggested stretch is already marked, with two marks:
  * "stretch starts" at its first image;
  * "back to the person" at the first image after it.
* The part between the marks is already painted with the verdict.
* The parts on both sides keep the person's label ("stays").
* The person moves a mark, adds one, repaints, or confirms.
* The reason line says why: "45 images in a row overlap another detection the same way and keep the same box".

**No neighbour looks the same:** the verdict applies to that one image at once, as today, and no view opens.

**Inside the split view:**

* a verdict key (P, M, U) over an image or a part paints that part; it never opens another editor;
* "a different person starts here" is a mark;
* person paints (A, B, ...) cut and assign;
* verdict paints flag the images and do not cut. The "after" bars show one lane with a hatched gap, not three
  tracklets.

**Edge cases:**

* **The stretch covers the whole tracklet:** the tracklet-level action is pre-chosen in the edit bar ("Not a person"
  for the tracklet), with the reason "all 171 images of this tracklet look like this one".
* **The stretch is over 300 images:** the verdict applies to the one image and the stretch is OFFERED ("Mark all
  2,288 too…"), never pre-selected.

### C.2 The rule

**One shape for every verdict:** the contiguous run of the tracklet around the flagged image whose images look like
the flagged one.

| Verdict | "Looks like the flagged image" means | Assumed thresholds |
|---|---|---|
| two people in one pose | overlaps another detection AND keeps the flagged image's box height | IoU >= 0.3; height ±15 % |
| not a person | same box position and size; same pose and appearance where vectors exist (vectors not in the mock) | IoU with the flagged box >= 0.6; height ±15 % |
| unusable | small or few joints, like the flagged image | < 0.5 × the tracklet's median height, or <= 5 confident joints |

**Caps:** pre-select up to 300 images; above that, offer only. A whole tracklet goes through the tracklet-level
action where one exists ("not a person").

### C.3 Measured against the owner's own hand marks

The owner's marks are golden @refix, Person 17, tracklet 391, statements 613-635 of 2026-11-29: 23 images marked
"mixed" one at a time.

| Run | Marked by hand | Rule's suggested stretch | His marks inside | Images the rule adds |
|---|---|---|---|---|
| 1 | 16 (t 3150-3165) | 45 (t 3139-3183) | 16 / 16 | 29 |
| 2 | 6 (t 3373-3378) | 14 (t 3365-3378) | 6 / 6 | 8 |

* By eye, the 29 extra images of run 1 look like his 16; he may have stopped early. Precision is unknown, because
  nothing labels unmarked neighbours.
* **The earlier study's rule found nothing here.** That rule required the SAME tracked partner at IoU >= 0.4 and
  selects 0 images in both runs. The overlapping box is an untracked detection, and it overlaps at IoU 0.40-0.49
  throughout t 3088-3400, marked or not. The signal that changes is the box height: about 290 px from t 3139,
  about 155 px before.
* **"Not a person", stillness rejected (owner agrees).** On golden's 893 person tracklets, "still" flags 8.3 % of
  real people, and 3.1 % with "few joints". Examples are the receptionist (2,288 images) and a woman on a machine.
  * The mock's "not a person" case is an air bike (tracklet 4791) inside Person 5. All 171 of its images have the
    same box, so the suggestion is the whole tracklet.
  * The long case shows what the 300 cap protects against: the receptionist, flagged by mistake, whose look-alike
    run is 2,288 images.
* **"Unusable":** tracklet 1332 has a 48-image stretch of a man bent over a barbell. It is debatable by eye.

### C.4 What it records

* **One person plus verdict parts:** a RANGE VERDICT. This is ONE statement: `kind: verdict`,
  `{verdict, tracklet, from_det, to_det, dets}`.
  * New State support is needed. Today a verdict names each detection, so the mock previews it as detection
    verdicts on the stretch, the first 500.
  * It applies the verdict flag to every detection in the range and does NOT cut the tracklet.
  * `seen` = the images shown on the strip inside the range (warrant), plus the range ends.
* **Mixed paints** (person parts with verdict parts): the existing `split` with parts and paints. Only person paints
  produce cuts. Verdict-painted parts become range verdicts in the same answer.
* **Whole tracklet "not a person":** the existing tracklet-level `not_person` (State `tracklet_not_object`), `seen`
  as today.
* **Later answer wins:**
  * a later "Fine" on one image takes back only that image's verdict;
  * a later range over part of the stretch re-states those images;
  * the preview says "already so" where nothing changes.
* **Undo:** one answer; the whole range comes back.
* **Flagged images and membership:** flagged images (OUT) never count as `seen` in membership statements (existing
  rule).
* **Falling off:** the preview's fall-off notes say what leaves the person. A tracklet that becomes entirely flagged
  belongs to no one; the preview names any split that follows.

### C.5 Failure modes and limits

* **A careless confirm of a long stretch:** limited by the 300 cap, the marks shown with their images, the count in
  the preview, and one undo.
* **A real person standing still marked "not a person":** look-alike neighbours, not stillness; the 300 cap; and the
  whole-tracklet route only through the edit bar's existing action, with its preview.
* **A mixed stretch where the person's own pose is fine for half of it:** the height rule ends the stretch where the
  box changes; the person moves a mark.

### C.6 Files, tests, measurement

* **Files:**
  * `state.py`: the range verdict action, its undo and its supersede.
  * `looks.py`: `neighbours(st, det, verdict)`.
  * `api_edit.py`: `GET edit/neighbours`.
  * `split.js`: initial marks and paints; verdict paints without a cut; verdict keys paint the part under the
    pointer.
  * `detection.js`: open the split view when the server suggests a stretch.
  * `config.py`: thresholds and the 300 cap.
* **Tests:**
  * a range verdict is one statement and one undo, and never cuts;
  * mixed splits;
  * the 300 cap;
  * whole tracklet -> tracklet-level action;
  * no signal -> applies at once;
  * HTTP and role scoping.
* **Measure afterwards:**
  * images per neighbours answer (versus 1 today);
  * stretches the person shrinks or extends (the over- and under-suggestion rate);
  * images "Fine"d later inside a confirmed stretch.

---------------------------------------------------------------------------------------------------------------------

## B. Look-alikes: pre-ticked rows in the tracklet list

### B.1 What happens

The trigger is a tracklet selected with "Not this person". That happens directly, after an image flag on a short
tracklet, or for the part cut off by a split.

* The look-alike tracklets of the same person are TICKED ROWS in the same viewer. They are unfolded where needed,
  marked "suggested", and the rest stays folded.
* The looser band is shown unticked ("similar - not ticked").
* The edit bar gains one line: "30 more tracklets look like this one - added to your selection (4,423 detections)",
  with the reason, "untick all" and the cap note.
* The ordinary preview line counts everything selected, and its notes say what would fall off.
* A flagged tracklet with no appearance vectors gets no suggestion, and the bar says so.

### B.2 The rule and its measurement

* **Pre-tick:** cos(mean, flagged mean) >= 0.75, AND closer to the flagged tracklet than to the rest of the person
  by >= 0.10, AND >= 3 vectors.
* **List unticked:** cos >= 0.50 and rel >= 0, at most 12.
* **Caps:**
  * never more than half of the person;
  * proposed absolute caps: 30 tracklets and 5,000 detections pre-ticked, best first;
  * the rest are listed or counted ("414 more look just as alike but are not ticked").
  * Without the caps, felix Person 5 pre-ticked 445 tracklets (113,577 detections). With them, 30 (4,423).
* **Measured** on golden, 1,073 injected mixtures, 3,242 positives, recording model:

  | rule | precision | recall | wrong moves per mixture |
  |---|---|---|---|
  | cos >= 0.75 | 0.996 | 0.704 | 0.01 |
  | **cos >= 0.75, rel >= 0.10, >= 3 vectors (pre-tick)** | **0.999** | **0.645** | **0.003** |
  | list band cos >= 0.50, rel >= 0 | 0.919 | +0.109 | 0.03 |

  * Recall by tracklet length (at 0.95 precision): under 10 detections 0.30; 10-50: 0.56; 50-200: 0.80;
    over 200: 0.96.
  * Flags needed fall to 0.46 of today's.
  * Felix 12-23: 354 of 505 plausible flags would pre-tick something (median 4 tracklets, max 327 before the caps).
    Felix 12-22: 236 (median 3).

### B.3 What it records

Nothing new: the existing tracklet-level `belongs` / `not_this` over the whole selection.

* It is one answer with one undo.
* `seen` per tracklet = the images shown for that row; a pre-ticked row is unfolded, so its images are shown.
* The look-alike scores are not stored.
* Preview, later-answer-wins, chains and fall-off notes are unchanged and apply to the whole selection.

### B.4 Failure modes

* **A careless confirm:** limited by precision 0.999, the caps, the count in the line and in the preview,
  "untick all", the "suggested" tags on the rows, and one undo.
* **A false flag:** its look-alikes are pre-ticked too; the preview shows what leaves, and Cancel ends it.
* **Short tracklets:** rarely suggested (recall 0.30 under 10 detections).
* **Optimistic model:** the fine-tuned model was trained on the same recording, so its scores are optimistic.

### B.5 Files, tests, measurement

* **Files:**
  * `looks.py`: `lookalikes(st, tracklet)`.
  * `api_edit.py`: `GET edit/lookalikes`.
  * `editbar.js` + `viewer.js`: pre-ticked and listed rows, the bar line, "untick all".
  * `config.py`: thresholds and the caps.
* **Tests:** the ranking, the caps and the half guard, no vectors, one answer with per-row `seen`, undo.
* **Measure afterwards:** flags per impure person; the share of pre-ticked rows the person unticks (in-use
  precision, target over 95 %); look-alikes moved back later.

### B.6 Edit-bar race found while mocking (reported, not fixed here)

When the viewer redraws the edit bar while a preview is being fetched, the new preview slot stays empty until the
next redraw. The mock works around it.

---------------------------------------------------------------------------------------------------------------------

## A. Purity: a prompt that opens the person view

### A.1 What happens

* **Generated recordings:** a freshly generated recording should contain no person the machine itself suspects,
  because appearance joins the machine's decision (separate work).
* **Where a person must still be pointed at a suspect** (imported recordings' old links; checks after the fact), an
  ordinary prompt asks it:
  * The sentence: "Some of these tracklets may be someone else".
  * It opens the PERSON VIEW with the suspect tracklets unfolded and pre-selected and everything else folded:
    "a hint to look at these portions of the identity".
  * The answers are the existing actions:
    * 1 "Not this person" -> "Where do they go?";
    * Y "They are all <name>";
    * 4 Not sure;
    * N Skip.
* **Joining two groups that look unlike** (any edit): the preview shows a non-blocking warning like the geometry one:
  "These look different: 0.31 similar. Same person anyway?".

### A.2 The rule and its measurement

* **Score:** weighted 2-means on tracklet-mean vectors (recording model, >= 3 vectors per tracklet),
  `km = separation × min(1, minority share / 0.05)`.
* **Prompt** when `km >= 0.40` and the person has at least 20 clear detections.
* **Measured** (injected mixtures on golden):

  | km threshold | precision / recall | pure wrongly flagged | identities flagged: golden / felix 12-23 / felix 12-22 |
  |---|---|---|---|
  | 0.30 | 0.92 / 0.97 | 4.5 % | 2 / 38 / 118 |
  | **0.40** | **0.96 / 0.96** | **2.0 %** | **2 / 25 / 85** |
  | 0.50 | 1.00 / 0.94 | 0.2 % | 2 / 15 / 62 |

  * Real golden: AUC 0.76-0.89, on only 2-6 impure identities.
  * Today's thumbnails showed the minority person in 2 of 6 impure golden identities.
* **Cases in the mock:** golden 22 and 17 (real mix-ups, the reference agrees), felix 65 (likely false alarm),
  felix 34 (its suspect tracklets never appear in today's thumbnails).
* **Ordering:** the prompt sits in the leverage order; a compare prompt using the person waits until it is answered
  or skipped.

### A.3 What it records

* **"Not this person":** what the tracklet tool records (tracklet-level `belongs` / `not_this`, `seen` as today).
* **"They are all <name>" (proposed; open decision 3):**
  * ONE answer with a "same" membership statement (`belong`) between the suspect tracklets and the rest of the
    person;
  * `seen` = the images on the screen for each side;
  * the prompt is not asked again while those tracklets stay in the person, or until new tracklets carrying at least
    10 % of its clear detections fall in the suspect group.
  * The alternative is an `asked` row only (remembered, not evidence).
* **The preview warning** is computed from the two sides' mean vectors. It is a warning, not a blocker; it is never
  stored.

### A.4 Failure modes

* **False alarms** (one person in two outfits or lights; felix 65): 2 % of pure injected identities at 0.40, and one
  answer stops them for good.
* **A careless "They are all":** the same risk as a compare "Same"; the warning line in the preview shows the
  similarity.

### A.5 Files, tests, measurement

* **Files:**
  * `looks.py`: `purity(st, identity)`.
  * `questions.py`: the prompt kind `purity:<identity>,…` opening the person view, and holding back compare prompts.
  * `edits.py` preview: the unlike-groups warning.
  * `person.js` / `work.js`: open the viewer with the suspects pre-selected and the prompt line.
  * `config.py`: thresholds.
* **Tests:** the score on synthetic vectors; the hold-back and its release; both answers; the warning; stale; no
  vectors means no prompt.
* **Measure afterwards:** the share answered "They are all" (false-alarm rate); people caught; time per prompt.

---------------------------------------------------------------------------------------------------------------------

## What the measurements cannot tell

* **Golden is small:** 17 people over ten minutes, with sparse reference labels that are wrong around persons 1/4
  and 14/16.
* **Mostly injected:** the look-alike and purity tables come from injected mixtures. The neighbours rules are checked
  only against the owner's two runs and by eye.
* **Optimistic model:** the recording model was trained on the same recording.
* **Upper bounds:** the felix counts are upper bounds.

## Size

* **The pieces:**
  * C: the range verdict in State (the largest piece), `looks.neighbours`, the split view's presets.
  * B: `looks.lookalikes`, the pre-ticked rows.
  * A: `looks.purity`, the prompt opening the person view.
  * Shared: the suggested-selection behaviour, about 25 i18n keys, about 400 lines of tests.
* **Lines of code:** roughly 900-1,100.
* **Elapsed time** for one builder, including the test suite and browser checks in two languages and two sizes:
  * C: about 1 day, because of the new State action.
  * B: half a day.
  * A: half a day.
  * Together: about 2 working days.
* **Order:** C, then B, then A.
