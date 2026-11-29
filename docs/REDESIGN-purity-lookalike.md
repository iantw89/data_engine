# 12.7 Purity prompts, look-alike suggestions and the neighbours check (proposal for approval - not built)

Status: PROPOSAL, 2026-11-28. When the owner approves it, this becomes section 12.7 of docs/REDESIGN.md. Nothing below
is built. A clickable mock-up on real data (nothing is saved) is at `/static/mock/index.html?r=<recording>`.
Screenshots are in `src/de2/web/static/mock/shots/`. The measurement scripts and outputs are in the builder's
scratchpad (`measure/`: `studyA_*.py|out`, `studyB_*.py|out`, `build_mock.py`).

Why. Two things a person cannot do well today:

* **A mixed person is invisible.** A compare prompt shows 3 to 5 thumbnails of each person. When a person
  contains someone else for a minority of its time, those thumbnails rarely show it. On golden, of 6 impure
  identities, the reference crops showed the minority person in 2, the candidate crops in 1 and the card
  thumbnails in 1. For the 4 identities whose minority is under 1 %, it was shown in none. Merging such a person
  into another spreads the error.
* **One flag fixes one tracklet.** After "Someone else" on an image, the person must find every other tracklet of
  the same wrong person by hand. On golden the 31 wrong tracklets sit in 13 wrong-person groups.

Both features are suggestions. A person's answer is human evidence (12.1). The machine's split or look-alike
ranking is never evidence and never feedback ("a machine join is never feedback").

---------------------------------------------------------------------------------------------------------------------

## A. The purity prompt: "Are all of these pictures the same person?"

### A.1 The rule (what raises a purity prompt)

* **Inputs:** each tracklet's mean appearance vector from the recording's fine-tuned model ("recording"; dense
  pass, `de2.embed`). The generic model is too weak (AUC 0.54-0.71 against 0.76-0.89 on real golden). A tracklet
  counts only with at least **3** vectors.
* **Score:** a weighted spherical 2-means on the identity's tracklet means (weights = vector counts) gives two
  groups. The separation is `sep = 1 - cos(centre A, centre B)` and `share` is the smaller group's weight share.
  The score is `km = sep × min(1, share / 0.05)`: a split only counts when its minority is not trivial.
* **Raised when:** `km >= 0.40`, the identity has at least 20 clear detections, and at least 2 measured tracklets.
* **Measurement behind 0.40** (`studyB_eval.out`, recording model):

  | km threshold | injected precision / recall (minority >= 5 %) | pure wrongly flagged | identities flagged: golden / felix 12-23 / felix 12-22 |
  |---|---|---|---|
  | 0.20 | 0.90 / 0.99 | 5.9 % | 2 / 50 / 168 |
  | 0.30 | 0.92 / 0.97 | 4.5 % | 2 / 38 / 118 |
  | **0.40** | **0.96 / 0.96** | **2.0 %** | **2 / 25 / 85** |
  | 0.50 | 1.00 / 0.94 | 0.2 % | 2 / 15 / 62 |

  * AUC on injected mixtures is 0.995 (minority >= 5 %) and 0.84 (minority < 5 %). On REAL golden it is 0.76-0.89,
    but that rests on only 2-6 impure identities.
  * At 0.40, the two golden identities flagged (17 and 22) are both real mix-ups by the reference.
  * It misses identity 19, whose other person has no vectors, and the four with under 1 % minority (the 1/4 weak
    spot of the reference).
  * The product's current per-tracklet `looks.agreement` ("Look at these first") is not usable as the trigger:
    69 % of pure identities would be flagged.
* **Where it sits in Work:**
  * A compare prompt that would use a flagged identity, as reference or as candidate, is HELD until that
    identity's purity prompt is answered, said not sure, or skipped.
  * The purity prompt then comes first, with one line saying why: "Person 22 is about to be compared with other
    people. Its pictures fall into two groups that look different, so first: is it one person?"
  * Leverage = (clear detections of the smaller group + clear detections of the compare prompts it unblocks) /
    8 s, so it competes with other prompts by what it settles. The sticky reference is kept: if the current
    reference becomes flagged after an edit, its purity prompt is asked next and the reference stays.
* **How much it adds** (first 50 compare prompts the Engine produces, `studyB_engine_*.out`):
  * golden: 2 purity prompts; 3 of 16 compare prompts touched.
  * felix 12-23: 25 purity prompts; 16 of 50 compare prompts touched (10 as reference).
  * felix 12-22: 85 purity prompts; 30 of 50 touched.

### A.2 What the person sees (mock: `?a=<identity>`)

* The sentence "Are all of these pictures the same person?"
* The two groups side by side: "Most of Person N" and "These look different". Each group has up to 8 clear
  thumbnails spread over cameras and time (`questions._spread`), its time span, cameras, tracklets and
  detections.
* One shared time bar with both groups.
* A line for the tracklets too poorly measured to place.

**Answers** (keys in the existing scheme):

* **Y "Yes, one person"**: see A.3.
* **X "No - the right group is someone else"**: the tracklet tool opens on this person with the right group's
  tracklets selected and "Not this person" chosen. Then the ordinary preview line, then "Where do these go?"
  (12.2 / 12.3 unchanged).
* **3 "Some of each"**: the same tool with the right group selected but no action chosen. The person unticks
  those that ARE this person, then presses 1.
* **4 "Not sure"** and **N "Skip"**: as for every prompt (`asked` memory). The held compare prompts are then
  released (not sure) or keep waiting (skip).

### A.3 What the answers record

* **"Yes, one person"** = ONE answer containing ONE membership statement, `belong`:
  * Side 1 is the right group's tracklets, `seen` = the thumbnails shown of them.
  * Side 2 is the identity with the left group's tracklets, `seen` = the thumbnails shown of them.
  * It is the same statement as "these tracklets ARE this person" (12.1). It takes effect on whole tracklets and
    survives cuts as 12.1 says.
  * Plus an `asked` row with key `purity:<identity>` holding the tracklet set at answer time.
  * Nothing moves. Undo removes the statement and the `asked` row as one answer.
* **"No …" / "Some of each"** record exactly what the tracklet tool records: tracklet-level `belongs` /
  `not_this` with `seen` as today, plus the `asked` row (answered).
* **When it is asked again:**
  * Never while the `asked` row holds.
  * The row lapses when the identity's membership changes materially: a later split puts in the minority group a
    tracklet that is NOT covered by the "Yes" statement, and those new tracklets carry at least 10 % of the
    identity's clear detections.
  * Tracklets covered by the "Yes" statement are never questioned again by this rule. A human statement wins over
    the machine's split; to overturn it, a person must say otherwise, and the preview then shows the earlier
    statement (12.2).

### A.4 Interaction with existing rules

* **Later answer wins, preview:** unchanged. A "Yes" contradicting an earlier "not this person" on one of the
  same tracklets is a direct override and needs accept (12.2 table, row 3).
* **Undo:** one answer, one undo. Undoing a "No" restores the tracklets; the purity prompt can come back.
* **`asked` memory:** per answer and append-only, as for every prompt.
* **Machine joins are never feedback:** the 2-means split is computed, shown and forgotten. Only the person's
  answer is stored. The split is never used as training data or as a reason in a later preview.
* **Reconcile / regrouping:** the "Yes" statement is a human `belong` like any other. It constrains regrouping,
  and reconcile treats it as it treats every human statement. A purity score is recomputed after regrouping; a
  held compare prompt waits for the new score.
* **Recordings without appearance vectors (or with too few measured tracklets):** no purity prompt. Compare
  prompts are never held for a score that does not exist.

### A.5 Failure modes and what limits them

* **False alarms** (one person in two outfits, two cameras with very different light, or a view through a rack).
  The mock shows two real ones:
  * felix 12-23 Person 65 (grey hoodie seen through a rack from another camera: very likely one person).
  * felix 12-23 Person 34 (may be one man who put on a jacket).
  * They are limited by the 0.40 threshold (2 % of pure injected identities), by the minority-share factor, and by
    the "Yes" answer being permanent for those tracklets.
  * Expected cost: about 5 s per false alarm. The rate will be measured (A.7).
* **Careless "Yes":** it records a human `belong`. That is no worse than today's compare "Same", and the preview
  of any later contradicting answer shows it with its author.
* **Fine-tuned model trained on the same recording:** its scores are optimistic on the recording it learned. The
  threshold must be re-checked on the first recording whose model was not trained on its own answers. Felix 12-22
  now has such a model.
* **Short tracklets:** below 3 vectors they are not placed in either group; the prompt says how many.

### A.6 Build plan (files)

* `de2/looks.py`: `purity(st, identity)` = groups, score, thumbnails. It uses the cached tracklet sums the
  proposers already read (`propose.Index._tracklet_sums`) and is cached per identity version. About 120 lines.
* `de2/questions.py`:
  * prompt kind `purity:<identity>,<first det>,<last det>`; `_purity_prompt`, `resolve_prompt`,
    `refresh_prompt`.
  * The hold on compare prompts (`_same_options` skips references and candidates with an open purity prompt) and
    the lapse rule.
  * About 150 lines.
* `de2/config.py`: `PURITY_KM = 0.40`, `PURITY_MIN_SHARE = 0.05`, `PURITY_MIN_VECTORS = 3`,
  `PURITY_MIN_CLEAR = 20`, `PURITY_SECONDS = 8`, `PURITY_LAPSE_SHARE = 0.10`, `PURITY_THUMBS = 8`.
* `de2/edits.py`: none (the answers are existing actions). Possibly a result sentence for "one person" (i18n).
* `web/api_edit.py`: none beyond the prompt presentation (`present_prompt` gains the kind).
* `web/static/pages/work.js`: `purityPrompt(p)` built from the mock's layout; keys Y / X / 3 / 4 / N. About 120
  lines.
* `i18n.json`: about 15 keys (English and Spanish).
* **Tests:**
  * score and groups on synthetic vectors (pure, 2 people, 2 % minority, unmeasured tracklets);
  * compare prompts held and released (answered / not sure / skip);
  * "Yes" records one `belong` with the shown `seen` and is not asked again;
  * the lapse rule;
  * undo; stale prompt;
  * no vectors means no prompt;
  * HTTP: each answer path.
  * About 200 lines.

### A.7 How we will know it helps

* **False alarm rate:** the share of purity prompts answered "Yes, one person". Target: under 40 %; above that,
  raise the threshold.
* **Mixed people caught:** "No" + "Some of each" answers per recording, and the detections they moved.
* **Time per purity prompt:** the page timings already recorded.
* **Leaks:** on golden, after a labeling session, the impure identities left (reference purity, `evaluation.score`)
  with and without the feature (an A/B over two scratch copies).

---------------------------------------------------------------------------------------------------------------------

## B. Look-alike suggestions after "Someone else"

### B.1 The rule

* **Inputs:**
  * the flagged tracklet W, which needs at least 3 vectors (recording model);
  * every other tracklet T of the same identity;
  * `cos = cos(mean T, mean W)`;
  * `rel = cos - cos(mean T, mean of the identity without W and T)`, i.e. closer to W than to the rest.
* **Pre-ticked:** `cos >= 0.75` and `rel >= 0.10` and T has at least 3 vectors.
* **Listed unticked:** `cos >= 0.50` and `rel >= 0`, at most 12, the best first, with "and K more, less alike".
* **Never pre-tick more than half of the person's vectors.** If W plus the pre-ticked would exceed half, nothing
  is pre-ticked and all are listed, with the reason said.
* **W without vectors:** nothing is offered, and that is said plainly.
* **Measurement** (golden, 1,073 injected mixtures of 2-6 tracklets of person q put into person p's identity,
  3,242 positives; `studyA_rule*.out`):

  | rule | precision | recall | wrong moves per mixture |
  |---|---|---|---|
  | cos >= 0.60 | 0.973 | 0.751 | 0.06 |
  | cos >= 0.75 | 0.996 | 0.704 | 0.01 |
  | **cos >= 0.75, rel >= 0.10, >= 3 vectors (proposed pre-tick)** | **0.999** | **0.645** | **0.003** |
  | list band: cos >= 0.50, rel >= 0, not pre-ticked | 0.919 | +0.109 | 0.03 |
  | generic model, cos >= 0.80 | 0.95 | 0.07 | (too weak) |

  * Recall by tracklet length at precision 0.95: under 10 detections 0.30; 10-50: 0.56; 50-200: 0.80; over 200:
    0.96. Short tracklets will mostly still need their own flag.
  * 20.7 % of the positives have no vector at all (unscorable).
  * **Flags saved:** flags needed fall to 0.46 of today with the pre-tick rule (0.37 counting only tracklets with
    at least 5 labelled detections), at the cost of 13 and 4 wrong moves out of about 4,300 flags.
* **How much it touches** (every "Look at these first" tracklet treated as flagged, an upper bound):

  | recording | flags that pre-tick something | in identities | tracklets per flag (median / p90 / max) |
  |---|---|---|---|
  | golden | 25 | 10 | 2 / 2 / 9 |
  | felix 12-23 | 354 | 28 | 4 / 58 / 327 |
  | felix 12-22 | 236 | 67 | 3 / 20 / 32 |

* **Eye check, felix 12-23** (15 contact sheets):
  * 4 cases looked right;
  * 2 matched the flagged tracklet, but the flag itself looked false;
  * 5 were unclear (occlusion at the same spot);
  * none was visibly wrong.
* **The big case.** The mock's big case is felix 12-23 Person 5: 3,328 tracklets, itself a mixture of about
  134,000 and 115,000 detections. One flag pre-ticks 445 tracklets (113,577 detections). That is under half of the
  person, so the half guard does not fire. See decision 3.

### B.2 What the person sees (mock: `?b=small|big|novectors`)

* **Where:** in the tracklet tool, right under the selection line, while "Not this person" is chosen for the
  flagged tracklet.
* **What it shows:**
  * "N more tracklets look like this one";
  * the count moving together ("3 tracklets · 882 detections");
  * "Untick all";
  * the pre-ticked list: thumbnail, camera, time, size and a plain reason ("looks alike 0.98 · closer to this one
    than to the rest");
  * a folded "Also similar - not ticked" band.
* **Ticked tracklets are part of the selection,** so the ordinary preview line says what will happen ("3
  tracklets leave Person 17 and join Person 11 (2,459 detections change person)") and "Where do these go?" applies
  to all of them.
* **Hundreds:** summarised per camera lane ("felix-0: 127 tracklets · 19,563 detections"), each lane tickable as
  a whole and expandable.
* **Long flagged tracklet (Split first):** the panel waits. A note says that if the WHOLE tracklet is someone
  else, choosing 1 shows the look-alikes.
* **Keys:** Tab / Space on the checkboxes. The tool's existing keys (1 2 3, Enter, Esc, the verdict letters on
  the hovered image) are unchanged.

### B.3 What it records

Nothing new. Committing is the existing tracklet-level `belongs` / `not_this` over the SELECTION:

* the flagged tracklet plus the ticked ones, as one answer with one undo;
* `seen` per tracklet = what was on the screen for it (the flagged image and the strip; for a look-alike, its
  thumbnail; in a folded lane, the lane's thumbnails).
* A ticked look-alike whose images were never shown is not allowed: a lane ticked without opening it sends its
  shown thumbnails as `seen`, and the server's rule that `seen` must lie in the objects named holds.

The look-alike scores are not stored.

### B.4 Interaction with existing rules

* **Preview / later answer wins / chains:** unchanged; they apply to the whole selection. Pre-ticking more
  tracklets can bring earlier statements into the preview, which then lists them as today.
* **Undo:** one answer.
* **Follow-up:** the "Where do these go?" groups are computed for what left together, as today.
* **No vectors:** said plainly, nothing offered.
* **Machine never feedback:** the ranking is not evidence; only the person's committed selection is.

### B.5 Failure modes and limits

* **A careless confirm of pre-ticked tracklets:** limited by:
  * precision 0.999 at the pre-tick rule;
  * the count always shown;
  * "Untick all";
  * the half guard;
  * the preview line, which states the size of the effect;
  * one undo.
* **Huge identities:** the case above (decision 3).
* **Short tracklets:** recall 0.30 under 10 detections. Most are listed or not offered, never pre-ticked without
  3 vectors.
* **Fine-tuned model on its own recording:** optimistic, as in A.5.
* **A false flag** (the flagged image was right): pre-ticks look-alikes of a correct tracklet. The preview shows
  them leaving, and "Untick all" or Cancel ends it.

### B.6 Build plan (files)

* `de2/looks.py`: `lookalikes(st, tracklet)` = pre-ticked, band, guard, reasons. It uses the per-tracklet sums
  and is cached per identity version. About 90 lines.
* `web/api_edit.py`: `GET edit/lookalikes?tracklet=`, added to `auth.LABELER_API` (no scores for a labeler beyond
  the plain reason). About 25 lines.
* `web/static/tools/editbar.js` (or a small `tools/lookalike.js`): the panel under the selection line for
  `not_this`, ticks joining `V.sel`, lanes for more than 12, guard text. About 160 lines.
* `config.py`: `LOOKALIKE_PRE_COS = 0.75`, `LOOKALIKE_PRE_REL = 0.10`, `LOOKALIKE_LIST_COS = 0.50`,
  `LOOKALIKE_LIST_MAX = 12`, `LOOKALIKE_MIN_VECTORS = 3`, `LOOKALIKE_HALF = 0.5`, and (decision 3)
  `LOOKALIKE_PRE_MAX`.
* `i18n.json`: about 12 keys.
* **Tests:**
  * ranking on synthetic vectors (pre, band, guard, no vectors);
  * the route and its role scoping;
  * commit of flagged plus ticked = one answer with per-tracklet `seen`;
  * undo;
  * a browser check.
  * About 150 lines.

### B.7 How we will know it helps

* Flags per impure person, before and after (log: someone-else flags vs tracklets moved per answer).
* The share of pre-ticked tracklets unticked by the person: the in-use precision. Target above 95 %.
* The share of moved look-alikes moved back later (undo or a later statement).

---------------------------------------------------------------------------------------------------------------------

## C. The neighbours check after an image verdict

When a person gives ONE image a detection verdict - "Two people in one pose" (`mixed`), "Not a person"
(`not_object`) or "Unusable" (`unusable`; the owner's "unclear") - the tool opens that image's tracklet as a strip
around it and pre-selects the neighbours that look the same way, so they are not marked one by one. The person
confirms, trims or extends; one confirm = one answer, one undo.

### C.1 The rule, per verdict (golden @refix, read-only; `measure/neighbours.py`, `neigh_cases.py`)

* **The owner's own case** (statements 613-635, 2026-11-29, Person 17, tracklet 391, camera golden-0): 23 images
  marked "mixed" one at a time, in runs of 16 (t 3150-3165) and 6 (t 3373-3378), plus one single at t 3077.
* **"Two people in one pose" - the earlier study's rule does not reproduce his runs.** That rule pre-selects
  neighbours within ±3 s whose box overlaps the SAME tracked partner at IoU >= 0.4.
  * In both runs the overlapping box is an UNTRACKED detection (tracklet -1). The tracked neighbours overlap at
    only 0.13-0.25. The rule selects 0 images in either run.
  * The overlap itself is no signal here: an untracked box overlaps at IoU 0.40-0.49 throughout 3088-3400. Over
    t 3100-3400 it holds for 20 of the 22 marked images and 216 of the 234 unmarked ones.
  * What does change is the box: from t 3139 the box is about 290 px tall (it covers both people), before that
    about 155 px.
* **Proposed rule for "mixed" (built into the mock):**
  * The contiguous run around the seed image, within ±3 s.
  * Each image in the run overlaps another detection at IoU >= 0.3, and keeps the seed's box height within 15 %.
  * Measured against his runs:

    | run | marked by hand | rule's range | his images inside | images the rule adds |
    |---|---|---|---|---|
    | 1 | 16 (t 3150-3165) | 45 (t 3139-3183) | 16 / 16 | 29 |
    | 2 | 6 (t 3373-3378) | 14 (t 3365-3378) | 6 / 6 | 8 |

  * By eye, the 29 extra images in run 1 look like his 16 (`measure/sheet_run1.png`): he may simply have stopped.
    Precision is unknown, because nothing labels the unmarked neighbours.
  * The rule's numbers are ASSUMED, not tuned: ±3 s, IoU 0.3, height ±15 %.
* **"Not a person": a still object.** The signal is a box that barely moves and few confident joints, over the
  whole tracklet:
  * median step of the box centre <= 0.01 × box height;
  * height variation <= 5 %;
  * median confident joints <= 13.
  * Measured on golden's 893 person tracklets (in a person of >= 2 tracklets, >= 20 images):
    * "still" alone flags 8.3 %; with the joints condition, 3.1 % (2.5 % at <= 12 joints, 3.4 % at <= 14).
    * These are real people sitting or standing still: the receptionist at a desk (tracklets 4061 and 4596, 2,288
      and 1,381 images), a woman on a machine, a man seated with a ball.
  * Recall cannot be measured on golden. People's "not a person" answers there are on 108 tracklets of 1-4
    images, too short to score.
  * Among the 25 longest tracklets the rule flags, by eye the true objects are an air bike (4791, 171 images,
    inside Person 5), rings with a pole (3507) and a pole (2367). The longest flagged ones are people.
  * **Unit: the WHOLE tracklet,** said as the existing tracklet-level "Not a person". A still object is still for
    its whole tracklet. A stretch is offered only when the tracklet is NOT still overall.
* **"Unusable": the image's own cause.** The signal is a contiguous run of images under half the tracklet's
  median box height, or with <= 5 confident joints, inside an otherwise fine tracklet.
  * The mock's case: tracklet 1332, a 48-image stretch of a man bent over a barbell (head and back visible).
    That one is debatable by eye: an honest example of what the signal finds.
  * **Unit: a stretch, never the whole tracklet by default.**
* **No signal:** nothing is pre-selected, and the line says plainly "No neighbouring images look the same way -
  only this image."
* **Caps:**
  * at most ±3 s for a mixed or unusable stretch;
  * at most `EDIT_MAX_TARGETS` (500) images per answer;
  * the whole tracklet goes through the tracklet-level action;
  * a whole-tracklet "Not a person" over 300 images is OFFERED, not pre-selected (decision C3).

### C.2 What the person sees (mock `&c=mixed1|mixed2|object|unusable|nosignal|long`)

* **The strip:** the split view's strip at the detection level: 12 images spread over a window, "🔍 N between"
  to look closer, Zoom out, the whole tracklet.
* **The range** is highlighted, with a handle at each end:
  * drag a handle onto an image;
  * Shift+click an image to move the nearer end there;
  * keys `[` `]` move the ends outward, `{` `}` inward.
* **Single images:** untick one inside the range, or tick one outside to add it.
* **Around the strip:**
  * one reason line in plain words;
  * the count and the time span;
  * "Only this image" (1), "The suggested stretch" (2), "The whole tracklet (N images)" (3);
  * the REAL preview line;
  * one confirm (Enter);
  * Esc returns to only this image.
* **For the owner's runs,** his hand marks are shown on the strip, with the line "You marked 16 by hand …;
  selected now 45; 16 of yours are inside, 29 more".

### C.3 What the answer records

* **A stretch or a set of images:** ONE answer with detection verdicts, the same action as today
  (`level: detection`, `action: mixed|not_object|unusable`, targets = the selected images). Each is a verdict on
  that detection. The latest verdict per detection wins (12.1).
* **The whole tracklet for "Not a person":** the existing tracklet-level `not_person` (State action
  `tracklet_not_object`), with `seen` = the strip's shown images. It is not 2,000 detection verdicts.
* **The whole tracklet for "mixed" / "unusable":** detection verdicts on every image, capped at 500 per answer.
  Above the cap, the person is told to split the tracklet first (cut + verdicts on the part); there is no
  tracklet-level mixed or unusable.
* **A stretch that is really a different object** (a person who becomes a poster when the tracker jumps) is a cut
  and a part paint: the split view's existing "Not a person" paint. The neighbours check never cuts on its own.
* **"Seen":** detection verdicts need no `seen` (the targets are the detections). The tracklet-level action keeps
  its `seen` rule (12.1).

### C.4 Interaction with existing rules

* **Undo:** one answer, one undo; all its verdicts come back.
* **Later answer wins:** a later "Fine" on one image of the stretch takes back only that image's verdict. A later
  stretch over the same images re-states them; the preview says "already so" for those.
* **Preview:** unchanged (a detection-level preview with the count). The tracklet-level preview names the person
  the detections leave.
* **Membership statements:** images with an OUT verdict (`not_object`, `mixed`, `unusable`) never count as `seen`
  (the existing rule in edits.parse, `flagged`). A "same" answer after a stretch was marked cannot lean on those
  images.
* **People losing detections:** OUT verdicts take images out of their person. The preview states how many
  ("2,288 detections leave their person").
* **A tracklet that becomes entirely flagged:** it then belongs to no person. If it was the person's only link
  between two tracks, that person may split. The preview of the answer shows the split, as any edit does (12.2).
* **Machine never feedback:** the suggested range is not stored. Only the verdicts the person confirmed are
  evidence.

### C.5 Failure modes and limits

* **A careless confirm of a long pre-selected range:**
  * the ±3 s cap for stretches;
  * the count and time span always shown;
  * the range ends shown with their images;
  * whole-tracklet "Not a person" above 300 images only offered;
  * one undo.
* **A real person standing still mistaken for an object** (the mock's long case, the receptionist): the joints
  condition removes most (8.3 % to 3.1 %) but not all. That is why the whole tracklet is not pre-selected above
  300 images, and why the reason line says what the signal is.
* **A mixed stretch where the person's own pose is fine for half of it:** the height rule stops the range where
  the box changes. Within the range, the person unticks or moves an end. The strip shows the images, not a score.
* **Short tracklets:** under 5 images there is no tracklet signal; only the stretch rule applies.

### C.6 Files and tests

* `de2/looks.py`:
  * `neighbours(st, det, verdict)` -> {suggest: lo/hi or whole, reason, values, window};
  * box and joint reads through `DetStore`;
  * overlap through `frame_boxes`.
  * About 120 lines.
* `web/api_edit.py`: `GET edit/neighbours?det=&verdict=` (labeler-visible, no scores). About 20 lines.
* `web/static/tools/`:
  * a range strip (`rangeStrip`) built from the split view's strip;
  * `detection.js` opens it after a verdict when the server suggests more than the image.
  * About 220 lines.
* `config.py`: `NEIGH_WINDOW_S = 3`, `NEIGH_MIXED_IOU = 0.3`, `NEIGH_HEIGHT_TOL = 0.15`, `NEIGH_STILL_STEP = 0.01`,
  `NEIGH_STILL_HVAR = 0.05`, `NEIGH_STILL_JOINTS = 13`, `NEIGH_SMALL_SHARE = 0.5`, `NEIGH_FEW_JOINTS = 5`,
  `NEIGH_WHOLE_OFFER_ONLY = 300`.
* **Tests:**
  * synthetic tracklets for each verdict (overlap run, still box, small stretch, no signal);
  * caps;
  * one answer with N verdicts and one undo;
  * tracklet-level for the whole tracklet;
  * HTTP route and role scoping.
  * About 180 lines.

### C.7 How we will know it helps

* Marks saved per answer: images per neighbours answer versus 1 today.
* Over-suggestion rate: ranges the person shrinks, or images they untick, per answer.
* Images "Fine"d again later inside a confirmed stretch.

---------------------------------------------------------------------------------------------------------------------

## A, B and C are one idea, and one component

All three take ONE human flag and generalise it with a machine suggestion that the person confirms:

* A: this person's pictures fall into two groups;
* B: these other tracklets look like the flagged one;
* C: these neighbouring images look like the flagged image.

They share one tool component, a **suggested selection**:

* a pre-ticked set;
* a listed-unticked set;
* a plain reason line;
* caps (at most half of the person for B, ±3 s / 500 for C, the threshold and minority share for A);
* a count;
* "only this" / "all of it" alternatives;
* the ordinary preview line;
* one confirm = one answer with one undo.

The component is given the objects (tracklets or detections), the server's suggestion and the action to take. The
tracklet tool (B, and A's "No") and the detection strip (C) only lay it out. The server side shares one shape:
`looks.purity` / `looks.lookalikes` / `looks.neighbours` each return `{pre, listed, reason, values, caps}`. One
test suite covers the component: the caps, never more than allowed pre-ticked, one answer.

---------------------------------------------------------------------------------------------------------------------

## What the measurements cannot tell

* **Golden is small:** 17 people over ten minutes. Only 14 % of detections carry a reference label, and the
  reference is wrong around persons 1/4 and 14/16. Real golden has only 2-6 impure identities, so the real-data
  AUCs are fragile.
* **Mostly injected:** the precision / recall tables come from mixtures injected into golden, which are cleaner
  than real contamination. Golden's 31 real wrong tracklets are mostly short or hidden, and 26 have no vector.
* **Optimistic model:** the recording model was trained on the same recording.
* **Felix counts are upper bounds:** they treat every "Look at these first" tracklet as flagged.
* **No timing data:** time per prompt and false-alarm annoyance are not measured until the feature is used (A.7,
  B.7).

## Size and order of work

C adds about 540 lines (server ~140, page ~220, tests ~180). It reuses the split view's strip and the preview, and
it changes `detection.js`, which another builder is editing now. For one builder that is about half a day plus
verification; with the shared "suggested selection" component, A + B + C together come to about 1.5 working days.
Order: C and B first (both save marks immediately), then A.

### Earlier estimate for A and B alone

* **The pieces:** two server helpers in `looks.py`, one prompt kind with a hold rule in `questions.py`, one route,
  two page parts, about 27 i18n keys, about 350 lines of tests, and browser verification in two languages and two
  sizes.
* **Lines of code:** roughly 700-900.
* **Elapsed time:** most of it is verification, not typing: the full test suite (about 3 minutes per run), the
  felix warm-up for a real check (about 4-6 minutes per start), and screenshots. For one builder, that is about
  one working day for both features including verification, or half a day each.
* **Order:** B first (smaller, no new prompt kind, immediately saves flags), then A.
