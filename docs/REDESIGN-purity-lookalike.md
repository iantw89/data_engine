# 12.7 Purity prompts and look-alike suggestions (proposal for approval - not built)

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

* **The pieces:** two server helpers in `looks.py`, one prompt kind with a hold rule in `questions.py`, one route,
  two page parts, about 27 i18n keys, about 350 lines of tests, and browser verification in two languages and two
  sizes.
* **Lines of code:** roughly 700-900.
* **Elapsed time:** most of it is verification, not typing: the full test suite (about 3 minutes per run), the
  felix warm-up for a real check (about 4-6 minutes per start), and screenshots. For one builder, that is about
  one working day for both features including verification, or half a day each.
* **Order:** B first (smaller, no new prompt kind, immediately saves flags), then A.
