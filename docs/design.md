# Design principles, acceptance and lessons

What the engine's design rests on, how it is accepted, the measurements that set current behaviour, and the dead ends
not to repeat. Back to the [root README](../README.md). How these principles show up in the parts:
[src/de2/README.md](../src/de2/README.md), [src/de2/web/README.md](../src/de2/web/README.md).

## Design principles

The owner decided each principle after a concrete failure. Every part of the system should read as an application of
them.

1. **The stored state is the authority.** What is on disk now is the answer. Machine rules propose changes to it; a
   full recomputation ("reconcile") is a deliberate, locked act that returns a difference to accept, never a silent
   rebuild.
2. **Human evidence applies in real time.** A statement changes the state the moment it is committed, as a local edit,
   and the person sees what it changed.
3. **Preview, then commit, then undo.** Every change a person makes is first shown as what it will do, then applied as
   ONE atomic answer, and can be undone as one. There are no held or pending statements on the server.
4. **The later answer wins, after a preview.** A new statement that contradicts one earlier statement supersedes it
   whole, with a warning that shows the earlier one. Warnings never block, with one exception: a chain that only several
   human answers together contradict. There the person must name the link that gives way.
5. **A statement records what the person saw.** Its warrant is the images that were on the screen. The server never
   substitutes images the person did not see, and refuses an edit whose seen images are no longer where the page
   thought.
6. **One thing, one implementation.** One tool per level of the data model (detection, tracklet, identity), one edit
   path on the server, one split session, one person chooser, one key map, one source of open questions. Nothing is
   solved by a special case in one page.
7. **The machine never leaves standing what it itself suspects.** Whatever the machine is confident of, it applies;
   whatever it only suspects, it does not apply and shows to a person with its reason. Appearance is part of that one
   decision, not a side rule.
8. **Suggestions live inside the tool that is already open.** The machine pre-selects; the person confirms or trims. A
   suggestion is never stored and never evidence. No editor opens another editor.
9. **A prompt ends when its question is settled in the state**, never because something was committed while it was
   open. While it is open it always shows what it is asking about.
10. **One in-progress intention, in one place.** A page holds one pending edit per edit bar and nothing else outside the
    stored state. A new intention never silently replaces a pending one.
11. **Decision support in three tiers.** Always visible: the images at the person's size, camera and time, the object's
    name, the preview line. One key away: skeleton, room view, magnifier, stepping along the tracklet, enlarge. Folded
    away: earlier statements, the chain, the machine's reasons, ids.
12. **Interpretable for a first-time labeler in their language.** Every string is English and Spanish (natural, neutral
    Latin American, gender-neutral). Errors say truthfully what failed and whether the answer was saved.
13. **Derived state is never trusted over the state.** Anything derived, in memory or on disk, in this process or
    another or on a page (what it shows and what floats over it: a pending edit's preview, a selection), is either keyed by everything it is computed from (the state's content and every input outside it: the
    cameras, the settings, the version of the computation), or registered in one place and invalidated by one counter.
    It is checked on every path that reads it. A check or a machine commit computes from the state as it is.
14. **Minimal and complete.** No feature flags, no legacy paths, no backward compatibility for superseded formats, no
    speculative options. Every threshold lives in one config file (`src/de2/config.py`) with the measurement that set
    it.
15. **The recording stays answerable.** Work that holds a recording's lock is short and never waits for anything.
    Longer work runs without the lock and says what it is doing and how far it has got, so a person always sees
    progress or a truthful reason. A wait inside the lock once stalled every page for tens of minutes.
16. **The next step is ready before it is taken.** A page knows from what it shows what the person will most likely
    open next: the suspect tracklets, the next question, the images beyond the one being stepped, the person behind the
    link under the pointer. It has those prepared in the background, named by the same rules that will draw them (one
    function the view and its hint share, never a separate guess: a new way of moving through a view - a review bar
    stepping through suspects - would otherwise draw what nobody hinted), in the order the person will see them, since a
    hint holds a few hundred images. Preparing never costs what someone is waiting for,
    never opens anything no page opened, and stores nothing of its own: it fills the caches every request reads, so
    principle 13 covers it. An image costs 1–2 s to make from the video and milliseconds once made
    ([web README](../src/de2/web/README.md#prepared-before-it-is-opened)).

## Acceptance

- **Golden @refix** is the target. The machine's grouping and the final labels are scored against its reference labels.
  A change to the machine's rules must not regress it (purity 0.99874, pair recall 0.82 at the last measurement).
  Inspect a difference before calling it a failure: the reference itself has errors (see the lessons below).
- **A fresh recording from a clean state** (felix 12-22) validates the pipeline and the experience as a new user meets
  them.
- **Performance.** Selecting shows in about 10 ms; a suggestion should arrive within 300 ms; a commit on the large
  recording takes about a quarter of a second. "What is left" answers in milliseconds once warm, and shows "pending"
  while the server warms. Design for about 2 million detections, 26 thousand tracklets and 14 thousand identities:
  any single operation under 100 ms, opening a recording under 5 s. An image the page could foresee shows in under
  50 ms.

## Measurements that set current behaviour

| Question | Measured | Decision |
|---|---|---|
| Can appearance join across time on its own? | About 96% precision at the strictest setting | No automatic join; raise as a question, ranked first |
| Does a pairwise "they look different" refusal help? | 28 of 36 refusals were the same person | Removed |
| Is a two-look person with a weak bridge really two people? | 10 two people, 5 one person, 5 unclear | Withdraw the bridge and ask |
| Do look-alike pre-ticks hold up? | 99.9% right when ticked, finds 65% | Pre-tick the strict set, list the looser band |
| Does the neighbours stretch match hand marks? | The owner's 16 and 6 marks fell inside the 45- and 14-image suggestions | Box height and overlap are the signals |
| Do per-person geometry caches pay? | No measurable saving for checks | Deleted in the cache redesign |
| Does making the next images ahead of time pay? | Felix: a suspect tracklet's lane opened 10 s after its page: 1–25 ms per image, against 0.3–1.4 s cold; the page's own first images unchanged | Pages hint what is likely next; the server makes it in the background ([principle 16](#design-principles)) |
| Does one blended appearance vector per person fail people who change clothes? | Felix 12-23, 59 reviewed people: 6 change look (before/after, 2+ cameras each); right person first for their tracklets 70% by the blend, 91% by the best look; 88.2% -> 88.0% for everyone else; golden: nobody changes | A person has up to three looks, scored by the best ([REDESIGN 13.4](REDESIGN.md)) |
| Does the corrected "two people" measurement keep correct links? | Golden: refuses 1 of the 10 owner-confirmed links of a reconcile replay (the old measurement refused all 10); no human-same tracklet pair flagged (old: 2) | One measurement for admission, re-runs and the join warning ([REDESIGN 6.1](REDESIGN.md)) |

| Where does a camera stop seeing the floor (a wall), without a site map? | Felix 12-22, 40 largest people, 354k triangulated instants: with the far range per 2° bearing at the 0.995 quantile of the camera's own ankle floor points (+0.5 m), 0.1–0.6% of a camera's sightings fall outside it (felix-4: 1.0%) (0.98: up to 4%; clear detections only: worse) | The Person page's "outside its view" uses that far range ([REDESIGN 12.5.1](REDESIGN.md)) |
| Which cameras that disagree with the others need a person's action? | Practice clip (5 min of golden, machine grouping, 28 identities) against golden: a tracklet whose median leave-one-out is > 0.2 box heights, or that the triangulator excluded at half its cells, catches 9 of 13 wrong-person tracklets (the other 4 have no 3D from the others), 8 of 29 suspects are right; the clean people's action time 1.25%; the remaining brief mismatches (10% of their time) are by eye the right person half hidden. Bone-length and spike rules flag 28% of clean time and do not separate identities holding two people | The 3D row: "a camera doesn't match" only for a suspect tracklet, "not used here" for the rest; no pose-plausibility kind ([REDESIGN 12.5.3](REDESIGN.md)) |
| How long a pause still counts as working time? | Five mock labelers (agents) on copies of golden, 2026-12-07/08: from answers alone with pauses under 5 min, 91–98% of each self-reported session; longest pause inside a session 285 s, none between 5 and 30 min; 2 min keeps 49–96%, 1 min 17–55%. One mock with 7 answers in 2 h 41 min shows what answers alone cannot see | Pauses under 5 min count, longer ones nothing; a page signal on the person's own input closes the reading and looking gap; to re-measure on people ([web README](../src/de2/web/README.md#time-spent)) |

Per-feature measurements are in the REDESIGN sections they belong to (14.7, 15.3, 16.7, 17.9, 17.10).

## Lessons and dead ends

Kept only to avoid repeating known mistakes.

**Why the previous engine was replaced.** It recomputed tracklets, tracks and identities from scratch at every solve
and never stored identities. Everything live was therefore a second system guessing what the next solve would do. The
results:
- two authorities that disagreed (62 of 1,865 human constraints not honoured on one felix round);
- a solve that could not be made incremental (one cut moved 12,024 detections up to 209 s away);
- answers that were not evidence until a round;
- detection keys that changed when the detector changed.

Do not reintroduce a global solve as the authority, and do not rewrite detection ids in place.

**Training data beat architecture, twice.** Detector: the production YOLO found 5.8% of the people that recovery later
had to go back for; the same YOLO retrained on curated data found 75.6%, and RF-DETR Large on the same data 76.3%.
Pose: about half of ViTPose-Huge's gain over Base came from newer data, half from model size.

**A "no effect" result is a red flag until the mechanism is shown.** A re-id experiment reported that vectors changed
no Autofit assignment. The cause was inside Autofit: appearance memory was never refreshed, and a cost could only lower
inside a 6-inch gate. One variant had also silently used the generic model throughout.

**The fine-tuned re-id model is much better, and unsafe alone.** Across gaps of a minute or more on golden its AUC is
0.997, against 0.837 for the generic model. But it knows a person only from where the engine tracked them: a person
seen only behind a rack is rated 0.98 alike to another once she stands elsewhere. Appearance ranks and suggests; it
does not join on its own.

**Keep the data root on the WSL disk, and one system on each database.** On `C:` through the container's mount (9P),
a full scan of a recording's evidence table cost ~50 ms, and the first question after an answer took 2.2 s on felix
12-23 (a copy on the WSL disk: opening 28 -> 20 s, first answer saved 1.3 -> 0.08 s, 2026-12-14). Windows SQLite
opening a database the container was serving deleted its WAL file (12-22, 2026-12-13). The data root moved to the
WSL disk on 2026-12-14 and the GPU stages into containers of the same image: never put it back on a Windows drive or
open it from Windows.

**Small samples mislead in both directions.** Golden is 17 people and ten minutes; one wrong episode flips with almost
any setting change. Trust a difference only when it holds on held-out data or against the owner's answers on another
recording.

**A machine check needs its error rate measured before it may act alone.** The same-time rule was audited across
recordings before it became standing. The first geometric "two people" measurement was not, and it judged all 10
owner-confirmed links of a golden reconcile plan to be two people. It had three faults:
- it compared roots rather than the same body points on both sides, without their uncertainty;
- one camera pair that disagreed (its calibration or timing) counted as "apart";
- its parts could contradict each other.

It was replaced by one measurement used everywhere ([REDESIGN 6.1](REDESIGN.md)). It compares the same torso joints
on both sides against their own triangulation uncertainty and decides two views per camera pair over distinct seconds.
Camera pairs that disagree conclude nothing, and a 3D "together" keeps every part from "two people". Its one remaining refusal on golden sits in the weak calibration region of cameras 0 and 2. Calibration
quality per region is not yet part of its noise model.

**A calibration fitted on the labels it is tested against looks better than it is.** Static scene points clicked by a
person exposed errors of up to 150 px that people-based fitting and testing had hidden. Check a calibration against
points it never saw, per camera and per image region.

**Resolution.** Test images understate resolution effects: RF-DETR at 704 looked level with YOLO on 1280-wide reviewed
images and lost 10% of detections on real 2048-wide frames. Fine-tune at the resolution the detector will run at. The
package squashes images to squares unless told not to, and padding a batch shifts boxes by 1 to 3 px.

**Reference labels are not ground truth.** Golden's CVAT-era reference has a label switch for persons 14 and 16, found
by the owner looking at crops.

**Speed problems were not where expected.** Recovery was slow because of frame seeks, a worker restart per pass and
small batches, not the pose model. Re-id embedding was bound by decoding, not batch size. Profile before optimizing.

**The machine runs out of commit before RAM.** Windows charges GPU memory and reserved memory against RAM plus the
page file; free commit fell under 1 GB with 37 GB of RAM free.
</content>
