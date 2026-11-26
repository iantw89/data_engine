# Re-solving only the affected people in a window around a human cut (2026-11-25)

Question (owner): after a strip is answered "break", can the solve re-decide just the people around the cut, over a
window, fast enough to run while people are answering, instead of waiting for a round?

`spike.py` loads felix 12-23 17:30 read-only (database copied to `C:\data_engine_data\_scratch\windowed_resolve`),
takes the kept association of r025 (`solve_state/`, its key matches the current inputs) as the reference, and for
15 of its 46 human cuts (seeded sample) re-runs the expensive part of the solve (`associate_and_refine`: pair
evidence, association, refinement) on a scene that holds only the people near the cut (the cut tracklet's people,
plus anyone whose root comes within 40 in of them) within +-15 s or +-60 s. CPU only.

## Time

| | +-15 s | +-60 s |
|---|---|---|
| people re-decided | 1-6 | 1-9 |
| detections | up to 3,840 | up to 21,708 |
| whole re-solve (pair evidence + association + refinement) | 0.05-1.45 s, median 0.47 s | 0.07-5.1 s, median 3.2 s |
| of which refinement | 65-85% | 70-95% |

Once per process: loading the scene took 46-61 s; the kept association 0.3 s. A worker that keeps the scene in
memory pays that once. Full solve of the same hour for comparison: 209 s pair evidence + 58 s association + 395 s
refinement.

## Does it agree with the full solve?

Over the window's detections (pairs of detections put in one person):

* the window puts together almost only what the full solve puts together: 97.3-100% (13 of 15 at 100% at +-15 s);
* it keeps 95.5-100% of what the full solve puts together (median 99.6%);
* the difference is fragmentation: a person who enters or leaves the window is sometimes two pieces in it (e.g. 2 ->
  5 groups) - the window lacks the evidence just outside it. Pinning the pieces that cross the window's edges to
  the people they belong to outside (not done in the spike) is what removes it, and the wider window shows less of
  it per detection.
* the cut: the window honours it exactly where the full solve does (15 of 15 the same both ways).

A first run reported the cut ignored in 2 of 3 windows: the spike's copy of the scene dropped
`source_raw_tracklet`, an attribute the unit scene sets after construction (not a dataclass field), and the human
cut was then mapped onto the wrong tracklet. Fixed in `restricted()`; any real implementation must carry it too.

## Conclusion

Real time is feasible: under a second for +-15 s, a few seconds for +-60 s, CPU only, given a process that holds the
scene. The work is in the edges (pins to the people outside the window, then writing the window's people back into
the solution and the Build-people index) and in the worker, not in the solver.

## Is it exact? (containment.py, 2026-11-26)

The agreement above is with a full solve that already had the answer; it does not say whether a windowed re-solve
reproduces what a full solve does *because of* the answer. `containment.py` measures that: per cut, BEFORE = a full
solve with that one answer switched off, AFTER = the kept full solve with every answer, LOCAL = BEFORE with the window
re-solved (answer on) and its pieces named after BEFORE's through the window's first and last 2 s. An edge check
("contained") passes when every BEFORE piece at those edges is exactly one window piece and the reverse.

Felix's live workspace started re-detecting (round 26) during the second run, so this ran on a frozen copy of golden
@refix (`snapshot.py`; kept association matches its inputs).

* The full solve is deterministic: run twice, 0 of 367,416 detections (golden) and 0 of 1,828,924 (felix) differ.
  Exactness is measurable with no noise.
* Most answers change nothing: of golden's 13 cuts whose tracklet spans the cut, 9 change no detection when switched
  off (other answers or the geometry already make the cut); felix: 4 of 5 sampled. The 4 that matter on golden
  change 1, 20 (within 1.9 s), 227 (within 13 s) and 12,024 detections - the last up to 209 s from the cut: a real
  cascade.
* Re-solving only the people near the cut (as in the timing above) is not exact, and the edge check is **unsafe**
  there: it passed with the result wrong for 2 of the 4 cuts (130 detections wrong inside the window for the 13 s
  answer; 11,550 for the cascading one). The answer moves detections onto people the selection left out, whom the
  check does not see.
* Re-solving every person seen in the window is safe but useless: the check fails for all 4 cuts at both widths, and
  rightly - LOCAL differs from AFTER by 3,300-33,000 detections, even for the answer that changes 1 detection. A
  solve started from nothing inside a window does not group as the full solve does: it lacks the evidence just
  outside, and the refinement's merges and attachments depend on it. Time: 4-16 s.

Conclusion: a windowed re-solve *from scratch* cannot be made exact. Exactness needs either the full solve (golden
57 s, felix about 7 min once the answer-independent pair evidence is kept between rounds) or an incremental solve that
starts from the current solution and re-decides only what the answer touches, spreading until nothing more changes.
The solve's steps are built as from-scratch fixpoints, so that is a deeper change.
