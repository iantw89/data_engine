"""A re-identification model fine-tuned on one recording (``data-engine reid-finetune DATASET``).

Why: a general ReID model compares the detection box, and two people who overlap share their boxes. On the
recordings measured (``experiments/part_appearance/REPORT.md``, ``experiments/reid_finetune/REPORT.md``) a copy of
the engine's fast-reid model, fine-tuned for a few minutes on what the engine already knows about THIS recording
and shown each person with the other people's bodies blanked out, tells the recording's people apart far better
than the general model does.

What it learns from (no label is invented, ``sample.py``):

* **same** - two clear detections of one linked track of the engine's current solution;
* **different** - two linked tracks the engine measures at the same instant (two tracks that coexist are two
  people), and pairs of linked tracks a reviewer called different;
* **unknown** - everything else (two linked tracks that never coexist may be one person whose track broke): never
  used as "different".

What it is used for: orders and guesses only (the order of the candidates in a re-identification question). It
never joins, cuts or closes anything: it has learnt the engine's own tracks, so it repeats their errors, and it
knows nothing about people it has not seen.

Modules: ``regions`` (body regions of a skeleton, the model input with the others blanked), ``context`` (who
else is in a detection's frame, and who is in front), ``sample`` (training detections and labels), ``crops``
(one decoding pass for the training crops), ``train`` (the fine-tuning), ``model`` (the recording's model as
the engine uses it).
"""
