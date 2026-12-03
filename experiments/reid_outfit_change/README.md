# Clothing changes vs one re-id vector per person (2026-12-03)

Read-only, CPU-only measurements behind `appearance.split_looks` and `config.LOOKS_*` ([REDESIGN 13.4](../../docs/REDESIGN.md)).

- `measure.py <dataset> ...` - how many reviewed people split into two looks, and a leave-one-tracklet-out attach test
  of person representations (mean, two prototypes, time-local, every tracklet).
- `eval_looks.py <dataset> ...` - the same test with the shipped rule: mean vs best look.
- `sheet.py <dataset> <identity> ... --out FILE` - a contact sheet of each person's two looks, to judge by eye.

Outputs go to `results/` (not committed: crops of real people).
