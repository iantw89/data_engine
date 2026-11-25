# Data Engine agent guidance

Read [README.md](README.md) and [docs/DESIGN.md](docs/DESIGN.md) first.

## Rules

- Platform agnostic (Windows and Unix). Run Python from the repository root with the
  repository `.venv`; workers under `src/data_engine/workers/` run in another repository's
  interpreter (see `config.SITE_DEFAULTS["interpreters"]`) and must only import
  `data_engine.dataset`, `data_engine.video` helpers and that repository.
- Never invent labels: no interpolation, extrapolation or default identity. What cannot be
  measured is an unknown or NaN. A stage reports the complete open set of every unknown
  kind it owns.
- Human evidence is append-only and keyed by detection keys (`camera/frame/index`). Never
  key anything durable on raw tracklet, tracklet, component or linked-track numbers. Never weaken or bypass
  a human `different`; supersede only with a later explicit human answer.
- The raw detection store is immutable. Filtering, rejection and suppression are
  assignments (`kept`, `tracklet = -1`, `not_person`), never deletions.
- A machine rule that closes questions on the strength of reviewers' answers
  (`tasks/triage_rule.py`) records its decisions with source `machine:<rule>:v<n>`, never as
  `human`, keeps an audit sample asked, and gives way to any human answer. It may record only
  what the human answer it stands for records; its state and evidence are an `adoptions` row.
- Every threshold that can change a label lives in `config.RECIPE`. Changing one is a
  recipe change: record it in the decision log of `docs/DESIGN.md`. The post-filter and
  tracker settings must stay equal to `cvat_labeling/prelabel_policy.json`.
- Do not modify `data_management`, `cvat_labeling` or `Autofit` from this repository's
  work unless the user asks. Alignment logic belongs to
  `data_management.alignment_generator`; fine-tuning of the detector and pose
  models belongs to `cvat_labeling/finetuning`. The one model trained here is the recording's own
  re-identification model (`src/data_engine/reid_finetune/`, owner's decision 2026-11-22): it is
  trained only on what the engine knows about that recording. As adopted today it only orders
  candidates and offers guesses. That is the state of the evidence, not a principle (owner,
  2026-11-23: "If we can safely use re-id to join or cut, then we should do it. It's not a universal
  rule."): appearance may join or cut where a measurement against golden's reference and against
  human answers shows it is safe - as a recipe change with a decision-log entry, recorded with a
  machine source (never as `human`), and always giving way to a human answer.
- A workspace reads with the pose model its detections were made with (`pose_model.py`): a stage that runs
  the refiner asks `pose_model.resolve(workspace)`, never `site.model("vitpose_onnx")`, and fails rather than
  read with another model. A model's identity covers every weight file next to its `.onnx`.
- A machine join is never feedback (owner, 2026-11-23): not training data of the recording's model
  (`reid_finetune/sample.py` cuts a linked track that a machine join holds together back into the parts
  that people and geometry vouch for; those parts are unknown to each other - neither positives nor
  negatives), and not evidence for a later rule or for a rule's own warm-up and audit. Only human
  answers and measured geometry are.
- Two tracks at the same time are two people only when they are SEEN APART (`solve/same_time.py`:
  measured apart in 3D, or apart in a view). Being tracked at the same time alone proves nothing:
  one person is sometimes tracked twice by cameras whose views were not merged (owner, 2026-11-23).
- Questions follow the state, not the round (owner, 2026-11-24): an answer of any type counts the moment it
  is given (`tasks/live.py`, `cluster.state_of`), questions the state answers are closed and held-back ones
  opened between rounds, and a round is suggested and started only on `live.signal`. A new answer type or
  question type must say what it records (`apply.outcome`) and, where it can, when the state answers it
  (`live.settle`); never write evidence to close a question.
- "Done" for a person is `tasks/done.py`: complete, pure, covered, solved, and seen the whole recording (owner,
  2026-11-24). A person seen only part of the time is at most "settled within its time": never report it as done
  for its whole range (a person who left the view and came back looking different is not caught). Never report
  Build people's "finished" or the settled share as a person being done.
- Labels are published only through the data_management label store
  (`stages/publish.py`), never by writing files into `data/labels`. Publication to the real
  store is an explicit operator action; machine provenance needs a commit of this repo.
- Do not start GPU jobs or kill processes you did not start without asking; the detector
  stage is resumable and can be re-run.
- The web application is reachable from outside (a tunnel). Every route is behind the sign-in
  (`web/access.py`); a route is the admin's unless it is listed in `WORKER_API`, and a dataset route
  for workers takes the `Scope` dependency and checks the task type against it. Nothing a labeler or
  validator can fetch may carry file paths, engine internals or another person's work. Never log,
  print or return a password or a session token; tests use throwaway accounts in a temporary directory.
- Tests: `.venv\Scripts\python.exe -m pytest tests -q` (no GPU or recordings needed).
