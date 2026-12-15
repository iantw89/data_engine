"""``python -m de2 ...`` (docs/REDESIGN.md section 10).

    status DATASET                what the workspace holds
    verify DATASET                 check the stored state against a full rebuild (State.verify)
    warm DATASET                   appearance vectors, 3D positions and the proposers' index
    backup DATASET                 the state now into <data root>/_backups (REDESIGN 19.4)
    pristine DATASET [BACKUP --by NAME [--note TEXT]]   show or set which backup is the recording's pristine state
    reset DATASET --by NAME --note TEXT [--apply]       back to the pristine state while a server serves (19.5)
    serve [--host H] [--port P] [--dev]
    user add EMAIL --role manager|labeler   an account (admins are only the admin_emails of <data root>/signin.toml)
    user remove EMAIL                       the account, its sessions and its recording
    user list                               every account, its role and recording
    guide-publish [--from DIR]              the labelers' guide (docs/labeler_guide) into <data root>/_guide
    valid-area DATASET [--refresh | --plan | --apply PLAN | --undo | --list | --restore ... | --sheets DIR --of PLAN],
    valid-area --all --refresh              mark the detections outside the site's approved valid area

Every command takes ``--data-root`` (default ``de2.workspace.DATA_ROOT``).
"""
from __future__ import annotations

import argparse
import contextlib
import sys
from pathlib import Path

from . import workspace as workspaces
from .workspace import Workspace

LOCALHOST = "127.0.0.1"
GUIDE_SOURCE = Path(__file__).resolve().parents[2] / "docs" / "labeler_guide"  # the checkout's copy


def _parser() -> argparse.ArgumentParser:
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--data-root", type=Path, default=None, help=f"default: {workspaces.DATA_ROOT}")
    parser = argparse.ArgumentParser(prog="python -m de2", description="Data Engine, redesigned core")
    commands = parser.add_subparsers(dest="command", required=True)

    for name, text in (("status", "what a recording's workspace holds"), ("verify", "check the stored state"),
                       ("warm", "appearance vectors, 3D positions and the proposers' index")):
        commands.add_parser(name, parents=[common], help=text).add_argument("dataset")

    command = commands.add_parser("serve", parents=[common], help="run the web application")
    command.add_argument("--host", default=LOCALHOST)
    command.add_argument("--port", type=int, default=8610)
    command.add_argument("--dev", action="store_true", help="no sign-in, everybody is admin 'local' (127.0.0.1 only)")
    command.add_argument("--no-warm", action="store_true", help="open no recording at start-up")

    users = commands.add_parser("user", help="accounts").add_subparsers(dest="action", required=True)
    command = users.add_parser("add", parents=[common], help="add a manager or labeler account")
    command.add_argument("email")
    command.add_argument("--role", required=True, choices=("manager", "labeler"))
    users.add_parser("remove", parents=[common], help="remove an account").add_argument("email")
    users.add_parser("list", parents=[common], help="every account")
    command = commands.add_parser("guide-publish", parents=[common],
                                  help="copy the labelers' guide into <data root>/_guide (writes nothing else)")
    command.add_argument("--from", dest="source", type=Path, default=GUIDE_SOURCE, help=f"default: {GUIDE_SOURCE}")
    _done_publish_recover_parsers(commands, common)
    _reconcile_parsers(commands, common)
    _embed_parsers(commands, common)
    _backup_parsers(commands, common)
    _reset_parsers(commands, common)
    _reid_parsers(commands, common)
    _group_parsers(commands, common)
    _pipeline_parsers(commands, common)
    _valid_area_parsers(commands, common)
    return parser


def _status(args) -> int:
    ws = Workspace.of(args.dataset, args.data_root)
    if not ws.root.is_dir():
        print(f"{args.dataset}: no workspace at {ws.root}", file=sys.stderr)
        return 1
    print(f"workspace  {ws.root}")
    if ws.source_json.is_file() and ws.source().get("old_workspace"):
        print(f"imported from  {ws.source()['old_workspace']}")
    if ws.det_npz.is_file():
        from .web.images import load_det_table
        table = load_det_table(ws.det_npz)
        print(f"detections {len(table)} in {len(table.cameras)} cameras ({', '.join(table.cameras)})")
    if ws.db.is_file():
        from .state import State
        state = State.open(ws)
        print(f"identities {len(state.identities())}")
    return 0


def _verify(args) -> int:
    from .state import State
    State.open(Workspace.of(args.dataset, args.data_root)).verify()
    print(f"{args.dataset}: the state is consistent")
    return 0


def _warm(args) -> int:
    """Appearance vectors (``appearance.build``), then every identity's 3D positions and the proposers' index."""
    import time

    from . import appearance, propose
    from .state import State
    ws = Workspace.of(args.dataset, args.data_root)
    if not ws.db.is_file():
        print(f"{args.dataset}: no workspace at {ws.root}", file=sys.stderr)
        return 1
    state = State.open(ws)
    started = time.perf_counter()
    counts = appearance.build(state.ws, state.cameras, state.det["cam"])
    print(f"  appearance vectors {counts} in {time.perf_counter() - started:.1f} s")
    mark = time.perf_counter()
    warmed = propose.warm(state)
    print(f"  warm: {warmed['identities']} identities, geometry {warmed['geometry_s']} s "
          f"({warmed['triangulated']} instants triangulated), proposers' index {warmed['index_s']} s, "
          f"total {time.perf_counter() - mark:.1f} s")
    return 0


def _serve(args) -> int:
    if args.dev and args.host != LOCALHOST:
        print(f"--dev turns sign-in off: it only runs on {LOCALHOST}, not on {args.host}", file=sys.stderr)
        return 2
    if args.dev:
        print("WARNING: development mode. There is no sign-in: anybody who reaches this port is the admin 'local'.",
              file=sys.stderr)
    import uvicorn

    from .web.app import create_app
    uvicorn.run(create_app(args.data_root, dev=args.dev, warm=not args.no_warm), host=args.host, port=args.port, log_level="info")
    return 0


def _user(args) -> int:
    from .web.auth import SETTINGS_FILE, Book, SettingsFile
    from .web.errors import AppError
    root = Path(args.data_root or workspaces.DATA_ROOT)
    with Book(root, SettingsFile(root / SETTINGS_FILE).get().admin_emails) as book:
        try:
            if args.action == "add":
                account = book.add(args.email, args.role, by="cli")
                print(f"added {account['role']} {account['email']}")
            elif args.action == "remove":
                row = book.account(args.email)
                if row is None:
                    print(f"no account {args.email}", file=sys.stderr)
                    return 1
                book.remove(row["id"])
                print(f"removed {row['email']}")
            else:
                for account in book.accounts():
                    print(f"{account['role']:8} {account['email']}"
                          + (f"  ({account['recording']})" if account.get("recording") else ""))
        except AppError as exc:
            print(f"{exc.code} {exc.values}", file=sys.stderr)
            return 1
    return 0


def _guide_publish(args) -> int:
    """The guide's files into ``<data root>/_guide`` (``web.guide.publish``). It writes only that folder and opens no
    recording, so it may run natively while the server container serves the same data root (docs/operations.md)."""
    from .web import guide
    root = Path(args.data_root or workspaces.DATA_ROOT)
    try:
        out = guide.publish(args.source, root)
    except guide.Refused as exc:
        print(f"nothing published: {exc}", file=sys.stderr)
        return 1
    print(f"published {', '.join(out['texts'])} and {len(out['images'])} images into {out['guide']}")
    return 0


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    if args.command == "user":
        return _user(args)
    return {"status": _status, "verify": _verify, "warm": _warm, "guide-publish": _guide_publish,
            "serve": _serve, **DONE_PUBLISH_RECOVER, **RECONCILE, **EMBED, **BACKUP, **RESET, **REID, **GROUP,
            **PIPELINE, **VALID_AREA}[args.command](args)


# --------------------------------------------------------------------------- done / publish / recover (appended)
#   done DATASET [--identity N]                    what is left per identity and for the recording (de2.done)
#   publish DATASET --draft [--out DIR] [--stride N] [--no-check]   label-set drafts only (de2.publish)
#   recover-plan DATASET [--identity N ...]        jobs file + the gpuq lines (CPU; nothing runs on the GPU)
#   recover-run DATASET --jobs F --out D           the GPU worker: refuses to start outside `gpuq run`
#   recover-apply DATASET --jobs F --out D [--author A]   acceptance (CPU) and new detections (de2.recover)
def _done_publish_recover_parsers(commands, common) -> None:
    command = commands.add_parser("done", parents=[common], help="what is left per identity and for the recording")
    command.add_argument("dataset")
    command.add_argument("--identity", type=int, default=None)
    command = commands.add_parser("publish", parents=[common], help="build label-set drafts (drafts only)")
    command.add_argument("dataset")
    command.add_argument("--draft", action="store_true", help="required: anything beyond a draft is refused")
    command.add_argument("--out", type=Path, default=None)
    command.add_argument("--stride", type=int, default=None)
    command.add_argument("--no-check", action="store_true", help="skip the scratch-store validation")
    command.add_argument("--progress", type=Path, default=None, help="write progress JSON here (the web's job)")
    command = commands.add_parser("recover-plan", parents=[common], help="plan crops of missed detections (CPU)")
    command.add_argument("dataset")
    command.add_argument("--identity", type=int, nargs="*", default=None)
    command.add_argument("--out", type=Path, default=None, help="jobs file (default <workspace>/recovered/jobs_*.npz)")
    for name, text in (("recover-run", "read the planned crops (GPU; only under gpuq run)"),
                       ("recover-apply", "accept what was read and add the detections")):
        command = commands.add_parser(name, parents=[common], help=text)
        command.add_argument("dataset")
        command.add_argument("--jobs", type=Path, required=True)
        command.add_argument("--out", type=Path, required=True)
        command.add_argument("--author", default="machine")


def _done(args) -> int:
    import json

    from . import done
    from .state import State
    st = State.open(Workspace.of(args.dataset, args.data_root))
    if args.identity is not None:
        print(json.dumps(done.of_identity(st, args.identity), indent=1, default=str))
    else:
        print(json.dumps(done.assess(st)["summary"], indent=1, default=str))
    return 0


def _publish(args) -> int:
    from . import publish
    if not args.draft:
        print("publish.needs_confirmation: the CLI builds drafts only (pass --draft); publishing is confirmed on the "
              "Publish page", file=sys.stderr)
        return 2
    publish.main_draft(args.dataset, args.data_root, args.out, args.stride, check=not args.no_check,
                       progress_file=args.progress)
    return 0


def _recover_plan(args) -> int:
    import json
    import time

    from . import recover
    from .state import State
    ws = Workspace.of(args.dataset, args.data_root)
    recover.repair(ws)
    st = State.open(ws)
    jobs = recover.plan_recover(st, args.identity)
    out = args.out or ws.root / recover.STORE_DIR / f"jobs_{time.strftime('%Y%m%d_%H%M%S')}.npz"
    recover.save_jobs(st, jobs, out)
    print(json.dumps({"jobs_file": str(out), "counts": jobs.counts,
                      "queue": recover.gpuq_command(args.dataset, out, data_root=args.data_root)}, indent=1))
    return 0


def _recover_run(args) -> int:
    from . import recover
    print(recover.run_jobs(args.jobs, args.out))
    return 0


def _recover_apply(args) -> int:
    import json

    from . import recover
    from .state import State
    ws = Workspace.of(args.dataset, args.data_root)
    recover.repair(ws)
    st = State.open(ws)
    jobs = recover.load_jobs(args.jobs)
    kp, box, missing = recover.collect_reads(jobs, args.out)
    if missing:
        print(f"{missing} chunk(s) not read yet: run recover-run again (it continues where it stopped)",
              file=sys.stderr)
        return 1
    results = recover.accept_reads(st, jobs, kp, box)
    r = recover.apply_recovered(st, results, args.author)
    r.pop("outcome", None)
    print(json.dumps({"reasons": results["reasons"], **{k: v for k, v in r.items() if k != "dets"},
                      "dets": len(r["dets"])}, indent=1, default=str))
    return 0


DONE_PUBLISH_RECOVER = {"done": _done, "publish": _publish, "recover-plan": _recover_plan,
                        "recover-run": _recover_run, "recover-apply": _recover_apply}


# --------------------------------------------------------------------------- reconcile / replace-detections (appended)
#   reconcile DATASET [--plan-only] [--t0 N --t1 N] [--identity N ...] [--author A]   (de2.reconcile)
#   replace-detections DATASET NEW_STORE [--plan-only] [--author A]                  (de2.redetect)
def _reconcile_parsers(commands, common) -> None:
    command = commands.add_parser("reconcile", parents=[common], help="recompute the machine rules; show / apply the difference")
    command.add_argument("dataset")
    command.add_argument("--plan-only", action="store_true")
    command.add_argument("--t0", type=int, default=None, help="sync instant")
    command.add_argument("--t1", type=int, default=None)
    command.add_argument("--identity", type=int, nargs="*", default=None)
    command.add_argument("--author", default="cli")
    command = commands.add_parser("replace-detections", parents=[common], help="replace the detections, keeping ids")
    command.add_argument("dataset")
    command.add_argument("new_store", type=Path)
    command.add_argument("--plan-only", action="store_true")
    command.add_argument("--author", default="cli")
    # recalibrate DATASET VERSION [--apply] [--author A] [--backup-root DIR]   (de2.recalibrate, docs 16)
    command = commands.add_parser("recalibrate", parents=[common],
                                  help="switch an imported recording to another data_management calibration version: "
                                       "show the plan; --apply applies it")
    command.add_argument("dataset")
    command.add_argument("version", help="a data_management calibration version id of the recording's dataset")
    command.add_argument("--apply", action="store_true", help="apply the plan just shown (exactly; after a backup)")
    command.add_argument("--author", default="cli")
    command.add_argument("--backup-root", type=Path, default=None, help="default: <data root>/_backups")
    # dm-migrate [--apply] [--recording NAME ...]   (de2.dm_migrate: file references -> data_management versions)
    command = commands.add_parser("dm-migrate", parents=[common],
                                  help="rewrite recordings' calibration file references to data_management versions "
                                       "(dry run; --apply writes; never writes data_management)")
    command.add_argument("--apply", action="store_true")
    command.add_argument("--recording", action="append", default=None, help="only this recording (repeat)")
    # narrow-splits DATASET [--apply]   (State.narrow_split_statements: owner's decision 2026-12-03, one-off)
    command = commands.add_parser("narrow-splits", parents=[common],
                                  help="narrow old split answers to the tracklet they split (dry run; --apply writes; "
                                       "with the web server stopped)")
    command.add_argument("dataset")
    command.add_argument("--apply", action="store_true")
    command.add_argument("--author", default="cli")
    # silent-answers DATASET [--apply]   (State.silent_answers: owner's decision 2026-12-12, once per recording)
    command = commands.add_parser("silent-answers", parents=[common],
                                  help="answers whose every image in a tracklet is flagged out stop speaking there "
                                       "(dry run; --apply writes)")
    command.add_argument("dataset")
    command.add_argument("--apply", action="store_true")
    command.add_argument("--author", default="cli")


def _reconcile(args) -> int:
    import json

    from . import reconcile
    from .state import State
    st = State.open(Workspace.of(args.dataset, args.data_root))
    scope = {k: v for k, v in (("t0", args.t0), ("t1", args.t1), ("identities", args.identity)) if v is not None}
    plan = reconcile.plan(st, scope or None, progress=lambda stage, done, total: print(
        f"  {stage} {done}/{total}", file=sys.stderr) if done % 2000 == 0 else None)
    print(json.dumps({"counts": plan.counts, "timings": plan.timings, "notes": plan.notes,
                      "effect": {k: (len(v) if isinstance(v, list) else v) for k, v in plan.effect.items()}}, indent=1))
    for item in plan.items[:50]:
        print(f"  #{item['id']} {item['op']} {item['rule']} tracklets {item['ta']}-{item['tb']} "
              f"({'/'.join(item['cameras'])}): {item['reason']['kind']}")
    if args.plan_only or not plan.items:
        return 0
    record = reconcile.apply(st, plan, args.author)
    print(json.dumps({k: record[k] for k in ("id", "apply_s", "verify")}, indent=1))
    return 0


def _replace_detections(args) -> int:
    import json

    from . import redetect
    from .state import State
    st = State.open(Workspace.of(args.dataset, args.data_root))
    plan = redetect.plan_replace(st, args.new_store)
    print(json.dumps(plan.summary(), indent=1))
    if args.plan_only:
        return 0
    record = redetect.apply_replace(st, plan, args.author)
    print(json.dumps(record, indent=1))
    print(f"suggested next: python -m de2 reconcile {args.dataset} (ranges {record['reconcile_scope'][:5]})")
    return 0


def _recalibrate(args) -> int:
    import json

    from . import recalibrate
    from .state import State
    st = State.open(Workspace.of(args.dataset, args.data_root))
    last = [0.0]

    def progress(stage, done, total):
        import time
        if time.perf_counter() - last[0] > 15:
            last[0] = time.perf_counter()
            print(f"  {stage} {done}/{total}", file=sys.stderr)
    try:
        shown = recalibrate.plan_version(st, args.version, args.author, progress=progress)
    except recalibrate.RecalError as exc:
        print(f"refused: {exc.code} {exc.values}", file=sys.stderr)
        return 3
    print(json.dumps(shown, indent=1, default=str))
    if not args.apply:
        print(f"to apply exactly this plan: python -m de2 recalibrate {args.dataset} {args.version} --apply",
              file=sys.stderr)
        return 0
    record = recalibrate.apply(st, shown["fingerprint"], args.author, backup_root=args.backup_root, progress=progress)
    print(json.dumps({k: record[k] for k in ("id", "exact", "backup", "apply_s", "new")}, indent=1, default=str))
    return 0 if record["exact"] else 4


def _dm_migrate(args) -> int:
    """dm-migrate [--apply] [--recording NAME ...]: calibration file references -> data_management versions."""
    import json

    from . import dm_adapter, dm_migrate
    try:
        store = dm_adapter.reader()
    except dm_adapter.StoreError as exc:
        print(f"refused: {exc.code} {exc.detail}", file=sys.stderr)
        return 3
    out = dm_migrate.run(Path(args.data_root or workspaces.DATA_ROOT), store, apply=args.apply, only=args.recording)
    print(json.dumps(out, indent=1, default=str))
    return 0


def _narrow_splits(args) -> int:
    import json

    from .state import State
    st = State.open(Workspace.of(args.dataset, args.data_root))
    try:
        report = st.narrow_split_statements(args.author, dry_run=True)
        for n in report["narrowed"]:
            print(json.dumps(n))
        for answer, tls in report["tracklets"].items():
            for t, v in tls.items():
                s = st.tracklet_summary(t)
                alone = " (ALONE after: unassigned)" if v["identity_after"] != v["identity_before"]                     and v["tracklets_with_it_after"] == 1 else ""
                print(f"answer {answer}: tracklet {t} {s['camera']} {s['t0']}-{s['t1']}: person "
                      f"{v['identity_before']} -> {v['identity_after']}{alone}")
        if not args.apply:
            print("dry run: nothing written (--apply writes)")
            return 0
        out = st.narrow_split_statements(args.author, context={"decided": "owner 2026-12-03"})
        st.verify()
        print(f"applied: evidence {out.evidence_id} ({out.status}); verify ok")
        return 0
    finally:
        st.close()


def _silent_answers(args) -> int:
    from .state import State
    st = State.open(Workspace.of(args.dataset, args.data_root))
    try:
        report = st.silent_answers(args.author, dry_run=True)

        def where(t):
            s = st.tracklet_summary(t) if st.has_tracklet(t) else None
            if s is None or s["t0"] is None or s["t0"] < 0:
                return f"tracklet {t}"
            clock = lambda x: f"{x // 600}:{x % 600 / 10:04.1f}"  # noqa: E731  (10 instants a second)
            who = st.identity_of(t)
            return (f"tracklet {t} {s['camera']} {clock(s['t0'])}-{clock(s['t1'])} "
                    f"({'no person' if who is None else f'person {who}'})")

        for r in report["statements"]:
            row = st.evidence(r["statement"]) or {}
            print(f"answer {row.get('answer')} statement {r['statement']} ({row.get('author')}, {row.get('ts')}): "
                  f"said {r['relation']}")
            for k, text in (("off", "stops speaking"), ("on", "speaks again"), ("added", "re-linked")):
                for _edge, ta, tb in r[k]:
                    print(f"    {text}: {where(ta)}  <->  {where(tb)}")
        for t, before, after in report["moved"]:
            print(f"moves: {where(t)}: person {before} -> {after}")
        for c in report["contradictions"]:
            print(f"CONTRADICTION: statement {c['statement']} inside person {c['identity']} (link {c['edge']})")
        print(f"{len(report['statements'])} statements, {len(report['moved'])} tracklets change person, "
              f"{len(report['contradictions'])} contradictions")
        if not args.apply:
            print("dry run: nothing written (--apply writes)")
            return 0
        if report["contradictions"]:
            print("not applied: a person has to decide the contradictions first")
            return 1
        out = st.silent_answers(args.author, context={"decided": "owner 2026-12-12"})
        st.verify()
        print(f"applied: evidence {out.evidence_id} ({out.status}); verify ok")
        return 0
    finally:
        st.close()


RECONCILE = {"silent-answers": _silent_answers, "reconcile": _reconcile, "replace-detections": _replace_detections, "recalibrate": _recalibrate,
             "dm-migrate": _dm_migrate, "narrow-splits": _narrow_splits}


# --------------------------------------------------------------------------- embed / fit-links (appended)
#   embed DATASET [--models recording,generic] [--limit N] [--batch B] [--decode gpu|cpu] [--out DIR] [--half]
#         [--processes P] [--max-gpu-gb G] [--channels-last] [--benchmark] [--dry-run]       a vector for every clear view in a tracklet (GPU: only under gpuq run)
#   fit-links DATASET [DATASET ...] [--seed S]   refit propose's link model on human answers (CPU); prints it
def _embed_parsers(commands, common) -> None:
    command = commands.add_parser("embed", parents=[common], help="dense appearance vectors (GPU; only under gpuq run)")
    command.add_argument("dataset")
    command.add_argument("--models", default="recording,generic", help="comma-separated: recording, generic")
    command.add_argument("--limit", type=int, default=None, help="trial: the first N wanted frames of each camera")
    command.add_argument("--batch", type=int, default=None)
    command.add_argument("--decode", default="cpu", choices=("cpu", "gpu"))
    command.add_argument("--out", type=Path, default=None, help="default <workspace>/cache/appearance/dense")
    command.add_argument("--half", action="store_true", help="fp16 autocast (measured slower on a shared GPU)")
    command.add_argument("--processes", type=int, default=None, help="decode-and-cut processes")
    command.add_argument("--max-gpu-gb", type=float, default=None, help="hard cap of GPU memory (default 8)")
    command.add_argument("--channels-last", action="store_true", help="NHWC models and inputs")
    command.add_argument("--benchmark", action="store_true", help="cudnn.benchmark (after a warm-up at the fixed shape)")
    command.add_argument("--dry-run", action="store_true", help="print the plan (CPU, nothing written)")
    command = commands.add_parser("fit-links", parents=[common], help="refit the link model on human answers (CPU)")
    command.add_argument("datasets", nargs="+")
    command.add_argument("--seed", type=int, default=0)


class _exit_on_failure:
    """GPU jobs run under the queue: on any error print it and leave AT ONCE with exit code 1 (no interpreter
    shutdown that could wait on a stuck thread and hold the queue's slot)."""

    def __enter__(self):
        return self

    def __exit__(self, kind, value, tb):
        if kind is None:
            return False
        import os
        import traceback
        traceback.print_exception(kind, value, tb)
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(1)


def _embed(args) -> int:
    import json

    from . import embed
    ws = Workspace.of(args.dataset, args.data_root)
    if not ws.det_npz.is_file():
        print(f"{args.dataset}: no workspace at {ws.root}", file=sys.stderr)
        return 1
    models = [m.strip() for m in args.models.split(",") if m.strip()]
    if args.dry_run:
        out = args.out or embed.default_out(ws)
        held = embed.load_plan(out)  # a pass already planned: what a rerun would do
        d = embed.describe(ws, held if held is not None else embed.plan(ws), models)
        if held is not None:
            d["remaining"] = embed.remaining(out, held, models)
        print(json.dumps(d, indent=1))
        return 0
    with _exit_on_failure():
        summary = embed.run(ws, models, out=args.out, limit=args.limit, batch=args.batch, half=args.half,
                            processes=args.processes, decode=args.decode, max_gpu_gb=args.max_gpu_gb,
                            channels_last=args.channels_last, benchmark=args.benchmark,
                            log=lambda m: print(m, flush=True))
    print(json.dumps(summary, indent=1), flush=True)
    return 0


def _fit_links(args) -> int:
    import json

    from . import propose
    from .state import State
    states = [State.open(Workspace.of(d, args.data_root)) for d in args.datasets]
    result = propose.fit_links(states, seed=args.seed, log=lambda m: print(m, file=sys.stderr, flush=True))
    print(json.dumps({k: v for k, v in result.items() if k != "model"}, indent=1))
    print("LINK_MODEL = " + json.dumps(result["model"]))
    return 0


EMBED = {"embed": _embed, "fit-links": _fit_links}


# --------------------------------------------------------------------------- backup (docs/REDESIGN.md 19.4)
#   backup DATASET [--backup-root DIR]   the state now, as the automatic backups take it (reconcile.snapshot), into
#                                        <data root>/_backups/<recording>.backup-<time>/ws; refused while locked

def _backup_parsers(commands, common) -> None:
    command = commands.add_parser("backup", parents=[common],
                                  help="back up a recording's state now (no caches); refused while it is locked")
    command.add_argument("dataset")
    command.add_argument("--backup-root", type=Path, default=None, help="default: <data root>/_backups")


def _backup(args) -> int:
    import json

    from . import reconcile
    from .state import State
    ws = Workspace.of(args.dataset, args.data_root)
    if not ws.db.is_file():
        print(f"{args.dataset}: no workspace at {ws.root}", file=sys.stderr)
        return 1
    try:
        out = reconcile.backup(State.open(ws), args.backup_root)
    except reconcile.Locked as exc:
        print(f"{args.dataset}: locked by {exc.marker.get('what', 'an operation')} "
              f"({exc.marker.get('by', '?')} since {exc.marker.get('since', '?')}); nothing was backed up",
              file=sys.stderr)
        return 1
    print(json.dumps(out, indent=1))
    return 0


BACKUP = {"backup": _backup}


# --------------------------------------------------------------------------- pristine / reset (docs/REDESIGN.md 19.5)
#   pristine DATASET                              the mark, and the recording's backups with what each holds
#   pristine DATASET BACKUP --by NAME [--note T]  mark BACKUP (a folder name under <data root>/_backups, or a path) as
#                                                 the pristine state; refused for another recording's backup, other
#                                                 inputs, a backup from before the last pipeline step, a state that
#                                                 does not verify
#   reset DATASET --by NAME --note TEXT           dry run (the default): the refusals, and what a reset would do
#   reset DATASET --by NAME --note TEXT --apply   the reset (de2.reset): works while a server serves the recording
#   reset DATASET --recover                       settle a reset whose process died (also done by the next reset)
def _reset_parsers(commands, common) -> None:
    command = commands.add_parser("pristine", parents=[common],
                                  help="show or set which backup is a recording's pristine state")
    command.add_argument("dataset")
    command.add_argument("backup", nargs="?", default=None, help="a folder name under <data root>/_backups, or a path")
    command.add_argument("--by", default=None, help="who says so (needed to set the mark)")
    command.add_argument("--note", default="")
    command = commands.add_parser("reset", parents=[common],
                                  help="put a recording back to its pristine state, also while a server serves it "
                                       "(a dry run unless --apply)")
    command.add_argument("dataset")
    command.add_argument("--by", default=None, help="who asked for the reset")
    command.add_argument("--note", default=None, help="why")
    command.add_argument("--apply", action="store_true", help="do it (after a backup of the current state)")
    command.add_argument("--dry-run", action="store_true", help="the default: show what would happen, change nothing")
    command.add_argument("--recover", action="store_true", help="only settle an interrupted reset")


def _pristine(args) -> int:
    import json

    from . import reset
    ws = Workspace.of(args.dataset, args.data_root)
    try:
        if args.backup is None:
            if not ws.db.is_file():
                raise reset.Refused("reset.no_recording", f"no recording at {ws.root}")
            print(json.dumps({"pristine": reset.pristine(ws), "backups": reset.backups(ws)}, indent=1))
            return 0
        if not (args.by or "").strip():
            raise reset.Refused("reset.who_and_why", "marking a pristine state needs --by NAME")
        print(json.dumps(reset.mark(ws, args.backup, args.by, args.note), indent=1))
        return 0
    except reset.Refused as exc:
        print(f"{args.dataset}: refused, nothing was changed - {exc}", file=sys.stderr)
        return 1


def _reset(args) -> int:
    import json

    from . import reset
    ws = Workspace.of(args.dataset, args.data_root)
    try:
        if args.recover:
            print(f"{args.dataset}: {reset.recover(ws) or 'no interrupted reset'}")
            return 0
        if args.apply and args.dry_run:
            raise reset.Refused("reset.apply_or_dry_run", "--apply and --dry-run exclude each other")
        if not args.apply:
            pending = reset.interrupted(ws)
            plan = reset.check(ws)
            m = plan["pristine"]
            print(json.dumps({
                "dry_run": True, "dataset": args.dataset,
                "interrupted_reset": None if pending is None else
                {"by": pending.get("by"), "since": pending.get("since"), "phase": pending.get("phase"),
                 "would": "finish it" if pending.get("phase") == "committed" else "roll it back first"},
                "pristine": {"backup": m["backup"], "marked_by": m.get("by"), "marked_at": m.get("at"),
                             "note": m.get("note"), **(m.get("facts") or {})},
                "current": plan["current"],
                "would": [f"copy and verify {m['backup']}", "ask a serving process to release the recording",
                          f"back up the current state into {reset.backups_root(ws)}"
                          f"{chr(92) if chr(92) in str(ws.root) else '/'}{args.dataset}.{reset.WHY}-<time>",
                          "keep the people's events for the time table (resets/)",
                          "exchange the state files, verify, record who and why (resets/log.jsonl)"],
                "to_apply": f"python -m de2 reset {args.dataset} --by NAME --note TEXT --apply"}, indent=1))
            return 0
        record = reset.reset(ws, args.by, args.note, say=lambda m: print(f"  {m}", flush=True))
    except reset.Refused as exc:
        print(f"{args.dataset}: refused, nothing was changed - {exc}", file=sys.stderr)
        return 1
    except reset.Failed as exc:
        print(f"{args.dataset}: the reset failed and the recording is as it was before - {exc}", file=sys.stderr)
        return 2
    print(json.dumps(record, indent=1))
    return 0


RESET = {"pristine": _pristine, "reset": _reset}


# --------------------------------------------------------------------------- reid-finetune / reid-eval (appended)
#   reid-finetune DATASET [--prepare] [--limit N] [--epochs E] [--max-gpu-gb G] [--processes P]
#       the recording's own re-id model from the state (de2.reid_train): sample + crops on the CPU (--prepare stops
#       there), training on the GPU only under gpuq run; resumable; writes <workspace>/cache/reid/
#   reid-eval DATASET    held-out AUC per time gap for both models' dense vectors, and fit-links' metrics (CPU)
#   media-adopt DATASET [--apply]    a recording built before the media store: its own model, vectors and crops
#       are moved into <data root>/_media under their keys (or replaced by a reference to an identical entry) and
#       its re-id checkpoints deleted (de2.media.adopt); CPU, nothing recomputed; dry run unless --apply
def _reid_parsers(commands, common) -> None:
    command = commands.add_parser("reid-finetune", parents=[common], help="train the recording's re-id model")
    command.add_argument("dataset")
    command.add_argument("--prepare", action="store_true", help="sample and crops only (CPU)")
    command.add_argument("--limit", type=int, default=None, help="trial: this many steps, nothing written but trial.json")
    command.add_argument("--epochs", type=int, default=None)
    command.add_argument("--max-gpu-gb", type=float, default=None)
    command.add_argument("--processes", type=int, default=None, help="decode-and-cut processes")
    command = commands.add_parser("reid-eval", parents=[common], help="evaluate the re-id models (CPU)")
    command.add_argument("dataset")
    command = commands.add_parser("media-adopt", parents=[common],
                                  help="move a recording's own re-id model, vectors and crops into the data root's "
                                       "media store and reference them (CPU; dry run unless --apply)")
    command.add_argument("dataset")
    command.add_argument("--apply", action="store_true")


def _reid_finetune(args) -> int:
    import json

    from . import reid_train
    from .state import State
    ws = Workspace.of(args.dataset, args.data_root)
    st = State.open(ws)
    with _exit_on_failure():
        r = reid_train.run(ws, st, epochs=args.epochs, limit=args.limit, prepare_only=args.prepare,
                           max_gpu_gb=args.max_gpu_gb, processes=args.processes, log=lambda m: print(m, flush=True))
    print(json.dumps(r, indent=1, default=str), flush=True)
    return 0


def _reid_eval(args) -> int:
    import json

    from . import reid_train
    from .state import State
    ws = Workspace.of(args.dataset, args.data_root)
    print(json.dumps(reid_train.evaluate(ws, State.open(ws), log=lambda m: print(m, file=sys.stderr)), indent=1,
                     default=str))
    return 0


def _media_adopt(args) -> int:
    import json

    from . import media
    ws = Workspace.of(args.dataset, args.data_root)
    with _exit_on_failure():
        report = media.adopt(ws, apply=args.apply, log=lambda m: print(m, file=sys.stderr, flush=True))
    print(json.dumps(report, indent=1, default=str), flush=True)
    return 0


REID = {"reid-finetune": _reid_finetune, "reid-eval": _reid_eval, "media-adopt": _media_adopt}

# --------------------------------------------------------------------------- group (appended by the grouping builder)
#   group DATASET
#       the first grouping, natively, from the pipeline's inputs/: tracklets cut from the raw tracklets, machine links
#       of the grouping's rules (de2.grouping); a new workspace (refused when one exists); report in
#       <workspace>/grouping/grouping.json
#   fragments DATASET [--apply] [--author A]
#       lone tracklets of at most 4 detections joined to the person their 3D fits with nobody stacked
#       (de2.grouping.fragments); counts only without --apply
def _group_parsers(commands, common) -> None:
    command = commands.add_parser("group", parents=[common], help="group a recording natively (no human input)")
    command.add_argument("dataset")
    command = commands.add_parser("fragments", parents=[common],
                                  help="join lone small fragments that fit one person in 3D (grouping.fragments)")
    command.add_argument("dataset")
    command.add_argument("--apply", action="store_true", help="commit the joins (default: count only)")
    command.add_argument("--author", default="fragments")


def _group(args) -> int:
    import json

    from .grouping import run
    report = run(args.dataset, data_root=args.data_root)
    print(json.dumps({"result": report["result"], "timings_total_s": report["timings"]["total_s"],
                      "committed": {k: v["committed"] for k, v in report["rules"].items()}}, indent=1))
    return 0


def _fragments(args) -> int:
    import json

    from .grouping import fragments
    from .state import State
    st = State.open(Workspace.of(args.dataset, args.data_root))
    report = fragments.run(st, author=args.author, apply=args.apply, log_fn=lambda m: print(m, file=sys.stderr))
    print(json.dumps(report, indent=1))
    return 0


GROUP = {"group": _group, "fragments": _fragments}


# --------------------------------------------------------------------------- new / pipeline / gpu-stage (appended by the pipeline builder)
#   new DATASET [--until STAGE] [--from STAGE] [--detections-from OLD] [--no-reid] [--limit-frames N]
#       the staged, resumable pipeline of a new recording (de2.pipeline); stops where the admin is needed or a GPU job
#       must run through the queue; rerun to go on
#   pipeline DATASET [--change [--preview [--no-baseline]] [--apply [--plan FINGERPRINT]] [--author A]] [--json]
#       status per stage; --change: a new alignment / calibration generation or new Autofit passes on a workspace that
#       already has a state (with human statements: --preview shows and keeps the plan, --apply --plan applies it)
#   gpu-stage DATASET detect|reid-finetune|embed    the GPU side of a pipeline stage (only under gpuq run)
#   align-confirm DATASET [--generation N] --by NAME --note TEXT [--stretch KEY ...] [--all]
#       confirm an alignment generation as the Alignment page does (every unflagged stretch; --all: flagged ones too)
def _pipeline_parsers(commands, common) -> None:
    from .pipeline.core import ORDER
    command = commands.add_parser("new", parents=[common], help="the pipeline of a new recording (resumable)")
    command.add_argument("dataset")
    command.add_argument("--until", choices=ORDER, default=None)
    command.add_argument("--from", dest="from_", choices=ORDER, default=None, help="rerun from this stage on")
    command.add_argument("--detections-from", type=Path, default=None,
                         help="adopt this old workspace's detection store (read in place) instead of detecting")
    command.add_argument("--no-reid", action="store_true", help="leave the optional re-id stage out")
    command.add_argument("--limit-frames", type=int, default=None, help="a pilot slice: the first N frames per camera")
    command.add_argument("--calibration-version", default=None,
                         help="the data_management calibration version to start from (default: the dataset's active "
                              "version at the first run, then pinned)")
    command.add_argument("--in-process", action="store_true", help="run the stages in this process (debugging)")
    command.add_argument("--discard-statements", action="store_true",
                         help="with --from group: rebuild from scratch, discarding the human statements (the old state "
                              "is kept in pipeline/replaced/); needs --by and --note")
    command.add_argument("--by", default=None, help="with --discard-statements: on whose instruction")
    command.add_argument("--note", default=None, help="with --discard-statements: why")
    command = commands.add_parser("pipeline", parents=[common], help="a pipeline workspace's status per stage")
    command.add_argument("dataset")
    command.add_argument("--change", action="store_true",
                         help="plan the recomputation after a new alignment or calibration generation or new Autofit "
                              "passes")
    command.add_argument("--preview", action="store_true",
                         help="with --change: compute what it would do on a copy and keep that plan")
    command.add_argument("--no-baseline", action="store_true",
                         help="with --preview: skip the baseline (the rules re-run without the pending inputs)")
    command.add_argument("--apply", action="store_true", help="with --change: apply it")
    command.add_argument("--plan", default=None,
                         help="with --change --apply: the fingerprint --preview printed (needed with human statements)")
    command.add_argument("--author", default="cli")
    command.add_argument("--json", action="store_true")
    command = commands.add_parser("align-confirm", parents=[common],
                                  help="confirm an alignment generation, as the Alignment page's confirm button does")
    command.add_argument("dataset")
    command.add_argument("--generation", type=int, default=None, help="default: the current one")
    command.add_argument("--by", required=True, help="who confirms (recorded in the statement)")
    command.add_argument("--note", required=True, help="why / on whose behalf (recorded in the statement)")
    command.add_argument("--stretch", action="append", default=None, help="a stretch key (camera:first-last); repeat")
    command.add_argument("--all", action="store_true",
                         help="also the flagged stretches (without it: every stretch that is not flagged, as the page)")
    command = commands.add_parser("gpu-stage", parents=[common], help="the GPU side of a stage (only under gpuq run)")
    command.add_argument("dataset")
    command.add_argument("job", choices=("detect", "reid-finetune", "embed"))


def _new(args) -> int:
    import json

    from .pipeline import core
    options = {"detections_from": str(args.detections_from.resolve()) if args.detections_from else None,
               "no_reid": True if args.no_reid else None, "limit_frames": args.limit_frames,
               "calibration_version": args.calibration_version}
    if args.discard_statements:
        if args.from_ not in ("group",) or not args.by or not args.note:
            print("--discard-statements needs --from group, --by NAME and --note TEXT", file=sys.stderr)
            return 2
        p = core.Pipeline(args.dataset, args.data_root)
        core.write_json(p.discard_path, {"by": args.by, "note": args.note, "at": core.now()})
    try:
        out = core.run(args.dataset, args.data_root, until=args.until, from_=args.from_, in_process=args.in_process,
                       **options)
    except core.Busy as exc:
        print(str(exc), file=sys.stderr)
        return 3
    print(json.dumps({"stopped": out["stopped"], "ready": out["ready"],
                      "stages": {r["stage"]: r["state"] for r in out["stages"]}}, indent=1, default=str))
    return 0 if out["stopped"] is None or out["stopped"]["status"] in ("needs_admin", "waiting_gpu") else 1


def _pipeline(args) -> int:
    import json

    from .pipeline import change, core
    p = core.Pipeline(args.dataset, args.data_root)
    if not p.exists():
        print(f"{args.dataset}: not a pipeline workspace ({p.root})", file=sys.stderr)
        return 1
    if args.change:
        log = lambda m: print(m, file=sys.stderr)  # noqa: E731
        if args.preview:
            out = change.preview(p, baseline=not args.no_baseline, log=log)
            print(json.dumps(out, indent=1, default=str))
            return 0
        if args.apply and change.plan(p).get("choice") == "rebase" and not args.plan:
            print("the recording holds human statements: run --change --preview, review the plan, then "
                  "--change --apply --plan FINGERPRINT", file=sys.stderr)
            return 2
        try:
            out = change.run(p, apply=args.apply, author=args.author, log=log, plan_fingerprint=args.plan)
        except change.Stale as exc:
            print(str(exc), file=sys.stderr)
            return 3
        print(json.dumps(out, indent=1, default=str))
        return 0
    st = core.status(p)
    if args.json:
        print(json.dumps(st, indent=1, default=str))
        return 0
    head = f"{args.dataset}: READY - labelers work on it" if st["ready"] else f"{args.dataset}: preparing"
    if st["ready"] and st.get("in_use_generation"):
        head += f", on alignment generation {st['in_use_generation']}"
    if st["ready"] and st.get("pending"):
        first = next(r for r in st["stages"] if r["stage"] == st["pending"][0])
        how = (first.get("progress") or {}).get("status")
        head += (f"; a re-run is pending from '{first['stage']}' ({first['state']}"
                 + (f", {how}" if how and how != "done" else "") + "): the recording stays as it is until it completes")
    print(head + (" (running)" if st["running"] else ""))
    for r in st["stages"]:
        prog = r.get("progress") or {}
        extra = f" [{prog.get('status')}] {prog.get('message') or ''}" if prog and r["state"] != "done" else ""
        took = f" {r['seconds']} s" if r.get("seconds") is not None and r["state"] == "done" else ""
        print(f"  {r['stage']:<12} {r['state']:<8}{took}{extra}"[:300])
    return 0


def _gpu_stage(args) -> int:
    import json

    from .pipeline import gpu
    with _exit_on_failure():
        out = gpu.run_job(args.dataset, args.job, args.data_root, log=lambda m: print(m, flush=True))
    print(json.dumps(out, indent=1, default=str), flush=True)
    return 0


def _align_confirm(args) -> int:
    """The Alignment page's confirmation from the command line: the same statements (who, when, generation, stretch,
    what was shown: here the note and that it came from the command line)."""
    import json

    from .pipeline import alignment, core
    p = core.Pipeline(args.dataset, args.data_root)
    g = alignment.generation(p, args.generation) if args.generation else alignment.current(p)
    if g is None:
        print(f"{args.dataset}: no alignment generation to confirm (run: python -m de2 new {args.dataset} --until align)",
              file=sys.stderr)
        return 1
    keys = args.stretch
    if keys is None and args.all:
        keys = [k for k, v in g["stretches"].items() if v["state"] == "proposed"]
    try:
        out = alignment.confirm(p, g["gen"], keys, args.by, {"page": "command line", "note": args.note})
    except alignment.AlignmentError as exc:
        print(f"{exc.code}: {exc.values}", file=sys.stderr)
        return 1
    waiting = [k for k, v in out["stretches"].items() if v["state"] != "confirmed"]
    print(json.dumps({"generation": out["gen"], "state": out["state"], "waiting": waiting}, indent=1))
    return 0


PIPELINE = {"new": _new, "pipeline": _pipeline, "gpu-stage": _gpu_stage, "align-confirm": _align_confirm}


# --------------------------------------------------------------------------- valid area (de2.valid_area)
#   valid-area DATASET                       what is in force, whether the recording is held to an area, and why
#   valid-area DATASET --refresh [--by WHO]  bring the mark up to date (nothing when it is; else undo, plan, apply)
#   valid-area --all --refresh [--by WHO]    the same for every recording of the data root, one by one
#   valid-area DATASET --plan                what would be marked now (the plan's files; no state change)
#   valid-area DATASET --apply PLAN --by WHO back up, then mark (one machine statement)
#   valid-area DATASET --undo --by WHO       retract the application in force (until the next refresh)
#   valid-area DATASET --list                what is marked outside, per tracklet
#   valid-area DATASET --restore --by WHO [--det N ...] [--tracklet T ...]   bring back, never marked outside again
#   valid-area DATASET --sheets DIR --of PLAN   contact sheets of a plan
def _valid_area_parsers(commands, common) -> None:
    command = commands.add_parser("valid-area", parents=[common],
                                  help="mark the detections outside the site's approved valid area "
                                       "(refresh, plan, apply, undo, list, restore)")
    command.add_argument("dataset", nargs="?", default=None)
    command.add_argument("--all", action="store_true", help="with --refresh: every recording of the data root")
    mode = command.add_mutually_exclusive_group()
    mode.add_argument("--refresh", action="store_true")
    mode.add_argument("--plan", action="store_true")
    mode.add_argument("--apply", metavar="PLAN", default=None)
    mode.add_argument("--undo", action="store_true")
    mode.add_argument("--list", action="store_true")
    mode.add_argument("--restore", action="store_true")
    mode.add_argument("--sheets", type=Path, default=None, metavar="DIR")
    command.add_argument("--of", default=None, metavar="PLAN", help="with --sheets: the plan")
    command.add_argument("--by", default=None, help="who applies / undoes / restores (recorded as the author); with "
                                                    "--refresh the default is the machine's name")
    command.add_argument("--det", type=int, nargs="*", default=(), help="with --restore: detection ids")
    command.add_argument("--tracklet", type=int, nargs="*", default=(), help="with --restore: tracklet ids")
    command.add_argument("--backup", action="store_true", help="with --refresh: back up before it writes")
    command.add_argument("--backup-root", type=Path, default=None, help="default: <data root>/_backups")
    command.add_argument("--no-release", action="store_true",
                         help="do not ask a serving process to let go first (only when no server serves the recording)")


def _valid_area_refresh(ws, args, say) -> dict:
    """One recording's refresh: read-only when it is up to date; a serving process is asked to let go only before
    the first write (``before_write``), and given the recording back when it is done."""
    from . import valid_area
    from .state import State
    st = State.open(ws)
    stack = contextlib.ExitStack()

    def before_write():
        if not args.no_release:
            answered = stack.enter_context(valid_area.released(ws, args.by or valid_area.AUTOMATIC, "valid-area"))
            say(f"{ws.dataset}: released by the server (pid {answered.get('pid')})" if answered else
                f"{ws.dataset}: no server answered (none has the recording open)")
    try:
        with stack:
            return valid_area.refresh(st, args.by or valid_area.AUTOMATIC, backup=args.backup,
                                      backup_root=args.backup_root, before_write=before_write,
                                      progress=lambda m: say(f"{ws.dataset}: {m}"))
    finally:
        st.close()


def _valid_area(args) -> int:
    import json

    from . import dm_adapter, valid_area
    from .state import State

    def say(text):
        print(text, file=sys.stderr, flush=True)

    if args.all:
        if not args.refresh or args.dataset:
            print("--all goes with --refresh and no DATASET", file=sys.stderr)
            return 2
        results, failed = [], 0
        for name in workspaces.datasets(args.data_root):
            try:
                r = _valid_area_refresh(Workspace.of(name, args.data_root), args, say)
            except Exception as exc:  # one recording's failure does not stop the others
                r = {"recording": name, "action": "failed", "error": f"{type(exc).__name__}: {exc}"[:500]}
            failed += r["action"] == "failed"
            say(f"{name}: {r['action']}" + (f" ({r.get('reason') or r.get('error') or ''})"
                                            if r.get("reason") or r.get("error") else ""))
            results.append(r)
        print(json.dumps(results, indent=1, default=str))
        return 1 if failed else 0
    if not args.dataset:
        print("DATASET (or --all --refresh) is required", file=sys.stderr)
        return 2
    ws = Workspace.of(args.dataset, args.data_root)
    if not ws.db.is_file():
        print(f"{args.dataset}: no workspace at {ws.root}", file=sys.stderr)
        return 1
    if args.refresh:
        out = _valid_area_refresh(ws, args, say)
        print(json.dumps(out, indent=1, default=str))
        return 1 if out["action"] == "failed" else 0
    writes = bool(args.apply or args.undo or args.restore)
    if writes and not args.by:
        print("--by WHO is required", file=sys.stderr)
        return 2

    def run():
        st = State.open(ws)
        try:
            if args.plan:
                return valid_area.plan(st, progress=say)
            if args.apply:
                return valid_area.apply(st, args.apply, args.by, backup_root=args.backup_root)
            if args.undo:
                return valid_area.undo(st, args.by)
            if args.restore:
                return valid_area.restore(st, args.by, dets=args.det, tracklets=args.tracklet)
            if args.list:
                return valid_area.listing(st)
            if args.sheets is not None:
                if not args.of:
                    raise valid_area.Refused("unknown_plan", "--sheets needs --of PLAN")
                return valid_area.sheets(st, args.of, args.sheets, progress=say)
            m = valid_area.meta(st)
            out = {"recording": ws.dataset, "in_force": m["applied"], "marked_outside": int(len(st.hidden_dets())),
                   "exempt_by_site_setting": ws.dataset in workspaces_config().valid_area_exempt()}
            if workspaces_config().valid_area_retired_setting():
                out["note"] = "the site setting valid_area_enforcement is retired and ignored (valid_area_exempt)"
            try:
                d, why = valid_area.enforcement(st)
            except dm_adapter.StoreError as exc:
                d, why = None, f"data_management unreachable: {exc.code}: {exc}"
            if d is not None:
                out["area"] = {k: d.get(k) for k in ("site", "version", "sha256", "status")}
                out["stale"] = valid_area.stale_pins(valid_area.last_pins(st, m), valid_area.pins(st, d))
                out["up_to_date"] = not out["stale"]
            else:
                out["area"] = None
                out["held_to_no_area_because"] = why
            return out
        finally:
            if writes:
                st.close()

    try:
        if writes and not args.no_release:
            with valid_area.released(ws, args.by, "valid-area") as answered:
                say(f"released by the server (pid {answered.get('pid')})" if answered else
                    "no server answered (none has the recording open)")
                out = run()
        else:
            out = run()
    except valid_area.Refused as exc:
        print(f"{args.dataset}: refused ({exc}); nothing was changed", file=sys.stderr)
        return 1
    except dm_adapter.StoreError as exc:
        print(f"{args.dataset}: {exc.code}: {exc}; nothing was changed", file=sys.stderr)
        return 1
    print(json.dumps(out, indent=1, default=str))
    return 0


def workspaces_config():
    from . import config
    return config


VALID_AREA = {"valid-area": _valid_area}
