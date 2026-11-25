"""Command line: ``data-engine <command>`` (also ``python -m data_engine.cli``).

Exit codes: 0 ok, 1 failure, 2 refused (run lock held, unknown dataset, bad arguments).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import traceback

OK, FAILED, REFUSED = 0, 1, 2


# ------------------------------------------------------------------ helpers
def _site():
    from .config import load_site
    return load_site()


def _existing(dataset_id: str):
    """The workspace of an initialised dataset, else None (never creates directories)."""
    from .workspace import Workspace
    site = _site()
    if not (site.data_root / dataset_id / "engine.sqlite3").is_file():
        print(f"unknown dataset {dataset_id!r}: no workspace under {site.data_root} (run `data-engine init {dataset_id}`)",
              file=sys.stderr)
        return None
    return Workspace(dataset_id, site)


def _when(timestamp) -> str:
    return time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(timestamp)) if timestamp else "-"


def _duration(seconds) -> str:
    if seconds is None:
        return "-"
    return f"{seconds:.0f}s" if seconds < 120 else f"{seconds / 60:.1f}min"


def _open_by_kind(status: dict) -> dict[str, int]:
    return {k["kind"]: k["open"] for k in status["unknowns"]["by_kind"] if k["open"]}


# ------------------------------------------------------------------ commands
def cmd_list(args) -> int:
    from .engine import Engine
    from .workspace import list_workspaces
    workspaces = list_workspaces(_site())
    if not workspaces:
        print("no workspaces")
        return OK
    print(f"{'dataset':45s} {'phase':18s} {'round':>5s} {'unknowns':>8s} {'tasks':>5s}")
    for workspace in workspaces:
        try:
            status = Engine(workspace).status()
        except Exception as exc:  # one broken workspace must not hide the others
            print(f"{workspace.dataset_id:45s} unreadable: {type(exc).__name__}: {exc}")
            continue
        print(f"{workspace.dataset_id:45s} {status['phase']:18s} {status['round']:>5d} "
              f"{status['unknowns']['open_total']:>8d} {status['tasks']['open_total']:>5d}")
    return OK


def cmd_init(args) -> int:
    from .dataset import parse_dataset_id
    from .workspace import Workspace
    try:
        parse_dataset_id(args.dataset_id.split("@", 1)[0])
    except ValueError:
        print(f"bad dataset id {args.dataset_id!r}: expected <scene>_<start>_<end>", file=sys.stderr)
        return REFUSED
    workspace = Workspace(args.dataset_id, _site())
    workspace.db.set_meta("created", time.strftime("%Y-%m-%dT%H:%M:%S%z"), overwrite=False)
    workspace.db.set_meta("dataset_id", args.dataset_id, overwrite=False)
    if getattr(args, "limit_frames", None):
        workspace.db.set_meta("limit_frames", int(args.limit_frames))
    print(workspace.root)
    return OK


def summary_text(summary: dict) -> str:
    lines = []
    lines.append("stages run:      " + (", ".join(summary["stages_run"]) or "none (everything up to date)"))
    if summary.get("stages_held"):
        lines.append("stages held:     " + ", ".join(summary["stages_held"]) + "  (hold_stages in engine.local.json; not run)")
    lines.append(f"answers applied: {summary['answers_applied']}")
    by_kind = summary["open_by_kind"]
    lines.append("open unknowns:   " + (", ".join(f"{k} {v}" for k, v in sorted(by_kind.items())) or "none")
                 + f"  (total {summary['open_total']}, severity {summary['open_severity_total']})")
    shrinking = summary.get("shrinking")
    lines.append("open set shrank: " + ("n/a (no solve this round or first round)" if shrinking is None
                                        else "yes" if shrinking else "NO - more human input or another lever is needed"))
    lines.append(f"open tasks:      {summary['tasks_open']}")
    lines.append("round stopped:   " + (summary["stopped"] or "no (all runnable stages finished)"))
    return "\n".join(lines)


def cmd_run(args) -> int:
    from . import runlock
    from .engine import STAGE, Engine
    workspace = _existing(args.dataset_id)
    if workspace is None:
        return REFUSED
    if not runlock.acquire(workspace, "data-engine " + args.command_line):
        holder = runlock.holder(workspace) or {}
        print(f"refused: a run is already in progress (pid {holder.get('pid')}, started {_when(holder.get('started'))}, "
              f"command: {holder.get('command')})", file=sys.stderr)
        return REFUSED
    try:
        engine = Engine(workspace)
        summary = engine.advance(until=args.until, trigger="manual", force=tuple(args.force or ()))
        print("\n" + summary_text(summary))
        failed = [name for name in summary["stages_run"]
                  if (engine.db.latest_stage_run(name) or {}).get("status") == "failed"]
        return FAILED if failed else OK
    except Exception:
        traceback.print_exc()
        return FAILED
    finally:
        runlock.release(workspace)


def cmd_status(args) -> int:
    from .engine import Engine
    workspace = _existing(args.dataset_id)
    if workspace is None:
        return REFUSED
    status = Engine(workspace).status()
    if args.json:
        print(json.dumps(status, indent=1, default=str))
        return OK
    from . import runlock
    print(f"{status['dataset_id']}")
    print(f"phase: {status['phase']} - {status['phase_detail']}   round: {status['round']}")
    holder = runlock.holder(workspace)
    if holder:
        print(f"run in progress: pid {holder['pid']} since {_when(holder['started'])} ({holder.get('command')})")
    if status["cameras"]:
        print(f"cameras: {len(status['cameras'])}, frames {sum(c['frames'] for c in status['cameras'])}")
    print("\nstages:")
    for stage in status["stages"]:
        message = (stage["message"] or "").replace("\n", " ")
        print(f"  {stage['name']:12s} {stage['status']:8s} round {stage['round'] if stage['round'] is not None else '-':>3} "
              f"{_duration(stage['duration_s']):>8s}  {message[:110]}")
    print("\nopen unknowns: " + (", ".join(f"{k} {v}" for k, v in _open_by_kind(status).items()) or "none"))
    task_types = [t for t in status["tasks"]["by_type"] if t["open"] or t["answered"]]
    print("tasks: " + (", ".join(f"{t['type']} {t['open']} open" + (f"/{t['answered']} answered" if t["answered"] else "")
                                 for t in task_types) or "none"))
    print("\nnext actions:")
    for action in status["next_actions"] or [{"kind": "-", "text": "nothing to do"}]:
        print(f"  [{action['kind']}] {action['text']}" + (f"   $ {action['command']}" if action.get("command") else ""))
    return OK


def cmd_tasks(args) -> int:
    from .taxonomy import TASK_TYPES
    workspace = _existing(args.dataset_id)
    if workspace is None:
        return REFUSED
    status = None if args.status == "all" else args.status
    tasks = workspace.db.tasks(status=status, task_type=args.type, limit=args.limit)
    if not tasks:
        print("no tasks")
        return OK
    print(f"{'id':>5s} {'type':20s} {'prio':>6s}  {'subject':40s} title")
    for task in tasks:
        title = task["payload"].get("title") or (TASK_TYPES[task["type"]].title if task["type"] in TASK_TYPES else "")
        print(f"{task['id']:>5d} {task['type']:20s} {task['priority']:>6.1f}  {task['subject'][:40]:40s} {title}")
    return OK


def cmd_publish(args) -> int:
    from . import runlock
    from .engine import STAGE, Engine
    workspace = _existing(args.dataset_id)
    if workspace is None:
        return REFUSED
    if not runlock.acquire(workspace, "data-engine " + args.command_line):
        print("refused: a run is already in progress", file=sys.stderr)
        return REFUSED
    try:
        engine = Engine(workspace)
        round_number = engine.db.current_round()
        if round_number < 0:
            print("refused: no round has run yet", file=sys.stderr)
            return REFUSED
        result = engine.run_stage(STAGE["publish"], round_number)
        print(f"publish: {result.status}" + (f" - {result.message}" if result.message else ""))
        return OK if result.status == "done" else FAILED
    except Exception:
        traceback.print_exc()
        return FAILED
    finally:
        runlock.release(workspace)


def cmd_cluster_index(args) -> int:
    """Build the index of the "build a person" screens for a solved round (the solve stage does it after a solve)."""
    from . import runlock
    from .config import RECIPE
    from .engine import Context
    from .reid_finetune import sample
    from .solve import cluster_index
    from .solve.scene import load_scene
    from .stages import solve as stage
    workspace = _existing(args.dataset_id)
    if workspace is None:
        return REFUSED
    solution = workspace.round_dir(args.round) / "solution.npz" if args.round is not None \
        else workspace.latest_round_file("solution.npz")
    if solution is None or not solution.is_file() or not (solution.parent / "tracks3d.npz").is_file():
        print("refused: no solved round (run a round first)", file=sys.stderr)
        return REFUSED
    if not runlock.acquire(workspace, "data-engine " + args.command_line):
        print("refused: a run is already in progress", file=sys.stderr)
        return REFUSED
    try:
        scene = load_scene(workspace, joint_peak=RECIPE["geometry"]["joint_peak"], rays=False)
        if args.retime:
            # what is known about two tracks at the same time, for an index written before 2026-11-23: nothing
            # is embedded, no crop changes
            return OK if cluster_index.retime(workspace, scene, solution.parent) is not None else REFUSED
        constraints, _ = stage.load_constraints(Context(workspace, 0, "solve"), scene)
        index = cluster_index.build(workspace, scene, solution.parent, exclude=sample.untrusted_rows(constraints),
                                    bad_pose=constraints.bad_pose)
        if index is None:
            return REFUSED
        print(f"cluster-index: {len(index)} tracks, {len(index.crop_row)} crops, for round {index.round} "
              f"({solution.parent / cluster_index.FILE}). Build people in the task runner (task type 'Build people').")
        return OK
    except Exception:
        traceback.print_exc()
        return FAILED
    finally:
        runlock.release(workspace)


def cmd_reid_finetune(args) -> int:
    """Explicit operator action (a GPU job): fine-tune the re-identification model on this recording."""
    from . import runlock
    from .config import RECIPE
    from .engine import Context
    from .reid_finetune import model
    from .solve.scene import load_scene
    from .stages import solve as stage
    workspace = _existing(args.dataset_id)
    if workspace is None:
        return REFUSED
    solution = workspace.round_dir(args.round) / "solution.npz" if args.round is not None \
        else workspace.latest_round_file("solution.npz")
    if solution is None or not solution.is_file() or not (solution.parent / "tracks3d.npz").is_file():
        print("refused: no solved round to learn from (run a round first)", file=sys.stderr)
        return REFUSED
    if not runlock.acquire(workspace, "data-engine " + args.command_line):
        print("refused: a run is already in progress", file=sys.stderr)
        return REFUSED
    try:
        scene = load_scene(workspace, joint_peak=RECIPE["geometry"]["joint_peak"], rays=False)
        constraints, _ = stage.load_constraints(Context(workspace, 0, "solve"), scene)
        recipe = dict(RECIPE["reid_finetune"])
        if args.steps is not None:
            recipe["steps"] = args.steps
        from .reid_finetune import sample
        from .tasks import triage_rule
        # Tracklets the triage rule closed are "a person, identity unknown": never a training label (they have no
        # linked track today; this keeps it so whatever the solution says).
        exclude = sample.merge_rows(sample.untrusted_rows(constraints),
                                    sample.rule_closed_rows(scene, triage_rule.closed_keys(workspace.db), solution.parent))
        info = model.train_workspace(workspace, scene, recipe, round_dir=solution.parent,
                                     human_different=constraints.different, exclude=exclude,
                                     bad_pose=constraints.bad_pose, seed=args.seed)
        print(f"reid-finetune: {info['crops_used']} crops of {info['identities']} identities from {info['labels_from']}, "
              f"{info['pairs_known_different']} pairs known different; loss {info['loss_first_100']:.2f} -> "
              f"{info['loss_last_100']:.2f} in {_duration(info['train_seconds'])}; model in {workspace.path(model.DIRECTORY)}")
        return OK
    except Exception:
        traceback.print_exc()
        return FAILED
    finally:
        runlock.release(workspace)


def cmd_store_calibration(args) -> int:
    """Explicit operator action: store the workspace's decided calibration as the dataset's in data_management."""
    from . import runlock
    from .stages.calibration import StoreRefused, store_calibration
    workspace = _existing(args.dataset_id)
    if workspace is None:
        return REFUSED
    if not runlock.acquire(workspace, "data-engine " + args.command_line):
        print("refused: a run is already in progress", file=sys.stderr)
        return REFUSED
    try:
        message = store_calibration(workspace, replace=args.replace)
    except StoreRefused as exc:
        print(f"refused: {exc}", file=sys.stderr)
        return REFUSED
    except Exception:
        traceback.print_exc()
        return FAILED
    finally:
        runlock.release(workspace)
    print(message)
    print("the calibration stage does not rerun by itself; use `data-engine run "
          f"{args.dataset_id} --force calibration` to start from the stored calibration")
    return OK


def cmd_reid_join(args) -> int:
    """Show the re-id join rule's state and evidence; --resume / --revoke / --enable / --disable are operator
    decisions."""
    from . import runlock
    from .tasks import reid_join
    workspace = _existing(args.dataset_id)
    if workspace is None:
        return REFUSED
    if args.resume or args.revoke or args.enable or args.disable:
        if not runlock.acquire(workspace, "data-engine " + args.command_line):
            print("refused: a run is already in progress", file=sys.stderr)
            return REFUSED
        try:
            if args.enable or args.disable:
                print(reid_join.set_switch(workspace, bool(args.enable), by="operator (command line)"))
            else:
                print((reid_join.resume if args.resume else reid_join.revoke)(workspace, by="operator (command line)"))
        finally:
            runlock.release(workspace)
    info = reid_join.summary(workspace.db, workspace)
    print(f"re-id join rule v{info['version']} ({info['source']}): {info['state']}"
          + (f" - {info['why_off']}" if info.get("why_off") else "")
          + (f" - idle: {info['idle']}" if info.get("idle") and info["state"] != "off" else ""))
    print(f"  joins when: the recording's model >= {info['recording_min']} and the generic model >= {info['generic_min']} "
          "for every pair of tracks of the two groups")
    print(f"  rests on:  {info['agreeing_in_a_row']} pairs it would have joined that reviewers joined, in a row "
          f"(warm-up {info['warmup']}); {info['confirmed']} confirmed in all, ruled out: {len(info['rejected'])}"
          + (f"; share of wrong joins below {info['error_bound_95']:.1%} at 95%" if info["error_bound_95"] else ""))
    print(f"  joined:    {info['joined']} (withdrawn: {info['withdrawn']})")
    print(f"  audit:     {info['audit_share']:.0%} of its joins ({info['audit_share_near']:.0%} of those near a threshold) "
          f"stay questions - {info['audits']['passed']} confirmed, {info['audits']['failed']} ruled out")
    if info.get("suspended_by"):
        print(f"  suspended: round {info['suspended_by']['round']}: {info['suspended_by']['what']}")
    return OK


def cmd_triage_rule(args) -> int:
    """Show the single-camera triage rule's state and evidence; --resume / --revoke are operator decisions."""
    from . import runlock
    from .tasks import triage_rule
    workspace = _existing(args.dataset_id)
    if workspace is None:
        return REFUSED
    if args.resume or args.revoke:
        if not runlock.acquire(workspace, "data-engine " + args.command_line):
            print("refused: a run is already in progress", file=sys.stderr)
            return REFUSED
        try:
            print((triage_rule.resume if args.resume else triage_rule.revoke)(workspace, by="operator (command line)"))
        finally:
            runlock.release(workspace)
    info = triage_rule.summary(workspace.db)
    audits = info["audits"]
    print(f"triage rule v{info['version']} ({info['source']}): {info['state']}")
    print(f"  rests on:  {info['agreeing_in_a_row']} reviewer answers 'a person' in a row (warm-up {info['warmup']}), "
          f"{info['decided_answers']} decided answers in all, exceptions: {info['exceptions'] or 'none'}"
          + (f"; error rate below {info['error_bound_95']:.1%} at 95%" if info["error_bound_95"] else ""))
    print(f"  closed:    {info['closed']} unknowns (withdrawn: {info['withdrawn']})")
    print(f"  audits:    {audits['passed'] and len(audits['passed']) or 0} passed, {len(audits['failed'])} failed, {audits['open']} open "
          f"({info['audit_share']:.0%} of the class is asked)")
    if info["suspended_by"]:
        print(f"  SUSPENDED in round {info['suspended_by']['round']}: {info['suspended_by']['what']}; "
              f"{info['suspended_by']['reopened']} closure(s) re-opened. Resume with: data-engine triage-rule {args.dataset_id} --resume")
    if info["last_change"]:
        change = info["last_change"]
        print(f"  last change: {change['from']} -> {change['to']} in round {change['round']} at {_when(change['time'])}: {change['reason']}")
    return OK


def _ask_password(prompt: str = "Password") -> str | None:
    """Typed twice, never echoed and never an argument (arguments end up in shell histories)."""
    import getpass

    from .accounts import MIN_PASSWORD
    first = getpass.getpass(f"{prompt} ({MIN_PASSWORD} characters or more): ")
    if first != getpass.getpass("Again: "):
        print("refused: the two entries differ", file=sys.stderr)
        return None
    return first


def cmd_user(args) -> int:
    """Accounts of the web application (``accounts.py``): admin, validator, labeler. There is no sign-up."""
    from .accounts import AccountError, Accounts

    with Accounts(_site().data_root) as book:
        try:
            if args.action == "list":
                for user in book.users():
                    print(f"{user['name']:24s} {user['role']:10s} {user['language']}  {'active' if user['active'] else 'disabled':8s} {user['display']}")
                if not book.any_users():
                    print("no accounts yet: data-engine user add NAME --role admin")
                return OK
            if args.action == "add":
                password = _ask_password()
                if password is None:
                    return REFUSED
                user = book.add_user(args.name, password, args.role, display=args.display or "", language=args.language)
                print(f"added {user['role']} '{user['name']}'")
                return OK
            if args.action == "passwd":
                password = _ask_password("New password")
                if password is None:
                    return REFUSED
                book.update_user(args.name, password=password)
                print(f"password of '{args.name}' changed; they have to sign in again")
                return OK
            changes = {"disable": {"active": False}, "enable": {"active": True}}.get(args.action)
            if changes is None:  # "set"
                changes = {key: value for key, value in (("role", args.role), ("language", args.language), ("display", args.display)) if value}
                if not changes:
                    print("refused: nothing to change (--role, --language, --display)", file=sys.stderr)
                    return REFUSED
            user = book.update_user(args.name, **changes)
            print(f"'{user['name']}': {user['role']}, {user['language']}, {'active' if user['active'] else 'disabled'}")
            return OK
        except AccountError as exc:
            print(f"refused: {exc}", file=sys.stderr)
            return REFUSED


def cmd_assign(args) -> int:
    """Who works on a dataset and which stage it is in (``accounts.py``); without options: show it."""
    from .accounts import AccountError, Accounts

    workspace = _existing(args.dataset_id)
    if workspace is None:
        return REFUSED
    with Accounts(_site().data_root) as book:
        try:
            if args.stage or args.labeler is not None or args.validator is not None:
                book.assign(args.dataset_id, by="cli", stage=args.stage,
                            labeler=(args.labeler or None) if args.labeler is not None else False,
                            validator=(args.validator or None) if args.validator is not None else False)
        except AccountError as exc:
            print(f"refused: {exc}", file=sys.stderr)
            return REFUSED
        row = book.assignment(args.dataset_id)
        name = lambda user_id: (book.user(user_id=user_id) or {}).get("name", "-") if user_id is not None else "-"  # noqa: E731
        print(f"{args.dataset_id}: stage {row['stage']}, labeler {name(row['labeler'])}, validator {name(row['validator'])}")
    return OK


def cmd_serve(args) -> int:
    from .web.app import serve  # lazy: the web module is optional for every other command
    serve(args.host, args.port)
    return OK


# ------------------------------------------------------------------ parser
def build_parser() -> argparse.ArgumentParser:
    from .engine import STAGE
    parser = argparse.ArgumentParser(prog="data-engine", description="Data Engine: recursive human-in-the-loop label engine.")
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("list", help="list workspaces").set_defaults(func=cmd_list)

    p = sub.add_parser("init", help="create the workspace and database for a dataset (idempotent)")
    p.add_argument("dataset_id", help="<scene>_<start>_<end>, optionally with @<tag> for a pilot slice")
    p.add_argument("--limit-frames", type=int, help="pilot slice: use only the first N frames of every camera")
    p.set_defaults(func=cmd_init)

    p = sub.add_parser("run", help="run one round")
    p.add_argument("dataset_id")
    p.add_argument("--until", choices=list(STAGE), help="stop after this stage")
    p.add_argument("--force", nargs="+", action="extend", choices=list(STAGE), metavar="STAGE",
                   help="rerun these stages even if up to date")
    p.set_defaults(func=cmd_run)

    p = sub.add_parser("status", help="show phase, stages, unknowns, tasks and next actions")
    p.add_argument("dataset_id")
    p.add_argument("--json", action="store_true")
    p.set_defaults(func=cmd_status)

    p = sub.add_parser("tasks", help="list human tasks")
    p.add_argument("dataset_id")
    p.add_argument("--status", default="open", help="open | answered | applied | skipped | superseded | all (default open)")
    p.add_argument("--type")
    p.add_argument("--limit", type=int)
    p.set_defaults(func=cmd_tasks)

    p = sub.add_parser("publish", help="run the publish stage")
    p.add_argument("dataset_id")
    p.set_defaults(func=cmd_publish)

    p = sub.add_parser("store-calibration",
                       help="store the workspace's decided calibration as the dataset's calibration in data_management "
                            "(explicit; refuses while any calibration unknown is open)")
    p.add_argument("dataset_id")
    p.add_argument("--replace", action="store_true", help="replace a calibration data_management already stores for the dataset")
    p.set_defaults(func=cmd_store_calibration)

    p = sub.add_parser("reid-finetune",
                       help="fine-tune the re-identification model on this recording (GPU, explicit; the model only "
                            "orders candidates and offers guesses)")
    p.add_argument("dataset_id")
    p.add_argument("--round", type=int, default=None, help="learn from this round's solution (default: the latest)")
    p.add_argument("--steps", type=int, default=None, help="training steps (default: the recipe's)")
    p.add_argument("--seed", type=int, default=0)
    p.set_defaults(func=cmd_reid_finetune)

    p = sub.add_parser("cluster-index",
                       help="build the index of the 'build a person' screens for a solved round (needs the recording's "
                            "own model: reid-finetune; the solve stage builds it after every solve)")
    p.add_argument("dataset_id")
    p.add_argument("--round", type=int, default=None, help="the round to index (default: the latest solved one)")
    p.add_argument("--retime", action="store_true",
                   help="only add what is known about two tracks at the same time (tracked together / measured apart) "
                        "to an index written before 2026-11-23; nothing is embedded")
    p.set_defaults(func=cmd_cluster_index)

    p = sub.add_parser("triage-rule",
                       help="state and evidence of the rule that closes single-camera triage questions as 'a person "
                            "seen by one camera'; --resume after a suspension, --revoke to switch it off and re-open "
                            "what it closed")
    p.add_argument("dataset_id")
    group = p.add_mutually_exclusive_group()
    group.add_argument("--resume", action="store_true", help="a suspended or revoked rule may start again (operator decision)")
    group.add_argument("--revoke", action="store_true", help="switch the rule off for this recording and re-open everything it closed")
    p.set_defaults(func=cmd_triage_rule)

    p = sub.add_parser("reid-join", help="the rule that joins tracks across a gap by appearance: state, evidence; "
                                         "--enable / --disable for this recording, --resume after a suspension, "
                                         "--revoke to withdraw what it joined")
    p.add_argument("dataset_id")
    group = p.add_mutually_exclusive_group()
    group.add_argument("--resume", action="store_true", help="a suspended or revoked rule may start again (operator decision)")
    group.add_argument("--revoke", action="store_true", help="switch the rule off for this recording and withdraw every join it made")
    group.add_argument("--enable", action="store_true",
                       help="switch the rule on for this recording (it is on by itself only for recordings created "
                            "from the recipe's new_recordings_from on)")
    group.add_argument("--disable", action="store_true", help="switch the rule off for this recording; what it joined stays")
    p.set_defaults(func=cmd_reid_join)

    p = sub.add_parser("user", help="accounts of the web application: add, list, passwd, set, disable, enable")
    p.add_argument("action", choices=("add", "list", "passwd", "set", "disable", "enable"))
    p.add_argument("name", nargs="?", default="")
    p.add_argument("--role", choices=("admin", "validator", "labeler"), default=None)
    p.add_argument("--language", choices=("en", "es"), default=None)
    p.add_argument("--display", default=None, help="the name the pages show")
    p.set_defaults(func=cmd_user)

    p = sub.add_parser("assign", help="a dataset's stage, labeler and validator (no option: show them)")
    p.add_argument("dataset_id")
    p.add_argument("--stage", choices=("setup", "people", "engine", "questions", "check", "handover", "published"), default=None)
    p.add_argument("--labeler", default=None, help="user name; an empty string clears it")
    p.add_argument("--validator", default=None, help="user name; an empty string clears it")
    p.set_defaults(func=cmd_assign)

    p = sub.add_parser("serve", help="start the web UI")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8600)
    p.set_defaults(func=cmd_serve)
    return parser


def main(argv=None) -> int:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(errors="replace")
    try:
        args = build_parser().parse_args(argv)
    except SystemExit as exc:  # argparse: 0 for --help, 2 for bad arguments (already "refused")
        return int(exc.code or 0)
    args.command_line = " ".join(argv if argv is not None else sys.argv[1:])
    try:
        return int(args.func(args) or 0)
    except KeyboardInterrupt:
        return FAILED


if __name__ == "__main__":
    sys.exit(main())
