"""Live state (tasks/live.py): every answer counts the moment it is given, questions close and open with the
state, and a round is suggested only where solving again would pay off.

The fake index of test_cluster: persons P (tracks 10 to 13, one after the other), Q (20 to 22) and R (30), on a
timeline of sync instants; a task's ``time_seconds`` is an instant / 10."""
import pytest

from test_cluster import answer, by_track
from test_inconsistency import P10, P11, P12, Q21, keys, resolve, say, workspace  # noqa: F401 (fixture)
from data_engine.config import RECIPE
from data_engine.tasks import cluster, inconsistency, live
from data_engine.tasks.apply import apply_task_answer


@pytest.fixture(autouse=True)
def _fresh():
    live._PENDING.clear()
    live._REFRESHED.clear()
    yield


def reidentify(ws, reference, candidates, *, t=None, subject=None, more=0):
    """An open re-identification question: ``candidates`` {letter: keys}."""
    payload = {"ui": "reference_candidates", "reference_keys": list(reference), "multiple": True, "single_choice": False,
               "more_candidates": more, "candidates": [{"id": cid, "keys": list(k)} for cid, k in candidates.items()]}
    if t is not None:
        payload["time_seconds"] = t / 10.0
    task_id = ws.db.add_task("reidentify", subject or f"identity_link:{reference[0]}", payload, priority=1, round_number=0)
    return ws.db.task(task_id)


def answered_same(ws, a, b, subject=None):
    """A re-identification answered "B is the same person", that no round has applied yet."""
    task = reidentify(ws, a, {"B": b}, subject=subject or f"identity_link:said:{a[0]}")
    ws.db.answer_task(task["id"], {"reference_ok": True, "candidates": {"B": "same"}}, "ian")
    return ws.db.task(task["id"])


def test_an_answer_of_any_type_counts_in_build_people_at_once(workspace):
    index = cluster.load_index(workspace)
    state = cluster.state_of(workspace, index)
    assert state.find(P10) != state.find(P12)
    answered_same(workspace, keys(index, P10), keys(index, P12))
    state = cluster.state_of(workspace, index)
    assert state.find(P10) == state.find(P12), "a re-identification answer joins the two before any round"
    assert cluster.state_of(workspace, index, pending=False).find(P10) != cluster.state_of(workspace, index, pending=False).find(P12), \
        "what the last solve had: applied constraints alone"


def test_a_constraint_an_answer_takes_back_no_longer_counts(workspace):
    index = cluster.load_index(workspace)
    wrong = say(workspace, "different", keys(index, P10), keys(index, P11))
    assert cluster.state_of(workspace, index)._between(cluster.state_of(workspace, index).apart, [P10], [P11])
    groups = {name: keys(index, k) for name, k in (("A", P11), ("B", P12), ("C", P10), ("D", P11))}
    payload = {"ui": "decision", "contradiction": {"groups": groups, "shared": {"first": False, "second": False},
               "same": {"constraint": 999, "a": groups["A"], "b": groups["B"]},
               "different": {"constraint": wrong, "a": groups["C"], "b": groups["D"], "all_a": groups["C"], "all_b": groups["D"]}}}
    task_id = workspace.db.add_task("answer_conflict", "answer_conflict:x", payload, priority=1, round_number=0)
    workspace.db.answer_task(task_id, {"choice": "different_wrong"}, "ian")
    assert live.withdrawn(workspace.db) == {wrong}
    state = cluster.state_of(workspace, index)
    assert state.find(P10) == state.find(P11), "the 'different' taken back is gone and the 'same' said instead counts"
    assert workspace.db.constraint_active(wrong), "nothing is written before a round"


def test_a_question_the_people_as_built_already_answer_is_closed(workspace):
    index = cluster.load_index(workspace)
    question = reidentify(workspace, keys(index, P12), {"B": keys(index, Q21)}, t=400)
    answered_same(workspace, keys(index, P11), keys(index, P12))  # track 11 ends at 300, before 12 appears at 400
    summary = live.refresh(workspace)
    assert workspace.db.task(question["id"])["status"] == "superseded"
    [closed] = [item for item in summary["closed"] if item["task"] == question["id"]]
    assert closed["kind"] == "settled" and "track(s) 11" in closed["why"]
    assert live.closed_recently(workspace.db)[0]["task"] == question["id"]
    assert not [row for row in workspace.db.constraints() if row["source"] != "human"], "nothing is written for it"


def test_a_question_whose_candidates_are_all_ruled_out_is_starved_and_counted(workspace):
    index = cluster.load_index(workspace)
    workspace.db.report_unknowns("solve", "identity_link", [{"subject": "identity_link:q", "severity": 1.0, "detail": {}}], 0)
    question = reidentify(workspace, keys(index, P12), {"B": keys(index, Q21)}, t=400, subject="identity_link:q", more=2)
    say(workspace, "different", keys(index, P12), keys(index, Q21))
    summary = live.refresh(workspace)
    [closed] = summary["closed"]
    assert closed["task"] == question["id"] and closed["kind"] == "starved" and "holds 2 more" in closed["why"]
    assert summary["signal"]["starved"] == 1


def test_a_question_stays_open_while_nothing_answers_it(workspace):
    index = cluster.load_index(workspace)
    question = reidentify(workspace, keys(index, P12), {"B": keys(index, Q21), "C": keys(index, P11)}, t=400)
    say(workspace, "different", keys(index, P12), keys(index, Q21))  # one candidate ruled out, the other open
    assert live.refresh(workspace)["closed"] == []
    assert workspace.db.task(question["id"])["status"] == "open"


def test_a_direct_answer_about_the_same_detections_closes_any_question(workspace):
    index = cluster.load_index(workspace)
    payload = {"ui": "reference_candidates", "reference_keys": keys(index, P10, 2), "single_choice": True, "multiple": False,
               "candidates": [{"id": "B", "keys": keys(index, P11, 2)}]}
    task_id = workspace.db.add_task("cross_view_match", "association:x", payload, priority=1, round_number=0)
    say(workspace, "same", keys(index, P10), keys(index, P11))
    found = live.refresh(workspace)["closed"]
    assert [item["task"] for item in found] == [task_id] and "candidate B is already the same person" in found[0]["why"]


def test_a_question_about_detections_said_to_be_no_person_is_closed(workspace):
    index = cluster.load_index(workspace)
    payload = {"ui": "reference_candidates", "reference_keys": keys(index, P10, 2), "candidates": []}
    task_id = workspace.db.add_task("detection_triage", "unassigned:x", payload, priority=1, round_number=0)
    workspace.db.add_constraint("not_person", keys(index, P10, 2), None, source="human", round_number=0, detail={})
    assert [item["task"] for item in live.refresh(workspace)["closed"]] == [task_id]


def test_an_undone_answer_closes_nothing_any_more(workspace):
    index = cluster.load_index(workspace)
    question = reidentify(workspace, keys(index, P12), {"B": keys(index, Q21)}, t=400)
    said = answered_same(workspace, keys(index, P11), keys(index, P12))
    found = live.settle(live.Live.of(workspace), "reidentify", question["subject"], question["payload"])
    assert found is not None and found[0] == "settled"
    workspace.db.execute("UPDATE tasks SET status = 'open', answer = NULL, answered = NULL WHERE id = ?", (said["id"],))
    assert live.settle(live.Live.of(workspace), "reidentify", question["subject"], question["payload"]) is None


def test_a_build_people_screen_overtaken_by_another_answer_is_made_again(workspace):
    index = cluster.load_index(workspace)
    first = cluster.open_or_next(workspace)
    tiles = by_track(first)
    assert 11 in tiles
    say(workspace, "different", keys(index, P10), keys(index, P11))  # the screen offers 11: now ruled out
    second = cluster.open_or_next(workspace)
    assert second["id"] != first["id"] and workspace.db.task(first["id"])["status"] == "superseded"
    assert 11 not in by_track(second)
    assert cluster.open_or_next(workspace)["id"] == second["id"], "a screen still valid is kept"


def test_a_contradiction_asked_as_its_own_question_is_not_listed_twice_and_closes_when_taken_back(workspace):
    index = cluster.load_index(workspace)
    task = cluster.open_or_next(workspace)
    answer(workspace, task, {by_track(task)[12]: "in"})
    wrong = say(workspace, "different", keys(index, P10), keys(index, P11), by="ana")
    same = say(workspace, "same", keys(index, P11), keys(index, P12))
    [item] = [item for item in inconsistency.listing(workspace) if item["kind"] == "clash"]
    groups = {name: keys(index, k) for name, k in (("A", P11), ("B", P12), ("C", P10), ("D", P11))}
    payload = {"ui": "decision", "contradiction": {"groups": groups, "shared": {"first": False, "second": False},
               "same": {"constraint": same, "a": groups["A"], "b": groups["B"]},
               "different": {"constraint": wrong, "a": groups["C"], "b": groups["D"], "all_a": groups["C"], "all_b": groups["D"]}}}
    conflict = workspace.db.add_task("answer_conflict", "answer_conflict:y", payload, priority=1, round_number=0)
    assert [i for i in inconsistency.listing(workspace) if i["kind"] == "clash"] == [], "asked there, not here as well"
    workspace.db.set_task_status(conflict, "superseded")
    [again] = [i for i in inconsistency.listing(workspace) if i["kind"] == "clash"]
    resolve(workspace, again, "wrong")  # the 'different' is taken back by a verdict
    workspace.db.set_task_status(conflict, "open")
    closed = live.refresh(workspace)["closed"]
    assert conflict in [item["task"] for item in closed] and workspace.db.task(conflict)["status"] == "superseded"


def test_the_signal_suggests_a_round_only_when_solving_again_pays_off(workspace, monkeypatch):
    index = cluster.load_index(workspace)
    reidentify(workspace, keys(index, Q21), {"B": keys(index, P10)}, t=250)  # something open to ask
    quiet = live.refresh(workspace)["signal"]
    assert not quiet["suggest"] and quiet["merges"] == 0 and quiet["pending_answers"] == 0
    answered_same(workspace, keys(index, P10), keys(index, P11))
    small = live.signal(workspace)
    assert small["merges"] == 1 and small["merged_head"] == 50 and not small["suggest"], "one join: below min_merges"
    monkeypatch.setitem(RECIPE["live"], "min_merges", 1)
    big = live.signal(workspace)
    assert big["suggest"] and "people joined since the last solve" in big["reasons"][0]
    assert big["head_share"] == round(50 / sum(index.head), 4)


def test_answers_that_wait_with_nothing_left_to_ask_suggest_a_round(workspace):
    index = cluster.load_index(workspace)
    say(workspace, "different", keys(index, P10), keys(index, Q21))
    answered_same(workspace, keys(index, P10), keys(index, P11))
    # Build people has people left in the fake index: not "nothing left"
    assert not live.signal(workspace)["nothing_left"]


def test_an_answer_taken_back_that_the_solve_still_follows_suggests_a_round(workspace):
    index = cluster.load_index(workspace)
    task = cluster.open_or_next(workspace)
    answer(workspace, task, {by_track(task)[12]: "in"})
    say(workspace, "different", keys(index, P10), keys(index, P11), by="ana")
    say(workspace, "same", keys(index, P11), keys(index, P12))
    [item] = [item for item in inconsistency.listing(workspace) if item["kind"] == "clash"]
    resolve(workspace, item, "wrong")
    found = live.signal(workspace)
    assert found["withdrawn"] == 1 and found["suggest"] and any("taken back" in reason for reason in found["reasons"])
    for task in sorted(workspace.db.tasks(status="answered"), key=lambda task: task["id"]):
        apply_task_answer(workspace, workspace.db.task(task["id"]), 1)
        workspace.db.set_task_status(task["id"], "applied", applied_round=1)
    assert live.signal(workspace)["withdrawn"] == 0, "applied: the round made it durable"


def test_the_top_up_opens_held_back_questions_but_not_answered_ones(workspace, monkeypatch):
    from data_engine.stages import tasks as stage

    index = cluster.load_index(workspace)
    built = []

    def builder(context, unknown):
        built.append(unknown["subject"])
        reference = keys(index, P12) if unknown["subject"].endswith("answered") else keys(index, Q21)
        return "cross_view_match", {"ui": "reference_candidates", "reference_keys": reference, "single_choice": True,
                                    "candidates": [{"id": "B", "keys": keys(index, P11)}], "evidence": {}}

    monkeypatch.setitem(stage.BUILDERS, "association", builder)
    workspace.db.report_unknowns("solve", "association", [
        {"subject": "association:answered", "severity": 2.0, "detail": {}},
        {"subject": "association:open", "severity": 1.0, "detail": {}},
        {"subject": "association:skipped", "severity": 1.5, "detail": {}}], 0)
    skipped = workspace.db.add_task("cross_view_match", "association:skipped", {"ui": "reference_candidates"}, priority=1, round_number=0)
    workspace.db.set_task_status(skipped, "skipped")
    say(workspace, "same", keys(index, P12), keys(index, P11))  # answers association:answered
    summary = live.refresh(workspace)
    assert summary["opened"] == {"cross_view_match": 1}
    opened = [task["subject"] for task in workspace.db.tasks(status="open")]
    assert opened == ["association:open"], "answered by the state: not opened; skipped by a person: not again"


# --------------------------------------------------------------------------- the ledger and the head
def solve_ran(ws, settled_share=0.3):
    run = ws.db.start_stage("solve", 1, None)
    ws.db.finish_stage(run, "done", metrics={"head": {"settled_share": settled_share}})


def link_question(ws, index, reference, subject="identity_link:q", t=400):
    ws.db.report_unknowns("solve", "identity_link", [{"subject": subject, "severity": 1.0,
                                                      "detail": {"reference_keys": list(reference)}}], 0)
    return reidentify(ws, reference, {"B": keys(index, Q21)}, t=t, subject=subject)


def unknown(ws, subject="identity_link:q"):
    return next(row for row in ws.db.unknowns(status=None) if row["subject"] == subject)


def test_an_unknown_the_state_answers_is_resolved_and_opened_again_when_it_no_longer_is(workspace):
    index = cluster.load_index(workspace)
    question = link_question(workspace, index, keys(index, P12))
    said = answered_same(workspace, keys(index, P11), keys(index, P12))
    summary = live.refresh(workspace)
    assert [item["subject"] for item in summary["unknowns_closed"]] == ["identity_link:q"]
    row = unknown(workspace)
    assert row["status"] == "resolved" and row["resolution"] == live.RESOLUTION == "machine:live"
    assert workspace.db.task(question["id"])["status"] == "superseded"
    workspace.db.execute("UPDATE tasks SET status = 'open', answer = NULL, answered = NULL WHERE id = ?", (said["id"],))
    summary = live.refresh(workspace)
    assert [item["subject"] for item in summary["unknowns_reopened"]] == ["identity_link:q"]
    assert unknown(workspace)["status"] == "open", "the answer that closed it was taken back"


def test_a_solve_re_opens_what_it_still_finds_undecided_and_then_has_the_say(workspace):
    index = cluster.load_index(workspace)
    link_question(workspace, index, keys(index, P12))
    answered_same(workspace, keys(index, P11), keys(index, P12))
    live.refresh(workspace)
    assert unknown(workspace)["status"] == "resolved"
    solve_ran(workspace)  # ... and it still reports the question (a machine resolution is re-opened)
    workspace.db.report_unknowns("solve", "identity_link", [{"subject": "identity_link:q", "severity": 1.0,
                                                              "detail": {"reference_keys": keys(index, P12)}}], 1)
    assert unknown(workspace)["status"] == "open"
    assert live.disputed(workspace.db) == {"identity_link:q"}
    again = reidentify(workspace, keys(index, P12), {"B": keys(index, Q21)}, t=400, subject="identity_link:q")
    summary = live.refresh(workspace, force=True)
    assert unknown(workspace)["status"] == "open" and workspace.db.task(again["id"])["status"] == "open", \
        "disputed: neither the unknown nor its question is closed here again"
    assert summary["signal"]["disputed"] == 1


def test_a_closing_the_next_solve_does_not_undo_becomes_the_solves(workspace):
    index = cluster.load_index(workspace)
    link_question(workspace, index, keys(index, P12))
    answered_same(workspace, keys(index, P11), keys(index, P12))
    live.refresh(workspace)
    solve_ran(workspace)  # it did not report the question again
    live.refresh(workspace, force=True)
    row = unknown(workspace)
    assert row["status"] == "resolved" and row["resolution"] == "machine:solve"


def test_an_unknown_whose_question_is_answered_and_waits_for_a_round_is_resolved(workspace):
    index = cluster.load_index(workspace)
    workspace.db.report_unknowns("solve", "identity_swap", [{"subject": "identity_swap:x", "severity": 1.0, "detail": {}}], 0)
    payload = {"ui": "reference_candidates", "reference_keys": keys(index, P10, 1), "multiple": True,
               "candidates": [{"id": "B", "keys": keys(index, P11, 1)}]}
    task_id = workspace.db.add_task("swap_check", "identity_swap:x", payload, priority=1, round_number=0)
    workspace.db.answer_task(task_id, {"reference_ok": True, "candidates": {"B": "same"}}, "ian")
    closed = live.refresh(workspace)["unknowns_closed"]
    assert [item["subject"] for item in closed] == ["identity_swap:x"] and "waits for a round" in closed[0]["why"]


def test_the_settled_share_moves_between_rounds_against_the_solves(workspace):
    index = cluster.load_index(workspace)
    solve_ran(workspace, settled_share=0.5)
    link_question(workspace, index, keys(index, P12))  # the start of track 12 is in question
    head = live.refresh(workspace)["signal"]["head"]
    total = int(index.head.sum())
    assert head["solve_share"] == 0.5 and head["index_share"] == round((total - int(index.head[P12])) / total, 4)
    assert head["settled_share"] == 0.5, "nothing changed since the solve"
    answered_same(workspace, keys(index, P11), keys(index, P12))
    head = live.refresh(workspace)["signal"]["head"]
    assert head["index_share"] == 1.0 and head["index_share_at_solve"] < 1.0
    assert head["settled_share"] == round(0.5 + 1.0 - head["index_share_at_solve"], 4)


def test_the_top_up_leaves_the_head_phase_when_the_settled_share_passes_the_gate(workspace, monkeypatch):
    index = cluster.load_index(workspace)
    workspace.db.set_meta("task_phase", {"phase": "head"})
    solve_ran(workspace, settled_share=0.79)
    link_question(workspace, index, keys(index, P12))
    answered_same(workspace, keys(index, P11), keys(index, P12))
    head = live.refresh(workspace)["signal"]["head"]
    assert head["settled_share"] >= 0.8 and head["phase"] == "tail" and head["phase_at_solve"] == "head"
    monkeypatch.setitem(RECIPE["live"], "live_phase", False)
    live._REFRESHED.clear()
    assert live.refresh(workspace, force=True)["signal"]["head"]["phase"] == "head"
