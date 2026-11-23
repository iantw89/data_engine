"""The task screens in English and Spanish (web/static/runner.js, i18n_runner.js; stages/tasks.text_key).

No JavaScript runs here: the two word lists and the runner are read as text. What is checked: every key the runner
uses exists in both languages, both lists have the same keys and the same {placeholders}, every key the server
writes into a task exists, and the English words of a server key say what the task's own English text says.
"""
import json
import re
from pathlib import Path

from test_cluster import workspace  # noqa: F401  (a fixture: a workspace with a small index)

from data_engine.config import RECIPE
from data_engine.stages.tasks import text_key
from data_engine.tasks import cluster

ROOT = Path(__file__).resolve().parents[1]
STATIC = ROOT / "src" / "data_engine" / "web" / "static"
BS = chr(92)
PLACEHOLDER = re.compile(r"[{](\w+)[}]")


def general_words() -> dict[str, dict[str, str]]:
    """i18n.js: const EN = {...}; const ES = {...}; with 'key': 'text' entries."""
    text = (STATIC / "i18n.js").read_text(encoding="utf-8")
    entry = re.compile("'([\\w.]+)':\\s*'((?:[^'" + BS + BS + "]|" + BS + BS + ".)*)'")
    found = {}
    for name, language in (("EN", "en"), ("ES", "es")):
        start = text.index(f"const {name} = {{")
        block = text[start:text.index("};", start)]
        found[language] = {key: value.replace(BS + "'", "'") for key, value in entry.findall(block)}
    return found


def runner_words() -> dict[str, list[str]]:
    """i18n_runner.js: "key": ["English", "Spanish"], one per line."""
    words = {}
    for line in (STATIC / "i18n_runner.js").read_text(encoding="utf-8").splitlines():
        match = re.match(r'^\s*("(?:[^"' + BS + BS + ']|' + BS + BS + r'.)*"): (\[.*\]),$', line)
        if match:
            key, pair = json.loads(match.group(1)), json.loads(match.group(2))
            assert key not in words, f"{key} is listed twice"
            assert len(pair) == 2 and all(isinstance(word, str) and word for word in pair), key
            words[key] = pair
    return words


def all_words() -> dict[str, dict[str, str]]:
    general, runner = general_words(), runner_words()
    return {"en": {**general["en"], **{key: pair[0] for key, pair in runner.items()}},
            "es": {**general["es"], **{key: pair[1] for key, pair in runner.items()}}}


def test_both_languages_have_the_same_keys_and_the_same_placeholders():
    runner = runner_words()
    assert len(runner) > 300
    for key, (english, spanish) in runner.items():
        assert set(PLACEHOLDER.findall(english)) == set(PLACEHOLDER.findall(spanish)), key
    general = general_words()
    assert set(general["en"]) == set(general["es"])
    for key in general["en"]:
        assert set(PLACEHOLDER.findall(general["en"][key])) == set(PLACEHOLDER.findall(general["es"][key])), key
    assert not set(runner) & set(general["en"]), "a key lives in one list"


def test_every_key_the_runner_uses_exists_in_english_and_spanish():
    source = (STATIC / "runner.js").read_text(encoding="utf-8")
    words = all_words()
    used = set(re.findall(r"'((?:runner|menu|btn|type|cluster|task|home|chart)[.][A-Za-z0-9_.]*[A-Za-z0-9_])'", source))
    assert len(used) > 250
    for key in sorted(used):
        assert key in words["en"] and key in words["es"], key
    # a count picks "<key>.1" for one: both forms are needed
    counted = set(re.findall(r"trn[(]'([^']+)'", source))
    assert counted
    for key in sorted(counted):
        assert key in words["en"] and f"{key}.1" in words["en"], key
    # keys that are put together while the page runs
    for status in ("open", "answered", "applied", "skipped", "superseded"):
        assert f"runner.status.{status}" in words["es"]
    # the runner brings its words with it, and no text is read through the name of a local variable
    assert "import './i18n_runner.js';" in source and "import { t as tr, tOr as trOr, language } from './i18n.js';" in source
    # no word of the runner's own list is left unused (a renamed key would otherwise stay behind unnoticed)
    server = set(server_keys())
    unused = [key for key in runner_words() if key.startswith("runner.") and key not in used and key[:-2] not in counted
              and not key.startswith("runner.status.")]
    assert not unused, unused
    assert server


def server_keys() -> list[str]:
    found = []
    for path in (ROOT / "src" / "data_engine" / "stages" / "tasks.py", ROOT / "src" / "data_engine" / "tasks" / "cluster.py"):
        found += re.findall(r'"((?:task|cluster)[.][A-Za-z0-9_.]*[A-Za-z0-9_])"', path.read_text(encoding="utf-8"))
    return found


def test_every_key_the_server_writes_into_a_task_exists():
    words = runner_words()
    keys = server_keys()
    assert len(set(keys)) > 80
    for key in sorted(set(keys)):
        assert key in words, key
    # and every word kept for the server is one the server can send, or a task type's question
    for key in words:
        if key.startswith(("task.", "cluster.")):
            assert key in keys, f"{key} is not written by the server"


def say(words: dict[str, list[str]], key: list, language: int = 0) -> str:
    """What the browser makes of a key and its values (runner.js: said / filled)."""
    name, values = key[0], key[1]
    values = {field: (say(words, value, language) if isinstance(value, list) else value) for field, value in values.items()}
    return PLACEHOLDER.sub(lambda match: str(values.get(match.group(1), match.group(0))), words[name][language])


def keyed(words: dict[str, list[str]], node, found: list) -> None:
    """Every text of a payload that carries a key: (its English text, what the key's English words say)."""
    if isinstance(node, dict):
        for field, value in node.items():
            if field.endswith("_key") and isinstance(value, list) and isinstance(node.get(field[:-4]), str):
                found.append((node[field[:-4]], say(words, value)))
            keyed(words, value, found)
        for label, key in (node.get("evidence_keys") or {}).items():
            found.append((label, words[key][0]))
        for label, key in (node.get("evidence_values") or {}).items():
            if label in (node.get("evidence") or {}):
                found.append((str(node["evidence"][label]), say(words, key)))
        for pair, key in zip(node.get("cannot_both") or [], node.get("cannot_both_keys") or []):
            found.append((pair["why"], say(words, key)))
    elif isinstance(node, list):
        for item in node:
            keyed(words, item, found)


def test_the_english_words_of_a_tasks_keys_say_what_its_english_text_says(tmp_path):
    """Every builder of a question a labeler or validator sees: title, question, captions, what an answer will do.
    An English reader is shown the task's own text; the key's English words are the same sentence, so the Spanish
    next to them translates what is really said."""
    from types import SimpleNamespace

    import test_answer_conflict
    import test_answer_model
    import test_identity_conflict
    import test_preselect
    from data_engine.stages import tasks as stage_tasks
    from data_engine.workspace import Workspace

    words = runner_words()
    ws = Workspace("x", root=tmp_path)
    context = SimpleNamespace(workspace=SimpleNamespace(detections=test_answer_model.StubDetections()), round=1, db=ws.db)
    try:
        purity = {"detail": {"camera": "0", "t": 100, "detections": 12, "why": "w", "keys": ["0/10/0", "0/20/0", "0/30/0"],
                             "flagged_crop": 2, "left_in_track": 30, "flagged_key": "0/20/0"}}
        apart = {"t": 50, "span_t": [20, 99], "seconds": 8.0, "distance_m": 3.0, "reference_keys": ["0/10/0"], "why": "w",
                 "candidates": [{"component": 4, "identity": 1, "keys": ["1/50/0"], "state": "joined"},
                                {"component": 5, "identity": 2, "keys": ["2/50/0"], "state": "held"},
                                {"component": 6, "identity": 3, "keys": ["3/50/0"]}]}
        ranked = {"detail": {"identity": 3, "t": 300, "reference_keys": ["0/10/0"], "feasible_candidates": 4, "why": "w",
                             "cannot_both": [{"components": [4, 5], "seconds": 55.0, "distance_m": 3.2}],
                             "candidates": [
                                 {"component": 4, "identity": 1, "gap_s": 3.0, "distance_m": 1.0, "keys": ["1/10/0"], "score": 2.0,
                                  "similarity": 0.71, "appearance": 2.0, "compared": "same_camera", "tracked_t": [100, 900]},
                                 {"component": 5, "identity": 2, "gap_s": 4.0, "distance_m": 2.0, "keys": ["2/10/0"], "score": 1.0,
                                  "similarity": None, "proposed_after_recovery": True},
                                 {"component": 6, "identity": 5, "gap_s": 5.0, "distance_m": 2.5, "keys": ["3/10/0"], "score": 0.5,
                                  "similarity": 0.2, "appearance": -3.0, "compared": "cross_camera"}]}}
        built = [
            test_answer_model.reidentify(context), stage_tasks.identity_task(context, ranked),
            test_answer_model.cross_view(context), test_answer_model.cross_view(context, more=2),
            test_answer_model.triage(context), test_answer_model.ownership(context), test_answer_model.swap(context),
            stage_tasks.purity_task(context, purity), stage_tasks.conflict_task(context, {"detail": apart}),
            test_answer_conflict.question(ws, context)[:2], test_answer_conflict.question(ws, context, shared_first=True)[:2],
            stage_tasks.association_task(test_preselect.CONTEXT, {"detail": test_preselect.detail([test_preselect.by_pose()])}),
        ]
        for moment in ("exchange", "ending"):
            unknown = {"detail": {"moment": moment, "identity": 7, "other": 9, "t": 100, "min_distance_m": 0.4, "why": "w",
                                  "cues": {}, "reference_keys": ["0/10/0"], "after_a_keys": ["1/10/0"]}}
            built.append(stage_tasks.swap_task(context, unknown))
        assert test_identity_conflict  # its builder is the one called above (conflict_task)
        total = 0
        for task_type, payload in built:
            found: list = []
            keyed(words, payload, found)
            assert found, task_type
            assert "title_key" in payload, task_type
            for english, from_key in found:
                assert from_key == english, (task_type, english, from_key)
            total += len(found)
        assert total > 120
    finally:
        ws.db.close()


def test_a_key_is_a_name_and_values():
    assert text_key("task.swap.ref", a=3) == ["task.swap.ref", {"a": 3}]
    assert text_key("cluster.why") == ["cluster.why", {}]


def test_a_build_people_screen_carries_keys_next_to_its_english_text(workspace, monkeypatch):  # noqa: F811
    """The English fields stay what they were (old pages and English readers use them); next to them a key and
    values, whose English words say the same."""
    monkeypatch.setitem(RECIPE["cluster"], "candidates", 3)
    words = runner_words()
    first = cluster.open_or_next(workspace)
    payload = first["payload"]
    assert payload["title"] == "Build a person: track 10" and say(words, payload["title_key"]) == payload["title"]
    assert say(words, payload["why_key"]) == payload["why"]
    assert set(payload["evidence_keys"]) >= set(payload["evidence"]), "every evidence line has a label key"
    for label, key in payload["evidence_keys"].items():
        assert words[key][0] == label
    assert say(words, payload["evidence_values"]["tracked"]) == payload["evidence"]["tracked"]
    reference = payload["reference"]
    assert say(words, reference["caption_key"]) == reference["caption"]
    for candidate in payload["candidates"]:
        assert say(words, candidate["caption_key"]) == candidate["caption"]
    # Spanish says it too, with the same numbers
    assert say(words, payload["title_key"], 1) == "Formar una persona: pista 10"
    assert "10" in say(words, reference["caption_key"], 1)
    # the next screen is about a group of tracks, in a later look: the title's parts are keys as well
    tiles = {candidate["track"]: str(candidate["id"]) for candidate in payload["candidates"]}
    cleaned = {"candidates": {tiles[11]: "in"}, "images": {}}
    workspace.db.answer_task(first["id"], cleaned, "ian")
    second = cluster.open_or_next(workspace)["payload"]
    assert second["title"] == "Build a person: track 10 and 1 more" and say(words, second["title_key"]) == second["title"]
    assert say(words, second["reference"]["caption_key"]) == second["reference"]["caption"]
    assert say(words, second["title_key"], 1) == "Formar una persona: pista 10 y 1 más"
