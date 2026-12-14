"""The de2 state: detections, tracklets, edges, identities (docs/REDESIGN.md sections 3, 4 and 5).

Creating a workspace (the grouping's entry point)
-------------------------------------------------
``State.create(workspace, det, tracklet_of, tracklets=None, machine_edges=(), source=None, flags=None, ts=None)``
returns the open ``State``.

* ``workspace``: ``de2.workspace.Workspace``; it must not hold a ``state.sqlite3`` yet (``FileExistsError``).
* ``det``: dict of equal-length 1-D arrays, index = detection id 0..N-1:
  ``cam`` (index into ``det['cameras']``), ``frame`` (native frame, 0 <= frame < 2**24), ``idx`` (row in the frame
  in the detection store, 0 <= idx < 2**16), ``t`` (sync instant, -1 if none), ``clear`` (bool); optional ``gen``
  (default 0) and ``kept`` (default True); and ``det['cameras']``: list of camera names.
* ``tracklet_of``: int array (N,), tracklet id of each detection or -1 (in no tracklet, e.g. not kept). Ids are kept
  as given (non-negative, need not be dense); a tracklet holds detections of one camera only. Tracklets made later
  get max+1.
* ``tracklets``: optional ``{tracklet id: {'origin': str}}`` (or ``{id: origin}``); default origin ``'import:<id>'``.
* ``machine_edges``: iterable of ``(rule, a_det, b_det, score)`` machine ``same`` edges. One evidence row per rule
  (source ``'machine:<rule>'``, kind ``same``, author ``'import'``); committed in bulk WITHOUT checks. Edges with a
  det in no tracklet or both dets in one tracklet are skipped (counted in that row's ``result.skipped``).
* ``source``: dict written to ``source.json``.
* ``flags``: optional uint8 (N,) initial flags; only ``RETIRED`` is accepted here. Human or machine rejections are
  replayed with ``State.reject`` so that they stay retractable.
* ``ts``: time stamp of the machine evidence rows (default now).

Identities are then computed from scratch (ids 1, 2, ... by decreasing detections). Historic human answers are then
replayed with the ordinary operations, passing ``source='import:human'`` and ``ts=<the time the answer was given>``.

Public API (all methods thread-safe; one RLock per State)
---------------------------------------------------------
``State.open(workspace)`` (process-wide instance), ``close()``, ``State.checks`` / ``State.register_check(fn)``
(``fn(state, tracklets_a, tracklets_b) -> {'kind', 'detail', 'evidence'?} | None``; every merge meets them),
``State.warnings`` / ``State.register_warning(fn)`` (same signature; only a HUMAN merge meets them, as a warning that
``accept`` / ``force`` passes; a machine merge never does), ``State.standing`` / ``State.register_standing(fn)``
(``fn(state, ctx) -> {'item', 'accepted'} | None``: an answer's own human `same` links meet it once, whichever identities
they are in - the same-time rule, docs/REDESIGN.md 14; accept 'geometry' passes it and the answer records
``result.answer.accepted_conflicts``), ``identity_links(identity)``, ``answer_accepts()``, ``subscribe(fn) -> unsubscribe``.
Derived state (docs/REDESIGN.md 5a): ``epoch()`` (moves wherever committed memory changes), ``det_epoch()``,
``changed_since(epoch) -> identities | None``, ``in_attempt()``, ``derived`` (the registry every cache lives in).
Without the lock, ``flags`` / ``tracklet_of`` / ``det`` / ``n_det`` are the last committed arrays.
Reads: ``identity_of(tracklet)``, ``tracklets_of(identity)``, ``tracklet_of_det(det)``, ``dets_of(tracklet)``,
``tracklet_summary(tracklet)``, ``identity_summary(identity)``, ``identities(min_clear=0)``, ``tracks_of(identity)``,
``edges_between(identity_a, identity_b, kind=None)``, ``edges_of_evidence(evidence_id)``, ``det_of_key(key)``,
``key_of_det(det)``, ``evidence(id)``, ``log(limit=50, offset=0)``; properties ``det``, ``cameras``, ``tracklet_of``,
``flags``, ``n_det``.
Operations (each returns ``Outcome(evidence_id, status, changes, conflict)``; ``ts`` = when the statement was made):
``say_same(a, b, author, source='human', force=False, context=None, ts=None)``,
``say_different(a, b, author, source='human', odd=None, context=None, ts=None)``,
``cut(at, author, source='human', keep_apart=True, context=None, ts=None)``,
``reject(dets=None, tracklet=None, *, reason, author, source='human', context=None, ts=None)``,
``retract(evidence_id, author, source='human', context=None, ts=None)``,
``rename(identity, label, author, source='human', context=None, ts=None)`` (label None clears; on a merge the
survivor keeps its own label or takes the absorbed one's),
``add_machine_edges(rule, edges, ts=None, author='machine', checks=True)``, ``retry(evidence_id, author, force=False, ts=None)``
(re-attempts a statement in conflict on the same row); read ``conflicts()``. A successful retract retries every
conflict that named its target; ``changes['retried'] = [[evidence_id, status]]``.
A retract of a retract re-applies the withdrawn statement (``changes['reapplied'] = [[evidence_id, status]]``).
Questions' memory: ``asked_set(shape, anchors, state, by, evidence=None, ts=None) -> id`` (upsert per shape, anchors,
by), ``asked_update(id, state=None, evidence=None)``, ``asked_get(shape=None, by=None, state=None, asked_id=None)``,
``asked_clear(id)``. ``State.lock``: the RLock; other modules take it first.
``meta_get(key, default=None)``, ``meta_set(key, value)`` (None deletes; the engine's own keys refused).
``retract_edges(edge_ids, author, source='human', context=None, ts=None)``: machine edges off, as one statement (kind
``unlink``). ``notify_reset(reason, **detail)``: listeners get ``Outcome(0, 'reset', {..., 'reset': reason})``; close()
sends ``'closed'``.
``change_detections(update=None, retire=None, append=None, tracklet_of_new=None, new_tracklets=None,
source_update=None, author='machine', source='machine:detections', context=None, ts=None)`` (kind ``detections``):
``changes['detections'] = {n_det, appended: [first, end) | None, removed: [first, end) | None, updated: ids array,
retired: ids array, unretired: ids array, cameras: [names], frames: {camera: [first, last]}, source: bool (source.json
changed), tracklets_new: [ids], tracklets_removed: [ids]}`` besides the usual keys (the evidence row stores the arrays
as counts). Its retract restores the previous table while nothing later uses the appended detections.
Maintenance: ``rebuild() -> tracklets changed``, ``verify()`` (raises AssertionError).

OLD PATH, to be removed once the callers are ported to the edits below: ``say_same``, ``say_different``, ``cut``,
``reject``, ``retract`` (of statements that are not part of an answer), ``rename``, ``retry``, ``conflicts()`` and the
automatic retry of held statements (``_retry_freed``, ``changes['retried']``), status ``conflict``. ``retract`` of a
row made by ``commit`` is refused (``EditError('edit.use_undo')``). Kept: reads, ``add_machine_edges``,
``retract_edges``, ``change_detections``, ``asked_*``, ``meta_*``, ``subscribe``, ``lock``.

Edits (docs/REDESIGN.md section 12): preview / commit / undo
-----------------------------------------------------------
An EDIT is a list of actions (or ``{'actions': [...]}``, or one action dict), applied in order as ONE answer (one
preview, one commit, one undo). Each action is validated in turn, after the earlier actions of the same edit: a
tracklet may be named by the id it had when the edit began (it then names the part of it that holds the action's
seen detections) or by the id an earlier cut of the edit gave a part (the first part keeps the tracklet's id, the
others get ``next_tracklet_id()``, +1, ... in time order, as predicted before the edit); an identity is named by the id
it had when the edit began. So a painted split is one edit: ``[cut(t, at=[x, y]), not_belong(a={seen in part 1},
b={seen in part 3}), verdict(part 2's dets, ...), belong(a={seen in part 1}, b={identity: X})]``. Detection ids are
``det`` ids; ``seen`` = the detections that were on the screen. One cut action per part: cut points of one action that
now lie in different parts are ``Stale``.

* ``{'action': 'verdict', 'dets': [d..], 'verdict': 'not_object'|'mixed'|'bad_pose'|'unusable'|'fine'}``: the latest
  verdict on a detection wins (``fine`` = none); an earlier verdict (or old ``reject``) whose every detection now has
  a later verdict becomes ``superseded``. ``unusable`` (flag 16) is out of identities like not_object / mixed.
* ``{'action': 'verdict_range', 'tracklet': t, 'first': d, 'last': d, 'verdict': ..., 'seen': [d..] (default
  [first, last]), 'except': [d..] (default [])}``: ONE statement for a stretch of any length: every detection of the
  tracklet from ``first`` to ``last`` in time (inclusive), except those listed, gets the verdict; the tracklet is NOT
  cut. The covered ids are resolved at commit and stored packed (``payload['dets_z']``, ``statement_dets(payload)``
  reads them; ``payload['range']`` = {tracklet, first, last, except, n, min, max, t0, t1} for audit), so later cuts
  never change what it covers (a redo, too, covers what the answer covered). Latest verdict wins per detection, as for
  ``verdict``: a later verdict on some of its detections overrides it there only; it is ``superseded`` once later
  verdicts cover all of it. ``first`` / ``last`` / ``seen`` / ``except`` outside the tracklet: ``Stale``; nothing
  left: ``edit.empty_range``. Inside an edit ``tracklet`` may name the tracklet as it was when the edit began: the
  range then spans every part an earlier cut of the same edit made (a painted split: cuts + ranges + memberships).
* ``{'action': 'tracklet_not_object', 'tracklets': [t..], 'seen': [d..]}``: verdict not_object on every detection of
  the tracklets (stored as a ``verdict`` row with ``tracklets``, ``seen`` and the ``dets`` list; kept as it is; a
  stretch that happens to be a whole tracklet may equally be sent as ``verdict_range`` with its ends).
* "They are all <name>" (a purity hint answered yes) = ``belong`` with side a = the shown tracklets, side b = the rest
  of the identity they are already in (both with that ``identity``): status ``noop`` (no identity changes), but the
  human ``same`` edges (a star over the seen detections) are stored and hold against machine rules; undo removes
  them.
* ``{'action': 'cut', 'tracklet': t, 'at': [d..], 'seen': [d..] (default: at)}``: the tracklet changes person at each
  detection of ``at`` (from that detection's frame on a new tracklet, the earlier part keeps the id); adjacent parts
  are kept apart (a human ``different``). A point at the tracklet's first detection is dropped
  (``edit.cut_at_start`` when none is left). A membership statement that saw detections in several parts stays with
  every part holding seen detections (edges are added for it); a part without one carries no human statement.
  The same rule for verdicts (``_voice``, docs/REDESIGN.md 12.12): a statement speaks for a tracklet through the
  detections it saw there that carry no ``SILENT`` flag; where all of them are flagged its links are off (the
  statement stays in force and speaks again when one is unflagged). ``plan['silent']`` = ``[{evidence, tracklets}]``
  lists the earlier statements an edit leaves silent somewhere (told to the person, never asked).
* ``{'action': 'one_object', 'tracklet': t, 'seen': [d..]}``: one person all the way (recorded, joins nothing; a later
  cut between its seen detections must supersede it).
* ``{'action': 'belong' | 'not_belong', 'a': side, 'b': side}``, side = ``{'tracklets': [t..] (optional), 'identity':
  id | None, 'seen': [d..]}``: "these are / are not one object". The statement takes effect on the whole tracklets that
  hold the seen detections; it names exactly those tracklets (a named tracklet without a seen detection:
  ``EditError('edit.unseen_tracklet')``). Edges are anchored on seen detections only: belong = a star from the first
  seen detection of the first tracklet to the first seen detection of each other tracklet; not_belong = every
  (tracklet of a, tracklet of b) pair (no cap). belong asserts that everything seen on both sides is one object;
  not_belong asserts nothing within a side. not_belong with one tracklet on both sides: ``edit.same_tracklet``
  (cut it first). When the separation is done by a minimum cut the side ``a`` is the one that detaches on a tie;
  which side keeps the identity id (and label) follows the usual rule (larger overlap in detections): ``plan['keeps']``.
* ``{'action': 'rename', 'identity': id, 'label': str | None}``.
* ``{'action': 'looks', 'identity': id, 'said': 'yes' | 'no', 'looks': [[d..] per look, in time order], 'bounds':
  [instant] (one per change, between consecutive looks)}``: "this person changed clothes there" / "these are not
  changes of clothes" (de2.looks.said_looks reads it; the "Did <name> change clothes?" prompt). It changes no
  membership: its row (evidence kind ``looks``) holds for the identity that holds its seen detections, and the commit
  marks that identity changed (every identity cache and the link ranking read its looks again). Stale when a seen
  detection is no longer in the identity named.

Stale page: a seen detection outside the tracklets named for it, a named tracklet or identity that is gone, or a
tracklet that is no longer in the identity named -> ``Stale`` (``EditError`` with code ``edit.stale``). Other invalid
edits -> ``EditError(code, **values)``.

``preview(edit, author, give_way=None, context=None) -> Plan`` changes nothing (a dry run in a rolled-back
transaction; memory restored from a journal). ``commit(edit, author, accept=False, give_way=None, ts=None,
context=None) -> Answer`` re-computes it under the lock and applies it as one SQLite transaction plus staged arrays
(a failure anywhere leaves everything as before). ``accept``: True, or a list of the evidence ids (and/or
``'geometry'``) the person accepted; ``give_way``: evidence ids of the chain links the person named;
``context={'cause': evidence id}``: the statement that raised the prompt - when it stands against the answer it gives
way with no accept. Raises ``NeedsAccept`` / ``NeedsChoice`` (both carry ``.plan``, the fresh preview) when more stands
against it than these cover. Rows of an answer share ``answer`` (= the first row's id); kinds ``verdict``,
``tracklet_cut``, ``one_object``, ``member``, ``label``, ``undo``; statuses applied | noop | superseded | retracted.

What stands against (``plan['against']``), resolved in this order: machine links never stand against a human
statement - machine ``same`` links are cut by a minimum cut, a machine ``different`` between two groups a belong joins
gives way (``plan['machine']``). Human statements: every active ``different`` that would end inside one identity is
traced back to the FEWEST human statements whose ``same`` links hold its two ends together (a cycle):
* ``{'kind': 'statement', 'evidence', 'relation': 'direct', 'author', 'ts', 'statement' (its kind), 'differing_views',
  'tracklet', 'look': [det of this edit, det of that statement] | None, 'gives_way'}`` - ONE earlier statement; with
  accept it is SUPERSEDED WHOLE (status ``superseded``, ``superseded_by``, its edges off). ``differing_views``: the two
  statements saw different detections of one tracklet (both may be right; look between ``look`` for a cut).
* ``{'kind': 'chain', 'tracklets': [t0..tk], 'links': [{evidence (None = this edit), relation 'same'|'different',
  new, author, ts, statement}], 'gives_way': [ids]}`` - several earlier statements that only together contradict it:
  links[i] joins tracklets[i] and tracklets[(i+1) % len]; the last link is the closing ``different``. Blocks until
  ``give_way`` names a link (all named links are superseded). Chains are of human statements only. Every chain item
  also carries ``nodes``: per tracklet {tracklet, camera, t0, t1, n, dets, cut_from} as it is INSIDE the answer
  (``_chain_node``; a part the answer cuts off exists only there).
  Blocking chains carry ``'machine': False`` (and every link ``'machine': None``).
* ``{'kind': 'chain', 'machine': True, 'tracklets', 'links', 'cut': [edge ids of the minimum cut], 'gives_way':
  'machine' | [ids]}`` - for a belong / not_belong whose `different` is held inside only through MACHINE links, when
  an earlier human statement is on the way (or is that `different`; else plan['machine'] alone tells): the shortest
  path, each link either a human statement (as above,
  ``machine: None``) or a machine link ``{evidence: None, relation: 'same', new: False, machine: rule, edge, score,
  cut: bool, also: [{machine, edge, score, cut}]}`` (``cut``: in the minimum cut, the default; ``also``: the other
  machine links between the same two tracklets), closed by the `different`. It never blocks: by default the
  ``cut`` machine links go (``gives_way: 'machine'``); ``give_way`` naming a human statement of the chain (not this
  edit's) supersedes that statement instead and the machine links stay (``gives_way: [ids]``).
* ``{'kind': 'other_author', 'evidence', 'author'}``: a statement that gives way is another person's (listed, no
  extra accept; ``overrides()``).
* Equivalent statements (docs/REDESIGN.md 12.9): active human statements whose active edges assert the same thing
  between the same tracklets now (``_footprint``: the `different` pairs, the groups their `same` edges join) are ONE
  obstacle / ONE link: ``evidence`` is the smallest id, ``equivalent`` = [{evidence, author, ts, statement}] lists them
  all; give_way / accept / cause naming ANY of them makes all of them give way (each ``superseded`` by the answer).
  "One object all the way" statements spanning a cut point are one obstacle the same way. ``plan['gave_way']``: the
  superseded statements per set (one entry per earlier answer; also in the answer row's result).

Plan (dict): ``{version (max evidence id seen), answer (None in a preview), actions: [{action, evidence, status}],
effect: {merged: [[kept, absorbed]], split: [[kept, new]], cut: [[tracklet, new tracklet]], identities, dets (number
of detections whose identity changes), ranges: [[identity, t0, t1]], groups: [{identity, tracklets, from}]}, machine:
{cut: [edge], reactivated: [edge]} (edge = {id, kind, rule, ta, tb, score}), against, superseded: [ids], keeps:
[{evidence, identity, label, side 'a'|'b'|None}], flipped (n >= 2: this answer overrides a statement that itself
overrode one: the same objects answered opposite ways n times in a row; else 0), needs_accept, needs_choice,
blocked}``. A blocked preview stops at the blocking action (later actions are not shown).

Answer (dataclass): ``answer`` (id), ``statements`` [ids], ``outcomes`` [Outcome per row], ``changes`` (the old
Outcome.changes shape plus ``groups``; ``detached`` = their tracklets), ``detached`` (the GROUPS that left together and
still hold links among themselves: identities this answer created), ``superseded``, ``plan``. Subscribers get one
``Outcome(answer, 'applied', changes)`` per answer. Nothing made through commit is ever in ``conflict``.

``undo_preview(answer_id, author) -> Plan`` runs undo's steps and rolls them back (nothing changes; ``restored``,
``followups`` added) and raises exactly what undo would - the pages' "Recent answers" ask it before an Undo.
``undo(answer_id, author, ts=None, context=None) -> Answer`` (one row of kind ``undo``): the answer's statements become
``retracted`` and their links go; what it superseded is in force again (status back, ``superseded_by`` cleared,
edges back); machine links it cut come back where no active ``different`` forbids; its cuts re-join; flags are
re-folded. It refuses (``EditError('edit.undo_blocked', why='cut_changed'|'depends_on_cut'|'contradiction',
evidence=[the statements in the way])``) rather than half-undo: a cut whose parts were changed again or carry later
human statements, or a restored statement contradicted by a later one. Later machine links on a re-joined part are
switched off. The answer's machine FOLLOW-UP (``add_machine_edges(..., follows=answer)``, or ``context={'cause':
answer}``) is withdrawn in the same transaction (rows ``retracted``; ``outcomes[0].changes['followups']``,
``['followup_edges']``); an answer a person gave in reply to it (``context={'cause': ...}`` naming one of its rows) blocks
it: ``edit.undo_blocked``, why ``answered_after``, evidence = those answers (undo them first). Undo of an undo commits
the undone answer's actions again as a new answer (anchored on their seen detections) with the same choices (the chain
links it named, accept for what it superseded otherwise) and then its follow-up again (as the new answer's). After
commit + undo the state means exactly what it meant before, and after a redo exactly what the commit made
(``synthetic.state_hash``: content, not row or identity ids). Where it can still differ, only when other answers came
in between: names go to the identity now holding most of the tracklets they had; later machine links that are not the
answer's follow-up are switched off on a re-joined part and stay off after a redo.

Small reads: ``version()`` (max evidence id), ``next_tracklet_id()`` (the second part of a cut gets it, further parts
the next ones), ``has_tracklet(t)``, ``has_identity(i)``, ``one_object_marks() -> {evidence: [seen]}``,
``verdicts_in_force() -> {evidence: {dets, bit, latest_wins}}``, ``verdicts_of(dets) -> {det: {flags, evidence}}``
(the badges of a page's visible detections: the latest verdict in force on each, or None), ``edge(id)``, ``edges_of_tracklet(t, active=True,
kind=None)`` (each with ``other``), ``statements(sources=HUMAN_SOURCES, statuses=('applied','noop'),
exclude_kinds=('undo',), limit=None)`` newest first, ``followups(answer, live=True)``, ``replaced_since(evidence_id)``
(detections whose observation a later detection change replaced: a statement's ``seen`` image is no longer what it saw).
Asked, per answer (12.4): ``asked_add(shape, anchors, state, by, answer=None, evidence=None, ts=None) -> id`` (append
only; ``asked_set`` never updates these rows), ``asked_said(anchors, by=None, shape=None, limit=50)`` newest first
(rows of asked_add carry ``answer``). ``overrides(author=None, other_only=False)`` -> the log
of supersessions, newest first. Machine side: ``add_machine_edges`` never overrides a human statement; with
``no_bridge`` (default for rule ``attach``) a group is never attached to two identities in one commit.

Detection stores
----------------
A detection's box and keypoints are read at (camera, frame, idx) from ``det['store']``: 0 = the shared store of its
generation ``det['gen']``: ``source.json`` ``detection_stores[str(gen)]`` (gen 0 defaults to ``detection_store.path``;
``de2.redetect`` adds one generation per replacement), idx = the row within the frame, < ``config.RECOVER_IDX_BASE``
(32768); 1 = the workspace's own recovered store (``de2.recover.RecoveredStore``), idx >= ``RECOVER_IDX_BASE``, gen 0.
``change_detections`` enforces both ranges. A workspace made before the ``store`` column reads it as all 0 and writes
it on its next detection change.

Notes on interpretation
-----------------------
* Tracklet columns ``n, n_clear, t0, t1, f0, f1`` describe all its detections; identity columns count only the
  detections that belong to it (no flag in ``OUT``: ``not_object``, ``mixed``, ``retired``, ``unusable``). A
  tracklet is in an identity
  only while it has at least one such detection; ``rejected`` = every detection is flagged ``not_object``.
* Every detection id in an operation must lie in a tracklet (``reject`` excepted).
* A human ``same`` overrides machine ``different`` edges between the groups (they are deactivated, ``cut_by`` the
  statement); a machine ``same`` is blocked by any active ``different``.
* ``say_same``/``say_different`` whose identities do not change still store their edges, with status ``noop``.
* ``Outcome.changes`` of ``add_machine_edges`` also has ``skipped``: ``[[a, b, score, conflict kind]]``.
* Tracks are numbered k = 1, 2, ... in time order; tracklets without any sync instant are in no track.
* Arrays are published through ``<name>.next`` files and a generation number (``meta.arrays_gen`` and
  ``arrays/arrays.gen``) so that a crash between the SQLite commit and the renames is rolled forward at open.
"""
from __future__ import annotations

import base64
import hashlib
import json
import logging
import os
import sqlite3
import threading
import zlib
from collections import defaultdict, deque
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from data_engine.site_paths import canonicalize

from . import config
from .graph import INF, UnionFind, min_cut
from .workspace import Workspace

log = logging.getLogger(__name__)

NOT_OBJECT, MIXED, BAD_POSE, RETIRED, UNUSABLE, OUTSIDE = 1, 2, 4, 8, 16, 32
# THE mask of flags that put a detection outside every identity
OUT = NOT_OBJECT | MIXED | RETIRED | UNUSABLE | OUTSIDE
# Flags of a detection that is MARKED OUTSIDE: outside the site's approved valid area (de2.valid_area, one machine `reject`
# statement with reason 'outside' per application). Such a detection is ABSENT for every reader: ``dets_of`` does not
# return it, a tracklet's n / n_clear / t0 / t1 / f0 / f1 do not count it, a range verdict does not cover it. Only
# the state's own bookkeeping (``_dets_of``) and ``dets_of(t, hidden=True)`` see it. A recording without such a
# statement has no such flag and reads exactly as before
HIDDEN = OUTSIDE
# The verdicts that say an image shows no one person (not a person, two people in one pose, unusable). A membership
# statement speaks for a tracklet through the images it saw there that carry none of these (State._voice). RETIRED is
# not among them: a re-detection retires images, and the machine never takes a person's answer away
SILENT = NOT_OBJECT | MIXED | UNUSABLE
REASONS = {"not_object": NOT_OBJECT, "mixed": MIXED, "bad_pose": BAD_POSE, "unusable": UNUSABLE}
VERDICTS = {**REASONS, "fine": 0}  # detection verdicts of an edit; the latest one on a detection wins
MACHINE_REASONS = {"outside": OUTSIDE}  # reasons only a machine `reject` may give (never offered to a person)
REJECT_BITS = {**REASONS, **MACHINE_REASONS}  # every reason a stored `reject` statement can carry
EDIT_ACTIONS = ("verdict", "verdict_range", "tracklet_not_object", "cut", "one_object", "belong", "not_belong",
                "rename", "lookalikes", "looks")
EDIT_KINDS = ("verdict", "tracklet_cut", "one_object", "member", "label", "undo", "lookalikes", "looks")  # evidence kinds of edits
HUMAN_SOURCES = ("human", "import:human")
DET_COLUMNS = {"cam": np.int16, "frame": np.int32, "idx": np.int32, "t": np.int32, "gen": np.int16,
               "clear": np.bool_, "kept": np.bool_, "store": np.int8}
STORE_SHARED, STORE_RECOVERED = 0, 1  # det['store']: where a detection's box and keypoints are read from
META_RESERVED = ("schema_version", "created", "arrays_gen", "next_tracklet", "next_identity")
_BIG = np.iinfo(np.int32).max

SCHEMA = """
CREATE TABLE tracklets(id INTEGER PRIMARY KEY, camera TEXT, t0 INT, t1 INT, f0 INT, f1 INT, n INT, n_clear INT,
                       identity INT, rejected INT DEFAULT 0, origin TEXT);
CREATE TABLE identities(id INTEGER PRIMARY KEY, cls TEXT DEFAULT 'person', label TEXT, n INT, n_clear INT,
                        t0 INT, t1 INT, n_tracklets INT);
CREATE TABLE edges(id INTEGER PRIMARY KEY, kind TEXT, a INT, b INT, ta INT, tb INT, source TEXT, score REAL,
                   evidence INT, active INT DEFAULT 1, cut_by INT);
CREATE TABLE evidence(id INTEGER PRIMARY KEY, ts TEXT, author TEXT, source TEXT, kind TEXT, payload TEXT,
                      status TEXT, result TEXT, retracts INT, answer INT, superseded_by INT, follows INT);
CREATE TABLE asked(id INTEGER PRIMARY KEY, shape TEXT, anchors TEXT, state TEXT, by TEXT, ts TEXT, evidence TEXT,
                   answer INT, appended INT DEFAULT 0);
CREATE TABLE meta(key TEXT PRIMARY KEY, value TEXT);
CREATE INDEX edges_ta ON edges(ta);
CREATE INDEX edges_tb ON edges(tb);
CREATE INDEX edges_evidence ON edges(evidence);
CREATE INDEX tracklets_identity ON tracklets(identity);
CREATE INDEX evidence_kind ON evidence(kind);
CREATE INDEX asked_key ON asked(shape, by);
CREATE INDEX evidence_answer ON evidence(answer);
CREATE INDEX evidence_superseded ON evidence(superseded_by);
CREATE INDEX evidence_follows ON evidence(follows);
CREATE INDEX asked_anchors ON asked(anchors, by);
"""
SCHEMA_VERSION = "3"
# columns added at open when missing (schema 2: answer, superseded_by; schema 3: follows, asked.answer/appended)
ADDED_COLUMNS = (("evidence", "answer", "INT"), ("evidence", "superseded_by", "INT"), ("evidence", "follows", "INT"),
                 ("asked", "answer", "INT"), ("asked", "appended", "INT DEFAULT 0"))
ADDED_INDICES = ("CREATE INDEX IF NOT EXISTS evidence_answer ON evidence(answer)",
                 "CREATE INDEX IF NOT EXISTS evidence_superseded ON evidence(superseded_by)",
                 "CREATE INDEX IF NOT EXISTS evidence_follows ON evidence(follows)",
                 "CREATE INDEX IF NOT EXISTS asked_anchors ON asked(anchors, by)")
_MISSING = object()


class EditError(ValueError):
    """An edit that cannot be applied as given: `code` (an i18n key) and `values`."""

    def __init__(self, code: str, **values):
        self.code, self.values = code, values
        super().__init__(f"{code}: {values}")


class Stale(EditError):
    """The page is stale: a seen detection no longer lies in the objects the edit names (reload)."""

    def __init__(self, **values):
        super().__init__("edit.stale", **values)


class NeedsChoice(Exception):
    """commit() refused: what stands against the edit needs the person's choice. `plan` is the fresh preview."""

    def __init__(self, plan: dict):
        self.plan = plan
        super().__init__("edit.needs_choice" if plan.get("needs_choice") else "edit.needs_accept")


class NeedsAccept(NeedsChoice):
    """commit() refused: an earlier statement or the geometry stands against it and `accept` does not cover it."""


class _DryRun(Exception):
    """Stops an operation after its plan (State.narrow_split_statements(dry_run=True)): nothing is written."""

    def __init__(self, report: dict):
        super().__init__("dry run")
        self.report = report


class _Journal:
    """Original values of everything an attempt changes in memory, to put back on abort (preview, failure)."""

    def __init__(self, st: "State"):
        self.keys: dict = {}
        self.objs: dict = {}
        self.arrs: list = []
        self.scalars = {k: getattr(st, k) for k in ("_next_edge", "_next_tracklet", "_next_identity", "_gen")}
        self.scalars["_dirty"] = set(st._dirty)

    def key(self, d, k) -> None:
        ref = (id(d), k)
        if ref in self.keys:
            return
        v = d.get(k, _MISSING)
        if isinstance(v, (set, list, dict)):
            v = type(v)(v) if not isinstance(v, dict) else dict(v)
        self.keys[ref] = (d, k, v)

    def obj(self, o) -> None:
        if id(o) in self.objs:
            return
        vals = {}
        for s in o.__slots__:
            try:
                vals[s] = getattr(o, s)
            except AttributeError:
                pass
        self.objs[id(o)] = (o, vals)

    def arr(self, a: np.ndarray, idx) -> None:
        idx = np.array(idx, np.int64, copy=True)
        self.arrs.append((a, idx, a[idx].copy()))

    def restore(self, st: "State") -> None:
        for a, idx, old in reversed(self.arrs):
            a[idx] = old
        for o, vals in self.objs.values():
            for s, v in vals.items():
                setattr(o, s, v)
        for d, k, v in self.keys.values():
            if v is _MISSING:
                d.pop(k, None)
            else:
                d[k] = v
        for k, v in self.scalars.items():
            setattr(st, k, v)


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


def is_human(source: str) -> bool:
    return source in HUMAN_SOURCES


def _check_source(source: str) -> None:
    if not (is_human(source) or (isinstance(source, str) and source.startswith("machine:") and len(source) > 8)):
        raise ValueError(f"source must be 'human', 'import:human' or 'machine:<rule>', not {source!r}")


def _edge_source(source: str) -> str:
    return "human" if is_human(source) else source


def _atomic_save(path: Path, arr: np.ndarray, fsync: bool = True) -> None:
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "wb") as f:
        np.save(f, arr)
        f.flush()
        if fsync:
            os.fsync(f.fileno())
    os.replace(tmp, path)


def _atomic_text(path: Path, text: str) -> None:
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        f.write(text)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def _segments(tl_of: np.ndarray, frame: np.ndarray, idx: np.ndarray):
    """Detections sorted by (tracklet, frame, idx) and the segment of each tracklet: (order, ids, starts, counts)."""
    valid = np.flatnonzero(tl_of >= 0)
    key = (tl_of[valid].astype(np.int64) << 40) | (frame[valid].astype(np.int64) << 16) | idx[valid].astype(np.int64)
    order = valid[np.argsort(key, kind="stable")]
    tls = tl_of[order]
    if len(order) == 0:
        e = np.zeros(0, np.int64)
        return order, e, e, e
    starts = np.r_[0, np.flatnonzero(np.diff(tls)) + 1].astype(np.int64)
    counts = np.diff(np.r_[starts, len(order)]).astype(np.int64)
    return order, tls[starts].astype(np.int64), starts, counts


STAT_FIELDS = ("n", "n_clear", "t0", "t1", "f0", "f1", "n_ok", "nc_ok", "t0_ok", "t1_ok", "rejected")


def _segment_stats(order, starts, counts, t, frame, clear, flags) -> dict:
    """Per-tracklet statistics for all segments at once (vectorised)."""
    if len(starts) == 0:
        return {k: np.zeros(0, np.int64) for k in STAT_FIELDS}
    ts, fr, cl, fl = t[order].astype(np.int64), frame[order].astype(np.int64), clear[order], flags[order]
    ok = (fl & OUT) == 0
    has_t = ts >= 0
    vis = (fl & HIDDEN) == 0  # a detection that is marked outside counts in nothing (all True without such detections)
    if vis.all():
        s = {"n": counts, "n_clear": np.add.reduceat(cl.astype(np.int64), starts)}
        s["f0"] = np.minimum.reduceat(fr, starts)
        s["f1"] = np.maximum.reduceat(fr, starts)
    else:
        s = {"n": np.add.reduceat(vis.astype(np.int64), starts),
             "n_clear": np.add.reduceat((cl & vis).astype(np.int64), starts)}
        f0 = np.minimum.reduceat(np.where(vis, fr, _BIG), starts)
        s["f0"] = np.where(f0 == _BIG, -1, f0)
        s["f1"] = np.maximum.reduceat(np.where(vis, fr, -1), starts)
        has_t = has_t & vis
    t0 = np.minimum.reduceat(np.where(has_t, ts, _BIG), starts)
    s["t0"] = np.where(t0 == _BIG, -1, t0)
    s["t1"] = np.maximum.reduceat(np.where(has_t, ts, -1), starts)
    s["n_ok"] = np.add.reduceat(ok.astype(np.int64), starts)
    s["nc_ok"] = np.add.reduceat((ok & cl).astype(np.int64), starts)
    t0 = np.minimum.reduceat(np.where(ok & has_t, ts, _BIG), starts)
    s["t0_ok"] = np.where(t0 == _BIG, -1, t0)
    s["t1_ok"] = np.maximum.reduceat(np.where(ok & has_t, ts, -1), starts)
    s["rejected"] = ((np.add.reduceat((((fl & NOT_OBJECT) != 0) & vis).astype(np.int64), starts) == s["n"])
                     & (s["n"] > 0)).astype(np.int64)
    return s


def _assign_ids(comps, old_of, weight, next_id, credit=(), keep=()):
    """Ids for new components: the old identity with the largest overlap (in detections) keeps its id, greedily;
    the rest get new ids (largest first). credit: (tracklet, old id, detections) of detections that moved into that
    tracklet from a tracklet of identity `old id`. keep: tracklets whose component keeps their old id before any
    overlap is weighed (a person's move: the part holding the rest they SAW as the person keeps the number and name,
    docs/REDESIGN.md 15.1); empty for every machine path (the larger overlap). Returns (ids, next_id, overlaps)."""
    cand, overlaps, sizes = [], [], []
    moved = defaultdict(list)
    for t, o, w in credit:
        moved[t].append((o, w))
    for ci, comp in enumerate(comps):
        ov: dict[int, int] = {}
        size = 0
        for t in comp:
            w = weight(t)
            size += w
            o = old_of(t)
            for o2, w2 in moved.get(t, ()):
                if o2 is not None:
                    ov[o2] = ov.get(o2, 0) + w2
                    w -= w2
            if o is not None and w > 0:
                ov[o] = ov.get(o, 0) + w
        overlaps.append(ov)
        sizes.append(size)
        kept = {old_of(t) for t in comp if t in keep}
        cand.extend((0 if o in kept else 1, -w, o, ci) for o, w in ov.items())
    cand.sort()
    ids: list = [None] * len(comps)
    used = set()
    for _, _, o, ci in cand:
        if ids[ci] is None and o not in used:
            ids[ci] = o
            used.add(o)
    for ci in sorted((ci for ci in range(len(comps)) if ids[ci] is None), key=lambda ci: (-sizes[ci], comps[ci][0])):
        ids[ci] = next_id
        next_id += 1
    return ids, next_id, overlaps


@dataclass
class Outcome:
    evidence_id: int
    status: str  # applied | conflict | noop
    changes: dict = field(default_factory=dict)
    conflict: dict | None = None


@dataclass
class Answer:
    """One committed answer (State.commit / State.undo)."""
    answer: int                 # the answer id = evidence id of its first statement row
    statements: list            # evidence ids of its rows, in order
    outcomes: list              # Outcome(evidence_id, status, extra, None) per row
    changes: dict               # the old Outcome.changes shape + 'groups', 'answer' (what subscribers get)
    detached: list              # groups that left together: [{identity, tracklets, from}]
    superseded: list            # evidence ids that gave way (undo: [])
    plan: dict                  # the plan as applied (same shape as preview's)


def pack_dets(d) -> str:
    """Detection ids, stored compactly in a row: sorted, delta-encoded, zlib, base64 (a 3,000-image stretch is ~1 KB)."""
    d = np.unique(np.asarray(d, np.int64))
    deltas = np.diff(np.r_[0, d]).astype("<i8")
    return base64.b64encode(zlib.compress(deltas.tobytes(), 9)).decode("ascii")


def unpack_dets(s: str) -> np.ndarray:
    return np.cumsum(np.frombuffer(zlib.decompress(base64.b64decode(s)), "<i8")).astype(np.int64)


def pack_ints(x) -> str:
    """An ordered list of ints (pairs kept in place, unlike pack_dets): little-endian int64, zlib, base64."""
    return base64.b64encode(zlib.compress(np.asarray(x, "<i8").tobytes(), 9)).decode("ascii")


def unpack_ints(s: str) -> np.ndarray:
    return np.frombuffer(zlib.decompress(base64.b64decode(s)), "<i8").astype(np.int64)


def statement_dets(payload: dict) -> np.ndarray:
    """The detections a verdict / reject row covers: its ``dets`` list, or the packed ``dets_z`` of a range verdict
    or whole-tracklet verdict (sorted ids)."""
    p = payload or {}
    if p.get("dets_z"):
        return unpack_dets(p["dets_z"])
    return np.asarray(p.get("dets") or [], np.int64)


def _jsonable(x):
    if isinstance(x, np.generic):
        return x.item()
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, (set, tuple)):
        return list(x)
    return str(x)


def _merge_changes(dst: dict, src: dict) -> None:
    """Fold the changes of a further statement applied in the same transaction into dst."""
    for k in ("merged", "split", "cut", "retried"):
        dst.setdefault(k, []).extend(src.get(k, []))
    dst["detached"] = sorted(set(dst["detached"]) | set(src["detached"]))
    dst["identities"] = sorted(set(dst["identities"]) | set(src["identities"]))
    dst["dets"] += src["dets"]
    ranges = {i: [a, b] for i, a, b in dst["ranges"]}
    for i, a, b in src["ranges"]:
        r = ranges.get(i)
        ranges[i] = [min(r[0], a), max(r[1], b)] if r else [a, b]
    dst["ranges"] = [[i, a, b] for i, (a, b) in sorted(ranges.items())]


def _empty_changes() -> dict:
    return {"merged": [], "split": [], "cut": [], "detached": [], "identities": [], "dets": 0, "ranges": []}


class _Tracklet:
    __slots__ = ("id", "camera", "origin", "identity") + STAT_FIELDS

    def row(self):
        return (self.id, self.camera, self.t0, self.t1, self.f0, self.f1, self.n, self.n_clear, self.identity,
                self.rejected, self.origin)


class _Identity:
    __slots__ = ("id", "cls", "label", "n", "n_clear", "t0", "t1", "n_tracklets")

    def row(self):
        return (self.id, self.cls, self.label, self.n, self.n_clear, self.t0, self.t1, self.n_tracklets)


class _Edge:
    __slots__ = ("id", "kind", "a", "b", "ta", "tb", "source", "score", "evidence", "active", "cut_by")

    def other(self, t):
        return self.tb if self.ta == t else self.ta

    def as_dict(self):
        return {k: getattr(self, k) for k in self.__slots__}


def link_capacity(source: str, score) -> float:
    """What a link weighs in every minimum cut: a human link cannot be cut (INF), a machine link weighs its score
    (MACHINE_SCORE_DEFAULT when it has none), at least CUT_MIN_WEIGHT."""
    if source == "human":
        return INF
    return max(config.MACHINE_SCORE_DEFAULT if score is None else score, config.CUT_MIN_WEIGHT)


def min_separation(nodes, edges, S, T, weight, odd=None) -> list:
    """The machine links of a minimum cut separating tracklets S from T: `edges` (u, v, e) with e.source / e.score;
    there must be no human path from S to T. Of the two extreme minimum cuts: odd 'a' detaches the S side, 'b' the T
    side, else the one moving fewer detections (`weight(tracklet)`). Pure (no State): State._min_separation and the
    same-time rule (de2.sametime, computed outside the State's lock) use the same function."""
    caps = [(u, v, link_capacity(e.source, e.score)) for u, v, e in edges]
    _, small, large = min_cut(sorted(nodes, key=lambda x: (isinstance(x, tuple), x)), caps, S, T)
    wt = {x: weight(x) for x in nodes}
    total = sum(wt.values())

    def minority(x):
        s = sum(wt[y] for y in x)
        return min(s, total - s)

    if odd == "a":
        side = small
    elif odd == "b":
        side = large
    else:
        side = small if minority(small) <= minority(large) else large
    cut = [e for u, v, e in edges if (u in side) != (v in side)]
    assert all(e.source != "human" for e in cut)
    return cut


def _conflict(kind, evidence=(), detail=None) -> dict:
    return {"kind": kind, "evidence": sorted({int(e) for e in evidence if e is not None}), "detail": detail or {}}


class _Merger:
    """Union-find over groups of tracklets, used to plan merges without touching the state.

    Initial groups: `base` (tracklet -> group key) inside a recomputed region, else the tracklet's identity, else the
    tracklet alone. `skip` edges are ignored, `extra` inactive `different` edges are counted as active."""

    def __init__(self, st: "State", base: dict | None = None, skip=()):
        self.st, self.base = st, base or {}
        self.skip, self.extra = set(skip), set()
        self.uf = UnionFind()
        self.mem: dict = {}
        self._base_members = defaultdict(list)
        for t, g in self.base.items():
            self._base_members[g].append(t)

    def _key(self, t):
        g = self.base.get(t)
        if g is not None:
            k, mem = g, self._base_members[g]
        else:
            i = self.st._ident.get(t)
            k, mem = (("i", i), self.st._members[i]) if i is not None else (("t", t), [t])
        if k not in self.mem:
            self.mem[k] = list(mem)
        return k

    def find(self, t):
        return self.uf.find(self._key(t))

    def members(self, r) -> list:
        return sorted(self.mem[r])

    def union(self, r1, r2):
        if len(self.mem[r1]) < len(self.mem[r2]):
            r1, r2 = r2, r1
        self.uf.union(r1, r2)
        self.mem[r1].extend(self.mem.pop(r2))
        return r1

    def differents(self, r1, r2) -> list:
        if len(self.mem[r1]) > len(self.mem[r2]):
            r1, r2 = r2, r1
        st, out, seen = self.st, [], set()
        for t in self.mem[r1]:
            for eid in st._adj.get(t, ()):
                if eid in seen:
                    continue
                e = st._edges[eid]
                if e.kind != "different" or not ((e.active and eid not in self.skip) or eid in self.extra):
                    continue
                if self.find(e.other(t)) == r2:
                    seen.add(eid)
                    out.append(e)
        return sorted(out, key=lambda e: e.id)


class State:
    """In-memory state of one workspace, backed by its arrays and SQLite database. Use `State.open`."""

    checks: list = []  # geometric checks: fn(state, tracklets_a, tracklets_b) -> conflict dict | None
    warnings: list = []  # the same signature, met by human merges only (a warning accept passes), never by the machine
    # standing measurements an ANSWER's own human `same` links may not cross unseen (docs/REDESIGN.md 14, R4):
    # fn(state, ctx) -> None | {'item': a geometry item, 'accepted': [[det, det], ...]} - met once per answer, after
    # all its actions, whichever identities its links join (inside one identity too); `accept` 'geometry' passes it and
    # the answer records `accepted` (result.answer.accepted_conflicts)
    standing: list = []
    # how a person's `different` inside one identity separates when it lies across a standing measurement (14.4):
    # fn(state, ctx, identity, S, T) -> None (the ordinary settle) | {'kind': 'held', 'path'} | {'kind': 'cut', 'edges'}
    separations: list = []
    _instances: dict = {}
    _instances_lock = threading.Lock()

    # ------------------------------------------------------------------ lifecycle
    def __init__(self, workspace: Workspace):
        self.ws = workspace
        self._lock = threading.RLock()
        self.lock = self._lock  # public: other modules take the State lock first (lock order State -> the rest)
        # one token per OPENING of the state (the pages' version, web.api_state.epoch): a State opened again - after a
        # restart, a release for the pipeline or a reset (de2.reset) - is another state even when its epoch is 0 again
        self.opening = f"{os.getpid():x}-{os.urandom(6).hex()}"
        self._listeners: list = []
        self._conn = sqlite3.connect(str(workspace.db), isolation_level=None, check_same_thread=False)
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.execute("PRAGMA synchronous=FULL")
        self._j: _Journal | None = None  # set while an operation runs (an edit attempt or an old-path operation)
        self._trk: dict | None = None
        self._followed: list | None = None
        self._dirty: set = set()
        # the epoch (docs/REDESIGN.md 5a): moved by _bump wherever committed memory changes; with it the identities
        # each commit changed (None: everything), for the registry's caches (de2.derived)
        self._epoch = 0
        self._human_applied_held = None  # (epoch, [(ts, id)]): _human_applied
        self._det_epoch = 0
        self._changes_log: deque = deque(maxlen=config.STATE_CHANGE_LOG)
        # the same record per identity (written in _bump with the log): the epoch of its last change, the last epoch
        # that changed "everything" and the last epoch that changed anything (changed_any / changed_nothing_since)
        self._changed_at: dict[int, int] = {}
        self._all_epoch = 0
        self._any_epoch = 0
        self._tl_epoch = 0  # the epoch of the last change of the detections' tracklets (tracklet_of)
        from .derived import Registry
        self.derived = Registry(self)
        self._migrate()
        self._load()

    def _migrate(self) -> None:
        """Schema 1/2 -> 3: add the columns of ADDED_COLUMNS (NULL / default on old rows) and their indices, in one
        transaction; idempotent."""
        c = self._conn

        def missing():
            have = {t: {r[1] for r in c.execute(f"PRAGMA table_info({t})")} for t in ("evidence", "asked")}
            return [(t, n, ty) for t, n, ty in ADDED_COLUMNS if n not in have[t]]

        if not missing():
            return
        try:
            c.execute("BEGIN IMMEDIATE")
            for table, name, typ in missing():
                c.execute(f"ALTER TABLE {table} ADD COLUMN {name} {typ}")
            for sql in ADDED_INDICES:
                c.execute(sql)
            c.execute("INSERT OR REPLACE INTO meta VALUES ('schema_version', ?)", (SCHEMA_VERSION,))
            c.execute("COMMIT")
        except BaseException:
            if c.in_transaction:
                c.execute("ROLLBACK")
            raise

    @classmethod
    def opened(cls, workspace: Workspace) -> "State | None":
        """The process-wide State of `workspace` if it is open already (never opens one)."""
        with cls._instances_lock:
            return cls._instances.get(str(Path(workspace.root).resolve()))

    @classmethod
    def open(cls, workspace: Workspace) -> "State":
        """The process-wide State of `workspace` (opened on first use)."""
        key = str(Path(workspace.root).resolve())
        with cls._instances_lock:
            st = cls._instances.get(key)
            if st is None:
                if not workspace.db.exists():
                    raise FileNotFoundError(workspace.db)
                st = cls(workspace)
                cls._instances[key] = st
            return st

    def meta_get(self, key: str, default=None):
        """A value of the state's ``meta`` table (text), or `default`."""
        with self._lock:
            row = self._conn.execute("SELECT value FROM meta WHERE key=?", (key,)).fetchone()
        return row[0] if row else default

    def meta_set(self, key: str, value) -> None:
        """Store a text value in ``meta`` (None deletes it); the engine's own keys cannot be set."""
        if key in META_RESERVED:
            raise ValueError(f"meta key {key!r} belongs to the state")
        with self._lock:
            c = self._conn
            try:
                c.execute("BEGIN IMMEDIATE")
                if value is None:
                    c.execute("DELETE FROM meta WHERE key=?", (key,))
                else:
                    c.execute("INSERT OR REPLACE INTO meta VALUES (?,?)", (key, str(value)))
                c.execute("COMMIT")
            except BaseException:
                if c.in_transaction:
                    c.execute("ROLLBACK")
                raise

    def notify_reset(self, reason: str, **detail) -> None:
        """Tell every subscriber that what it derived from this State must be dropped: fn(Outcome(0, 'reset',
        {'reset': reason, **detail, ...the usual empty changes})). Sent by close() with reason 'closed'. The epoch
        moves (everything changed)."""
        with self._lock:
            self._bump(None)
            listeners = list(self._listeners)
        outcome = Outcome(0, "reset", _empty_changes() | {"retried": [], "reset": reason, **detail})
        for fn in listeners:
            try:
                fn(outcome)
            except Exception:
                log.exception("state listener failed")

    def close(self) -> None:
        self.notify_reset("closed")
        self.derived.close()  # the geometry writes its memo, every cache goes
        with self._lock:
            key = str(Path(self.ws.root).resolve())
            with State._instances_lock:
                if State._instances.get(key) is self:
                    del State._instances[key]
            self.closed = True  # a background reader that outlives the State stops (questions' scans)
            self._conn.close()

    @classmethod
    def register_check(cls, fn):
        """Register a geometric check (usable as a decorator)."""
        if fn not in cls.checks:
            cls.checks.append(fn)
        return fn

    @classmethod
    def register_warning(cls, fn):
        """Register a check that only a human merge meets (a warning that accept passes; machine merges never)."""
        if fn not in cls.warnings:
            cls.warnings.append(fn)
        return fn

    @classmethod
    def register_separation(cls, fn):
        """Register how a person's `different` across a standing measurement separates (see ``State.separations``)."""
        if fn not in cls.separations:
            cls.separations.append(fn)
        return fn

    @classmethod
    def register_standing(cls, fn):
        """Register a standing measurement an answer's human `same` links meet (see ``State.standing``)."""
        if fn not in cls.standing:
            cls.standing.append(fn)
        return fn

    def identity_links(self, identity: int) -> tuple[list, list, dict]:
        """(members, active `same` links between two of its tracklets [(ta, tb, edge id, source, score, evidence)], usable
        detections per member) of one identity, as it is (inside an attempt: the attempt's memory). For computations
        done outside the lock on what this read returned (de2.sametime)."""
        with self._lock:
            members, edges = self._identity_graph(int(identity))
            return (sorted(members), [(u, v, e.id, e.source, e.score, e.evidence) for u, v, e in edges],
                    {t: self._tracklets[t].n_ok for t in members})

    def answer_accepts(self) -> list:
        """[[det, det], ...] of every answer in force that accepted crossing a measured conflict (its
        ``result.answer.accepted_conflicts``; docs/REDESIGN.md 14)."""
        with self._lock:
            out = []
            for (res,) in self._conn.execute(
                    "SELECT result FROM evidence WHERE answer=id AND status IN ('applied','noop') "
                    "AND result LIKE '%accepted_conflicts%'"):
                ans = json.loads(res or "{}").get("answer") or {}
                flat = unpack_ints(ans["accepted_conflicts_z"]).tolist() if ans.get("accepted_conflicts_z") else []
                out += [[int(flat[k]), int(flat[k + 1])] for k in range(0, len(flat) - 1, 2)]
            return out

    def subscribe(self, fn):
        """Call fn(outcome) after every operation. Returns a function that unsubscribes."""
        with self._lock:
            self._listeners.append(fn)

        def unsubscribe():
            with self._lock:
                if fn in self._listeners:
                    self._listeners.remove(fn)
        return unsubscribe

    @classmethod
    def create(cls, workspace: Workspace, det: dict, tracklet_of, tracklets: dict | None = None,
               machine_edges=(), source: dict | None = None, flags=None, ts: str | None = None) -> "State":
        """Initialise a workspace from arrays (see the module docstring) and return its open State."""
        if workspace.db.exists():
            raise FileExistsError(workspace.db)
        cameras = [str(c) for c in det["cameras"]]
        n = len(np.asarray(det["cam"]))
        cols = {}
        for name, dtype in DET_COLUMNS.items():
            if name in det:
                arr = np.asarray(det[name])
            elif name == "gen":
                arr = np.zeros(n, dtype)
            elif name == "kept":
                arr = np.ones(n, dtype)
            elif name == "store":
                arr = np.zeros(n, dtype)
            else:
                raise KeyError(f"det[{name!r}] is required")
            if arr.shape != (n,):
                raise ValueError(f"det[{name!r}] has shape {arr.shape}, expected ({n},)")
            cols[name] = arr.astype(dtype)
        if n and (cols["cam"].min() < 0 or cols["cam"].max() >= len(cameras)):
            raise ValueError("det['cam'] out of range of det['cameras']")
        if n and (cols["frame"].min() < 0 or cols["frame"].max() >= 2 ** 24 or cols["idx"].min() < 0
                  or cols["idx"].max() >= 2 ** 16):
            raise ValueError("frame must be in [0, 2**24) and idx in [0, 2**16)")
        tl = np.asarray(tracklet_of).astype(np.int32)
        if tl.shape != (n,) or (n and tl.min() < -1):
            raise ValueError("tracklet_of must be (N,) ints >= -1")
        fl = np.zeros(n, np.uint8) if flags is None else np.asarray(flags).astype(np.uint8)
        if fl.shape != (n,) or (fl & ~np.uint8(RETIRED)).any():
            raise ValueError("initial flags may only carry RETIRED; replay rejections with State.reject")
        ts = ts or _now()

        order, ids, starts, counts = _segments(tl, cols["frame"], cols["idx"])
        stats = _segment_stats(order, starts, counts, cols["t"], cols["frame"], cols["clear"], fl)
        if len(ids):
            cam_sorted = cols["cam"][order]
            if (np.minimum.reduceat(cam_sorted, starts) != np.maximum.reduceat(cam_sorted, starts)).any():
                raise ValueError("a tracklet holds detections of more than one camera")
            tl_cam = cam_sorted[starts]
        meta = tracklets or {}
        unknown = sorted(set(int(k) for k in meta) - set(ids.tolist()))
        if unknown:
            raise ValueError(f"tracklets metadata names tracklets absent from tracklet_of: {unknown[:10]}")

        workspace.make()
        tmp = workspace.det_npz.with_name("det.tmp.npz")
        np.savez(tmp, cameras=np.array(cameras), **cols)
        os.replace(tmp, workspace.det_npz)
        _atomic_save(workspace.tracklet_of_npy, tl)
        _atomic_save(workspace.flags_npy, fl)
        _atomic_text(workspace.source_json, json.dumps(canonicalize(source or {}), indent=2, sort_keys=True))
        _atomic_text(workspace.arrays / "arrays.gen", "0")

        # identities from scratch over eligible tracklets and valid machine edges
        id_list = ids.tolist()
        pos = {t: i for i, t in enumerate(id_list)}
        n_ok = stats["n_ok"]
        rules: dict[str, list] = {}
        for rule, a, b, score in machine_edges:
            rules.setdefault(str(rule), []).append((int(a), int(b), None if score is None else float(score)))
        uf = UnionFind()
        edge_rows, ev_rows = [], []
        eid = 1
        for ev, (rule, lst) in enumerate(rules.items(), start=1):
            arr = np.array([(a, b) for a, b, _ in lst], np.int64).reshape(-1, 2)
            if len(arr) and (arr.min() < 0 or arr.max() >= n):
                raise ValueError(f"machine edge det out of range (rule {rule})")
            ta, tb = tl[arr[:, 0]], tl[arr[:, 1]]
            valid = (ta >= 0) & (tb >= 0) & (ta != tb)
            for k in np.flatnonzero(valid).tolist():
                a, b, score = lst[k]
                x, y = int(ta[k]), int(tb[k])
                edge_rows.append((eid, "same", a, b, x, y, f"machine:{rule}", score, ev, 1, None))
                eid += 1
                if n_ok[pos[x]] > 0 and n_ok[pos[y]] > 0:
                    uf.union(x, y)
            ev_rows.append((ev, ts, "import", f"machine:{rule}", "same",
                            json.dumps({"rule": rule, "bulk": True, "n_edges": len(lst)}), "applied",
                            json.dumps({"edges": int(valid.sum()), "skipped": int((~valid).sum())}), None))
        groups: dict = defaultdict(list)
        for i, t in enumerate(id_list):
            if n_ok[i] > 0:
                groups[uf.find(t)].append(t)
        comps = sorted((sorted(g) for g in groups.values()), key=lambda c: c[0])
        cids, next_identity, _ = _assign_ids(comps, lambda t: None, lambda t: int(n_ok[pos[t]]), 1)
        ident_of = {t: cid for cid, comp in zip(cids, comps) for t in comp}

        tl_rows = []
        for i, t in enumerate(id_list):
            m = meta.get(t, {})
            origin = m if isinstance(m, str) else m.get("origin", f"import:{t}")
            tl_rows.append((t, cameras[int(tl_cam[i])], int(stats["t0"][i]), int(stats["t1"][i]), int(stats["f0"][i]),
                            int(stats["f1"][i]), int(stats["n"][i]), int(stats["n_clear"][i]), ident_of.get(t),
                            int(stats["rejected"][i]), origin))
        id_rows = []
        for cid, comp in zip(cids, comps):
            ii = [pos[t] for t in comp]
            t0 = [int(stats["t0_ok"][i]) for i in ii if stats["t0_ok"][i] >= 0]
            id_rows.append((cid, config.DEFAULT_CLS, None, int(sum(n_ok[i] for i in ii)),
                            int(sum(stats["nc_ok"][i] for i in ii)), min(t0) if t0 else -1,
                            max(int(stats["t1_ok"][i]) for i in ii), len(comp)))

        db_tmp = workspace.db.with_name("state.sqlite3.tmp")
        if db_tmp.exists():
            db_tmp.unlink()
        conn = sqlite3.connect(str(db_tmp))
        try:
            conn.executescript(SCHEMA)
            conn.executemany("INSERT INTO tracklets VALUES (?,?,?,?,?,?,?,?,?,?,?)", tl_rows)
            conn.executemany("INSERT INTO identities VALUES (?,?,?,?,?,?,?,?)", id_rows)
            conn.executemany("INSERT INTO evidence(id, ts, author, source, kind, payload, status, result, retracts) "
                             "VALUES (?,?,?,?,?,?,?,?,?)", ev_rows)
            conn.executemany("INSERT INTO edges VALUES (?,?,?,?,?,?,?,?,?,?,?)", edge_rows)
            conn.executemany("INSERT INTO meta VALUES (?,?)", [
                ("schema_version", SCHEMA_VERSION), ("created", ts), ("arrays_gen", "0"),
                ("next_tracklet", str(int(ids.max()) + 1 if len(ids) else 0)),
                ("next_identity", str(next_identity))])
            conn.commit()
        finally:
            conn.close()
        os.replace(db_tmp, workspace.db)
        return cls.open(workspace)

    # ------------------------------------------------------------------ loading
    def _gen_file(self) -> Path:
        return self.ws.arrays / "arrays.gen"

    def _next_paths(self):
        return {"tracklet_of": self.ws.tracklet_of_npy.with_name("tracklet_of.npy.next"),
                "flags": self.ws.flags_npy.with_name("flags.npy.next"),
                "det": self.ws.det_npz.with_name("det.npz.next"),
                "source": self.ws.source_json.with_name("source.json.next")}

    def _final_paths(self):
        return {"tracklet_of": self.ws.tracklet_of_npy, "flags": self.ws.flags_npy, "det": self.ws.det_npz,
                "source": self.ws.source_json}

    def _settle_arrays(self, db_gen: int) -> None:
        """Roll array files forward to the committed generation, or drop uncommitted ones."""
        gf = self._gen_file()
        file_gen = int(gf.read_text().strip()) if gf.exists() else 0
        nexts = {k: p for k, p in self._next_paths().items() if p.exists()}
        if file_gen == db_gen:
            for p in nexts.values():
                p.unlink()
        elif file_gen == db_gen - 1:
            for k, p in nexts.items():
                os.replace(p, self._final_paths()[k])
            _atomic_text(gf, str(db_gen))
        else:
            raise RuntimeError(f"array generation {file_gen} does not match the database ({db_gen})")

    def _load(self) -> None:
        c = self._conn
        meta = dict(c.execute("SELECT key, value FROM meta"))
        self._gen = int(meta.get("arrays_gen", 0))
        self._settle_arrays(self._gen)
        self._next_tracklet = int(meta["next_tracklet"])
        self._next_identity = int(meta["next_identity"])
        with np.load(self.ws.det_npz, allow_pickle=False) as z:
            self.cameras = [str(x) for x in z["cameras"]]
            n = len(z["cam"])
            # a workspace made before the `store` column: every detection from the shared store (written on the
            # next detection change)
            self._cols = {k: (z[k] if k in z.files else np.zeros(n, dt)).astype(dt) for k, dt in DET_COLUMNS.items()}
        self._bind_cols()
        self._source_text = None
        self._tl_of = np.load(self.ws.tracklet_of_npy).astype(np.int32)
        self._flags = np.load(self.ws.flags_npy).astype(np.uint8)
        self._n_det = len(self._tl_of)
        self._cam_index = {name: i for i, name in enumerate(self.cameras)}
        self._key_sorted = None
        self._dirty: set = set()

        order, ids, starts, counts = _segments(self._tl_of, self._frame, self._idx)
        self._order = order
        self._seg = dict(zip(ids.tolist(), zip(starts.tolist(), counts.tolist())))
        self._override: dict[int, np.ndarray] = {}
        stats = _segment_stats(order, starts, counts, self._t, self._frame, self._clear, self._flags)
        pos = {t: i for i, t in enumerate(ids.tolist())}
        stat_lists = {k: v.tolist() for k, v in stats.items()}

        self._tracklets: dict[int, _Tracklet] = {}
        self._ident: dict[int, int | None] = {}
        self._members: dict[int, set] = defaultdict(set)
        for tid, camera, identity, origin in c.execute("SELECT id, camera, identity, origin FROM tracklets"):
            r = _Tracklet()
            r.id, r.camera, r.origin, r.identity = tid, camera, origin, identity
            i = pos.get(tid)
            for k in STAT_FIELDS:
                setattr(r, k, int(stat_lists[k][i]) if i is not None else (-1 if k[0] in "tf" else 0))
            self._tracklets[tid] = r
            self._ident[tid] = identity
            if identity is not None:
                self._members[identity].add(tid)
        self._identities: dict[int, _Identity] = {}
        for row in c.execute("SELECT id, cls, label, n, n_clear, t0, t1, n_tracklets FROM identities"):
            r = _Identity()
            for k, v in zip(_Identity.__slots__, row):
                setattr(r, k, v)
            self._identities[r.id] = r
        self._edges: dict[int, _Edge] = {}
        self._adj: dict[int, set] = defaultdict(set)
        self._by_ev: dict[int, list] = defaultdict(list)
        self._by_cut: dict[int, set] = defaultdict(set)
        for row in c.execute("SELECT id, kind, a, b, ta, tb, source, score, evidence, active, cut_by FROM edges"):
            e = _Edge()
            for k, v in zip(_Edge.__slots__, row):
                setattr(e, k, v)
            self._index_edge(e)
        self._next_edge = (max(self._edges) + 1) if self._edges else 1
        self._ev_cols = [r[1] for r in c.execute("PRAGMA table_info(evidence)")]
        # detection verdicts in force: evidence id -> (dets, bit, exclusive). Flags = RETIRED | the fold of these in
        # evidence order (an old `reject` adds its bit, a `verdict` replaces the verdict of its detections)
        self._rejects: dict[int, tuple] = {}
        # membership statements in force: evidence id -> (relation 'same'|'different', seen a, seen b)
        self._member_st: dict[int, tuple] = {}
        self._one_obj: dict[int, np.ndarray] = {}  # 'one object all the way' statements in force: id -> seen dets
        for eid, kind, payload in c.execute(
                "SELECT id, kind, payload FROM evidence WHERE kind IN ('reject','verdict','member','one_object') "
                "AND status IN ('applied','noop')"):
            p = json.loads(payload)
            if kind == "reject":
                self._rejects[eid] = (np.asarray(p["dets"], np.int64), REJECT_BITS[p["reason"]], False)
            elif kind == "verdict":
                self._rejects[eid] = (statement_dets(p), VERDICTS[p["verdict"]], True)
            elif kind == "member":
                self._member_st[eid] = (p["relation"], np.asarray(p["a"]["seen"], np.int64),
                                        np.asarray(p["b"]["seen"], np.int64))
            else:
                self._one_obj[eid] = np.asarray(p["seen"], np.int64)
        self._bump(None, dirty={"det", "tracklet_of", "flags"})  # memory (re)loaded: everything is new

    # ------------------------------------------------------------------ the epoch (docs/REDESIGN.md 5a)
    def epoch(self) -> int:
        """The in-memory epoch: moves whenever committed memory changes (never derived from an evidence id)."""
        return self._epoch

    def det_epoch(self) -> int:
        """The epoch at which the detection table (columns, count) last changed or memory was last loaded."""
        return self._det_epoch

    def tracklet_epoch(self) -> int:
        """The epoch at which the detections' tracklets (``tracklet_of``) last changed (or memory was last loaded)."""
        return self._tl_epoch

    def changed_since(self, epoch: int) -> set | None:
        """The identities (old and new ids) whose content a commit after `epoch` changed, or None when that is not
        known as a set (a reload, rebuild, detection change or reset since, or `epoch` older than the log)."""
        with self._lock:
            now = self._epoch
            epoch = int(epoch)
            if epoch >= now:
                return set()
            log_ = self._changes_log
            if not log_ or log_[0][0] > epoch + 1:
                return None
            out: set = set()
            for e, ids in reversed(log_):
                if e <= epoch:
                    break
                if ids is None:
                    return None
                out |= ids
            return out

    def changed_any(self, ids, epoch: int) -> bool:
        """Did any of these identities change after `epoch` (True when everything did: a reload, rebuild, detection
        change or reset since)? The same record as ``changed_since`` (written together in _bump), read per identity:
        ``changed_any(ids, e)`` is ``changed_since(e) is None or bool(ids & changed_since(e))``, in O(len(ids)) without
        building the union (an epoch older than the log is "everything", as for changed_since: so no stamp older than
        the log is ever read, _bump drops them, and the record holds at most the identities the log names)."""
        with self._lock:
            epoch = int(epoch)
            if epoch >= self._epoch:
                return False
            if self._all_epoch > epoch or self._log_too_old(epoch):
                return True
            at = self._changed_at
            return any(at.get(int(i), -1) > epoch for i in ids)

    def changed_nothing_since(self, epoch: int) -> bool:
        """Is ``changed_since(epoch)`` the empty set (no commit since changed any identity, nothing reloaded)?"""
        with self._lock:
            epoch = int(epoch)
            return epoch >= self._epoch or (self._all_epoch <= epoch and self._any_epoch <= epoch
                                            and not self._log_too_old(epoch))

    def _log_too_old(self, epoch: int) -> bool:
        """Does the change log not reach back to `epoch` (changed_since says None)?"""
        log_ = self._changes_log
        return not log_ or log_[0][0] > epoch + 1

    def in_attempt(self) -> bool:
        """Is this thread inside an operation whose memory is not committed yet (an edit attempt, an old-path
        operation)? Only that thread can be: it holds the lock."""
        return self._j is not None and self._lock._is_owned()

    def _bump(self, touched, dirty=(), det: bool = False) -> None:
        """THE place where the epoch moves (under the lock, after committed memory changed): `touched` - the
        identities the commit changed, None for everything; `dirty` - the arrays it rewrote (their committed copies,
        which readers without the lock see, are swapped in here); det - the detection table changed."""
        dirty = set(dirty)
        if "det" in dirty or det:
            self._cols_c = {k: v.copy() for k, v in self._cols.items()}
            self._n_det_c = self._n_det
            dirty |= {"tracklet_of", "flags"}
            touched = None
        if "tracklet_of" in dirty:
            self._tl_of_c = self._tl_of.copy()
        if "flags" in dirty:
            self._flags_c = self._flags.copy()
        self._epoch += 1
        if touched is None and ("det" in dirty or det):
            self._det_epoch = self._epoch
        if "tracklet_of" in dirty:
            self._tl_epoch = self._epoch
        ids = None if touched is None else frozenset(int(i) for i in touched)
        self._changes_log.append((self._epoch, ids))
        if ids is None:
            self._all_epoch = self._epoch
            self._changed_at.clear()  # every stamp is older than _all_epoch now
        elif ids:
            self._any_epoch = self._epoch
            for i in ids:
                self._changed_at[i] = self._epoch
        if self._epoch % config.STATE_CHANGE_LOG == 0:  # stamps older than the log are never read (changed_any)
            oldest = self._changes_log[0][0]
            self._changed_at = {i: e for i, e in self._changed_at.items() if e >= oldest}

    def _journal_touched(self, j: "_Journal") -> set:
        """The identities (ids before and after) whose content the journal's changes touched: members, identity rows
        (labels), tracklets (their parts, statistics, identity), detections' flags and tracklet membership, edges."""
        ident = self._ident
        out: set = set()
        tls: set = set()
        for d, k, old in j.keys.values():
            if d is self._members or d is self._identities:
                out.add(k)
            elif d is ident:
                tls.add(k)
                if old is not _MISSING:
                    out.add(old)
            elif d is self._adj or d is self._override or d is self._tracklets or d is self._seg:
                tls.add(k)
            elif d is self._edges:
                e = self._edges.get(k)
                if e is not None:
                    tls |= {e.ta, e.tb}
                if old is not _MISSING and old is not None:
                    tls |= {old.ta, old.tb}
        for o, vals in j.objs.values():
            if isinstance(o, _Tracklet):
                out.add(vals.get("identity"))
                tls.add(o.id)
            elif isinstance(o, _Identity):
                out.add(o.id)
            elif isinstance(o, _Edge):
                tls |= {o.ta, o.tb, vals.get("ta"), vals.get("tb")}
        for a, idx, old in j.arrs:
            if a is self._flags or a is self._tl_of:
                tls |= set(np.unique(self._tl_of[idx]).tolist())
                if a is self._tl_of:
                    tls |= set(np.unique(old).tolist())
        for t in tls:
            if t is not None and t >= 0:
                out.add(ident.get(int(t)))
        out.discard(None)
        return {int(i) for i in out}

    def _bind_cols(self) -> None:
        c = self._cols
        self._cam, self._frame, self._idx, self._t = c["cam"], c["frame"], c["idx"], c["t"]
        self._detgen, self._clear, self._kept, self._store = c["gen"], c["clear"], c["kept"], c["store"]

    # journal hooks (no-ops outside an edit attempt)
    def _jk(self, d, k) -> None:
        if self._j is not None:
            self._j.key(d, k)

    def _jo(self, o) -> None:
        if self._j is not None:
            self._j.obj(o)

    def _ja(self, a, idx) -> None:
        if self._j is not None:
            self._j.arr(a, idx)

    def _index_edge(self, e: _Edge) -> None:
        if self._j is not None:
            for d, k in ((self._edges, e.id), (self._adj, e.ta), (self._adj, e.tb), (self._by_ev, e.evidence),
                         (self._by_cut, e.cut_by)):
                self._j.key(d, k)
        self._edges[e.id] = e
        self._adj[e.ta].add(e.id)
        self._adj[e.tb].add(e.id)
        self._by_ev[e.evidence].append(e.id)
        if e.cut_by is not None:
            self._by_cut[e.cut_by].add(e.id)

    # ------------------------------------------------------------------ reads
    # Reads of the arrays (docs/REDESIGN.md 5a): a thread holding the lock sees the State as it is (inside an attempt
    # that thread runs: the attempt's memory); any other thread sees the arrays as last committed (copies swapped in
    # by _bump), so a reader on another thread never sees an attempt in progress.
    @property
    def det(self) -> dict:
        """Read-only views of the detection table columns, plus 'cameras'."""
        out = {}
        for k, a in (self._cols if self._lock._is_owned() else self._cols_c).items():
            v = a.view()
            v.flags.writeable = False
            out[k] = v
        out["cameras"] = list(self.cameras)
        return out

    @property
    def tracklet_of(self) -> np.ndarray:
        v = (self._tl_of if self._lock._is_owned() else self._tl_of_c).view()
        v.flags.writeable = False
        return v

    @property
    def flags(self) -> np.ndarray:
        v = (self._flags if self._lock._is_owned() else self._flags_c).view()
        v.flags.writeable = False
        return v

    @property
    def n_det(self) -> int:
        return self._n_det if self._lock._is_owned() else self._n_det_c

    def identity_of(self, tracklet: int) -> int | None:
        with self._lock:
            return self._ident[tracklet]

    def tracklets_of(self, identity: int) -> list[int]:
        with self._lock:
            return sorted(self._members.get(identity, ()))

    def tracklet_of_det(self, det: int) -> int:
        return int(self.tracklet_of[det])

    def dets_of(self, tracklet: int, hidden: bool = False) -> np.ndarray:
        """Detection ids of a tracklet in time order (read-only). Detections that are marked outside (``HIDDEN``) are
        absent unless ``hidden`` (only tools that list or restore them ask for it)."""
        with self._lock:
            d = self._dets_of(tracklet)
            if hidden or not len(d):
                return d
            h = self._flags[d] & np.uint8(HIDDEN)
            if not h.any():
                return d
            v = d[h == 0]
            v.flags.writeable = False
            return v

    def hidden_dets(self) -> np.ndarray:
        """Every detection that is marked outside (``HIDDEN``), ascending."""
        with self._lock:
            return np.flatnonzero(self._flags & np.uint8(HIDDEN)).astype(np.int64)

    def _dets_of(self, tracklet: int) -> np.ndarray:
        d = self._override.get(tracklet)
        if d is None:
            s = self._seg.get(tracklet)
            if s is None:
                if tracklet not in self._tracklets:
                    raise KeyError(tracklet)
                return np.zeros(0, np.int64)
            d = self._order[s[0]:s[0] + s[1]]
        v = d.view()
        v.flags.writeable = False
        return v

    def _dets_of_many(self, tracklets) -> np.ndarray:
        """The detections of several tracklets (each in time order; tracklets in id order, the ones a cut changed
        last), in one vectorised read (under the lock; a tracklet that does not exist is skipped)."""
        seg, over = self._seg, self._override
        plain, cut = [], []
        for t in sorted({int(x) for x in tracklets}):
            if t in over:
                cut.append(over[t])
            else:
                s = seg.get(t)
                if s is not None:
                    plain.append(s)
        parts = []
        if plain:
            starts, counts = np.asarray(plain, np.int64).T
            n = int(counts.sum())
            if n:
                offs = np.repeat(starts - np.r_[0, np.cumsum(counts)[:-1]], counts)
                parts.append(self._order[offs + np.arange(n)])
        parts += [c for c in cut if len(c)]
        return np.concatenate(parts).astype(np.int64) if parts else np.zeros(0, np.int64)

    def tracklet_summary(self, tracklet: int) -> dict:
        with self._lock:  # the fields too: an attempt changes the object in place
            r = self._tracklets[tracklet]
            return {"id": r.id, "camera": r.camera, "t0": r.t0, "t1": r.t1, "f0": r.f0, "f1": r.f1, "n": r.n,
                    "n_clear": r.n_clear, "identity": r.identity, "rejected": r.rejected, "origin": r.origin,
                    "n_ok": r.n_ok}

    def identity_summary(self, identity: int) -> dict:
        with self._lock:
            r = self._identities[identity]
            return {k: getattr(r, k) for k in _Identity.__slots__}

    def identities(self, min_clear: int = 0) -> list[dict]:
        """Identity summaries with at least `min_clear` clear detections, largest first."""
        with self._lock:
            rs = [r for r in self._identities.values() if r.n_clear >= min_clear]
            rs.sort(key=lambda r: (-r.n, r.id))
            return [{k: getattr(r, k) for k in _Identity.__slots__} for r in rs]

    def tracks_of(self, identity: int) -> list[dict]:
        """Time-contiguous parts of an identity: [{k, t0, t1, tracklets}] in time order, k = 1, 2, ..."""
        with self._lock:
            gap = config.TRACK_GAP_S * config.SYNC_HZ
            iv = sorted((self._tracklets[t].t0_ok, self._tracklets[t].t1_ok, t) for t in self._members.get(identity, ())
                        if self._tracklets[t].t0_ok >= 0)
            tracks: list[dict] = []
            for t0, t1, t in iv:
                if tracks and t0 - tracks[-1]["t1"] <= gap:
                    tr = tracks[-1]
                    tr["t1"] = max(tr["t1"], t1)
                    tr["tracklets"].append(t)
                else:
                    tracks.append({"k": len(tracks) + 1, "t0": t0, "t1": t1, "tracklets": [t]})
            for tr in tracks:
                tr["tracklets"].sort()
            return tracks

    def edges_between(self, identity_a: int, identity_b: int, kind: str | None = None) -> list[dict]:
        """Active edges with one end in each identity (identity_a == identity_b: the edges inside it)."""
        with self._lock:
            ma, mb = self._members.get(identity_a, set()), self._members.get(identity_b, set())
            if len(ma) > len(mb):
                ma, mb = mb, ma
            out, seen = [], set()
            for t in ma:
                for eid in self._adj.get(t, ()):
                    e = self._edges[eid]
                    if eid in seen or not e.active or (kind and e.kind != kind):
                        continue
                    o = e.other(t)
                    if o in mb and (identity_a != identity_b or o != t):
                        seen.add(eid)
                        out.append(e.as_dict())
            return sorted(out, key=lambda e: e["id"])

    def edges_of_evidence(self, evidence_id: int) -> list[dict]:
        with self._lock:
            return [self._edges[i].as_dict() for i in self._by_ev.get(evidence_id, ())]

    def key_of_det(self, det: int) -> str:
        c = self._cols if self._lock._is_owned() else self._cols_c
        return f"{self.cameras[c['cam'][det]]}/{int(c['frame'][det])}/{int(c['idx'][det])}"

    def _det_keys(self, cam, frame, idx):
        return (np.asarray(cam, np.int64) << 40) | (np.asarray(frame, np.int64) << 16) | np.asarray(idx, np.int64)

    def det_of_key(self, key: str) -> int | None:
        cam, frame, idx = key.rsplit("/", 2)
        ci = self._cam_index.get(cam)
        if ci is None:
            return None
        with self._lock:
            if self._key_sorted is None:
                k = self._det_keys(self._cam, self._frame, self._idx)
                o = np.argsort(k, kind="stable")
                self._key_sorted = (k[o], o)
        ks, o = self._key_sorted
        q = int(self._det_keys(ci, int(frame), int(idx)))
        i = int(np.searchsorted(ks, q))
        return int(o[i]) if i < len(ks) and ks[i] == q else None

    def _row_to_evidence(self, row) -> dict:
        d = dict(zip(self._ev_cols, row))
        d["payload"] = json.loads(d["payload"]) if d["payload"] else None
        d["result"] = json.loads(d["result"]) if d["result"] else None
        return d

    def evidence(self, evidence_id: int) -> dict | None:
        with self._lock:
            row = self._conn.execute("SELECT * FROM evidence WHERE id=?", (evidence_id,)).fetchone()
        return self._row_to_evidence(row) if row else None

    def log(self, limit: int = 50, offset: int = 0) -> list[dict]:
        """Evidence rows, newest first."""
        with self._lock:
            rows = self._conn.execute("SELECT * FROM evidence ORDER BY id DESC LIMIT ? OFFSET ?",
                                      (limit, offset)).fetchall()
        return [self._row_to_evidence(r) for r in rows]

    # ------------------------------------------------------------------ small public reads (for edits / web)
    def version(self) -> int:
        """The largest evidence id (every statement, answer, undo or machine commit raises it): what a page saw, in its
        statements' context. NEVER a cache key: read inside an attempt it is the id the next commit will take again
        (rolled-back ids are reused); caches use ``epoch()``."""
        with self._lock:
            return int(self._conn.execute("SELECT COALESCE(MAX(id), 0) FROM evidence").fetchone()[0])

    def next_tracklet_id(self) -> int:
        """The id the next new tracklet gets; the parts after the first of one cut get consecutive ids from it, in
        time order (the first part keeps the tracklet's id)."""
        with self._lock:
            return int(self._next_tracklet)

    def replaced_since(self, evidence_id: int) -> np.ndarray:
        """Detection ids whose observation a detection change applied AFTER `evidence_id` replaced (same det id, a new
        box and pose: ``change_detections(update=...)``): an image of such a detection is no longer what a statement
        made before saw. Read from the changes' history files (sorted, unique; a change without one is skipped)."""
        with self._lock:
            ids = [int(r[0]) for r in self._conn.execute(
                "SELECT id FROM evidence WHERE kind='detections' AND status='applied' AND id>?", (int(evidence_id),))]
            # a committed detection change's history file never changes: kept by its evidence id (only committed rows
            # are asked for, so a rolled-back attempt's reused id is never read)
            cache = self.derived.content_cache("state.replaced", 4096)
            out = []
            for eid in ids:
                got = cache.get(eid)
                if got is None:
                    try:
                        with np.load(self._history_path(eid), allow_pickle=False) as z:
                            got = np.asarray(z["upd_ids"], np.int64)
                    except (OSError, KeyError, ValueError):
                        got = np.zeros(0, np.int64)
                    cache.put(eid, got)
                out.append(got)
        return np.unique(np.concatenate(out)) if out else np.zeros(0, np.int64)

    def has_tracklet(self, tracklet) -> bool:
        with self._lock:
            return int(tracklet) in self._tracklets

    def has_identity(self, identity) -> bool:
        with self._lock:
            return identity is not None and int(identity) in self._identities

    def one_object_marks(self) -> dict:
        """'One object all the way' statements in force: {evidence id: [seen detections]}."""
        with self._lock:
            return {int(k): v.tolist() for k, v in self._one_obj.items()}

    def verdicts_in_force(self) -> dict:
        """Detection verdicts (and old rejections) in force: {evidence id: {'dets': array, 'bit', 'latest_wins'}}."""
        with self._lock:
            return {int(k): {"dets": d, "bit": int(b), "latest_wins": bool(x)} for k, (d, b, x) in self._rejects.items()}

    def verdicts_of(self, dets) -> dict:
        """For the badges of the detections on a page: {det: {'flags': int, 'evidence': the latest verdict statement
        in force on it or None}} (a range verdict is looked up by its packed ids; cost ~ statements in force)."""
        d = np.unique(np.asarray(dets, np.int64))
        with self._lock:
            last = np.full(len(d), -1, np.int64)
            if len(d):
                lo, hi = int(d[0]), int(d[-1])
                for eid in sorted(self._rejects):
                    od = self._rejects[eid][0]
                    if len(od) and int(od[0]) <= hi and int(od[-1]) >= lo:
                        last[np.isin(d, od)] = eid
            return {int(x): {"flags": int(self._flags[x]), "evidence": None if e < 0 else int(e)}
                    for x, e in zip(d.tolist(), last.tolist())}

    def edge(self, edge_id) -> dict | None:
        """One edge as a dict (its columns), or None."""
        with self._lock:
            e = self._edges.get(int(edge_id))
            return None if e is None else e.as_dict()

    def edges_of_tracklet(self, tracklet, active=True, kind=None) -> list[dict]:
        """Edges with an end in this tracklet (active only by default; kind 'same'|'different'|None), by id, each
        with 'other' = the tracklet at its other end."""
        with self._lock:
            t = int(tracklet)
            out = []
            for i in sorted(self._adj.get(t, ())):
                e = self._edges[i]
                if (active and not e.active) or (kind and e.kind != kind):
                    continue
                out.append(e.as_dict() | {"other": e.other(t)})
            return out

    def people_changes(self, tracklets, since_ts: str) -> list[int]:
        """The statements of people still in force (status applied, made after `since_ts`) that changed who is with
        these tracklets: a `same` link such a statement made with an end in one of them, or a link it withdrew (cut_by)
        with an end in one of them. A statement that only said "not the same" about them changed nothing and is not
        one. Their ids, ascending (the outside questions' return rule, questions.Engine._aside)."""
        with self._lock:
            ids = {i for ts, i in self._human_applied() if ts is not None and ts > since_ts}
            if not ids:
                return []
            out = set()
            for t in tracklets:
                for i in self._adj.get(int(t), ()):
                    e = self._edges[i]
                    if e.kind == "same" and e.evidence in ids:
                        out.add(int(e.evidence))
                    if e.cut_by is not None and e.cut_by in ids:
                        out.add(int(e.cut_by))
            return sorted(out)

    def _human_applied(self) -> list:
        """[(ts, id)] of the statements of people in force (status applied), read once per epoch: the set-aside list
        asks people_changes for every item after each answer, and a scan of the evidence table costs ~50 ms where the
        state lives on a mounted Windows drive (the container: 20 items took ~0.9 s of the next question). An applied
        statement and every change of its status move the epoch (they change committed memory); an attempt's rows are
        never kept (rolled back without moving it). Under the lock."""
        held = self._human_applied_held
        if held is not None and held[0] == self._epoch and not self.in_attempt():
            return held[1]
        ph = ",".join("?" * len(HUMAN_SOURCES))
        rows = [(r[0], int(r[1])) for r in self._conn.execute(
            f"SELECT ts, id FROM evidence WHERE source IN ({ph}) AND status='applied'", HUMAN_SOURCES)]
        if not self.in_attempt():
            self._human_applied_held = (self._epoch, rows)
        return rows

    def statements(self, sources=HUMAN_SOURCES, statuses=("applied", "noop"), exclude_kinds=("undo",),
                   limit=None) -> list[dict]:
        """Evidence rows, newest first, filtered by source (None: all), status (None: all) and kinds left out."""
        q, args = "SELECT * FROM evidence WHERE 1=1", []
        for col, vals in (("source", sources), ("status", statuses)):
            if vals is not None:
                q += f" AND {col} IN ({','.join('?' * len(vals))})"
                args += list(vals)
        if exclude_kinds:
            q += f" AND kind NOT IN ({','.join('?' * len(exclude_kinds))})"
            args += list(exclude_kinds)
        q += " ORDER BY id DESC" + (" LIMIT ?" if limit else "")
        if limit:
            args.append(int(limit))
        with self._lock:
            return [self._row_to_evidence(r) for r in self._conn.execute(q, args)]

    # ------------------------------------------------------------------ asked (questions module)
    @staticmethod
    def _asked_anchors(anchors) -> str:
        if isinstance(anchors, (list, tuple, np.ndarray)):
            anchors = sorted({int(x) for x in anchors})
        return json.dumps(anchors, sort_keys=True)

    @staticmethod
    def _asked_row(r) -> dict:
        return {"id": r[0], "shape": r[1], "anchors": json.loads(r[2]) if r[2] else None, "state": r[3], "by": r[4],
                "ts": r[5], "evidence": json.loads(r[6]) if r[6] else None,
                **({"answer": r[7]} if len(r) > 8 and r[8] else {})}  # rows of asked_add carry their answer

    def asked_add(self, shape: str, anchors, state: str, by, answer=None, evidence=None, ts=None) -> int:
        """Append one asked row per ANSWER (never an update in place; docs/REDESIGN.md 12.4). answer: the answer id
        it belongs to (None for a 'not sure' / skip that made no statement). Returns the row id."""
        a = self._asked_anchors(anchors)
        ev = None if evidence is None else json.dumps(evidence, sort_keys=True)
        return self._asked_tx(lambda c: c.execute(
            "INSERT INTO asked(shape, anchors, state, by, ts, evidence, answer, appended) VALUES (?,?,?,?,?,?,?,1)",
            (shape, a, state, by, ts or _now(), ev, None if answer is None else int(answer))).lastrowid)

    def asked_said(self, anchors, by=None, shape=None, limit=50) -> list[dict]:
        """What has been said about these anchors (exactly these, as asked_add stores them), newest first; by: one
        user (None: everyone); shape: one shape (None: all)."""
        q, args = "SELECT id, shape, anchors, state, by, ts, evidence, answer, appended FROM asked WHERE anchors=?", \
            [self._asked_anchors(anchors)]
        for col, v in (("by", by), ("shape", shape)):
            if v is not None:
                q += f" AND {col}=?"
                args.append(v)
        with self._lock:
            rows = self._conn.execute(q + " ORDER BY id DESC LIMIT ?", args + [int(limit)]).fetchall()
        return [self._asked_row(r) for r in rows]

    def _asked_tx(self, fn):
        with self._lock:
            c = self._conn
            try:
                c.execute("BEGIN IMMEDIATE")
                out = fn(c)
                c.execute("COMMIT")
                return out
            except BaseException:
                if c.in_transaction:
                    c.execute("ROLLBACK")
                raise

    def asked_set(self, shape: str, anchors, state: str, by, evidence=None, ts=None) -> int:
        """Record a question's fate; one row per (shape, anchors, by), updated in place. anchors: a list of det ids
        (stored sorted) or a dict (stored as given, keys sorted). Returns the row id."""
        a = self._asked_anchors(anchors)
        ev = None if evidence is None else json.dumps(evidence, sort_keys=True)
        ts = ts or _now()

        def write(c):
            row = c.execute("SELECT id FROM asked WHERE shape=? AND anchors=? AND by IS ? AND appended=0",
                            (shape, a, by)).fetchone()
            if row:
                c.execute("UPDATE asked SET state=?, ts=?, evidence=? WHERE id=?", (state, ts, ev, row[0]))
                return row[0]
            return c.execute("INSERT INTO asked(shape, anchors, state, by, ts, evidence) VALUES (?,?,?,?,?,?)",
                             (shape, a, state, by, ts, ev)).lastrowid
        return self._asked_tx(write)

    def asked_update(self, asked_id: int, state: str | None = None, evidence=None) -> None:
        """Change the state and/or evidence of one asked row."""
        def write(c):
            if state is not None:
                c.execute("UPDATE asked SET state=? WHERE id=?", (state, asked_id))
            if evidence is not None:
                c.execute("UPDATE asked SET evidence=? WHERE id=?", (json.dumps(evidence, sort_keys=True), asked_id))
        self._asked_tx(write)

    def asked_get(self, shape=None, by=None, state=None, asked_id=None) -> list[dict]:
        """Asked rows (oldest first), filtered by any of shape, by, state, id."""
        q, args = "SELECT id, shape, anchors, state, by, ts, evidence, answer, appended FROM asked WHERE 1=1", []
        for col, v in (("shape", shape), ("by", by), ("state", state), ("id", asked_id)):
            if v is not None:
                q += f" AND {col}=?"
                args.append(v)
        with self._lock:
            rows = self._conn.execute(q + " ORDER BY id", args).fetchall()
        return [self._asked_row(r) for r in rows]

    def asked_clear(self, asked_id: int) -> None:
        self._asked_tx(lambda c: c.execute("DELETE FROM asked WHERE id=?", (asked_id,)))

    # ------------------------------------------------------------------ helpers
    def _eligible(self, t) -> bool:
        return self._tracklets[t].n_ok > 0

    def _dets_arg(self, x, tracked=True) -> list[int]:
        arr = np.atleast_1d(np.asarray(x, dtype=np.int64)).ravel()
        if len(arr) == 0:
            raise ValueError("no detections given")
        if arr.min() < 0 or arr.max() >= self.n_det:
            raise ValueError("detection id out of range")
        if tracked and (self._tl_of[arr] < 0).any():
            raise ValueError("a detection is in no tracklet")
        return list(dict.fromkeys(int(d) for d in arr))

    def _anchors(self, dets) -> dict:
        out: dict[int, int] = {}
        for d in dets:
            out.setdefault(int(self._tl_of[d]), d)
        return out

    def _stats_of(self, d: np.ndarray) -> dict:
        n = len(d)
        if n == 0:
            return dict.fromkeys(STAT_FIELDS, 0) | {"t0": -1, "t1": -1, "f0": -1, "f1": -1, "t0_ok": -1, "t1_ok": -1}
        d = d[(self._flags[d] & np.uint8(HIDDEN)) == 0]  # marked outside: counts in nothing (see _segment_stats)
        n = len(d)
        if n == 0:
            return dict.fromkeys(STAT_FIELDS, 0) | {"t0": -1, "t1": -1, "f0": -1, "f1": -1, "t0_ok": -1, "t1_ok": -1}
        t, fr, cl, fl = self._t[d], self._frame[d], self._clear[d], self._flags[d]
        ok = (fl & OUT) == 0
        tv, tok = t[t >= 0], t[ok & (t >= 0)]
        return {"n": n, "n_clear": int(cl.sum()), "t0": int(tv.min()) if len(tv) else -1,
                "t1": int(tv.max()) if len(tv) else -1, "f0": int(fr.min()), "f1": int(fr.max()),
                "n_ok": int(ok.sum()), "nc_ok": int((ok & cl).sum()),
                "t0_ok": int(tok.min()) if len(tok) else -1, "t1_ok": int(tok.max()) if len(tok) else -1,
                "rejected": int(bool(((fl & NOT_OBJECT) != 0).all()))}

    def _refresh_tracklet(self, t) -> None:
        r = self._tracklets[t]
        self._jo(r)
        for k, v in self._stats_of(self._dets_of(t)).items():
            setattr(r, k, v)
        self._write_tracklet(r)

    def _write_tracklet(self, r: _Tracklet) -> None:
        self._conn.execute("INSERT OR REPLACE INTO tracklets VALUES (?,?,?,?,?,?,?,?,?,?,?)", r.row())

    def _det_identity(self, d: np.ndarray) -> np.ndarray:
        out = np.full(len(d), -1, np.int64)
        if len(d) == 0:
            return out
        tl = self._tl_of[d]
        ok = ((self._flags[d] & OUT) == 0) & (tl >= 0)
        for u in np.unique(tl[ok]).tolist():
            i = self._ident.get(u)
            if i is not None:
                out[ok & (tl == u)] = i
        return out

    def _add_edge(self, kind, a, b, source, score, evidence) -> _Edge:
        e = _Edge()
        e.id, e.kind, e.a, e.b = self._next_edge, kind, int(a), int(b)
        e.ta, e.tb = int(self._tl_of[a]), int(self._tl_of[b])
        e.source, e.score, e.evidence, e.active, e.cut_by = _edge_source(source), score, evidence, 1, None
        self._next_edge += 1
        self._index_edge(e)
        self._conn.execute("INSERT INTO edges VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                           (e.id, e.kind, e.a, e.b, e.ta, e.tb, e.source, e.score, e.evidence, 1, None))
        return e

    def _drop_edge(self, e: _Edge) -> None:
        """Remove an edge an attempt made (a scaffold link, _do_member): gone from memory and the table."""
        if self._j is not None:
            for d, k in ((self._edges, e.id), (self._adj, e.ta), (self._adj, e.tb), (self._by_ev, e.evidence),
                         (self._by_cut, e.cut_by)):
                self._j.key(d, k)
        self._edges.pop(e.id, None)
        for t in (e.ta, e.tb):
            self._adj.get(t, set()).discard(e.id)
        if e.id in self._by_ev.get(e.evidence, []):
            self._by_ev[e.evidence].remove(e.id)
        if e.cut_by is not None:
            self._by_cut[e.cut_by].discard(e.id)
        self._conn.execute("DELETE FROM edges WHERE id=?", (e.id,))

    def _set_active(self, e: _Edge, active: bool, by: int | None) -> None:
        if self._j is not None:
            self._j.obj(e)
            self._j.key(self._by_cut, e.cut_by)
            self._j.key(self._by_cut, None if active else by)
            if self._trk is not None:
                self._trk["active"].setdefault(e.id, e.active)
        if e.cut_by is not None:
            self._by_cut[e.cut_by].discard(e.id)
        e.active = 1 if active else 0
        e.cut_by = None if active else by
        if e.cut_by is not None:
            self._by_cut[e.cut_by].add(e.id)
        self._conn.execute("UPDATE edges SET active=?, cut_by=? WHERE id=?", (e.active, e.cut_by, e.id))

    def _set_meta(self, key, value) -> None:
        self._conn.execute("INSERT OR REPLACE INTO meta VALUES (?,?)", (key, str(value)))

    def _bfs(self, start) -> set:
        comp, q = {start}, [start]
        adj, edges = self._adj, self._edges
        while q:
            u = q.pop()
            for eid in adj.get(u, ()):
                e = edges[eid]
                if e.active and e.kind == "same":
                    v = e.other(u)
                    if v not in comp and self._eligible(v):
                        comp.add(v)
                        q.append(v)
        return comp

    def _identity_record(self, r: _Identity, members) -> None:
        trs = [self._tracklets[t] for t in members]
        t0 = [x.t0_ok for x in trs if x.t0_ok >= 0]
        r.n, r.n_clear = sum(x.n_ok for x in trs), sum(x.nc_ok for x in trs)
        r.t0, r.t1 = (min(t0) if t0 else -1), max((x.t1_ok for x in trs), default=-1)
        r.n_tracklets = len(trs)

    def _recompute(self, seeds, gone=(), credit=(), keep=()) -> dict:
        """Recompute the identities of `seeds` (tracklets whose edges, flags or parts changed) and of every
        identity they were or become part of; assign ids; write memory and the database."""
        ident, members = self._ident, self._members
        seeds = {t for t in seeds if t in self._tracklets}
        old_ids = {ident[t] for t in seeds if ident.get(t) is not None} | {g for g in gone if g is not None}
        region = set(seeds)
        for o in old_ids:
            region |= members.get(o, set())
        visited: set = set()
        comps = []
        for t in sorted(region):
            if t in visited or not self._eligible(t):
                continue
            comp = self._bfs(t)
            visited |= comp
            comps.append(sorted(comp))
        for t in visited - region:
            o = ident.get(t)
            if o is not None and o not in old_ids:
                old_ids.add(o)
                region |= members.get(o, set())
        allt = region | visited
        comps.sort(key=lambda c: c[0])
        ids, self._next_identity, overlaps = _assign_ids(comps, ident.get, lambda t: self._tracklets[t].n_ok,
                                                         self._next_identity, credit, keep)
        new_of = {t: cid for cid, comp in zip(ids, comps) for t in comp}
        changed = [(t, ident.get(t), new_of.get(t)) for t in sorted(allt) if ident.get(t) != new_of.get(t)]
        used = set(ids)
        merged, split = [], []
        for cid, ov in zip(ids, overlaps):
            for o in sorted(ov):
                if o != cid:
                    (split.append([o, cid]) if o in used else merged.append([cid, o]))
        cls_of = {o: self._identities[o].cls for o in old_ids if o in self._identities}
        label_of = {o: self._identities[o].label for o in old_ids if o in self._identities}
        if self._j is not None:
            for t in allt:
                self._j.key(ident, t)
                self._j.obj(self._tracklets[t])
            for o in old_ids | used:
                self._j.key(members, o)
                self._j.key(self._identities, o)
                if o in self._identities:
                    self._j.obj(self._identities[o])
            if self._trk is not None:
                self._trk["n"] += len(changed)
                for t, o, _ in changed:
                    self._trk["tl"].setdefault(t, o)
                for o in old_ids:
                    if o in self._identities and o not in self._trk["labels"] and o < self._trk["id0"]:
                        self._trk["labels"][o] = (self._identities[o].label, sorted(members.get(o, ())))
        for t in allt:
            ident[t] = new_of.get(t)
            self._tracklets[t].identity = new_of.get(t)
        for o in old_ids:
            members.pop(o, None)
        removed = sorted(old_ids - used)
        for o in removed:
            self._identities.pop(o, None)
        if removed:
            self._conn.executemany("DELETE FROM identities WHERE id=?", [(o,) for o in removed])
        rows = []
        for cid, comp, ov in zip(ids, comps, overlaps):
            members[cid] = set(comp)
            r = self._identities.get(cid)
            if r is None:
                r = _Identity()
                src = max(ov, key=lambda o: (ov[o], -o)) if ov else None
                r.id, r.cls, r.label = cid, cls_of.get(src, config.DEFAULT_CLS), None
                self._identities[cid] = r
            if r.label is None and cid in label_of:  # a merge: the survivor takes an absorbed identity's label
                named = [o for o in ov if o != cid and o not in used and label_of.get(o)]
                if named:
                    r.label = label_of[max(named, key=lambda o: (ov[o], -o))]
            self._identity_record(r, comp)
            rows.append(r.row())
        self._conn.executemany("INSERT OR REPLACE INTO identities VALUES (?,?,?,?,?,?,?,?)", rows)
        self._conn.executemany("UPDATE tracklets SET identity=? WHERE id=?", [(n, t) for t, _, n in changed])
        self._set_meta("next_identity", self._next_identity)
        return {"changed": changed, "merged": merged, "split": split, "touched": sorted(old_ids | used),
                "removed": removed}

    def _changes(self, delta, special=None, old_sid=None, cut=()) -> dict:
        ch = _empty_changes()
        if delta is None:
            return ch
        ch["merged"], ch["split"] = delta["merged"], delta["split"]
        ch["cut"] = [[int(a), int(b)] for a, b in cut]
        ranges: dict[int, list] = {}

        def add(i, t0, t1):
            if i is None or i < 0 or t0 < 0:
                return
            r = ranges.get(i)
            ranges[i] = [min(r[0], t0), max(r[1], t1)] if r else [int(t0), int(t1)]

        n = 0
        sp = special if special is not None and len(special) else None
        mask = None
        if sp is not None:
            new_sid = self._det_identity(sp)
            n += int((old_sid != new_sid).sum())
            tt = self._t[sp].astype(np.int64)
            for arr in (old_sid, new_sid):
                sel = (arr >= 0) & (tt >= 0)
                if not sel.any():
                    continue
                a, x = arr[sel], tt[sel]
                o = np.argsort(a, kind="stable")
                a, x = a[o], x[o]
                starts = np.r_[0, np.flatnonzero(np.diff(a)) + 1]
                for i, t0, t1 in zip(a[starts].tolist(), np.minimum.reduceat(x, starts).tolist(),
                                     np.maximum.reduceat(x, starts).tolist()):
                    add(int(i), int(t0), int(t1))
            mask = np.zeros(self.n_det, bool)
            mask[sp[sp < self.n_det]] = True
        for t, o, nw in delta["changed"]:
            r = self._tracklets.get(t)
            if r is None:
                continue
            d = self._dets_of(t)
            ok = (self._flags[d] & OUT) == 0
            if mask is not None:
                ok &= ~mask[d]
            n += int(ok.sum())
            add(o, r.t0_ok, r.t1_ok)
            add(nw, r.t0_ok, r.t1_ok)
        ch["dets"] = n
        ch["ranges"] = [[i, r[0], r[1]] for i, r in sorted(ranges.items())]
        ch["identities"] = sorted(set(delta["touched"]) | set(ranges))
        cand = {t for t, _, _ in delta["changed"]} | {int(c) for _, c in cut}
        ch["detached"] = sorted(t for t in cand if self._ident.get(t) is not None
                                and len(self._members[self._ident[t]]) == 1)
        return ch

    # ------------------------------------------------------------------ transaction frame
    def _run(self, kind, source, author, payload, ts, plan, retracts=None, existing=None, retry=None,
             retry_held=True) -> Outcome:
        """One operation: one evidence row, one SQLite transaction, atomic array writes. `plan(eid)` returns
        (status, changes, conflict, extra_result); it decides conflicts before mutating anything. With `existing`
        (an evidence dict) no row is added: that row is re-attempted and `retry` is recorded in its result."""
        conn = self._conn
        with self._lock:
            published = False
            try:
                conn.execute("BEGIN IMMEDIATE")
                if existing is None:
                    cur = conn.execute(
                        "INSERT INTO evidence(ts, author, source, kind, payload, status, result, retracts) "
                        "VALUES (?,?,?,?,?,?,?,?)",
                        (ts or _now(), author, source, kind, json.dumps(payload), "pending", None, retracts))
                    eid = cur.lastrowid
                else:
                    eid = existing["id"]
                self._dirty = set()
                self._j = _Journal(self)  # what this operation changes in memory: the epoch's record of it
                self._op_ts = (retry or {}).get("ts") or ts or _now()  # time of what re-applies inside this op
                status, changes, conflict, extra = plan(eid)
                changes.setdefault("retried", [])
                if status == "applied" and retry_held:  # old path; a follow-up never retries held statements
                    self._retry_freed(eid, kind, payload or {}, changes)
                self._finish_row(eid, status, changes, conflict, extra, existing, retry)
                dirty = set(self._dirty)
                touched = None if "det" in dirty else self._journal_touched(self._j)
                staged = self._stage_arrays()
                conn.execute("COMMIT")
                published = True
                self._j = None
                self._publish_arrays(staged)
                self._bump(touched, dirty)
            except BaseException:
                self._j = None
                if conn.in_transaction:
                    conn.execute("ROLLBACK")
                if not published:
                    for p in self._next_paths().values():
                        if p.exists():
                            p.unlink()
                self._load()  # moves the epoch (everything)
                raise
            outcome = Outcome(eid, status, changes, conflict)
            listeners = list(self._listeners)
        for fn in listeners:
            try:
                fn(outcome)
            except Exception:  # a listener never breaks an operation that is already committed
                log.exception("state listener failed")
        return outcome

    def _finish_row(self, eid, status, changes, conflict, extra, existing=None, retry=None) -> None:
        result = dict(changes)
        if isinstance(result.get("detections"), dict):
            result["detections"] = {k: (len(v) if isinstance(v, np.ndarray) else v)
                                    for k, v in result["detections"].items()}
        if conflict:
            result["conflict"] = conflict
        result.update(extra or {})
        if existing is not None:
            result["retries"] = list((existing.get("result") or {}).get("retries", [])) + [dict(retry, status=status)]
        self._conn.execute("UPDATE evidence SET status=?, result=? WHERE id=?", (status, json.dumps(result), eid))

    def _stage_arrays(self) -> dict:
        if not self._dirty:
            return {}
        arrays = {"tracklet_of": self._tl_of, "flags": self._flags}
        nxt = self._next_paths()
        staged = {}
        for k in sorted(self._dirty):
            with open(nxt[k], "wb") as f:
                if k == "det":
                    np.savez(f, cameras=np.array(self.cameras), **self._cols)
                elif k == "source":
                    f.write(self._source_text.encode("utf-8"))
                else:
                    np.save(f, arrays[k])
                f.flush()
                os.fsync(f.fileno())
            staged[k] = nxt[k]
        self._gen += 1
        self._set_meta("arrays_gen", self._gen)
        return staged

    def _publish_arrays(self, staged: dict) -> None:
        if not staged:
            return
        for k, p in staged.items():
            os.replace(p, self._final_paths()[k])
        _atomic_text(self._gen_file(), str(self._gen))
        self._dirty = set()

    # ------------------------------------------------------------------ planning
    def _plan_merge(self, pairs, human: bool, force: bool, m: _Merger | None = None, geometric: bool = True):
        """Check merging the groups of each tracklet pair in turn. Returns (conflict, machine differents to cut)."""
        m = m or _Merger(self)
        cut = []
        for u, v in pairs:
            if not (self._eligible(u) and self._eligible(v)):
                continue
            r1, r2 = m.find(u), m.find(v)
            if r1 == r2:
                continue
            diffs = m.differents(r1, r2)
            blocking = [e for e in diffs if e.source == "human"] if human else diffs
            if blocking:
                return _conflict("said_different", [e.evidence for e in blocking],
                                 {"edges": [e.id for e in blocking]}), []
            if geometric and not (human and force):
                c = self._run_checks(m.members(r1), m.members(r2), human)
                if c:
                    return c, []
            cut += diffs
            m.skip.update(e.id for e in diffs)
            m.union(r1, r2)
        return None, cut

    def _run_checks(self, ta: list, tb: list, human: bool) -> dict | None:
        for check in list(self.checks) + (list(self.warnings) if human else []):
            c = check(self, ta, tb)
            if c:
                return _conflict(c.get("kind", "seen_apart"), c.get("evidence", ()), c.get("detail"))
        return None

    def _identity_graph(self, ident, split=None):
        """Nodes and active `same` edges inside one identity, as (u, v, edge). split = (tracklet, frame, node):
        that tracklet's detections from `frame` on form the separate node `node`."""
        members = self._members[ident]
        nodes = set(members)
        if split:
            nodes.add(split[2])

        def node(t, d):
            if split and t == split[0] and self._frame[d] >= split[1]:
                return split[2]
            return t

        out, seen = [], set()
        for t in members:
            for eid in self._adj.get(t, ()):
                if eid in seen:
                    continue
                e = self._edges[eid]
                if not e.active or e.kind != "same" or e.ta not in members or e.tb not in members:
                    continue
                seen.add(eid)
                u, v = node(e.ta, e.a), node(e.tb, e.b)
                if u != v:
                    out.append((u, v, e))
        return nodes, out

    @staticmethod
    def _human_path(edges, S, T):
        """Shortest path of human `same` edges from any of S to any of T (list of edges) or None."""
        hadj = defaultdict(list)
        for u, v, e in edges:
            if e.source == "human":
                hadj[u].append((v, e))
                hadj[v].append((u, e))
        prev = {s: None for s in S}
        q = deque(S)
        targets = set(T)
        while q:
            u = q.popleft()
            for v, e in hadj[u]:
                if v not in prev:
                    prev[v] = (u, e)
                    if v in targets:
                        path, x = [], v
                        while prev[x] is not None:
                            x, pe = prev[x]
                            path.append(pe)
                        return path[::-1]
                    q.append(v)
        return None

    def _min_separation(self, nodes, edges, S, T, odd=None, weights=None) -> list:
        """Machine edges of a minimum cut separating S from T (human edges are infinite; there must be no human
        path). odd: 'a' detach the S side, 'b' the T side when tied; default the cut moving fewer detections."""
        return min_separation(nodes, edges, S, T, weights or (lambda x: self._tracklets[x].n_ok), odd)

    # What happens to the others (docs/REDESIGN.md 15). A person moved side a (S) out of identity i, apart from the rest
    # they saw (T). The answer decides ONE partition of i: what moved with its followers (A), what stays (S-class),
    # what becomes unassigned (U); it is realised by withdrawing exactly the machine links that cross it (links inside
    # U are kept: the pieces stay together as the machine had them). Nothing is ever linked: a direction only withdraws,
    # so a follower without a link to what moved ends on its own, and the preview says so. The defaults are the
    # released rules - measured sides follow (14.4), what the minimum cut would carry along becomes unassigned
    # (2026-11-29) - so an answer without choices is exactly the released one. Groups are formed by evidence, are unions
    # of human-link components (a choice never splits what a person's answer joins), and are disjoint by construction.
    OTHERS_REASONS = ("measured", "only_through", "mostly_through", "held", "linked")  # "rest_split": old rows only

    def _others(self, ctx, eid, e0, i, nodes, edges, S, T, odd, isolate) -> dict:
        co = ctx.get("cur_others") or {}
        hadj, mach = defaultdict(set), []
        for u, v, e in edges:
            if e.source == "human":
                hadj[u].add(v)
                hadj[v].add(u)
            else:
                mach.append((u, v, e))

        def closure(seed):
            out, todo = set(seed), list(seed)
            while todo:
                for v in hadj[todo.pop()]:
                    if v not in out:
                        out.add(v)
                        todo.append(v)
            return out

        fixed = ctx.setdefault("others_fixed", {}).get((eid, i)) if e0.evidence == eid else None
        if fixed is None:
            fixed = self._others_fix(ctx, eid, e0, i, nodes, edges, mach, closure, S, T, odd, isolate, co)
            if fixed["kind"] == "held":
                return fixed
            if e0.evidence == eid:  # decided ONCE per statement, on the state it met: earlier answers that give way
                ctx["others_fixed"][(eid, i)] = fixed  # later in its settle only remove human links, never re-form groups
        for key, tls, choice in list(fixed["pending"]):
            path = self._statement_path(edges, tls, sorted(fixed["rest_all"]))
            if path is not None:  # the earlier answers holding a group the person sent away are asked first
                return {"kind": "group_held", "path": path, "group": key, "choice": choice}
            fixed["pending"].remove((key, tls, choice))
        a0, dest = fixed["a0"], fixed["dest"]
        # classes: A (what moved and what follows), U (unassigned, its pieces keep their links), each part of the rest
        # that falls apart its own (apart:k), S (the person)
        cls = lambda t: "A" if t in a0 or dest.get(t) == "follow" else dest.get(t, "S")  # noqa: E731
        withdraw = [e for u, v, e in mach if cls(u) != cls(v)]
        # a scaffold end (an image only on the screen as the person, _do_member) the partition sends with what moved
        # is not where the person is: the person's choice for its group (or the measurement) says so, and its scaffold
        # link goes - else it would stand inside the moved person with nothing left to cut, or silently undo the choice
        sc = ctx.get("scaffold") or set()
        dropped = 0
        for x in [x for x in sc if x in self._edges]:
            e = self._edges[x]
            if e.evidence == eid and e.ta in nodes and e.tb in nodes and cls(e.ta) == "A" and cls(e.tb) == "A":
                self._drop_edge(e)
                sc.discard(x)
                dropped += 1
        rec = {"statement": eid, "identity": i, "kind": fixed["kind"], "shown": fixed["show"], "moved": sorted(a0),
               "groups": fixed["groups"], "rest": sorted(set(T) & nodes), "label": fixed["label"],
               "follow": sorted(t for t, d in dest.items() if d == "follow"),
               "unassoc": sorted(t for t, d in dest.items() if d == "unassoc"),
               "withdrawn": sorted(e.id for e in withdraw)}
        rec["selected"] = fixed["selected"]
        rec["compare"] = bool(ctx.get("cur_compare"))
        ctx["others"] = [o for o in ctx.get("others") or [] if (o["statement"], o["identity"]) != (eid, i)] + [rec]
        # the number and name stay with the largest part left when the page showed the partition, else with the part
        # holding the rest the person saw as the person (15.1)
        keep = [] if ctx.get("cur_compare") else (
            [t for t in fixed.get("main") or () if t in nodes and cls(t) == "S"]
            or [t for t in fixed["rest_all"] if t in nodes and cls(t) == "S"])
        return {"kind": fixed["kind"], "withdraw": withdraw, "keep": keep, "dropped": dropped}

    def _others_fix(self, ctx, eid, e0, i, nodes, edges, mach, closure, S, T, odd, isolate, co) -> dict:
        """The partition a moving statement decides (see _others): defaults by the released rules, the groups by
        evidence with their options, the person's choices applied; held groups sent away are returned as `pending`
        (their earlier answers are resolved by the settle loop)."""
        own_cut = bool(isolate) and e0.evidence == eid and set(S) <= isolate
        selected = set(S) | ((isolate & nodes) if own_cut else set())  # what the person selected...
        a0 = closure(selected)  # ...and what earlier answers of people join to it (it moves with it)
        sep = None
        if self.separations:
            sep = next((x for x in (fn(self, ctx, i, S, T) for fn in list(self.separations)) if x), None)
        if sep is not None and sep["kind"] == "held" and sep.get("path"):
            return {"kind": "held", "path": sep["path"]}
        adj = defaultdict(list)
        if sep is not None and sep["kind"] == "cut":
            kind, gone = "measured", set(sep["edges"])
            mine = next((set(x) for x in sep["sides"] if set(x) & set(S)), set(sep["sides"][0]))
        else:
            kind, mine = "ordinary", set(a0)
            gone = {e.id for e in self._min_separation(nodes, edges, S, T, odd)}
        for u, v, e in edges:
            if e.id not in gone:
                adj[u].append(v)
                adj[v].append(u)
        region, todo = set(mine | a0), list(mine | a0)  # the side of the cut that holds what moved
        while todo:
            for v in adj[todo.pop()]:
                if v not in region:
                    region.add(v)
                    todo.append(v)
        dest = {t: ("follow" if kind == "measured" or not own_cut else "unassoc") for t in region - a0}
        z = co.get("z")
        if z:  # a redo / replay: the sets the answer decided, whatever the groups would be now
            fz = unpack_dets(z["follow"]) if z.get("follow") else np.zeros(0, np.int64)
            uz = unpack_dets(z["unassoc"]) if z.get("unassoc") else np.zeros(0, np.int64)
            dest = {}
            for t in nodes - a0:
                d = self._dets_of(t)
                if len(fz) and np.isin(d, fz).any():
                    dest[t] = "follow"
                elif len(uz) and np.isin(d, uz).any():
                    dest[t] = "unassoc"
        show = e0.evidence == eid and not z
        tset = set(T)
        tc = closure(tset)
        # the ends the statement itself names (the person's card images: a human `different` of this answer). A scaffold
        # end only places the partition; a said end can never go with what moved - the answer would contradict itself
        sc = ctx.get("scaffold") or set()
        said_t = {t for x in self._by_ev.get(eid, ()) if x not in sc and self._edges[x].kind == "different"
                  for t in (self._edges[x].ta, self._edges[x].tb)} & tset if e0.evidence == eid else set()
        groups, pending = [], []
        if show:
            # without what moved the person may fall into parts: the parts of the staying side, and the pieces that
            # hung on what moved alone (no link of their own to the staying side). The LARGEST of them all (most
            # detections) stays the person and keeps the number and name: sizes are what the person can see, which
            # images they were shown is not (owner, 2026-12-07). Every other one ends on its own by default - a part
            # of the staying side in a class of its own (its links to the moved side are withdrawn), a piece in U
            stay_nodes = nodes - a0 - set(dest)
            una0 = {t for t, d in dest.items() if d == "unassoc"}
            comp0 = {}
            for t in sorted(una0):
                if t not in comp0:
                    for x in closure({t}):
                        comp0[x] = t
            weak0 = set()  # linked to the staying side too (the cut took those links): never a piece of its own
            for u, v, e in mach:
                for x, y in ((u, v), (v, u)):
                    if x in una0 and y in stay_nodes:
                        weak0 |= {t for t in una0 if comp0.get(t) == comp0.get(x)}
            pool = stay_nodes | (una0 - weak0)
            sadj = defaultdict(list)
            for u, v, e in edges:
                if u in pool and v in pool:
                    sadj[u].append(v)
                    sadj[v].append(u)
            parts, seen_p = [], set()
            for t in sorted(pool):
                if t in seen_p:
                    continue
                part, todo = {t}, [t]
                while todo:
                    for v in sadj[todo.pop()]:
                        if v not in part:
                            part.add(v)
                            todo.append(v)
                seen_p |= part
                parts.append(part)
            tw = lambda p: sum(self._tracklets[t].n for t in p if t in tset)  # noqa: E731
            main = max(parts, key=lambda p: (sum(self._tracklets[t].n for t in p), tw(p), -min(p))) if parts else set()
            for t in main:  # a piece that hung on what moved can be the largest: it stays the person
                dest.pop(t, None)
            for k, part in enumerate(x for x in parts if x is not main and x <= stay_nodes):
                for t in part:
                    dest[t] = f"apart:{k}"
            moved_side = a0 | {t for t, d in dest.items() if not d.startswith("apart")}
            nbr = set()
            for u, v, e in mach:
                if (u in moved_side) != (v in moved_side):
                    nbr.add(v if u in moved_side else u)
            comp = {}
            for t in sorted(nodes - a0):
                if t not in comp:
                    for x in closure({t}):
                        comp[x] = t
            touching = {comp[t] for t in nbr if t in comp}
            byc = defaultdict(set)
            for t, c in comp.items():
                byc[c].add(t)
            held, linked = set(), set()
            for c in touching:
                mem = byc[c]
                if mem & set(dest):
                    continue
                (held if mem & tc else linked).update(mem - tset)
            fol = {t for t, d in dest.items() if d == "follow"}
            una = {t for t, d in dest.items() if d == "unassoc"}
            # what the minimum cut would carry along: hung on what moved alone, or linked to the rest too but more
            # weakly than to what moved (the cut took those links) - both unassigned by default (2026-11-29)
            stay_cls = nodes - a0 - set(dest)
            weak = set()
            for u, v, e in mach:
                for x, y in ((u, v), (v, u)):
                    if x in una and y in stay_cls:
                        weak |= {t for t in una if comp.get(t) == comp.get(x)}
            for reason, mem, dflt in (("measured", fol, "follow"), ("mostly_through", weak, "unassoc"),
                                      ("held", held, "stay"), ("linked", linked, "stay")):
                if mem:
                    groups.append({"key": self._others_key(mem), "reason": reason, "default": dflt,
                                   "tracklets": sorted(mem)})
            # what nothing but what moved held to the person, one group per piece, largest first: a piece hanging on
            # what moved and a part of the rest cut off by it are the same thing to the person (owner, 2026-12-07) -
            # the person decides each from what it shows, never from which images they were shown before
            only = una - weak
            oadj = defaultdict(list)
            for u, v, e in edges:
                if u in only and v in only:
                    oadj[u].append(v)
                    oadj[v].append(u)
            pieces, seen_o = [], set()
            for t in sorted(only):
                if t in seen_o:
                    continue
                piece, todo = {t}, [t]
                while todo:
                    for v in oadj[todo.pop()]:
                        if v not in piece:
                            piece.add(v)
                            todo.append(v)
                seen_o |= piece
                pieces.append((piece, None))
            apart = defaultdict(set)
            for t, d in dest.items():
                if d.startswith("apart"):
                    apart[d].add(t)
            pieces += [(mem, d) for d, mem in sorted(apart.items())]
            pieces.sort(key=lambda x: (-sum(self._tracklets[t].n for t in x[0]), min(x[0])))
            for mem, d in pieces:
                groups.append({"key": self._others_key(mem), "reason": "only_through", "default": "unassoc",
                               "tracklets": sorted(mem)} | ({"apart": d} if d else {}))
            # the measured pairs of this identity (14.1): a choice that would put two bodies one camera shows at once
            # into one class by machine links alone is not offered (the standing rule would take them apart again)
            pairs = []
            g3 = self.derived.peek("geometry") if self.separations else None
            if g3 is not None:
                from . import sametime
                pairs = [tuple(p["tracklets"]) for p in sametime.pairs_among(self, g3, sorted(nodes))]

            def apart(mem, others):
                return any((a in mem and b in others) or (b in mem and a in others) for a, b in pairs)

            for g in groups:  # what the page shows of a group: counts, time, a few images, the rows to look inside
                rs = sorted((self._tracklets[t] for t in g["tracklets"]), key=lambda r: (-r.n, r.id))
                g["dets"] = int(sum(r.n for r in rs))
                g["cameras"] = len({r.camera for r in rs})
                ts = [x for r in rs for x in (r.t0, r.t1) if x is not None]
                g["t0"], g["t1"] = (min(ts), max(ts)) if ts else (None, None)
                g["rows"] = [{"tracklet": r.id, "camera": r.camera, "t0": r.t0, "t1": r.t1, "n": r.n,
                              "det": self._middle_det(r.id)} for r in rs[:config.OTHERS_ROWS]]
                g["samples"] = [x["det"] for x in g["rows"][:config.OTHERS_SAMPLES] if x["det"] is not None]
                if g["reason"] == "held":
                    p = self._statement_path(edges, g["tracklets"], sorted(tset))
                    g["held_by"] = [s for s in (p or {}).get("links", []) if s not in ctx["own"]]
                if g["reason"] == "measured" and sep is not None:
                    on = {t for x in sep["sides"] for t in x}
                    g["measured_n"] = len(set(g["tracklets"]) & on)
                mem = set(g["tracklets"])
                cls_rest = nodes - a0 - fol - una - mem
                can_follow = any((u in mem and (v in a0 or v in fol - mem)) or (v in mem and (u in a0 or u in fol - mem))
                                 for u, v, _e in mach)
                if g.get("apart"):  # a part of the rest cut off by what moved
                    # "Still <name>": the person's OWN statement that this part and the person are one, made of the
                    # part's images shown in its box and the person's summary images shown next to the choice (at most
                    # 3, in the main part) - never the rest sample, which would tie the part to every tracklet it
                    # touches (owner, 2026-12-03); offered when both have some
                    part_seen = [int(d) for d in g["samples"]]
                    main_seen = [int(d) for d in co.get("person") or () if 0 <= int(d) < len(self._tl_of)
                                 and int(self._tl_of[d]) in main][:3]
                    g["still_seen"] = {"a": part_seen, "b": main_seen}
                    g["stay_person"] = True
                    g["still_why"] = None if part_seen and main_seen else ("part" if not part_seen else "card")
                    g["measured_apart"] = ["follow"] if apart(mem, a0 | fol) else []
                    g["said_apart"] = bool(mem & said_t)  # it holds an image the answer says is not what moved
                    g["options"] = (["follow"] if can_follow and not g["measured_apart"] and not g["said_apart"]
                                    else []) + \
                        (["stay"] if part_seen and main_seen else []) + ["unassoc"]
                    continue
                g["measured_apart"] = [o for o, side in (("follow", a0 | (fol - mem)), ("stay", cls_rest))
                                       if apart(mem, side)]
                held_on = any((u in mem and v in cls_rest) or (v in mem and u in cls_rest) for u, v, _e in mach)
                said = False
                if not held_on and g["default"] != "stay" and "stay" not in g["measured_apart"]:
                    # nothing holds them to the person but what moved: "Stay" is then the person's OWN statement that
                    # they are the person, made of the group's images shown in its box and the person's summary images
                    # shown next to the choice (at most 3, in what stays the person) - never the rest sample, which
                    # would tie the group to every tracklet it touches (owner, 2026-12-03)
                    main_seen = [int(d) for d in co.get("person") or () if 0 <= int(d) < len(self._tl_of)
                                 and int(self._tl_of[d]) in cls_rest][:3]
                    part_seen = [int(d) for d in g["samples"]]
                    said = bool(part_seen and main_seen)
                    g["still_seen"] = {"a": part_seen, "b": main_seen}
                    g["stay_said"], g["stay_person"] = said, True
                    g["still_why"] = None if said else ("part" if not part_seen else "card")
                g["options"] = [o for o, ok in (
                    ("follow", can_follow and "follow" not in g["measured_apart"]),
                    ("stay", "stay" not in g["measured_apart"] and (held_on or said)),
                    ("unassoc", True)) if ok or o == g["default"]]
            choices = co.get("choices") or {}
            if co.get("exact") and not {g["key"] for g in groups} <= set(choices):  # a group the page never showed
                raise Stale(others=sorted({g["key"] for g in groups} - set(choices)))
            for g in groups:
                c = choices.get(g["key"], g["default"])
                if c not in g["options"]:
                    raise EditError("edit.others_choice", choice=c, reason=g["reason"])
                g["choice"] = c
                if g["reason"] == "held" and c != "stay":
                    pending.append((g["key"], list(g["tracklets"]), c))
                if c == "stay" and (g.get("apart") or g.get("stay_said")):  # its own statement, after the settle
                    ctx.setdefault("still", []).append({"statement": eid, "group": g["key"], **g["still_seen"]})
                for t in g["tracklets"]:
                    if c == "stay":
                        dest.pop(t, None)
                    elif c == "unassoc" and g.get("apart"):
                        dest[t] = g["apart"]
                    else:
                        dest[t] = c
        return {"kind": kind, "a0": a0, "dest": dest, "groups": groups, "show": show, "pending": pending,
                "rest_all": sorted(tset), "label": self._identities[i].label, "selected": sorted(selected),
                "main": sorted(main) if show else None}
    def _apart_already(self, ctx, eid, fa, fb) -> None:
        """A moving statement whose two sides were ONE person when the answer began but are apart already when it
        settles (a split's leaving part whose links all hang on the part itself: the cut separated them): what hangs on
        what moved still gets the partition (docs/REDESIGN.md 15.1) - over the two persons as they are now, which held
        the one person - so it is shown and decided, never carried along silently."""
        start = {self._ident_at_start(ctx, t) for t in list(fa) + list(fb)} - {None}
        ia = {self._ident.get(t) for t in fa} - {None}
        ib = {self._ident.get(t) for t in fb} - {None}
        if len(start) != 1 or len(ia) != 1 or len(ib) != 1 or ia == ib:
            return
        e0 = next((self._edges[i] for i in self._by_ev.get(eid, ()) if self._edges[i].kind == "different"), None)
        if e0 is None:
            return
        nodes, edges = set(), []
        for x in (ia | ib):
            n, e = self._identity_graph(x)
            nodes |= n
            edges += e
        for _ in range(50):
            plan = self._others(ctx, eid, e0, next(iter(ib)), nodes, edges, sorted(fa), sorted(fb), "a", set(fa))
            if plan["kind"] != "group_held":
                break
            # a group the person sent away is held to the person by earlier answers: resolved as on the other path - the
            # statement item / chain view under the group, closing with the person's choice (never silently not applied)
            item, others = self._obstacle(ctx, plan["path"], e0)
            item["group"] = plan["group"]
            if item["kind"] == "chain" and item["links"]:
                item["links"][-1] = dict(item["links"][-1], choice=plan["choice"], relation="choice")
            else:
                item["choice"] = plan["choice"]
            give = self._resolve(ctx, item, others)
            if give is None:
                ctx["blocked"] = True
                return
            for s in give:
                self._supersede(s, eid, ctx)
            nodes, edges = set(), []
            for x in ({self._ident.get(t) for t in fa} | {self._ident.get(t) for t in fb}) - {None}:
                n, e = self._identity_graph(x)
                nodes |= n
                edges += e
        if plan["kind"] in ("held", "group_held") or not plan["withdraw"]:
            return  # nothing hangs on what moved (or a measurement holds: the ordinary path met it already)
        self._withdraw_directed(plan["withdraw"], eid)
        self._recompute({x for e in plan["withdraw"] for x in (e.ta, e.tb)}, keep=plan["keep"])

    DIRECTION = "machine:direction"

    def _withdraw_directed(self, cut, eid) -> None:
        """A moving statement's withdrawal (docs/REDESIGN.md 15.1): each machine link that crosses its partition is
        withdrawn (cut_by = the statement) and a machine `different` is put at the same two detections, owned by the
        statement (source machine:direction, never human). So no machine rule re-joins across the person's direction -
        a reconcile's rerun, a follow-up attach, the grouping - while a person's later join still overrides it (a
        machine `different` gives way to a human join), and undo takes it away with the answer."""
        for e in cut:
            self._set_active(e, False, eid)
        for a, b in sorted({(min(e.a, e.b), max(e.a, e.b)) for e in cut}):
            self._add_edge("different", a, b, self.DIRECTION, None, eid)

    def _middle_det(self, t: int) -> int | None:
        """A clear usable view near the middle of a tracklet (the cards' rule, looks._det_middle), as it is now."""
        d = np.asarray(self._dets_of(int(t)), np.int64)
        if not len(d):
            return None
        ok = (self._flags[d] & OUT) == 0
        good = ok & self._clear[d]
        pool = d[good] if good.any() else d[ok] if ok.any() else d
        return int(pool[len(pool) // 2])

    def _others_key(self, tracklets) -> str:
        """A group named by what it holds (the first detection of each tracklet): the same between a preview and its
        commit while nothing changed, never an id that an attempt makes again."""
        first = sorted(int(self._dets_of(t)[0]) for t in tracklets if len(self._dets_of(t)))
        return hashlib.sha1(",".join(map(str, first)).encode()).hexdigest()[:12]

    def _others_record(self, entries) -> dict:
        """After the statement settled: what its partition did (one entry per identity it cut inside), for the page
        (where each group really ended: with what moved, with the person, or on its own - a follower without a link to
        what moved is on its own) and for the row (durable: the decided sets as detections, packed, so a redo or
        replay withdraws the same links whatever the grouping rule says then; counts and reasons for the log).
        Mutates the entries with the outcome."""
        for o in entries:
            self._others_outcome(o)
        live = lambda t: t in self._tracklets  # noqa: E731
        fol = [t for o in entries for t in o["follow"]]
        una = [t for o in entries for t in o["unassoc"]]

        def z(ts):
            ds = [self._dets_of(t) for t in ts if live(t)]
            return pack_dets(np.concatenate(ds)) if ds else None
        return {"identities": [o["identity"] for o in entries], "kind": entries[0]["kind"],
                "withdrawn": sum(len(o["withdrawn"]) for o in entries),
                "follow_z": z(fol), "unassoc_z": z(una), "follow_n": len(fol), "unassoc_n": len(una),
                "groups": [{k: g[k] for k in ("key", "reason", "default", "choice", "dets")}
                           | {"tracklets": len(g["tracklets"])} for o in entries for g in o["groups"]]}

    def _others_outcome(self, o) -> None:
        live = lambda t: t in self._tracklets  # noqa: E731
        at = lambda ts: next((self._ident.get(t) for t in ts if live(t)), None)  # noqa: E731
        n = lambda ts: int(sum(self._tracklets[t].n for t in ts if live(t)))  # noqa: E731
        moved_id = at(o["moved"])
        w = defaultdict(int)  # the person = where most of the rest the person saw is now (the rest may fall apart)
        for t in o["rest"]:
            if live(t) and self._ident.get(t) is not None:
                w[self._ident[t]] += self._tracklets[t].n
        person_id = max(w, key=lambda x: (w[x], -x)) if w else None
        for g in o["groups"]:
            w = defaultdict(list)
            for t in g["tracklets"]:
                x = self._ident.get(t) if live(t) else None
                w["moved" if x is not None and x == moved_id else "person" if x is not None and x == person_id
                  else "alone"].append(t)
            g["outcome"] = {k: {"tracklets": len(v), "dets": n(v)} for k, v in w.items()}
            g["went"] = sorted(w["moved"])
            g["dets"] = n(g["tracklets"])
        o["withdrawn_n"] = len(o["withdrawn"])
        o["moved_dets"] = n(o["moved"])
        mem = self._members.get(person_id, ()) if person_id is not None else ()
        moved_mem = self._members.get(moved_id, ()) if moved_id is not None else ()
        o["keep"] = {"identity": person_id, "tracklets": len(mem), "dets": n(mem),
                     "larger_moved": moved_id is not None and moved_id != person_id and n(moved_mem) > n(mem)}
        if o.get("compare"):  # two shown things compared: the identity divides; the larger part keeps it (15.1)
            big = o["identity"] if o["identity"] in self._identities else person_id
            other = moved_id if moved_id != big else person_id
            bm = self._members.get(big, ()) if big is not None else ()
            om = self._members.get(other, ()) if other is not None else ()
            o["divide"] = {"keeps": {"tracklets": len(bm), "dets": n(bm)}, "new": {"tracklets": len(om), "dets": n(om)}}

    def _plan_separation(self, ident, S, T, odd=None, split=None, weights=None):
        """Minimum cut of an identity's `same` edges separating tracklets S from T. Returns (conflict, edges to cut).
        Human edges cannot be cut: a human path from S to T is a `said_same` conflict."""
        nodes, edges = self._identity_graph(ident, split)
        path = self._human_path(edges, S, T)
        if path is not None:
            return _conflict("said_same", [e.evidence for e in path], {"edges": [e.id for e in path]}), []
        return None, self._min_separation(nodes, edges, S, T, odd, weights)

    def _plan_human_same(self, tls, force):
        """A human `same` over tracklets tls (star from tls[0]). Merges the groups; every human `different` that
        then lies inside is separated by a minimum cut of machine edges, unless a path of human `same` edges joins
        its ends (conflict `said_different`). Returns (conflict, machine `same` edges to cut, machine differents)."""
        if not self._eligible(tls[0]):
            return None, [], []
        m = _Merger(self)
        merged = []
        for t in tls[1:]:
            if not self._eligible(t):
                continue
            r1, r2 = m.find(tls[0]), m.find(t)
            if r1 != r2:
                merged.append((m.members(r1), m.members(r2)))
                m.union(r1, r2)
        if not merged:
            return None, [], []
        nodes = set(m.members(m.find(tls[0])))
        edges, seen, diffs = [], set(), {}
        for t in nodes:
            for i in self._adj.get(t, ()):
                e = self._edges[i]
                if i in seen or not e.active or e.ta not in nodes or e.tb not in nodes:
                    continue
                seen.add(i)
                if e.kind == "same":
                    if e.ta != e.tb:
                        edges.append((e.ta, e.tb, e))
                else:
                    diffs[i] = e
        for t in tls[1:]:
            if t in nodes:
                v = _Edge()
                v.id, v.kind, v.source, v.score, v.evidence, v.active = None, "same", "human", None, None, 1
                edges.append((tls[0], t, v))
        cut_ids: set = set()
        cut = []

        def components():
            uf = UnionFind()
            for u, v, e in edges:
                if e.id is None or e.id not in cut_ids:
                    uf.union(u, v)
            return {x: uf.find(x) for x in nodes}

        label = components()
        for i in sorted(diffs):
            d = diffs[i]
            if d.source != "human" or label[d.ta] != label[d.tb]:
                continue  # already apart: nothing to cut, and no human path can join them
            root = label[d.ta]
            part = {x for x in nodes if label[x] == root}
            cur = [x for x in edges if x[0] in part and (x[2].id is None or x[2].id not in cut_ids)]
            path = self._human_path(cur, [d.ta], [d.tb])
            if path is not None:
                return _conflict("said_different", [d.evidence] + [e.evidence for e in path],
                                 {"different": d.id, "edges": [e.id for e in path if e.id is not None]}), [], []
            for e in self._min_separation(part, cur, [d.ta], [d.tb]):
                cut_ids.add(e.id)
                cut.append(e)
            label = components()
        if not force:
            for ta, tb in merged:
                c = self._run_checks(ta, tb, True)
                if c:
                    return c, [], []
        uf = UnionFind()
        for u, v, e in edges:
            if e.id is None or e.id not in cut_ids:
                uf.union(u, v)
        mdiffs = [d for i, d in sorted(diffs.items()) if d.source != "human" and uf.find(d.ta) == uf.find(d.tb)]
        return None, cut, mdiffs

    # ------------------------------------------------------------------ operations
    def say_same(self, a, b, author, source="human", force=False, context=None, ts=None) -> Outcome:
        """All detections of a and b show one object."""
        _check_source(source)
        with self._lock:
            da, db = self._dets_arg(a), self._dets_arg(b)
            payload = {"a": da, "b": db, "force": bool(force), "context": context}
            return self._run("same", source, author, payload, ts,
                             lambda eid: self._plan_same(eid, da, db, source, bool(force)))

    def _plan_same(self, eid, da, db, source, force):
        anchors = self._anchors(da + db)
        tls = list(anchors)
        if len(tls) < 2:
            return "noop", _empty_changes(), None, {}
        if is_human(source):
            conflict, cut, mdiffs = self._plan_human_same(tls, force)
            cut = cut + mdiffs
        else:
            conflict, cut = self._plan_merge([(tls[0], t) for t in tls[1:]], False, False)
        if conflict:
            return "conflict", _empty_changes(), conflict, {}
        for t in tls[1:]:
            self._add_edge("same", anchors[tls[0]], anchors[t], source, None, eid)
        for e in cut:
            self._set_active(e, False, eid)
        delta = self._recompute(set(tls) | {x for e in cut for x in (e.ta, e.tb)})
        return ("applied" if delta["changed"] else "noop"), self._changes(delta), None, {}

    def say_different(self, a, b, author, source="human", odd=None, context=None, ts=None) -> Outcome:
        """No detection of a shows the object of any detection of b."""
        _check_source(source)
        if odd not in (None, "a", "b"):
            raise ValueError("odd must be None, 'a' or 'b'")
        with self._lock:
            da, db = self._dets_arg(a), self._dets_arg(b)
            payload = {"a": da, "b": db, "odd": odd, "context": context}
            return self._run("different", source, author, payload, ts,
                             lambda eid: self._plan_different(eid, da, db, source, odd))

    def _plan_different(self, eid, da, db, source, odd):
        aa, ab = self._anchors(da), self._anchors(db)
        both = sorted(set(aa) & set(ab))
        if both:
            return "conflict", _empty_changes(), _conflict("same_tracklet", (), {"tracklet": both[0]}), {}
        pairs = [(x, y) for x in aa for y in ab][:config.DIFFERENT_MAX_PAIRS]
        cut = []
        ia = {t: self._ident[t] for t in aa if self._ident[t] is not None}
        ib = {t: self._ident[t] for t in ab if self._ident[t] is not None}
        for i in sorted(set(ia.values()) & set(ib.values())):
            S = [t for t, x in ia.items() if x == i]
            T = [t for t, x in ib.items() if x == i]
            conflict, c = self._plan_separation(i, S, T, odd)
            if conflict:
                return "conflict", _empty_changes(), conflict, {}
            cut += c
        for x, y in pairs:
            self._add_edge("different", aa[x], ab[y], source, None, eid)
        for e in cut:
            self._set_active(e, False, eid)
        delta = self._recompute(set(aa) | set(ab) | {x for e in cut for x in (e.ta, e.tb)})
        return ("applied" if delta["changed"] else "noop"), self._changes(delta), None, {}

    def cut(self, at, author, source="human", keep_apart=True, context=None, ts=None) -> Outcome:
        """The detections of at's tracklet from at's time on become a new tracklet (the earlier part keeps the id);
        with keep_apart the two parts are said to be different objects."""
        _check_source(source)
        with self._lock:
            at = self._dets_arg(at)[0]
            payload = {"at": at, "keep_apart": bool(keep_apart), "context": context}
            return self._run("cut", source, author, payload, ts,
                             lambda eid: self._plan_cut(eid, at, bool(keep_apart), source))

    def _plan_cut(self, eid, at, keep_apart, source):
        t = int(self._tl_of[at])
        d = self._dets_of(t)
        f_at = int(self._frame[at])
        later = self._frame[d] >= f_at
        if later.all():
            return "noop", _empty_changes(), None, {}
        earlier_d, later_d = d[~later].copy(), d[later].copy()
        prev = int(earlier_d[-1])
        cut_edges = []
        i = self._ident[t]
        new_node = ("new",)
        ok_e = int(((self._flags[earlier_d] & OUT) == 0).sum())
        ok_l = int(((self._flags[later_d] & OUT) == 0).sum())
        if keep_apart:  # a membership statement that saw both parts as one object holds them together
            for s in self._spanning_same(t, f_at):
                return "conflict", _empty_changes(), _conflict("said_same", [s], {}), {}
        if keep_apart and i is not None and ok_e and ok_l:
            def weights(x):
                return ok_l if x == new_node else ok_e if x == t else self._tracklets[x].n_ok
            conflict, cut_edges = self._plan_separation(i, [t], [new_node], None, (t, f_at, new_node), weights)
            if conflict:
                return "conflict", _empty_changes(), conflict, {}
        old_sid = self._det_identity(later_d)
        c = self._split_tracklet(t, earlier_d, later_d, eid)
        if keep_apart:
            self._add_edge("different", prev, at, source, None, eid)
        for e in cut_edges:
            self._set_active(e, False, eid)
        delta = self._recompute({t, c} | {x for e in cut_edges for x in (e.ta, e.tb)})
        changes = self._changes(delta, later_d, old_sid, cut=[(t, c)])
        return "applied", changes, None, {"boundary": {"parent": t, "child": c, "prev": prev, "at": at}}

    def _planner(self, row, force=False):
        """plan(eid) re-attempting a stored statement with its original payload."""
        p, src = row["payload"], row["source"]
        if row["kind"] == "same" and "a" in p:
            return lambda eid: self._plan_same(eid, p["a"], p["b"], src, bool(p.get("force")) or force)
        if row["kind"] == "different":
            return lambda eid: self._plan_different(eid, p["a"], p["b"], src, p.get("odd"))
        if row["kind"] == "cut":
            return lambda eid: self._plan_cut(eid, p["at"], bool(p.get("keep_apart", True)), src)
        if row["kind"] == "retract":
            target = self.evidence(p["target"])
            return lambda eid: self._plan_retract(eid, target)
        if row["kind"] == "reject":
            return lambda eid: self._plan_reject(eid, p["dets"], REJECT_BITS[p["reason"]])
        if row["kind"] == "rename":
            return lambda eid: self._plan_rename(eid, p["anchor"], p["label"])
        if row["kind"] == "unlink":
            return lambda eid: self._plan_unlink(eid, p["edges"])
        if row["kind"] == "same" and not is_human(src):
            if "edges" in p:
                lst = [(int(a), int(b), sc) for a, b, sc in p["edges"]]
                checks = bool(p.get("checks", True))
            else:  # a bulk import row: its own edges
                lst = sorted({(e.a, e.b, e.score) for e in (self._edges[i] for i in self._by_ev.get(row["id"], ()))})
                checks = False
            return lambda eid: self._plan_machine(eid, src, lst, checks, bool(p.get("no_bridge")))
        raise ValueError(f"a {row['kind']} statement cannot be re-applied")

    def retry(self, evidence_id: int, author, force=False, ts=None) -> Outcome:
        """Re-attempt a statement in `conflict` with its original payload, kind, author and time. The same evidence
        row becomes `applied` (or `noop`), or stays `conflict` with the conflict refreshed; the retry is recorded in
        its result under `retries` (with `ts`, default now). force: a human `same` despite a geometric conflict."""
        with self._lock:
            row = self.evidence(evidence_id)
            if row is None:
                raise KeyError(evidence_id)
            if row["status"] != "conflict":
                raise ValueError(f"evidence {evidence_id} is {row['status']}, not in conflict")
            plan = self._planner(row, force)
            info = {"ts": ts or _now(), "author": author, "force": bool(force)}
            return self._run(row["kind"], row["source"], row["author"], row["payload"], row["ts"], plan,
                             existing=row, retry=info)

    def conflicts(self) -> list[dict]:
        """Statements in `conflict`, newest first."""
        with self._lock:
            rows = self._conn.execute("SELECT * FROM evidence WHERE status='conflict' ORDER BY id DESC").fetchall()
        return [self._row_to_evidence(r) for r in rows]

    def _payload_dets(self, row) -> list[int]:
        """The detections a stored statement is about (a retract: those of the statement it withdraws)."""
        p = row["payload"] or {}
        if row["kind"] == "retract":
            target = self.evidence(p.get("target"))
            return self._payload_dets(target) if target and target["kind"] != "retract" else []
        out = statement_dets(p).tolist() if p.get("dets_z") else list(p.get("dets") or [])
        out += list(p.get("seen") or [])
        for k in ("a", "b"):  # old say_same/say_different: lists of dets; a membership statement: sides
            v = p.get(k)
            out += list(v.get("seen") or []) if isinstance(v, dict) else list(v or [])
        out += [x for pair in (p.get("anchors") or []) for x in pair]
        out += [x for e in (p.get("edges") or []) if isinstance(e, (list, tuple)) for x in e[:2]]
        for k in ("at", "anchor"):
            v = p.get(k)
            if isinstance(v, list):
                out += v
            elif v is not None:
                out.append(v)
        return [int(d) for d in out]

    def _retry_freed(self, eid, kind, payload, changes) -> None:
        """After statement `eid` applied: retry, oldest first and in the same transaction, every statement in conflict
        it could have freed - its detections lie in a tracklet or identity `changes` touched (or, after a retract, its
        conflict named the withdrawn statement). Repeats while retries apply; each statement is attempted again only
        after something else applied. Results in changes['retried']; the effect of those that applied is merged."""
        named = {payload.get("target")} if kind == "retract" else set()
        version, attempted, last = 0, {}, {}
        while True:
            progress = False
            rows = self._conn.execute("SELECT * FROM evidence WHERE status='conflict' AND id<>? ORDER BY id",
                                      (eid,)).fetchall()
            ids = set(changes["identities"])
            tls = {int(t) for pair in changes["cut"] for t in pair} | set(changes["detached"])
            for r in rows:
                row = self._row_to_evidence(r)
                if attempted.get(row["id"]) == version:
                    continue
                c = (row["result"] or {}).get("conflict") or {}
                said = set(c.get("evidence", []))
                if said & named:
                    pass
                elif c.get("kind") in ("said_same", "said_different"):  # held by human edges: one must have gone
                    if not any(not e.active or e.ta in tls or e.tb in tls
                               for ev in said for e in (self._edges[i] for i in self._by_ev.get(ev, ()))):
                        continue
                else:  # same_tracklet or geometric: its tracklets were cut or its identities changed
                    dets = self._payload_dets(row)
                    cur = {int(t) for t in self._tl_of[np.asarray(dets, np.int64)]} - {-1} if dets else set()
                    if not (cur & tls or (c.get("kind") != "same_tracklet"
                                          and {self._ident.get(t) for t in cur} & ids)):
                        continue
                attempted[row["id"]] = version
                status, ch, conflict, extra = self._planner(row)(row["id"])
                info = {"ts": self._op_ts, "author": None, "force": False, "after": eid}
                if kind == "retract":
                    info["after_retract"] = eid
                self._finish_row(row["id"], status, ch, conflict, extra, row, info)
                last[row["id"]] = status
                if status != "conflict":
                    if row["kind"] == "retract":
                        named.add(row["payload"].get("target"))
                    _merge_changes(changes, ch)
                    version += 1
                    progress = True
                    break  # the touched sets grew: rescan from the oldest
            if not progress:
                break
        changes["retried"] = changes.get("retried", []) + [[i, st] for i, st in sorted(last.items())]

    def _split_tracklet(self, t, earlier_d, later_d, by=None) -> int:
        c = self._next_tracklet
        self._next_tracklet += 1
        self._set_meta("next_tracklet", self._next_tracklet)
        p = self._tracklets[t]
        if self._j is not None:
            self._j.arr(self._tl_of, later_d)
            for d, k in ((self._override, t), (self._override, c), (self._tracklets, c), (self._ident, c),
                         (self._members, p.identity), (self._adj, t), (self._adj, c)):
                self._j.key(d, k)
            for eid in self._adj.get(t, ()):
                self._j.obj(self._edges[eid])
        self._tl_of[later_d] = c
        self._dirty.add("tracklet_of")
        self._override[t], self._override[c] = earlier_d, later_d
        r = _Tracklet()
        r.id, r.camera, r.origin, r.identity = c, p.camera, f"cut:{t}", p.identity
        self._tracklets[c] = r
        self._ident[c] = p.identity
        if p.identity is not None:
            self._members[p.identity].add(c)
        self._refresh_tracklet(t)
        self._refresh_tracklet(c)
        moved = []
        for eid in sorted(self._adj.get(t, ())):
            e = self._edges[eid]
            if e.ta == t and self._tl_of[e.a] == c:
                e.ta = c
            if e.tb == t and self._tl_of[e.b] == c:
                e.tb = c
            if t not in (e.ta, e.tb):
                self._adj[t].discard(eid)
            if c in (e.ta, e.tb):
                self._adj[c].add(eid)
                moved.append((e.ta, e.tb, eid))
        self._conn.executemany("UPDATE edges SET ta=?, tb=? WHERE id=?", moved)
        self._follow_seen(t, c, by)
        return c

    def _follow_seen(self, t, c, by=None) -> list:
        """After tracklet t was cut into t and c: every membership statement in force that saw detections there
        speaks for each part by the images it saw in THAT part (_voice): a 'same' statement gets an edge that links
        the part it no longer reached, a 'different' one gets the pairs it lacks (edges owned by that statement); a
        part where every image it saw is flagged out gets none. Returns the edges added (also listed in
        self._followed while an operation runs)."""
        _seeds, added = self._voice(self._stmts_on((t, c)), by)
        if added and getattr(self, "_followed", None) is not None:
            self._followed.extend(e.id for e in added)
        return added

    def _stmts_on(self, tracklets) -> set:
        """The membership statements in force that saw a detection of one of these tracklets (whether or not they
        have a link there now: one that is silent about a part a cut made has none)."""
        tls = np.fromiter((int(t) for t in tracklets), np.int64)
        if not len(tls) or not self._member_st:
            return set()
        ids = list(self._member_st)
        seen = [np.r_[self._member_st[s][1], self._member_st[s][2]] for s in ids]
        owner = np.repeat(np.asarray(ids, np.int64), [len(x) for x in seen])
        return set(owner[np.isin(self._tl_of[np.concatenate(seen)], tls)].tolist())

    def _voice(self, stmts, by, ctx=None) -> tuple:
        """THE rule of where a membership statement speaks (docs/REDESIGN.md 12.12), applied to these statements.

        A person's 'same' / 'different' is a statement about the images they saw. It speaks for a tracklet through
        the images it saw there that no verdict flags out (SILENT: not a person, two people in one pose, unusable);
        a tracklet where EVERY image it saw is flagged out is one it says nothing about - what the person looked at
        there is not a person, so it tells nothing of who the rest of that tracklet is. So, for a statement in force:
        its human links are ON exactly between the tracklets it speaks for - 'different': every pair (side a, side
        b); 'same': the tracklets it speaks for are connected by its own links (a star whose centre fell silent is
        re-linked among the others) - and OFF at a tracklet it is silent about (cut_by = the statement that made the
        change: a verdict, a cut, an undo). The statement itself is untouched (status, payload): it speaks again the
        moment an image it saw there is unflagged (the verdict undone, or said Fine), and every caller that changes
        flags, tracklet membership or the statements in force calls this - one rule, never a second copy.

        Returns (tracklets whose links changed, edges added). With ctx, the statements that fell silent somewhere are
        noted in ctx['silent'] = [{evidence, tracklets}] (the preview tells the person; nothing is asked)."""
        seeds, added = set(), []
        tl_of, flags = self._tl_of, self._flags

        def side(seen):
            first, speak = {}, {}
            for d in seen.tolist():
                t = int(tl_of[d])
                if t < 0:
                    continue
                first.setdefault(t, int(d))
                if not (flags[d] & SILENT):
                    speak.setdefault(t, int(d))
            return first, speak

        def off(e, s):
            self._set_active(e, False, by)
            seeds.update((e.ta, e.tb))
            if ctx is not None and ctx["mode"] != "undo" and s not in ctx["own"]:
                quiet.update(t for t in (e.ta, e.tb) if t not in spoken)

        def on(e):
            self._set_active(e, True, None)
            seeds.update((e.ta, e.tb))

        for s in sorted(x for x in stmts if x in self._member_st):
            rel, sa, sb = self._member_st[s]
            own = sorted((self._edges[i] for i in self._by_ev.get(s, ()) if self._edges[i].source == "human"),
                         key=lambda e: e.id)
            quiet: set = set()
            if rel == "same":
                _first, speak = side(np.r_[sa, sb])
                spoken = set(speak)
                uf = UnionFind()
                want = lambda e: e.ta != e.tb and e.ta in speak and e.tb in speak  # noqa: E731
                for e in own:
                    if e.active and want(e):
                        uf.union(e.ta, e.tb)
                    elif e.active:
                        off(e, s)
                for e in own:  # a link that was off comes back where the statement speaks again and lacks it
                    if not e.active and want(e) and uf.find(e.ta) != uf.find(e.tb):
                        on(e)
                        uf.union(e.ta, e.tb)
                tls = list(speak)
                for x in tls[1:]:
                    if uf.find(x) != uf.find(tls[0]):
                        added.append(self._add_edge("same", speak[tls[0]], speak[x], "human", None, s))
                        uf.union(tls[0], x)
            else:
                _fa, a = side(sa)
                _fb, b = side(sb)
                spoken = set(a) | set(b)
                have = set()
                pair = lambda x, y: (min(x, y), max(x, y))  # noqa: E731
                want = lambda e: e.ta != e.tb and ((e.ta in a and e.tb in b)  # noqa: E731
                                                   or (e.ta in b and e.tb in a))
                for e in own:
                    if e.active and want(e):
                        have.add(pair(e.ta, e.tb))
                    elif e.active:
                        off(e, s)
                for e in own:
                    if not e.active and want(e) and pair(e.ta, e.tb) not in have:
                        on(e)
                        have.add(pair(e.ta, e.tb))
                for x, dx in a.items():
                    for y, dy in b.items():
                        if x != y and pair(x, y) not in have:
                            added.append(self._add_edge("different", dx, dy, "human", None, s))
                            have.add(pair(x, y))
            if quiet:
                ctx.setdefault("silent", []).append({"evidence": int(s), "tracklets": sorted(quiet)})
        seeds.update(x for e in added for x in (e.ta, e.tb))
        return seeds, added

    def _rejoin(self, p, c) -> tuple:
        """Undo a cut: tracklet c (right after p) becomes part of p again. Returns (c's identity, its detections
        in that identity)."""
        dp, dc = self._dets_of(p).copy(), self._dets_of(c).copy()
        oc = self._ident.get(c)
        w = self._tracklets[c].n_ok
        if self._j is not None:
            self._j.arr(self._tl_of, dc)
            for d, k in ((self._members, oc), (self._override, p), (self._override, c), (self._seg, c),
                         (self._adj, c), (self._adj, p), (self._tracklets, c), (self._ident, c)):
                self._j.key(d, k)
            for eid in self._adj.get(c, ()):
                self._j.obj(self._edges[eid])
        if oc is not None:
            self._members[oc].discard(c)
        self._tl_of[dc] = p
        self._dirty.add("tracklet_of")
        self._override[p] = np.concatenate([dp, dc])
        self._override.pop(c, None)
        self._seg.pop(c, None)
        moved = []
        for eid in sorted(self._adj.pop(c, ())):
            e = self._edges[eid]
            if e.ta == c:
                e.ta = p
            if e.tb == c:
                e.tb = p
            self._adj[p].add(eid)
            moved.append((e.ta, e.tb, eid))
        self._conn.executemany("UPDATE edges SET ta=?, tb=? WHERE id=?", moved)
        del self._tracklets[c]
        del self._ident[c]
        self._conn.execute("DELETE FROM tracklets WHERE id=?", (c,))
        self._refresh_tracklet(p)
        return oc, w

    def reject(self, dets=None, tracklet=None, *, reason, author, source="human", context=None, ts=None) -> Outcome:
        """Flag detections (or a whole tracklet): reason 'not_object' | 'mixed' | 'bad_pose' | 'unusable'; a machine
        source may also give 'outside' (``MACHINE_REASONS``: the detections are marked outside, see ``HIDDEN``)."""
        _check_source(source)
        allowed = REASONS if is_human(source) else REJECT_BITS
        if reason not in allowed:
            raise ValueError(f"reason must be one of {sorted(allowed)}")
        if (dets is None) == (tracklet is None):
            raise ValueError("give dets or tracklet")
        bit = REJECT_BITS[reason]
        with self._lock:
            if tracklet is not None:
                d = np.array(self._dets_of(int(tracklet)), np.int64)
                if len(d) == 0:
                    raise ValueError("empty tracklet")
            else:
                d = np.asarray(self._dets_arg(dets, tracked=False), np.int64)
            d = np.unique(d)
            payload = {"dets": d.tolist(), "tracklet": None if tracklet is None else int(tracklet),
                       "reason": reason, "context": context}
            return self._run("reject", source, author, payload, ts, lambda eid: self._plan_reject(eid, d, bit))

    def _fold_flags(self, d, exclude=()) -> np.ndarray:
        """Flags of detections d: their RETIRED bit and the fold of the verdicts in force, in evidence order (an old
        `reject` adds its bit; a `verdict` replaces what earlier statements said about the detection)."""
        d = np.asarray(d, np.int64)
        v = np.zeros(len(d), np.uint8)
        if len(d):
            lo, hi = int(d.min()), int(d.max())
            for eid in sorted(self._rejects):
                if eid in exclude:
                    continue
                od, bit, excl = self._rejects[eid]
                if not len(od) or int(od.max()) < lo or int(od.min()) > hi:
                    continue
                hit = np.isin(d, od)
                if hit.any():
                    v[hit] = np.uint8(bit) if excl else (v[hit] | np.uint8(bit))
        return (self._flags[d] & np.uint8(RETIRED)) | v

    def _plan_reject(self, eid, d, bit):
        d = np.asarray(d, np.int64)
        self._rejects[eid] = (d, bit, False)
        new = self._fold_flags(d)
        ch = new != self._flags[d]
        if not ch.any():
            return "noop", _empty_changes(), None, {}
        special = d[ch]
        old_sid = self._det_identity(special)
        self._ja(self._flags, special)
        self._flags[special] = new[ch]
        self._dirty.add("flags")
        tls = np.unique(self._tl_of[special])
        tls = tls[tls >= 0].tolist()
        for t in tls:
            self._refresh_tracklet(t)
        seeds, _added = self._voice(self._stmts_on(tls), eid)
        delta = self._recompute(set(tls) | seeds)
        return "applied", self._changes(delta, special, old_sid), None, {}

    def add_machine_edges(self, rule: str, edges, ts=None, author="machine", checks=True, context=None,
                          no_bridge=None, follows=None) -> Outcome:
        """Commit machine `same` edges (a, b, score); each merge runs the checks (the registered geometric ones only
        with checks=True; active `different` edges always block); conflicting edges are skipped and returned in
        changes['skipped']. A human statement is never overridden (its edges block; the proposal is dropped).

        no_bridge (default: True for rule 'attach'): `a` is the detection of the group being attached, `b` one of
        the identity it goes to. When the edges would attach one group (the identity of `a` before this commit) to
        two or more different identities, none of that group's edges is applied (skipped with kind 'bridge'): an
        attach never merges two existing identities as a side effect.

        follows: the answer id this commit is the FOLLOW-UP of (column ``follows``; also taken from
        ``context['cause']``): ``undo(answer)`` withdraws it in the same transaction."""
        source = f"machine:{rule}"
        _check_source(source)
        no_bridge = (rule == "attach") if no_bridge is None else bool(no_bridge)
        if follows is None and isinstance(context, dict) and context.get("cause") is not None:
            follows = context["cause"]
        with self._lock:
            if follows is not None:
                follows = int(follows)
                row = self._conn.execute("SELECT answer FROM evidence WHERE id=?", (follows,)).fetchone()
                if row is None or row[0] is None:
                    raise EditError("edit.unknown_answer", answer=follows)
                follows = int(row[0])  # any statement of the answer names the answer
            lst = [(int(a), int(b), None if s is None else float(s)) for a, b, s in edges]
            if lst:
                self._dets_arg([x for a, b, _ in lst for x in (a, b)], tracked=False)
            payload = {"rule": rule, "edges": [list(e) for e in lst], "checks": bool(checks), "context": context,
                       "no_bridge": no_bridge, "follows": follows}

            def plan(eid):
                if follows is None:
                    return self._plan_machine(eid, source, lst, bool(checks), no_bridge)
                self._conn.execute("UPDATE evidence SET follows=? WHERE id=?", (follows, eid))
                labels = self._label_groups({int(self._tl_of[x]) for e in lst for x in e[:2] if x < self.n_det})
                status, ch, conflict, extra = self._plan_machine(eid, source, lst, bool(checks), no_bridge)
                return status, ch, conflict, dict(extra, labels=labels) if labels else extra
            return self._run("same", source, author, payload, ts, plan, retry_held=follows is None)

    def _group_key(self, t):
        i = self._ident.get(t)
        return ("i", i) if i is not None else ("t", t)

    def _plan_machine(self, eid, source, lst, checks, no_bridge=False):
        m = _Merger(self)
        skipped, added, seeds = [], [], set()
        bridging = set()
        if no_bridge:
            targets = defaultdict(set)
            for a, b, s in lst:
                if max(a, b) < self.n_det and self._tl_of[a] >= 0 and self._tl_of[b] >= 0:
                    ga, gb = self._group_key(int(self._tl_of[a])), self._group_key(int(self._tl_of[b]))
                    if ga != gb:
                        targets[ga].add(gb)
            bridging = {g for g, ts_ in targets.items() if len(ts_) > 1}
        for a, b, s in lst:
            if bridging and max(a, b) < self.n_det and self._tl_of[a] >= 0 \
                    and self._group_key(int(self._tl_of[a])) in bridging:
                skipped.append([a, b, s, "bridge"])
                continue
            if max(a, b) >= self.n_det:
                skipped.append([a, b, s, "invalid"])
                continue
            ta, tb = int(self._tl_of[a]), int(self._tl_of[b])
            if ta < 0 or tb < 0 or ta == tb:
                skipped.append([a, b, s, "invalid"])
                continue
            conflict, _ = self._plan_merge([(ta, tb)], False, False, m, geometric=checks)
            if conflict:
                skipped.append([a, b, s, conflict["kind"]])
                continue
            added.append((a, b, s))
            seeds |= {ta, tb}
        for a, b, s in added:
            self._add_edge("same", a, b, source, s, eid)
        delta = self._recompute(seeds)
        changes = self._changes(delta)
        changes["skipped"] = skipped
        return ("applied" if delta["changed"] else "noop"), changes, None, {}

    def retract_edges(self, edge_ids, author, source="human", context=None, ts=None) -> Outcome:
        """Deactivate single MACHINE edges as one logged, retractable statement (kind ``unlink``; its retract
        re-activates them where no active `different` forbids). Human edges go only by retracting their statement."""
        _check_source(source)
        with self._lock:
            ids = sorted({int(i) for i in edge_ids})
            for i in ids:
                e = self._edges.get(i)
                if e is None:
                    raise KeyError(i)
                if e.source == "human":
                    raise ValueError(f"edge {i} is human: retract its statement ({e.evidence}) instead")
            payload = {"edges": ids, "anchors": [[self._edges[i].a, self._edges[i].b] for i in ids],
                       "context": context}
            return self._run("unlink", source, author, payload, ts, lambda eid: self._plan_unlink(eid, ids))

    def narrow_split_statements(self, author, context=None, ts=None, dry_run=False):
        """Owner's decision 2026-12-03: a split states things about the tracklet it splits only. Splits made before
        it also compared their parts with the rest of the person on the screen (up to 80 images of other tracklets).
        This narrows those statements as the rule would have made them, as ONE logged machine statement (kind
        ``narrow``, source ``machine:narrow_split``; not retractable): in each human split answer, a membership
        statement whose two sides were one person loses the images outside the split tracklet (its parts as they are
        now); its links to other tracklets are removed; one left with nothing on a side is retracted. The rows keep
        what they said before in ``payload.narrowed.b_before``. Statements to another person (the destination as
        shown) are untouched. Idempotent: a second run finds nothing. ``dry_run``: nothing is written; returns the
        report (each statement, and where each split tracklet's parts would end: same person or apart)."""
        with self._lock:
            if not dry_run:
                return self._run("narrow", "machine:narrow_split", author, {"context": context}, ts,
                                 self._plan_narrow)
            try:
                self._run("narrow", "machine:narrow_split", author, {"context": context}, ts,
                          lambda eid: self._plan_narrow(eid, dry=True))
            except _DryRun as x:
                return x.report
            raise RuntimeError("dry run did not stop")

    def silent_answers(self, author, context=None, ts=None, dry_run=False):
        """Owner's decision 2026-12-12: an answer speaks for a tracklet through the images it saw there that no
        verdict flags out (_voice). Verdicts given before that rule left links of answers on at tracklets where every
        image the answer saw is flagged. This applies the rule to every membership statement in force, as ONE logged
        machine statement (kind ``voice``, source ``machine:silent_answers``; not retractable). Nothing a person said
        is changed: the statements stay in force and speak again when an image is unflagged. It refuses (nothing
        written) if applying the rule would put a 'different' inside a person: a person decides that, not this.
        Idempotent. ``dry_run``: nothing is written; returns the report."""
        with self._lock:
            if not dry_run:
                return self._run("voice", "machine:silent_answers", author, {"context": context}, ts,
                                 self._plan_voice)
            try:
                self._run("voice", "machine:silent_answers", author, {"context": context}, ts,
                          lambda eid: self._plan_voice(eid, dry=True))
            except _DryRun as x:
                return x.report
            raise RuntimeError("dry run did not stop")

    def _plan_voice(self, eid, dry=False):
        was = {e.id: e.active for e in self._edges.values() if e.evidence in self._member_st}
        where = {t: self._ident.get(t) for t in self._tracklets}
        seeds, added = self._voice(set(self._member_st), eid)
        report: dict = {}
        for i, a in sorted(was.items()):
            e = self._edges[i]
            if bool(a) != bool(e.active):
                r = report.setdefault(e.evidence, {"statement": int(e.evidence), "relation": e.kind,
                                                   "off": [], "on": [], "added": []})
                r["on" if e.active else "off"].append([e.id, e.ta, e.tb])
        for e in added:
            r = report.setdefault(e.evidence, {"statement": int(e.evidence), "relation": e.kind,
                                               "off": [], "on": [], "added": []})
            r["added"].append([e.id, e.ta, e.tb])
        out = [report[k] for k in sorted(report)]
        if not out:
            if dry:
                raise _DryRun({"statements": [], "moved": [], "contradictions": []})
            return "noop", _empty_changes(), None, {"statements": []}
        delta = self._recompute({t for t in seeds if t in self._tracklets})
        viol = self._violations(set(delta["touched"]) | {self._ident.get(t) for t in seeds})
        moved = sorted([t, where[t], self._ident.get(t)] for t in where
                       if t in self._tracklets and self._ident.get(t) != where[t])
        contra = [{"edge": e.id, "statement": e.evidence, "identity": self._ident.get(e.ta)} for e in viol]
        if dry:
            raise _DryRun({"statements": out, "moved": moved, "contradictions": contra})
        if contra:
            raise ValueError(f"applying the rule would contradict answers: {contra[:10]}")
        return "applied", self._changes(delta), None, {"statements": out, "moved": moved}

    def _split_families(self) -> dict:
        """answer id -> the tracklets the answer's cuts made of its split tracklets (as they are now)."""
        origin = {int(t): o for t, o in self._conn.execute("SELECT id, origin FROM tracklets")}
        kids = defaultdict(set)
        for t, o in origin.items():
            if isinstance(o, str) and o.startswith("cut:"):
                kids[int(o[4:])].add(t)
        out: dict = {}
        for ans, payload in self._conn.execute(
                "SELECT answer, payload FROM evidence WHERE kind='tracklet_cut' AND source='human' "
                "AND status IN ('applied','noop') AND answer IS NOT NULL"):
            fam, todo = set(), [int(json.loads(payload)["tracklet"])]
            while todo:
                t = todo.pop()
                if t not in fam:
                    fam.add(t)
                    todo += sorted(kids.get(t, ()))
            out.setdefault(int(ans), set()).update(fam)
        return out

    def _plan_narrow(self, eid, dry=False):
        fams = self._split_families()
        seeds, narrowed = set(), []
        def where() -> dict:
            out = {}
            for an, f in fams.items():
                out[an] = {}
                for t in sorted(f):
                    if t in self._tracklets:
                        i = self._ident.get(t)
                        out[an][t] = (i, len(self._members.get(i, ())) if i is not None else 0)
            return out

        before = where() if dry else None
        for ans, fam in sorted(fams.items()):
            rows = self._conn.execute(
                "SELECT id, status, payload FROM evidence WHERE kind='member' AND answer=? "
                "AND status IN ('applied','noop','superseded') ORDER BY id", (ans,)).fetchall()
            for sid, status, raw in rows:
                p = json.loads(raw)
                a, b = p.get("a") or {}, p.get("b") or {}
                if a.get("identity") is None or a.get("identity") != b.get("identity") or p.get("narrowed"):
                    continue  # to another person (the destination as shown), or narrowed already
                inside = lambda d: int(self._tl_of[d]) in fam  # noqa: E731
                if not all(inside(d) for d in a.get("seen") or ()):
                    continue
                b_new = [int(d) for d in b.get("seen") or () if inside(d)]
                if len(b_new) == len(b.get("seen") or ()):
                    continue
                for i in list(self._by_ev.get(sid, ())):
                    e = self._edges[i]
                    if not (inside(e.a) and inside(e.b)):
                        seeds |= {e.ta, e.tb}
                        self._drop_edge(e)
                b_before = dict(b)
                tls = sorted({int(self._tl_of[d]) for d in b_new})
                nb = dict(b, seen=b_new, tracklets=tls)
                act = dict(p.get("action") or {})
                if isinstance(act.get("b"), dict):
                    act["b"] = dict(act["b"], seen=b_new, tracklets=tls)
                p.update(b=nb, action=act, narrowed={"by": eid, "b_before": b_before})
                gone = not b_new
                if gone:
                    self._conn.execute("UPDATE evidence SET payload=?, status='retracted', superseded_by=NULL "
                                       "WHERE id=?", (json.dumps(p), sid))
                else:
                    self._conn.execute("UPDATE evidence SET payload=? WHERE id=?", (json.dumps(p), sid))
                if sid in self._member_st:
                    self._jk(self._member_st, sid)
                    if gone:
                        self._member_st.pop(sid)
                    else:
                        rel, sa, _sb = self._member_st[sid]
                        self._member_st[sid] = (rel, sa, np.asarray(b_new, np.int64))
                narrowed.append({"statement": sid, "answer": ans, "relation": p.get("relation"), "was": status,
                                 "retracted": gone, "images_before": len(b_before.get("seen") or ()),
                                 "images_after": len(b_new)})
        if not narrowed:
            if dry:
                raise _DryRun({"narrowed": [], "tracklets": {}})
            return "noop", _empty_changes(), None, {"narrowed": []}
        delta = self._recompute(seeds)
        if dry:
            after, out = where(), {}
            for an in sorted({n["answer"] for n in narrowed}):
                out[an] = {}
                for t, (i0, _n0) in before.get(an, {}).items():
                    i1, n1 = after.get(an, {}).get(t, (None, 0))
                    out[an][t] = {"identity_before": i0, "identity_after": i1, "tracklets_with_it_after": n1}
            raise _DryRun({"narrowed": narrowed, "tracklets": out})
        return "applied", self._changes(delta), None, {"narrowed": narrowed}

    def _plan_unlink(self, eid, ids):
        es = [self._edges[i] for i in ids if i in self._edges and self._edges[i].active]
        if not es:
            return "noop", _empty_changes(), None, {"deactivated": []}
        for e in es:
            self._set_active(e, False, eid)
        delta = self._recompute({x for e in es for x in (e.ta, e.tb)})
        return ("applied" if delta["changed"] else "noop"), self._changes(delta), None, \
            {"deactivated": [e.id for e in es]}

    # ------------------------------------------------------------------ the detection table
    def _history_path(self, eid) -> Path:
        return self.ws.arrays / "history" / f"detections_{eid}.npz"

    def _reindex(self) -> None:
        order, ids, starts, counts = _segments(self._tl_of, self._frame, self._idx)
        self._order = order
        self._seg = dict(zip(ids.tolist(), zip(starts.tolist(), counts.tolist())))
        self._override = {}
        self._key_sorted = None

    def _touched(self, dets: np.ndarray) -> tuple[list, dict]:
        """(camera names, {camera: [first frame, last frame]}) of some detections."""
        cams, frames = [], {}
        if len(dets):
            c, f = self._cam[dets], self._frame[dets]
            for ci in np.unique(c).tolist():
                ff = f[c == ci]
                cams.append(self.cameras[ci])
                frames[self.cameras[ci]] = [int(ff.min()), int(ff.max())]
        return cams, frames

    def change_detections(self, update=None, retire=None, append=None, tracklet_of_new=None, new_tracklets=None,
                          source_update=None, author="machine", source="machine:detections", context=None,
                          ts=None) -> Outcome:
        """Change the detection table in one atomic, crash-safe statement (evidence kind ``detections``).

        update: {'ids': det ids, and any of 'idx', 'gen', 't', 'clear', 'kept', 'store': new values}; retire: det ids
        flagged RETIRED; append: columns of new detections {'cam', 'frame', 'idx', 't'; 'gen' (0), 'clear' (False),
        'kept' (True), 'store' (0)} - they get ids n_det, n_det+1, ...; tracklet_of_new: tracklet of each appended
        detection (-1 none; an existing tracklet of its camera, or a new id >= meta next_tracklet named in
        new_tracklets = {id: origin}); source_update: top-level keys replaced in source.json (written with the arrays).
        det.npz, tracklet_of, flags and source.json are staged with the arrays generation (roll-forward at open).
        changes['detections'] tells subscribers what to drop (see the module docstring). A retract restores the
        previous table while no later statement uses the appended detections and no later change was made."""
        _check_source(source)
        with self._lock:
            n0 = self.n_det
            upd = dict(update or {})
            uids = np.asarray(upd.pop("ids", []), np.int64).ravel()
            ucols = {}
            for k, v in upd.items():
                if k not in ("idx", "gen", "t", "clear", "kept", "store"):
                    raise ValueError(f"update cannot change {k!r}")
                v = np.asarray(v).ravel()
                if v.shape != uids.shape:
                    raise ValueError(f"update[{k!r}] has {len(v)} values for {len(uids)} ids")
                ucols[k] = v.astype(DET_COLUMNS[k])
            if len(uids) and (uids.min() < 0 or uids.max() >= n0 or len(np.unique(uids)) != len(uids)):
                raise ValueError("update ids must be distinct existing detections")
            rids = np.unique(np.asarray(retire if retire is not None else [], np.int64).ravel())
            if len(rids) and (rids.min() < 0 or rids.max() >= n0):
                raise ValueError("retire: unknown detection")
            app = dict(append or {})
            m = len(np.asarray(app.get("cam", [])))
            acols = {}
            if m:
                for k, dt in DET_COLUMNS.items():
                    if k in app:
                        v = np.asarray(app[k]).ravel()
                    elif k in ("cam", "frame", "idx", "t"):
                        raise ValueError(f"append[{k!r}] is required")
                    else:
                        v = np.full(m, {"gen": 0, "clear": False, "kept": True, "store": STORE_SHARED}[k])
                    if len(v) != m:
                        raise ValueError(f"append[{k!r}] has {len(v)} values, expected {m}")
                    acols[k] = v.astype(dt)
                if acols["cam"].min() < 0 or acols["cam"].max() >= len(self.cameras):
                    raise ValueError("append: camera out of range")
            tl_new = np.full(m, -1, np.int64) if tracklet_of_new is None else np.asarray(tracklet_of_new,
                                                                                          np.int64).ravel()
            if len(tl_new) != m:
                raise ValueError("tracklet_of_new must give one tracklet per appended detection")
            made = {int(k): str(v) for k, v in (new_tracklets or {}).items()}
            for t in made:
                if t in self._tracklets or t < self._next_tracklet:
                    raise ValueError(f"new tracklet {t} must be a new id >= {self._next_tracklet}")
            for t in np.unique(tl_new[tl_new >= 0]).tolist():
                cams = np.unique(acols["cam"][tl_new == t])
                if t in made:
                    if len(cams) != 1:
                        raise ValueError(f"new tracklet {t} would hold detections of several cameras")
                elif t in self._tracklets:
                    if [self.cameras[c] for c in cams.tolist()] != [self._tracklets[t].camera]:
                        raise ValueError(f"tracklet {t} is of camera {self._tracklets[t].camera}")
                else:
                    raise ValueError(f"tracklet {t} does not exist and is not in new_tracklets")
            # keys stay unique; the two stores keep to their idx ranges
            idx = np.concatenate([self._idx, acols["idx"]]) if m else self._idx.copy()
            store = np.concatenate([self._store, acols["store"]]) if m else self._store.copy()
            if "idx" in ucols:
                idx[uids] = ucols["idx"]
            if "store" in ucols:
                store[uids] = ucols["store"]
            changed = np.r_[uids, np.arange(n0, n0 + m)]
            base = config.RECOVER_IDX_BASE
            bad = (store[changed] == STORE_SHARED) & (idx[changed] >= base) | \
                (store[changed] == STORE_RECOVERED) & (idx[changed] < base)
            if bad.any() or (idx[changed] < 0).any():
                raise ValueError(f"idx must be < {base} in the shared stores and >= {base} in the recovered store")
            cam = np.concatenate([self._cam, acols["cam"]]) if m else self._cam
            frame = np.concatenate([self._frame, acols["frame"]]) if m else self._frame
            if m and (frame[n0:].min() < 0 or frame[n0:].max() >= 2 ** 24):
                raise ValueError("frame out of range")
            if len(changed):  # a key is unique within its store and generation (retired ones keep older rows)
                gen = np.concatenate([self._detgen, acols["gen"]]) if m else self._detgen.copy()
                if "gen" in ucols:
                    gen[uids] = ucols["gen"]
                keys = self._det_keys(cam, frame, idx)
                gs = gen.astype(np.int64) * 2 + store
                o = np.lexsort((gs, keys))
                ks, gg = keys[o], gs[o]
                if ((ks[1:] == ks[:-1]) & (gg[1:] == gg[:-1])).any():
                    raise ValueError("two detections would share a (camera, frame, idx) key in one store")
            text = None
            if source_update:
                src = self.ws.source()
                src.update(source_update)
                text = json.dumps(canonicalize(src), indent=2, sort_keys=True)
            payload = {"updated": int(len(uids)), "retired": int(len(rids)), "appended": int(m), "n_before": int(n0),
                       "new_tracklets": sorted(made), "source_keys": sorted(source_update or {}), "context": context}
            return self._run("detections", source, author, payload, ts,
                             lambda eid: self._plan_detections(eid, uids, ucols, rids, acols, m, tl_new, made, text))

    def _plan_detections(self, eid, uids, ucols, rids, acols, m, tl_new, made, text):
        n0 = self.n_det
        hist = {"n0": np.int64(n0), "n1": np.int64(n0 + m), "upd_ids": uids, "ret_ids": rids,
                "ret_prev": (self._flags[rids] & RETIRED) != 0, "new_tl": np.array(sorted(made), np.int64),
                "source_changed": np.bool_(text is not None),
                "source_before": np.array(self.ws.source_json.read_text(encoding="utf-8")
                                          if text is not None else "")}
        for k in ucols:
            hist["upd_" + k] = self._cols[k][uids].copy()
        hp = self._history_path(eid)
        hp.parent.mkdir(parents=True, exist_ok=True)
        tmp = hp.with_name(hp.name + ".tmp")
        with open(tmp, "wb") as f:
            np.savez(f, **hist)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, hp)
        special = np.unique(np.concatenate([uids, rids]))
        old_sid = self._det_identity(special)
        old_tl = set(np.unique(self._tl_of[special]).tolist())
        for k, v in ucols.items():
            self._cols[k][uids] = v
        if m:
            for k in DET_COLUMNS:
                self._cols[k] = np.concatenate([self._cols[k], acols[k]])
            self._tl_of = np.concatenate([self._tl_of, tl_new.astype(np.int32)])
            self._flags = np.concatenate([self._flags, np.zeros(m, np.uint8)])
        self._bind_cols()
        self._flags[rids] |= np.uint8(RETIRED)
        self._n_det = n0 + m
        self._reindex()
        for t, origin in sorted(made.items()):
            r = _Tracklet()
            d = np.flatnonzero(tl_new == t)
            r.id, r.camera, r.origin, r.identity = t, self.cameras[int(acols["cam"][d[0]])], origin, None
            self._tracklets[t] = r
            self._ident[t] = None
            self._next_tracklet = max(self._next_tracklet, t + 1)
        self._set_meta("next_tracklet", self._next_tracklet)
        affected = (old_tl | set(np.unique(tl_new).tolist()) | set(made)) - {-1}
        for t in sorted(affected):
            self._refresh_tracklet(t)
        if text is not None:
            self._source_text = text
            self._dirty.add("source")
        self._dirty |= {"det", "tracklet_of", "flags"}
        delta = self._recompute(affected)
        new = np.arange(n0, n0 + m, dtype=np.int64)
        changes = self._changes(delta, np.concatenate([special, new]),
                                np.concatenate([old_sid, np.full(m, -1, np.int64)]))
        cams, frames = self._touched(np.concatenate([special, new]))
        changes["detections"] = {"n_det": int(self.n_det), "appended": [int(n0), int(n0 + m)], "removed": None,
                                 "updated": uids, "retired": rids, "unretired": np.zeros(0, np.int64),
                                 "cameras": cams, "frames": frames, "source": text is not None,
                                 "tracklets_new": sorted(made), "tracklets_removed": []}
        return "applied", changes, None, {"history": hp.name}

    def _detections_blockers(self, row) -> list:
        """Later statements that keep a detection change from being undone: a later detection change, or any live
        statement or edge that uses a detection it appended."""
        n0 = int(row["payload"]["n_before"])
        out = set()
        for r in self._conn.execute("SELECT * FROM evidence WHERE id>? AND status<>'retracted'", (row["id"],)):
            r = self._row_to_evidence(r)
            if r["kind"] == "detections":
                out.add(r["id"])
            elif r["kind"] != "retract" and any(d >= n0 for d in self._payload_dets(r)):
                out.add(r["id"])
        for e in self._edges.values():
            if e.active and (e.a >= n0 or e.b >= n0):
                out.add(e.evidence)
        return sorted(out)

    def _plan_undetect(self, eid, row):
        """Retract of a detection change: the table, tracklet_of, flags and source.json as before it."""
        target = row["id"]
        self._conn.execute("UPDATE evidence SET status='retracted' WHERE id=?", (target,))
        with np.load(self._history_path(target), allow_pickle=False) as z:
            hist = {k: z[k] for k in z.files}
        n0, n1 = int(hist["n0"]), self.n_det
        uids, rids = hist["upd_ids"].astype(np.int64), hist["ret_ids"].astype(np.int64)
        removed = np.arange(n0, n1, dtype=np.int64)
        cand = set(np.unique(self._tl_of[removed]).tolist()) - {-1}
        special = np.unique(np.concatenate([uids, rids]))
        old_sid = self._det_identity(special)
        rem_sid = self._det_identity(removed)
        old_tl = set(np.unique(self._tl_of[special]).tolist()) - {-1}
        cams, frames = self._touched(np.concatenate([special, removed]))
        for k in DET_COLUMNS:
            self._cols[k] = self._cols[k][:n0].copy()
            if "upd_" + k in hist:
                self._cols[k][uids] = hist["upd_" + k]
        self._bind_cols()
        self._tl_of = self._tl_of[:n0].copy()
        self._flags = self._flags[:n0].copy()
        self._flags[rids] = (self._flags[rids] & np.uint8(~RETIRED & 0xFF)) | \
            np.where(hist["ret_prev"], np.uint8(RETIRED), np.uint8(0)).astype(np.uint8)
        self._n_det = n0
        self._reindex()
        # edges anchored on removed detections (only inactive ones are left: see _detections_blockers) go with them
        dead = [e for e in self._edges.values() if e.a >= n0 or e.b >= n0]
        for e in dead:
            del self._edges[e.id]
            for t in (e.ta, e.tb):
                self._adj.get(t, set()).discard(e.id)
            if e.id in self._by_ev.get(e.evidence, []):
                self._by_ev[e.evidence].remove(e.id)
            if e.cut_by is not None:
                self._by_cut[e.cut_by].discard(e.id)
        if dead:
            self._conn.executemany("DELETE FROM edges WHERE id=?", [(e.id,) for e in dead])
        gone, removed_tl = [], []
        for t in sorted(cand):
            if t in self._tracklets and len(self._dets_of(t)) == 0:
                i = self._ident.pop(t, None)
                if i is not None:
                    self._members[i].discard(t)
                    gone.append(i)
                del self._tracklets[t]
                self._adj.pop(t, None)
                self._conn.execute("DELETE FROM tracklets WHERE id=?", (t,))
                removed_tl.append(t)
        affected = (old_tl | cand) - set(removed_tl)
        for t in sorted(affected):
            self._refresh_tracklet(t)
        if bool(hist["source_changed"]):
            self._source_text = str(hist["source_before"])
            self._dirty.add("source")
        self._dirty |= {"det", "tracklet_of", "flags"}
        delta = self._recompute(affected, gone)
        changes = self._changes(delta, special, old_sid)
        changes["dets"] += int((rem_sid >= 0).sum())
        changes["identities"] = sorted(set(changes["identities"]) | {int(i) for i in rem_sid[rem_sid >= 0]})
        changes["detections"] = {"n_det": int(n0), "appended": None, "removed": [n0, n1], "updated": uids,
                                 "retired": np.zeros(0, np.int64), "unretired": rids, "cameras": cams,
                                 "frames": frames, "source": bool(hist["source_changed"]), "tracklets_new": [],
                                 "tracklets_removed": removed_tl}
        return "applied", changes, None, {}

    def _set_label(self, identity, label) -> None:
        r = self._identities[identity]
        self._jo(r)
        if self._trk is not None and identity not in self._trk["labels"] and identity < self._trk["id0"]:
            self._trk["labels"][identity] = (r.label, sorted(self._members.get(identity, ())))
        r.label = label
        self._conn.execute("UPDATE identities SET label=? WHERE id=?", (label, identity))

    def rename(self, identity: int, label: str | None, author, source="human", context=None, ts=None) -> Outcome:
        """Name an identity (label None clears it). Logged and retractable; the statement is anchored on one of
        the identity's detections, and a retract restores the previous label if the name is still the one given."""
        _check_source(source)
        with self._lock:
            if identity not in self._identities:
                raise KeyError(identity)
            t = min(self._members[identity])
            d = self._dets_of(t)
            anchor = int(d[np.flatnonzero((self._flags[d] & OUT) == 0)[0]])
            payload = {"identity": int(identity), "label": label, "anchor": anchor, "context": context}
            return self._run("rename", source, author, payload, ts, lambda eid: self._plan_rename(eid, anchor, label))

    def _plan_rename(self, eid, anchor, label):
        t = int(self._tl_of[anchor])
        identity = self._ident.get(t) if t >= 0 else None
        ch = _empty_changes()
        if identity is None:
            return "noop", ch, None, {"previous": None}
        previous = self._identities[identity].label
        if previous == label:
            return "noop", ch, None, {"previous": previous}
        self._set_label(identity, label)
        ch["identities"] = [int(identity)]
        return "applied", ch, None, {"previous": previous}

    def say_interest(self, seen, of_interest: bool, author, note: str | None = None, source="human", context=None,
                     ts=None) -> Outcome:
        """"This person is (not) of interest" (docs/REDESIGN.md 17): a statement about the identity that the `seen`
        detections show (the images on the publisher's screen; all of one identity, none flagged out). It changes
        nothing in the state; ``de2.interest`` reads it: it holds for the identity that contains any of its seen
        detections now (a piece without one carries no statement), the latest such statement wins. Kind ``interest``,
        status applied; retractable (the identity falls back to the statement before, else to the machine default)."""
        _check_source(source)
        if not isinstance(of_interest, bool):
            raise EditError("edit.bad_interest")
        if note is not None and (not isinstance(note, str) or len(note) > 500):
            raise EditError("edit.bad_interest")
        with self._lock:
            seen = sorted({int(d) for d in seen or ()})
            if not seen or any(not 0 <= d < self.n_det for d in seen):
                raise EditError("edit.stale")
            idents = set()
            for d in seen:
                t = int(self._tl_of[d])
                i = self._ident.get(t) if t >= 0 and not (self._flags[d] & OUT) else None
                if i is None:
                    raise EditError("edit.stale")
                idents.add(i)
            if len(idents) != 1:
                raise EditError("edit.stale")
            identity = idents.pop()
            payload = {"dets": seen, "of_interest": of_interest, "note": note, "identity": int(identity),
                       "context": context}
            return self._run("interest", source, author, payload, ts,
                             lambda eid: ("applied", _empty_changes(), None, {"identity": int(identity)}),
                             retry_held=False)

    def say_published(self, record: dict, author, ts=None) -> Outcome:
        """The admin's confirmation of a publication (docs/REDESIGN.md 17): who, when, the draft's digest, the set
        names, the identities acknowledged open. Kind ``publish``, source human; changes nothing in the state."""
        with self._lock:
            return self._run("publish", "human", author, dict(record), ts,
                             lambda eid: ("applied", _empty_changes(), None, {}), retry_held=False)

    def retract(self, evidence_id: int, author, source="human", context=None, ts=None) -> Outcome:
        """Withdraw a statement (see docs/REDESIGN.md section 5)."""
        _check_source(source)
        with self._lock:
            row = self.evidence(evidence_id)
            if row is None:
                raise KeyError(evidence_id)
            if is_human(row["source"]) and not is_human(source):
                raise PermissionError("human evidence can only be retracted by a human")
            if row.get("answer") is not None:
                raise EditError("edit.use_undo", evidence=int(evidence_id), answer=int(row["answer"]))
            if row["kind"] == "detections" and row["status"] == "applied" \
                    and "calibration" in ((row["payload"] or {}).get("source_keys") or []):
                # a calibration change is undone by changing the calibration back (de2.recalibrate: the geometry and
                # every rule that depends on it are recomputed); a bare retract would restore source.json only
                raise EditError("recalibration.use_panel", evidence=int(evidence_id))
            if row["kind"] == "publish":  # a publication has no undo: publish a newer version (docs/REDESIGN.md 17)
                raise EditError("publish.no_undo", evidence=int(evidence_id))
            if row["kind"] == "narrow":  # the owner's one-off narrowing of old splits (narrow_split_statements)
                raise ValueError("narrow.not_retractable: the narrowing applies an owner's decision; restore a backup")
            if row["kind"] == "voice":  # the rule of where an answer speaks, applied to old answers (silent_answers)
                raise ValueError("voice.not_retractable: it applies the rule every later answer follows; a person's "
                                 "answer speaks again when its image is said Fine")
            if row["kind"] == "detections" and row["status"] == "applied":
                blockers = self._detections_blockers(row)
                if blockers:
                    raise ValueError(f"detections.depended_on: later statements use the detections this change made "
                                     f"or changed them again: evidence {blockers[:20]}")
            if row["kind"] == "retract" and row["status"] == "applied":
                target = self.evidence(row["payload"]["target"])
                if target and target["kind"] == "detections":
                    raise ValueError("detections.not_reapplicable: make the detection change again instead")
                if target and any(d >= self.n_det for d in self._payload_dets(target)):
                    raise ValueError("detections.gone: the statement names detections that were removed")
            payload = {"target": int(evidence_id), "context": context}
            return self._run("retract", source, author, payload, ts, lambda eid: self._plan_retract(eid, row),
                             retracts=int(evidence_id))

    def _plan_unretract(self, eid, row):
        """Withdraw the retract `row`: the statement it withdrew is applied again through the retry path (its row
        becomes applied, or conflict if it no longer fits)."""
        ch = _empty_changes() | {"retried": [], "reapplied": []}
        if row["status"] == "retracted":
            return "noop", ch, None, {}
        self._conn.execute("UPDATE evidence SET status='retracted' WHERE id=?", (row["id"],))
        target = self.evidence(row["payload"]["target"])
        if row["status"] != "applied" or target is None or target["status"] != "retracted":
            return "applied", ch, None, {}
        status, tch, conflict, extra = self._planner(target)(target["id"])
        self._finish_row(target["id"], status, tch, conflict, extra, target,
                         {"ts": self._op_ts, "author": None, "force": False, "after_retract": eid})
        _merge_changes(ch, tch)
        ch["reapplied"] = [[target["id"], status]]
        return "applied", ch, None, {}

    def _plan_retract(self, eid, row):
        target = row["id"]
        if row["kind"] == "retract":
            return self._plan_unretract(eid, row)
        if row["kind"] == "detections" and row["status"] == "applied":
            return self._plan_undetect(eid, row)
        if row["status"] == "retracted":
            return "noop", _empty_changes() | {"retried": []}, None, {}

        def mark():
            self._conn.execute("UPDATE evidence SET status='retracted', superseded_by=NULL WHERE id=?", (target,))

        if row["status"] not in ("applied", "noop"):
            mark()
            return "applied", _empty_changes() | {"retried": []}, None, {}
        if row["kind"] == "rename":
            mark()
            ch = _empty_changes() | {"retried": []}
            p = row["payload"]
            t = int(self._tl_of[p["anchor"]])
            i = self._ident.get(t) if t >= 0 else None
            if row["status"] == "applied" and i is not None and self._identities[i].label == p["label"]:
                self._set_label(i, (row["result"] or {}).get("previous"))
                ch["identities"] = [i]
            return "applied", ch, None, {}
        own = [self._edges[i] for i in self._by_ev.get(target, ()) if self._edges[i].active]
        own_ids = {e.id for e in own}
        cand = sorted((self._edges[i] for i in self._by_cut.get(target, ()) if not self._edges[i].active),
                      key=lambda e: e.id)
        seeds = {x for e in own + cand for x in (e.ta, e.tb)}
        elig_after = {}
        special, new_flags = None, None
        if row["kind"] == "reject":
            d = np.asarray(row["payload"]["dets"], np.int64)
            new_flags = self._fold_flags(d, exclude={target})
            special = d[new_flags != self._flags[d]]
            tmp = self._flags.copy()
            tmp[d] = new_flags
            for t in np.unique(self._tl_of[special]).tolist():
                if t >= 0:
                    seeds.add(t)
                    elig_after[t] = bool(((tmp[self._dets_of(t)] & OUT) == 0).any())
        newly = {t for t, e in elig_after.items() if e and not self._eligible(t)}

        def eligible(t):
            return elig_after.get(t, self._eligible(t))

        rejoin = None
        bnd = (row["result"] or {}).get("boundary") if row["kind"] == "cut" else None
        if bnd:
            p, c, prev, at = bnd["parent"], bnd["child"], bnd["prev"], bnd["at"]
            if p in self._tracklets and c in self._tracklets:
                seeds |= {p, c}
                dp, dc = self._dets_of(p), self._dets_of(c)
                intact = len(dp) and len(dc) and int(dp[-1]) == prev and int(dc[0]) == at
                direct = any(self._edges[i].other(c) == p and self._edges[i].active and i not in own_ids
                             for i in self._adj.get(c, ()))
                if intact and not direct and eligible(p) == eligible(c):
                    rejoin = (p, c)
        # base groups: the region's components over the edges that stay
        region = set(seeds)
        for t in list(seeds):
            i = self._ident.get(t)
            if i is not None:
                region |= self._members[i]
        base: dict = {}
        for t in sorted(region):
            if t in base:
                continue
            if not eligible(t) or t in newly:
                base[t] = ("t", t)
                continue
            comp, q = {t}, [t]
            while q:
                u = q.pop()
                for i in self._adj.get(u, ()):
                    e = self._edges[i]
                    if not e.active or e.kind != "same" or i in own_ids:
                        continue
                    v = e.other(u)
                    if v not in comp and eligible(v) and v not in newly:
                        comp.add(v)
                        q.append(v)
            for x in comp:
                base[x] = ("b", t)
        m = _Merger(self, base, skip=own_ids)
        activate, deactivate = [], []
        if rejoin and eligible(rejoin[0]):
            r1, r2 = m.find(rejoin[0]), m.find(rejoin[1])
            if r1 != r2:
                if m.differents(r1, r2):
                    rejoin = None
                else:
                    m.union(r1, r2)
        incident = sorted({i for t in newly for i in self._adj.get(t, ())
                           if self._edges[i].active and self._edges[i].kind == "same" and i not in own_ids})
        for i in incident:  # human edges that become effective again
            e = self._edges[i]
            if e.source != "human" or not (eligible(e.ta) and eligible(e.tb)):
                continue
            r1, r2 = m.find(e.ta), m.find(e.tb)
            if r1 == r2:
                continue
            diffs = m.differents(r1, r2)
            hd = [x for x in diffs if x.source == "human"]
            if hd:
                return "conflict", _empty_changes() | {"retried": []}, _conflict(
                    "said_different", [x.evidence for x in hd], {"edges": [x.id for x in hd]}), {}
            deactivate += diffs
            m.skip.update(x.id for x in diffs)
            m.union(r1, r2)
        for e in cand:  # differents this statement had overridden
            if e.kind == "different" and (not (eligible(e.ta) and eligible(e.tb)) or m.find(e.ta) != m.find(e.tb)):
                activate.append(e)
                m.extra.add(e.id)
        machine = sorted([self._edges[i] for i in incident if self._edges[i].source != "human"]
                         + [e for e in cand if e.kind == "same"], key=lambda e: e.id)
        for e in machine:
            is_cand = not e.active
            if not (eligible(e.ta) and eligible(e.tb)):
                if is_cand:
                    activate.append(e)
                continue
            r1, r2 = m.find(e.ta), m.find(e.tb)
            if r1 != r2 and m.differents(r1, r2):
                if not is_cand:
                    deactivate.append(e)
                continue
            if r1 != r2:
                m.union(r1, r2)
            if is_cand:
                activate.append(e)
        # apply
        old_sid = None
        if special is not None or rejoin:
            parts = [special] if special is not None else []
            if rejoin:
                parts.append(np.array(self._dets_of(rejoin[1]), np.int64))
            special = np.unique(np.concatenate(parts))
            old_sid = self._det_identity(special)
        mark()
        for e in own:
            self._set_active(e, False, eid)
        gone, credit = (), ()
        if row["kind"] == "reject":
            self._rejects.pop(target, None)
            self._ja(self._flags, d)
            self._flags[d] = new_flags
            self._dirty.add("flags")
            for t in elig_after:
                self._refresh_tracklet(t)
            hit = {int(t) for t in np.unique(self._tl_of[d]) if t >= 0}
            seeds |= self._voice(self._stmts_on(hit), eid)[0]
        if rejoin:
            oc, w = self._rejoin(*rejoin)
            gone, credit = (oc,), ((rejoin[0], oc, w),)
            seeds.discard(rejoin[1])
        for e in activate:
            self._set_active(e, True, None)
        for e in deactivate:
            self._set_active(e, False, eid)
        seeds |= {x for e in activate + deactivate for x in (e.ta, e.tb)}
        delta = self._recompute(seeds, gone, credit)
        extra = {"rejoined": list(rejoin) if rejoin else None, "reactivated": [e.id for e in activate],
                 "deactivated": sorted(e.id for e in own + deactivate)}
        changes = self._changes(delta, special, old_sid)
        return "applied", changes, None, extra

    # ------------------------------------------------------------------ edits (docs/REDESIGN.md section 12)
    def _spans(self, seen: np.ndarray, t: int, f_at: int) -> bool:
        """Do the seen detections lie in tracklet t on both sides of frame f_at?"""
        s = seen[self._tl_of[seen] == t]
        return bool(len(s)) and bool((self._frame[s] < f_at).any()) and bool((self._frame[s] >= f_at).any())

    def _spanning_same(self, t: int, f_at: int) -> list:
        """'same' membership statements in force that saw tracklet t on both sides of frame f_at."""
        return [s for s, (rel, sa, sb) in sorted(self._member_st.items())
                if rel == "same" and self._spans(np.r_[sa, sb], t, f_at)]

    def _edit_seen(self, x, what) -> list:
        try:
            arr = np.atleast_1d(np.asarray(x, dtype=np.int64)).ravel()
        except (TypeError, ValueError):
            raise EditError("edit.bad_detections", what=what) from None
        if len(arr) == 0:
            raise EditError("edit.nothing_seen", what=what)
        if arr.min() < 0 or arr.max() >= self.n_det:
            raise EditError("edit.unknown_detection", what=what)
        return list(dict.fromkeys(int(d) for d in arr))

    def _edit_tracklet(self, t, what) -> int:
        try:
            t = int(t)
        except (TypeError, ValueError):
            raise EditError("edit.bad_tracklet", what=what) from None
        if t not in self._tracklets:
            raise Stale(what=what, tracklet=t)
        return t

    def _names(self, ctx, t: int, named) -> bool:
        """Does a set of tracklet ids name tracklet t? Its own id (also an id an earlier cut of the same edit gave
        it, as next_tracklet_id predicts), or the id of the tracklet it was part of when the edit began."""
        return t in named or (ctx is not None and self._start_tracklet(ctx, t) in named)

    def _ident_at_start(self, ctx, t: int):
        """The identity tracklet t (or the tracklet it was part of) had when the edit began."""
        if ctx is None or self._trk is None:
            return self._ident.get(t)
        s = self._start_tracklet(ctx, t)
        return self._trk["tl"][s] if s in self._trk["tl"] else self._ident.get(s)

    def _check_side(self, side, name, stale=True, ctx=None, allow_empty=False) -> dict:
        if not isinstance(side, dict):
            raise EditError("edit.bad_side", side=name)
        seen = [] if allow_empty and not side.get("seen") else self._edit_seen(side.get("seen"), name)
        given = side.get("tracklets")
        named = None if given is None else {int(t) for t in given}
        identity = side.get("identity")
        identity = None if identity is None else int(identity)
        cur: dict = {}
        for d in seen:
            t = int(self._tl_of[d])
            if t < 0 or (stale and named is not None and not self._names(ctx, t, named)):
                raise Stale(side=name, det=d, tracklet=t if t >= 0 else None)
            cur.setdefault(t, d)
        if stale and named is not None:
            reached = set(cur) | ({self._start_tracklet(ctx, t) for t in cur} if ctx is not None else set())
            if named - reached:
                raise EditError("edit.unseen_tracklet", side=name, tracklets=sorted(named - reached))
        if stale and identity is not None:
            if ctx is None and identity not in self._identities:
                raise Stale(side=name, identity=identity)
            wrong = sorted(t for t in cur if self._ident_at_start(ctx, t) != identity)
            if wrong:
                raise Stale(side=name, identity=identity, tracklets=wrong)
        return {"tracklets": sorted(cur), "identity": identity if stale else None, "seen": seen}

    def _check_action(self, a, stale=True, ctx=None) -> dict:
        """Validate one action and return it normalised (see the module docstring). Inside an edit (ctx) it is
        validated after the earlier actions of the same edit: a tracklet may be named by the id it had when the edit
        began or by the id an earlier cut gave it; an identity by the id it had when the edit began."""
        if not isinstance(a, dict) or a.get("action") not in EDIT_ACTIONS:
            raise EditError("edit.unknown_action", action=a.get("action") if isinstance(a, dict) else None)
        kind = a["action"]
        if kind == "verdict":
            if a.get("verdict") not in VERDICTS:
                raise EditError("edit.bad_verdict", verdict=a.get("verdict"))
            return {"action": kind, "dets": sorted(self._edit_seen(a.get("dets"), "dets")), "verdict": a["verdict"]}
        if kind == "verdict_range":
            if a.get("verdict") not in VERDICTS:
                raise EditError("edit.bad_verdict", verdict=a.get("verdict"))
            first, last = self._edit_seen([a.get("first")], "first")[0], self._edit_seen([a.get("last")], "last")[0]
            exc = self._edit_seen(a.get("except"), "except") if a.get("except") else []
            seen = self._edit_seen(a.get("seen") or [first, last], "seen")
            if stale:
                named = self._edit_tracklet(a.get("tracklet"), "tracklet")
                for d in [first, last] + seen + exc:
                    if int(self._tl_of[d]) < 0 or not self._names(ctx, int(self._tl_of[d]), {named}):
                        raise Stale(det=d, tracklet=named)
            else:
                named = int(self._tl_of[first])
            if self._tl_of[first] < 0 or self._tl_of[last] < 0:
                raise Stale(det=first, tracklet=named)
            if int(self._frame[first]) > int(self._frame[last]):
                first, last = last, first
            out = {"action": kind, "tracklet": named, "first": first, "last": last, "except": sorted(exc),
                   "verdict": a["verdict"], "seen": seen}
            if not stale and a.get("_dets_z"):  # a redo covers what the answer covered when it was given
                out["_dets_z"] = a["_dets_z"]
            return out
        if kind in ("belong", "not_belong"):
            where = kind == "not_belong" and bool(a.get("person_seen"))
            sa = self._check_side(a.get("a"), "a", stale, ctx)
            sb = self._check_side(a.get("b"), "b", stale, ctx, allow_empty=where)
            both = sorted(set(sa["tracklets"]) & set(sb["tracklets"]))
            if kind == "not_belong" and both:
                raise EditError("edit.same_tracklet", tracklet=both[0])
            out = {"action": kind, "a": sa, "b": sb}
            if where:  # where the person is (a split's moving part): see _do_member; never part of the statement
                ps = self._edit_seen(a.get("person_seen"), "person_seen")
                mine = set(sa["tracklets"]) | set(sb["tracklets"])
                ps = [d for d in ps if self._tl_of[d] >= 0 and int(self._tl_of[d]) not in mine
                      and not self._flags[d] & OUT]
                if not sb["seen"] and not ps:
                    raise EditError("edit.nothing_seen", what="b")
                if ps:  # (stored only when some are left: a redo reads an empty list as none, so the action is the same)
                    out["person_seen"] = ps
            if kind == "belong" and isinstance(a.get("still"), str):  # "Still <name>" made inside a move (15.2)
                out["still"] = a["still"]
            if kind == "not_belong":  # what happens to the others (docs/REDESIGN.md 15): the person's choices per
                # group (shown: the page drew the section), or on a redo the sets the answer decided
                if isinstance(a.get("others"), dict):
                    out["others"] = {str(k): str(v) for k, v in a["others"].items()}
                if a.get("others_exact"):  # checked only for a fresh request (a redo replays the decided sets)
                    out["others_exact"] = True
                if a.get("others_seen"):  # the person's summary images shown next to "Stay"
                    out["others_seen"] = self._edit_seen(a["others_seen"], "others_seen")
                if a.get("compare"):  # two shown things compared: the larger part keeps the number and name
                    out["compare"] = True
                if not stale and isinstance(a.get("_others_z"), dict):  # a redo: the recorded direction
                    out["_others_z"] = dict(a["_others_z"])
            return out
        if kind == "lookalikes":  # de2.lookalikes: the labeler's request; the links are its machine follow-up
            identity = a.get("identity")
            raw = a.get("edges")
            if isinstance(identity, bool) or not isinstance(identity, int) or not isinstance(raw, list) or not raw:
                raise EditError("edit.bad_request", field="edges")
            lst = []
            for e in raw:
                if not isinstance(e, (list, tuple)) or len(e) != 3:
                    raise EditError("edit.bad_request", field="edges")
                lst.append([int(e[0]), int(e[1]), float(e[2])])
            self._dets_arg([x for e in lst for x in e[:2]], tracked=True)
            if stale:  # every link from outside the person to the person, as the page drew it
                members = set(self._members.get(int(identity), ()))
                for fa, pb, _ in lst:
                    if int(self._tl_of[pb]) not in members or int(self._tl_of[fa]) in members:
                        raise Stale(identity=int(identity))
            return {"action": kind, "identity": int(identity), "edges": lst}
        if kind == "looks":  # de2.looks.said_looks: a person's answer about the person's changes of clothes
            identity = a.get("identity")
            raw, bounds = a.get("looks"), a.get("bounds")
            if isinstance(identity, bool) or not isinstance(identity, int) or a.get("said") not in ("yes", "no") \
                    or not isinstance(raw, list) or not isinstance(bounds, list) or len(raw) < 2 \
                    or len(raw) > config.LOOKS_MAX_SAID or len(bounds) != len(raw) - 1:
                raise EditError("edit.bad_request", field="looks")
            try:
                bounds = [int(b) for b in bounds]
            except (TypeError, ValueError):
                raise EditError("edit.bad_request", field="looks") from None
            if bounds != sorted(bounds):
                raise EditError("edit.bad_request", field="looks")
            looks = [self._edit_seen(x, "looks") for x in raw]
            if stale:  # every image of every look in the person the page showed
                members = set(self._members.get(int(identity), ()))
                for d in (d for x in looks for d in x):
                    if int(self._tl_of[d]) not in members:
                        raise Stale(identity=int(identity), det=d)
            return {"action": kind, "identity": int(identity), "said": a["said"], "looks": looks, "bounds": bounds}
        if kind == "rename":
            identity = a.get("identity")
            anchor = None if stale else a.get("anchor")
            if anchor is None:
                members = None
                if identity is not None and int(identity) in self._identities:
                    members = self._members[int(identity)]
                elif identity is not None and self._trk is not None and int(identity) in self._trk["labels"]:
                    members = [t for t in self._trk["labels"][int(identity)][1] if t in self._tracklets
                               and self._ident.get(t) is not None]  # merged away by an earlier action of the edit
                if not members:
                    raise Stale(identity=identity)
                t = min(members)
                d = self._dets_of(t)
                anchor = int(d[np.flatnonzero((self._flags[d] & OUT) == 0)[0]])
            label = a.get("label")
            if label is not None and not isinstance(label, str):
                raise EditError("edit.bad_label")
            return {"action": kind, "identity": None if identity is None else int(identity), "label": label,
                    "anchor": int(anchor)}
        if kind == "tracklet_not_object":
            seen = self._edit_seen(a.get("seen"), "seen")
            tls = [self._edit_tracklet(t, "tracklets") for t in (a.get("tracklets") or [])] if stale else \
                sorted({int(self._tl_of[d]) for d in seen} - {-1})
            if not tls:
                raise EditError("edit.no_tracklet")
            for d in seen:
                if not self._names(ctx, int(self._tl_of[d]), tls):
                    raise Stale(det=d, tracklet=int(self._tl_of[d]))
            reached = {int(self._tl_of[d]) for d in seen}
            if ctx is not None:
                reached |= {self._start_tracklet(ctx, t) for t in reached}
            unseen = sorted(set(tls) - reached)
            if ctx is not None:
                tls = sorted({int(self._tl_of[d]) for d in seen})  # the parts it saw, now
            if unseen:
                raise EditError("edit.unseen_tracklet", tracklets=unseen)
            return {"action": kind, "tracklets": sorted(set(tls)), "seen": seen}
        # cut, one_object: one tracklet
        if kind == "cut":
            at = self._edit_seen(a.get("at"), "at")
            seen = self._edit_seen(a.get("seen") or at, "seen")
        else:
            seen = self._edit_seen(a.get("seen"), "seen")
            at = []
        if stale:
            named = self._edit_tracklet(a.get("tracklet"), "tracklet")
            t = int(self._tl_of[(at or seen)[0]]) if ctx is not None else named
            for d in seen + at:
                if int(self._tl_of[d]) < 0 or not self._names(ctx, int(self._tl_of[d]), {named}):
                    raise Stale(det=d, tracklet=named)
            if any(int(self._tl_of[d]) != t for d in at):  # cut points in two parts: one cut action per part
                raise Stale(det=at[0], tracklet=named)
            seen = [d for d in seen if int(self._tl_of[d]) == t] or at
        else:
            t = int(self._tl_of[(at or seen)[0]])
        if kind == "one_object":
            return {"action": kind, "tracklet": t, "seen": seen}
        first = int(self._dets_of(t)[0])
        by_frame = {}
        for d in sorted(at, key=lambda d: (int(self._frame[d]), int(self._idx[d]))):
            if d != first:
                by_frame.setdefault(int(self._frame[d]), d)
        if not by_frame:
            raise EditError("edit.cut_at_start", tracklet=t)
        out = {"action": kind, "tracklet": t, "at": list(by_frame.values()), "seen": seen}
        if a.get("then_moves"):  # a later not_belong of the same answer moves a part: it separates them (15.1)
            out["then_moves"] = True
        return out

    @staticmethod
    def _edit_list(edit) -> list:
        if isinstance(edit, dict):
            acts = [edit] if "action" in edit else edit.get("actions")
        else:
            acts = edit
        if not acts:
            raise EditError("edit.empty")
        return list(acts)

    def _ctx(self, mode, author, accept=False, give_way=None, context=None, ts=None, source="human"):
        if not is_human(source):
            raise ValueError("an edit is a human statement: source 'human' or 'import:human'")
        context = dict(context or {})
        cause = context.get("cause")
        return {"mode": mode, "author": author, "source": source, "ts": ts or _now(), "context": context or None,
                "accept_all": accept is True,
                "accept": {int(x) if str(x).isdigit() else x for x in accept}
                if isinstance(accept, (list, tuple, set)) else set(),
                "give_way": {int(x) for x in (give_way or ())}, "cause": None if cause is None else int(cause),
                "against": [], "superseded": [], "gave_way": [], "own": set(), "rows": [], "answer": None, "cur": None,
                "cur_seen": [], "blocked": False, "flipped": 0, "actions": [], "keeps": [], "labels": [],
                "boundaries": [], "version": self._conn.execute(
                    "SELECT COALESCE(MAX(id), 0) FROM evidence").fetchone()[0]}

    def _begin(self, ctx) -> None:
        self._conn.execute("BEGIN IMMEDIATE")
        self._dirty = set()
        self._j = _Journal(self)
        self._trk = {"tl": {}, "spec": [], "active": {}, "n": 0, "labels": {}, "id0": self._next_identity}
        ctx["next_tl0"], ctx["next_id0"] = self._next_tracklet, self._next_identity

    def _abort(self) -> None:
        """Put memory, the database and the array files back as they were before _begin."""
        j, self._j, self._trk, self._followed = self._j, None, None, None
        try:
            if self._conn.in_transaction:
                self._conn.execute("ROLLBACK")
            for p in self._next_paths().values():
                if p.exists():
                    p.unlink()
            if j is not None:
                j.restore(self)  # memory exactly as committed: the epoch does not move (checked by the tests)
        except BaseException:
            self._load()  # moves the epoch (everything)
            raise

    def _new_row(self, ctx, kind, payload) -> int:
        eid = self._conn.execute(
            "INSERT INTO evidence(ts, author, source, kind, payload, status, result, retracts, answer) "
            "VALUES (?,?,?,?,?,?,?,?,?)", (ctx["ts"], ctx["author"], ctx["source"], kind, json.dumps(payload),
                                           "pending", None, None, ctx["answer"])).lastrowid
        if ctx["answer"] is None:
            ctx["answer"] = eid
            self._conn.execute("UPDATE evidence SET answer=? WHERE id=?", (eid, eid))
        ctx["own"].add(eid)
        ctx["cur"] = eid
        return eid

    def _mark_special(self, d: np.ndarray) -> None:
        """Remember the identity of detections before they move between tracklets or change flags."""
        if self._trk is not None and len(d):
            d = np.asarray(d, np.int64).copy()
            self._trk["spec"].append((d, self._det_identity(d)))

    def _start_tracklet(self, ctx, t: int) -> int:
        """The tracklet that a tracklet cut during this attempt was part of when the attempt began."""
        while t >= ctx["next_tl0"] and t in self._tracklets and self._tracklets[t].origin.startswith("cut:"):
            t = int(self._tracklets[t].origin[4:])
        return t

    def _differing_views(self, ctx, s: int):
        """Did statement s and the current one see DIFFERENT detections of one tracklet? -> {tracklet, look} or None;
        look = the nearest pair (one detection of each) in that tracklet: where it may change person."""
        row = self.evidence(s)
        theirs = [d for d in self._payload_dets(row) if 0 <= d < self.n_det] if row else []
        mine = [d for d in ctx["cur_seen"] if 0 <= d < self.n_det]

        def by_tl(ds):
            out = defaultdict(list)
            for d in ds:
                t = int(self._tl_of[d])
                if t >= 0:
                    out[self._start_tracklet(ctx, t)].append(d)
            return out

        a, b = by_tl(mine), by_tl(theirs)
        best = None
        for t in sorted(set(a) & set(b)):
            if set(a[t]) & set(b[t]):
                continue
            fa, fb = self._frame[np.asarray(a[t])].astype(np.int64), self._frame[np.asarray(b[t])].astype(np.int64)
            gap = np.abs(fa[:, None] - fb[None, :])
            i, j = np.unravel_index(int(np.argmin(gap)), gap.shape)
            if best is None or gap[i, j] < best[0]:
                best = (int(gap[i, j]), t, int(a[t][i]), int(b[t][j]))
        return None if best is None else {"tracklet": best[1], "look": [best[2], best[3]]}

    # Equivalent statements (docs/REDESIGN.md 12.9). A statement gives way WHOLE, so two statements are interchangeable
    # only when giving one way without the other would leave the identical contradiction: they put the same edges
    # between the same tracklets as the state stands now. That is the FOOTPRINT: per relation, what its active human
    # edges assert between tracklets - `same`: the groups of tracklets its edges join (a star over one set and a star
    # over the same set with another centre assert the same thing), `different`: the unordered pairs of tracklets its
    # edges keep apart. Statements with equal (non-empty) footprints are ONE link of a chain: choosing it makes them all
    # give way. A statement that says the same AND more (a wider side) is not equivalent: giving it way drops more.
    def _footprint(self, s: int):
        same, diff = [], set()
        for i in self._by_ev.get(s, ()):
            e = self._edges[i]
            if not e.active or e.source != "human" or e.ta == e.tb:
                continue
            if e.kind == "same":
                same.append((e.ta, e.tb))
            else:
                diff.add((min(e.ta, e.tb), max(e.ta, e.tb)))
        if not same and not diff:
            return None
        uf = UnionFind()
        for u, v in same:
            uf.add(u)
            uf.add(v)
            uf.union(u, v)
        groups = defaultdict(set)
        for u, v in same:
            groups[uf.find(u)] |= {u, v}
        return frozenset(frozenset(g) for g in groups.values()), frozenset(diff)

    def _equivalents(self, ctx, s) -> list:
        """The active human statements (not this answer's own) equivalent to statement s, s included, sorted."""
        if s is None or s in ctx["own"]:
            return [s]
        fp = self._footprint(int(s))
        if fp is None:
            return [int(s)]
        tls = next(iter(fp[1]), None) or tuple(next(iter(fp[0])))
        cand = set()
        for eid in self._adj.get(tls[0], ()):
            e = self._edges[eid]
            if e.active and e.source == "human" and e.evidence not in ctx["own"] and e.evidence is not None:
                cand.add(int(e.evidence))
        return sorted(c for c in cand | {int(s)} if c == int(s) or self._footprint(c) == fp)

    def _resolve(self, ctx, item, others) -> list | None:
        """Record what stands against the current statement; return the statements that give way, or None (blocked).
        `others` are the links' representatives (the smallest id of each equivalence set, item['_groups']); a choice
        naming ANY member of a set (give_way, accept, the prompt's cause) makes the whole set give way."""
        kind = item["kind"]
        groups = item.get("_groups") or {}
        members = lambda r: groups.get(r) or [r]  # noqa: E731
        key = (kind, item.get("evidence"), tuple(others))
        if key not in {(i["kind"], i.get("evidence"), tuple(i.get("_others", ()))) for i in ctx["against"]}:
            item["_others"] = list(others)
            ctx["against"].append(item)
        if ctx["mode"] == "undo":
            item["gives_way"] = False
            return None
        if kind == "statement":
            ev = item["evidence"]
            g = members(ev)
            ok = ctx["mode"] == "preview" or ctx["accept_all"] or bool(set(g) & ctx["accept"]) or ctx["cause"] in g
            item["gives_way"] = bool(ok)
            if ok:
                ctx["gave_way"].append(list(g))
            return list(g) if ok else None
        if kind == "chain":
            chosen = [r for r in others if set(members(r)) & ctx["give_way"]]
            if not chosen:
                chosen = [r for r in others if ctx["cause"] in members(r)]
            out = [s for r in chosen for s in members(r)]
            item["gives_way"] = out
            ctx["gave_way"] += [list(members(r)) for r in chosen]
            return out or None
        ok = ctx["mode"] == "preview" or ctx["accept_all"] or "geometry" in ctx["accept"]  # geometry
        item["gives_way"] = bool(ok)
        return [] if ok else None

    def _supersede(self, s: int, by: int, ctx) -> set:
        """Statement s gives way to statement `by` WHOLE: its edges go (cut_by = by), status `superseded`."""
        row = self._conn.execute("SELECT status, author, kind FROM evidence WHERE id=?", (s,)).fetchone()
        if row is None or row[0] not in ("applied", "noop"):
            return set()
        seeds = set()
        for i in list(self._by_ev.get(s, ())):
            e = self._edges[i]
            if e.active:
                self._set_active(e, False, by)
                seeds |= {e.ta, e.tb}
        self._conn.execute("UPDATE evidence SET status='superseded', superseded_by=? WHERE id=?", (by, s))
        for d in (self._rejects, self._member_st, self._one_obj):
            if s in d:
                self._jk(d, s)
                d.pop(s)
        ctx["superseded"].append([s, row[0], by])
        if row[1] != ctx["author"]:
            item = {"kind": "other_author", "evidence": s, "author": row[1]}
            if not any(i["kind"] == "other_author" and i["evidence"] == s for i in ctx["against"]):
                ctx["against"].append(item)
        k, x = 1, s  # flips: the same objects answered opposite ways again and again
        for _ in range(64):
            r = self._conn.execute("SELECT id FROM evidence WHERE superseded_by=? AND status='superseded'",
                                   (x,)).fetchone()
            if not r:
                break
            k, x = k + 1, r[0]
        if k >= 2:
            ctx["flipped"] = max(ctx["flipped"], k)
        return seeds | {-1}  # never empty: something gave way

    def _violations(self, ids) -> list:
        """Active `different` edges with both ends in one of these identities."""
        out, seen = [], set()
        for i in sorted(x for x in ids if x is not None and x in self._identities):
            for t in self._members.get(i, ()):
                for eid in self._adj.get(t, ()):
                    if eid in seen:
                        continue
                    e = self._edges[eid]
                    if e.active and e.kind == "different" and e.ta != e.tb and self._ident.get(e.other(t)) == i:
                        seen.add(eid)
                        out.append(e)
        return sorted(out, key=lambda e: e.id)

    @staticmethod
    def _statement_path(edges, S, T):
        """Fewest human statements whose `same` edges join a tracklet of S to one of T (breadth first over tracklets
        and statements): {'tracklets': [t0..tk], 'links': [s1..sk]} (link i joins tracklets i-1 and i) or None."""
        t2s, s2t = defaultdict(set), defaultdict(set)
        for u, v, e in edges:
            if e.source == "human":
                t2s[u].add(e.evidence)
                t2s[v].add(e.evidence)
                s2t[e.evidence] |= {u, v}
        prev = {x: None for x in S}
        targets, used = set(T), set()
        q = deque(sorted(S))
        while q:
            u = q.popleft()
            for s in sorted(t2s[u]):
                if s in used:
                    continue
                used.add(s)
                for v in sorted(s2t[s]):
                    if v in prev:
                        continue
                    prev[v] = (u, s)
                    if v in targets:
                        tls, links, x = [v], [], v
                        while prev[x] is not None:
                            x, ls = prev[x]
                            tls.append(x)
                            links.append(ls)
                        return {"tracklets": tls[::-1], "links": links[::-1]}
                    q.append(v)
        return None

    @staticmethod
    def _human_reach(edges, S) -> set:
        """The tracklets people's `same` statements join to S inside the identity graph (S included)."""
        adj = defaultdict(set)
        for u, v, e in edges:
            if e.source == "human":
                adj[u].add(v)
                adj[v].add(u)
        seen, todo = set(S), list(S)
        while todo:
            for v in adj[todo.pop()] - seen:
                seen.add(v)
                todo.append(v)
        return seen

    def _machine_chain(self, ctx, edges, S, T, cut_ids, closing: _Edge):
        """The shortest path of links (machine edges one by one, human statements as one hop each) joining S to T
        inside the identity graph, closed by the `different` that lies inside: (chain item, the earlier human
        statements on it that could give way instead of the machine links)."""
        t2s, s2t, madj = defaultdict(set), defaultdict(set), defaultdict(list)
        for u, v, e in edges:
            if e.source == "human":
                t2s[u].add(e.evidence)
                t2s[v].add(e.evidence)
                s2t[e.evidence] |= {u, v}
            else:
                madj[u].append((v, e))
                madj[v].append((u, e))
        prev = {x: None for x in S}
        q, used, targets, end = deque(sorted(S)), set(), set(T), None
        while q and end is None:
            u = q.popleft()
            hops = [(v, ("m", e)) for v, e in sorted(madj[u], key=lambda x: x[1].id)]
            for s in sorted(t2s[u]):
                if s not in used:
                    used.add(s)
                    hops += [(v, ("h", s)) for v in sorted(s2t[s])]
            for v, link in hops:
                if v not in prev:
                    prev[v] = (u, link)
                    if v in targets:
                        end = v
                        break
                    q.append(v)
        tls, links = [end], []
        x = end
        while prev[x] is not None:
            x, link = prev[x]
            tls.append(x)
            links.append(link)
        tls, links = tls[::-1], links[::-1]
        parallel = defaultdict(list)  # several machine rules often link one pair of tracklets (felix: 26,778 pairs)
        for u, v, e in edges:
            if e.source != "human":
                parallel[(min(u, v), max(u, v))].append(e)
        out, humans = [], []
        for k, (kind, v) in enumerate(links):
            if kind == "h":
                out.append(self._link(ctx, v, "same") | {"machine": None})
                if v not in ctx["own"]:
                    humans.append(int(out[-1]["evidence"]))
            else:
                pair = (min(tls[k], tls[k + 1]), max(tls[k], tls[k + 1]))
                also = [{"machine": x.source, "edge": x.id, "score": x.score, "cut": x.id in cut_ids}
                        for x in sorted(parallel[pair], key=lambda x: x.id) if x.id != v.id]
                out.append({"evidence": None, "relation": "same", "new": False, "machine": v.source, "edge": v.id,
                            "score": v.score, "cut": v.id in cut_ids, "also": also})
        out.append(self._link(ctx, closing.evidence, "different") | {"machine": None})
        if closing.evidence not in ctx["own"]:
            humans.append(int(out[-1]["evidence"]))
        groups = {x["evidence"]: [y["evidence"] for y in x["equivalent"]] for x in out
                  if x.get("machine") is None and not x["new"]}
        item = {"kind": "chain", "machine": True, "tracklets": [int(t) for t in tls], "links": out,
                "cut": sorted(cut_ids), "_groups": groups}
        return item, list(dict.fromkeys(humans))

    def _said(self, ids) -> list:
        """Who said each of these statements and when: [{evidence, author, ts, statement}] in id order."""
        out = []
        for s in ids:
            row = self._conn.execute("SELECT author, ts, kind FROM evidence WHERE id=?", (int(s),)).fetchone()
            out.append({"evidence": int(s), "author": row[0] if row else None, "ts": row[1] if row else None,
                        "statement": row[2] if row else None})
        return out

    def _link(self, ctx, s, relation) -> dict:
        """One link of a chain: this answer's own statement (new), or an earlier statement WITH its equivalents
        (`evidence`: the smallest id of the set, `equivalent`: every member, who and when)."""
        own = s in ctx["own"]
        if own:
            return {"evidence": None, "relation": relation, "new": True, "author": ctx["author"], "ts": None,
                    "statement": None, "equivalent": []}
        said = self._said(self._equivalents(ctx, s))
        first = said[0]
        return {"evidence": first["evidence"], "relation": relation, "new": False, "author": first["author"],
                "ts": first["ts"], "statement": first["statement"], "equivalent": said}

    def _obstacle(self, ctx, path, closing: _Edge):
        """What stands against: the cycle of human statements (path of `same` + the `different` closing it). Each
        earlier statement on it is a link together with its equivalents (one link, one choice)."""
        cycle = list(path["links"]) + [closing.evidence]
        groups = {}
        for s in cycle:
            if s not in ctx["own"]:
                g = self._equivalents(ctx, s)
                groups[g[0]] = g
        others = list(groups)
        if not others:
            raise EditError("edit.self_contradictory", tracklets=path["tracklets"])
        if len(others) == 1:
            g = groups[others[0]]
            said = self._said(g)
            dv = next((x for x in (self._differing_views(ctx, s) for s in g) if x is not None), None)
            return {"kind": "statement", "evidence": int(g[0]), "relation": "direct", "author": said[0]["author"],
                    "ts": said[0]["ts"], "statement": said[0]["statement"], "equivalent": said,
                    "differing_views": dv is not None, "tracklet": dv and dv["tracklet"], "look": dv and dv["look"],
                    "_groups": groups}, others
        links = [self._link(ctx, s, "same") for s in path["links"]] + [self._link(ctx, closing.evidence,
                                                                                    "different")]
        links = [x | {"machine": None} for x in links]
        return {"kind": "chain", "machine": False, "tracklets": [int(t) for t in path["tracklets"]],
                "links": links, "_groups": groups}, others

    def _settle(self, ctx, eid, seeds, odd=None, group_own=False, isolate=None, keep=()) -> bool:
        """Recompute after an action's raw change, then resolve every active `different` now inside an identity:
        machine `same` links are cut by a minimum cut; a machine `different` held inside by human links gives way;
        human statements against it are resolved (_resolve) or block (returns False, ctx['blocked']).

        isolate (a not_belong's side-a tracklets): after the minimum cut of the edit's own `different`, the tracklets
        the cut would carry along with side a (on its part, not named by the statement, not joined to it by a human
        statement) are cut from side a too: they stay where other links hold them, or fall off on their own (owner's
        decision 2026-11-29: what the person did not touch never goes with what they moved)."""
        check: set = set()

        def recompute(sd, keep=()):
            sd = {t for t in sd if t in self._tracklets}
            delta = self._recompute(sd, keep=keep)
            check.update(delta["touched"])
            check.update(self._ident.get(t) for t in sd)

        recompute(seeds, keep)
        for _ in range(500):
            viol = self._violations(check)
            if not viol:
                return True
            own = sorted((e for e in viol if e.evidence in ctx["own"] and e.source == "human"),
                         key=lambda e: e.evidence != eid)  # the current statement's first (a deferred cut's after)
            if own and group_own:
                e0 = own[0]
                i = self._ident[e0.ta]
                grp = [e for e in own if e.evidence == e0.evidence and self._ident[e.ta] == i]
            else:
                e0 = own[0] if own else ([e for e in viol if e.source == "human"] or viol)[0]
                i, grp = self._ident[e0.ta], [e0]
            S, T = sorted({e.ta for e in grp}), sorted({e.tb for e in grp})
            nodes, edges = self._identity_graph(i)
            # what the statement is about (scaffold links - where the person is - only place the partition): only
            # people's answers joining what moved to THOSE tracklets stand against it
            sc = ctx.get("scaffold") or set()
            T_said = sorted({e.tb for e in grp if e.id not in sc})
            if sc and any(e.id in sc for e in grp):
                # a scaffold end that people's answers join to what moved goes with it (it is not where the person is)
                reach = self._human_reach(edges, S)
                T = sorted(set(T_said) | {t for t in T if t not in reach})
                if not T:
                    for e in [e for e in grp if e.id in sc]:
                        self._drop_edge(e)
                        sc.discard(e.id)
                    continue
            path = self._statement_path(edges, S, T_said) if T_said else None
            moving = path is None and e0.source == "human" and e0.evidence in ctx["own"] \
                and ctx.get("cur_action") == "not_belong" and ctx["mode"] != "undo"
            if moving:
                # a person moved something out of the identity (docs/REDESIGN.md 15): ONE partition of the identity -
                # what moved (+ what follows it), what stays, what becomes unassigned - realised by withdrawing
                # exactly the machine links that cross it. The defaults are the rules of 14.4 (measured sides) and
                # of 2026-11-29 (nothing carried along); the person's choices per group change them
                plan = self._others(ctx, eid, e0, i, nodes, edges, S, T, odd, isolate)
                if plan["kind"] in ("held", "group_held"):
                    # an answer holds a measured pair (14.4), or a group the person sent away is held to the staying
                    # side by earlier answers: they are asked first; nothing is cut while a human path joins them
                    item, others = self._obstacle(ctx, plan["path"], e0)
                    if plan["kind"] == "group_held":  # the cycle closes with the person's choice in the section
                        item["group"] = plan["group"]
                        if item["kind"] == "chain" and item["links"]:
                            item["links"][-1] = dict(item["links"][-1], choice=plan["choice"], relation="choice")
                        else:
                            item["choice"] = plan["choice"]
                    give = self._resolve(ctx, item, others)
                    if give is None:
                        ctx["blocked"] = True
                        return False
                    sd = set()
                    for s in give:
                        sd |= self._supersede(s, eid, ctx)
                    if not sd:
                        raise RuntimeError(f"nothing gave way to statement {eid}")
                    recompute(sd)
                    continue
                cut = plan["withdraw"]
                if not cut and plan.get("dropped"):
                    continue  # only scaffold links stood inside what moved: gone with the person's choice
                if plan["kind"] == "measured":
                    if not cut:
                        raise RuntimeError(f"no link to cut inside identity {i}")
                    ctx["measured_cut"] = sorted(e.id for e in cut)
                    self._withdraw_directed(cut, eid)
                    recompute({x for e in cut for x in (e.ta, e.tb)}, plan["keep"])
                    continue
            if path is None:
                if not moving:
                    cut = self._min_separation(nodes, edges, S, T, odd if e0.evidence in ctx["own"] else None)
                if not cut:
                    raise RuntimeError(f"no link to cut inside identity {i}")
                if e0.source == "human" and ctx.get("cur_action") in ("belong", "not_belong") \
                        and ctx["mode"] != "undo" and T_said and (e0.evidence not in ctx["own"] or any(
                            e.source == "human" and e.evidence not in ctx["own"] for _, _, e in edges)):
                    # a chain with machine links and an earlier statement: report it, let the person choose (only
                    # towards what the statement is about: never towards a scaffold end)
                    item, humans = self._machine_chain(ctx, edges, S, T_said, {e.id for e in cut}, e0)
                    grp = item["_groups"]
                    picked = [r for r in humans if set(grp[r]) & ctx["give_way"]]
                    chosen = [s for r in picked for s in grp[r]]  # a link gives way with all its equivalents
                    item["gives_way"] = chosen or "machine"
                    if humans:  # only machine links and this edit: nothing to choose (plan['machine'] tells)
                        ctx["against"].append(item)
                    if chosen:  # the person's statement gives way instead: the machine links stay
                        ctx["gave_way"] += [list(grp[r]) for r in picked]
                        sd: set = set()
                        for s in chosen:
                            sd |= self._supersede(s, eid, ctx)
                        recompute(sd)
                        continue
                if moving:
                    self._withdraw_directed(cut, eid)
                else:
                    for e in cut:
                        self._set_active(e, False, eid)
                recompute({x for e in cut for x in (e.ta, e.tb)}, plan["keep"] if moving else ())
                continue
            if all(e.source != "human" for e in grp):
                for e in grp:
                    self._set_active(e, False, eid)
                recompute({x for e in grp for x in (e.ta, e.tb)})
                continue
            item, others = self._obstacle(ctx, path, e0)
            give = self._resolve(ctx, item, others)
            if give is None:
                ctx["blocked"] = True
                return False
            sd: set = set()
            for s in give:
                sd |= self._supersede(s, eid, ctx)
            if not sd:
                raise RuntimeError(f"nothing gave way to statement {eid}")
            recompute(sd)
        raise RuntimeError(f"statement {eid} did not settle")

    # actions -------------------------------------------------------------
    def _range_dets(self, ctx, act) -> np.ndarray:
        """The detections a range verdict covers NOW: those of its tracklet (all parts of it an earlier cut of the same
        edit made) from `first` to `last` in time, inclusive, except those listed."""
        t0, t1 = int(self._tl_of[act["first"]]), int(self._tl_of[act["last"]])
        start = self._start_tracklet(ctx, t0)
        cand = {t0, t1} | {int(x) for pair in ctx["boundaries"] for x in pair
                           if x in self._tracklets and self._start_tracklet(ctx, int(x)) == start}
        d = np.concatenate([np.asarray(self._dets_of(t), np.int64) for t in sorted(cand)])
        f = self._frame[d]
        d = d[(f >= self._frame[act["first"]]) & (f <= self._frame[act["last"]])]
        d = d[(self._flags[d] & np.uint8(HIDDEN)) == 0]  # a person's range never covers what was not shown
        if act["except"]:
            d = d[~np.isin(d, np.asarray(act["except"], np.int64))]
        return np.unique(d)

    def _do_verdict(self, ctx, act):
        if act["action"] == "verdict_range":
            act = dict(act)
            z = act.pop("_dets_z", None)
            d = unpack_dets(z) if z else self._range_dets(ctx, act)
            if not len(d):
                raise EditError("edit.empty_range", tracklet=act["tracklet"])
            payload = {"verdict": act["verdict"], "seen": act["seen"], "dets_z": pack_dets(d),
                       "range": {"tracklet": int(self._tl_of[act["first"]]), "first": act["first"],
                                 "last": act["last"], "except": act["except"], "n": int(len(d)),
                                 "min": int(d[0]), "max": int(d[-1]),
                                 "t0": int(self._t[act["first"]]), "t1": int(self._t[act["last"]])}}
            ctx["cur_seen"] = act["seen"]
        elif act["action"] == "tracklet_not_object":
            tls = set(act["tracklets"]) | {int(self._tl_of[d]) for d in act["seen"]}
            d = np.unique(np.concatenate([self._dets_of(t) for t in sorted(tls) if t in self._tracklets]))
            d = d[(self._flags[d] & np.uint8(HIDDEN)) == 0]  # "the whole tracklet" is what the person was shown
            payload = {"verdict": "not_object", "dets": d.tolist(), "tracklets": act["tracklets"],
                       "seen": act["seen"]}
            ctx["cur_seen"] = act["seen"]
        else:
            d = np.asarray(act["dets"], np.int64)
            payload = {"verdict": act["verdict"], "dets": act["dets"]}
            ctx["cur_seen"] = act["dets"]
        bit = VERDICTS[payload["verdict"]]
        eid = self._new_row(ctx, "verdict", payload | {"action": act, "version": ctx["version"],
                                                       "context": ctx["context"]})
        self._jk(self._rejects, eid)
        self._rejects[eid] = (d, bit, True)
        old = self._flags[d]
        new = (old & np.uint8(RETIRED)) | np.uint8(bit)  # the latest verdict on a detection wins
        ch = new != old
        special = d[ch]
        gave = 0
        lo, hi = (int(d.min()), int(d.max())) if len(d) else (0, -1)
        for o in sorted(x for x in self._rejects if x < eid):  # earlier verdicts now overridden on every detection
            od = self._rejects[o][0]
            if not len(od) or int(od.max()) < lo or int(od.min()) > hi or not np.isin(od, d).any():
                continue
            covered = np.zeros(len(od), bool)
            olo, ohi = int(od.min()), int(od.max())
            for x, (xd, _, excl) in self._rejects.items():
                if x > o and excl and len(xd) and int(xd.max()) >= olo and int(xd.min()) <= ohi:
                    covered |= np.isin(od, xd)
            if covered.all():
                self._supersede(o, eid, ctx)
                gave += 1
        if len(special):
            self._mark_special(special)
            self._ja(self._flags, special)
            self._flags[special] = new[ch]
            self._dirty.add("flags")
            tls = np.unique(self._tl_of[special])
            tls = [int(t) for t in tls if t >= 0]
            for t in tls:
                self._refresh_tracklet(t)
            # what the images now say for the answers that saw them (_voice): an answer whose every image in a
            # tracklet is flagged out stops speaking there; one whose image is Fine again speaks again - and then
            # meets what was decided meanwhile like any other statement (the settle asks; it never drops silently)
            seeds, linked = self._voice(self._stmts_on(tls), eid, ctx)
            self._settle(ctx, eid, set(tls) | seeds)
            if linked:
                return eid, "applied", {"followed": [e.id for e in linked]}
        return eid, ("applied" if len(special) or gave else "noop"), {}

    def _do_cut(self, ctx, act):
        ctx["cur_seen"] = list(dict.fromkeys(act["seen"] + act["at"]))
        eid = self._new_row(ctx, "tracklet_cut", {"tracklet": act["tracklet"], "at": act["at"], "seen": act["seen"],
                                                  "action": act, "version": ctx["version"],
                                                  "context": ctx["context"]})
        # 'one object all the way', said of detections on both sides of a cut point: every such statement says the same
        # thing about this point (no change here), so they are ONE obstacle and give way together (12.9)
        spanning = [o for o in sorted(self._one_obj) if o not in ctx["own"] and any(
            self._spans(self._one_obj[o], int(self._tl_of[a]), int(self._frame[a])) for a in act["at"])]
        if spanning:
            said = self._said(spanning)
            dv = next((x for x in (self._differing_views(ctx, o) for o in spanning) if x is not None), None)
            item = {"kind": "statement", "evidence": int(spanning[0]), "relation": "direct",
                    "author": said[0]["author"], "ts": said[0]["ts"], "statement": "one_object", "equivalent": said,
                    "differing_views": dv is not None, "tracklet": dv and dv["tracklet"], "look": dv and dv["look"],
                    "_groups": {int(spanning[0]): spanning}}
            give = self._resolve(ctx, item, [int(spanning[0])])
            if give is None:
                ctx["blocked"] = True
                return eid, "blocked", {}
            for s in give:
                self._supersede(s, eid, ctx)
        boundaries, seeds = [], set()
        self._followed = []
        try:
            for a in act["at"]:
                t = int(self._tl_of[a])
                d = self._dets_of(t)
                later = self._frame[d] >= self._frame[a]
                if later.all() or not later.any():
                    continue
                earlier_d, later_d = d[~later].copy(), d[later].copy()
                self._mark_special(later_d)
                prev = int(earlier_d[-1])
                c = self._split_tracklet(t, earlier_d, later_d, eid)
                boundaries.append({"parent": t, "child": c, "prev": prev, "at": int(a)})
                self._add_edge("different", prev, a, ctx["source"], None, eid)
                seeds |= {t, c}
            followed = self._followed
        finally:
            self._followed = None
        ctx["boundaries"] += [[b["parent"], b["child"]] for b in boundaries]
        if act.get("then_moves"):
            # a painted split / track split whose leaving part a later not_belong of this answer moves: that statement
            # separates the parts with its one partition (what happens to the others, docs/REDESIGN.md 15); the cut's
            # own `different` is met there (it is this answer's), not by a minimum cut of its own first
            self._recompute({t for t in seeds if t in self._tracklets})
        else:
            self._settle(ctx, eid, seeds)
        return eid, ("applied" if boundaries else "noop"), {"boundaries": boundaries, "followed": followed}

    def _do_one_object(self, ctx, act):
        ctx["cur_seen"] = act["seen"]
        eid = self._new_row(ctx, "one_object", {"tracklet": act["tracklet"], "seen": act["seen"], "action": act,
                                                "version": ctx["version"], "context": ctx["context"]})
        self._jk(self._one_obj, eid)
        self._one_obj[eid] = np.asarray(act["seen"], np.int64)
        return eid, "applied", {}

    def _do_member(self, ctx, act):
        rel = "same" if act["action"] == "belong" else "different"
        act = dict(act)
        oz = act.pop("_others_z", None)  # a redo's decided sets: used (no groups, no "Still" made again: its own
        # belong row replays itself), not stored again in the action
        sa, sb = act["a"], act["b"]
        ctx["cur_seen"] = sa["seen"] + sb["seen"]
        eid = self._new_row(ctx, "member", {"relation": rel, "a": sa, "b": sb, "action": act,
                                            "version": ctx["version"], "context": ctx["context"]})
        fa, fb = {}, {}
        for d in sa["seen"]:
            fa.setdefault(int(self._tl_of[d]), d)
        for d in sb["seen"]:
            fb.setdefault(int(self._tl_of[d]), d)
        before = {t: self._ident.get(t) for t in list(fa) + list(fb)}
        if rel == "same":
            anchors = {**fb, **fa}
            tls = list(dict.fromkeys(list(fa) + list(fb)))
            elig = [t for t in tls if self._eligible(t)]
            m, mdiffs = _Merger(self), {}
            for t in elig[1:]:
                r1, r2 = m.find(elig[0]), m.find(t)
                if r1 == r2:
                    continue
                c = self._run_checks(m.members(r1), m.members(r2), True)
                if c:
                    item = {"kind": "geometry", "check": c["kind"], "detail": c.get("detail") or {}}
                    if self._resolve(ctx, item, []) is None:
                        ctx["blocked"] = True
                        return eid, "blocked", {}
                for e in m.differents(r1, r2):  # a machine `different` between the two gives way
                    if e.source != "human":
                        mdiffs[e.id] = e
                m.union(r1, r2)
            for e in mdiffs.values():
                self._set_active(e, False, eid)
            for t in tls[1:]:
                self._add_edge("same", anchors[tls[0]], anchors[t], ctx["source"], None, eid)
            seeds = set(tls) | {x for e in mdiffs.values() for x in (e.ta, e.tb)}
            self._jk(self._member_st, eid)
            self._member_st[eid] = (rel, np.asarray(sa["seen"], np.int64), np.asarray(sb["seen"], np.int64))
            seeds |= self._voice([eid], eid)[0]
            self._settle(ctx, eid, seeds)
        else:
            for x, dx in fa.items():
                for y, dy in fb.items():
                    self._add_edge("different", dx, dy, ctx["source"], None, eid)
            self._jk(self._member_st, eid)
            self._member_st[eid] = (rel, np.asarray(sa["seen"], np.int64), np.asarray(sb["seen"], np.int64))
            self._voice([eid], eid)
            # where the person is (a split's moving part, `person_seen`: the person's other images on the screen): it
            # decides which side of the partition stays the person, exactly as a side b would, but it is NOT a
            # statement - no human link is kept to those images, so a later fix of the person never meets it. During
            # the settle they are scaffold links (ctx['scaffold']: never a chain end, see _settle); then dropped. What
            # holds the move afterwards is the partition's machine:direction links (docs/REDESIGN.md 15.1)
            ph: dict = {}
            for d in act.get("person_seen") or ():
                t = int(self._tl_of[d])
                if t >= 0 and t not in fa and t not in fb:
                    ph.setdefault(t, d)
            scaffold = [self._add_edge("different", dx, dy, ctx["source"], None, eid)
                        for dx in fa.values() for dy in ph.values()]
            ctx.setdefault("scaffold", set()).update(e.id for e in scaffold)
            ctx["cur_others"] = {"choices": act.get("others") or {}, "person": list(act.get("others_seen") or ()),
                                 "exact": bool(act.get("others_exact")) and ctx.get("stale", True), "z": oz}
            ctx["cur_rest_seen"] = list(sb["seen"]) + list(act.get("person_seen") or ())
            ctx["cur_compare"] = bool(act.get("compare"))
            try:
                self._settle(ctx, eid, set(fa) | set(fb) | set(ph), odd="a", group_own=True, isolate=set(fa))
                if not ctx["blocked"] and not any(o["statement"] == eid for o in ctx.get("others") or []):
                    self._apart_already(ctx, eid, fa, {**ph, **fb})
            finally:
                ctx["cur_others"] = None
                ctx["cur_rest_seen"] = None
                for e in scaffold:
                    self._drop_edge(e)
                ctx["scaffold"] -= {e.id for e in scaffold}
            for still in [s for s in ctx.get("still") or [] if s["statement"] == eid and not ctx["blocked"]]:
                # "Still <name>" for a part of the rest that fell apart: the person's own statement over the images of
                # both parts they saw as the person (docs/REDESIGN.md 15.2), in the same answer, its own row
                b_act = self._check_action({"action": "belong", "a": {"seen": still["a"], "tracklets": None},
                                            "b": {"seen": still["b"], "tracklets": None}}, False, ctx)
                b_act["still"] = still["group"]
                ctx["cur_action"] = "belong"
                try:
                    e2, st2, ex2 = self._do_member(ctx, b_act)
                finally:
                    ctx["cur_action"] = "not_belong"
                if ctx["blocked"]:
                    break
                ctx["actions"].append({"action": "belong", "evidence": e2, "status": st2 or "applied"})
                ctx["rows"].append((e2, st2 or "applied", ex2))
            got = [o for o in ctx.get("others") or [] if o["statement"] == eid]
            extra = {"others": self._others_record(got)} if got and not ctx["blocked"] else {}
            if not ctx["blocked"]:  # which side keeps the identity id (and label): the larger overlap, as always
                for x in sorted({i for i in before.values() if i is not None}):
                    if x in self._identities:
                        side = "a" if any(self._ident.get(t) == x for t in fa) else \
                            "b" if any(self._ident.get(t) == x for t in fb) else None
                        ctx["keeps"].append({"evidence": None if ctx["mode"] == "preview" else eid,
                                             "identity": x, "label": self._identities[x].label, "side": side})
            return eid, None, extra
        return eid, None, {}

    def _do_rename(self, ctx, act):
        ctx["cur_seen"] = [act["anchor"]]
        eid = self._new_row(ctx, "label", {"identity": act["identity"], "label": act["label"],
                                           "anchor": act["anchor"], "action": act, "version": ctx["version"],
                                           "context": ctx["context"]})
        t = int(self._tl_of[act["anchor"]])
        identity = self._ident.get(t) if t >= 0 else None
        if identity is None:
            return eid, "noop", {"previous": None}
        previous = self._identities[identity].label
        if previous == act["label"]:
            return eid, "noop", {"previous": previous}
        self._set_label(identity, act["label"])
        ctx["labels"].append(identity)
        return eid, "applied", {"previous": previous}

    def _do_looks(self, ctx, act):
        """A person's answer about the person's changes of clothes (de2.looks.said_looks reads the rows): one row,
        no membership change; the identity holding its images is marked changed (the journal names it), so every
        identity cache and the link ranking read the person's looks again."""
        seen = [d for x in act["looks"] for d in x]
        ctx["cur_seen"] = seen
        eid = self._new_row(ctx, "looks", {"identity": act["identity"], "said": act["said"], "looks": act["looks"],
                                           "bounds": act["bounds"], "seen": seen, "action": act,
                                           "version": ctx["version"], "context": ctx["context"]})
        self._touch_seen(seen)
        return eid, "applied", {}

    def _touch_seen(self, dets) -> None:
        """Mark the identities holding these detections changed by the current operation (nothing in them moves)."""
        for i in sorted({self._ident.get(int(self._tl_of[d])) for d in dets if int(self._tl_of[d]) >= 0} - {None}):
            if i in self._identities:
                self._jk(self._identities, i)

    def _do_lookalikes(self, ctx, act):
        """The labeler's "Add look-alike pieces" (de2.lookalikes): one row of the answer saying what was asked, and
        the links as the answer's MACHINE follow-up (rule ``lookalike``, ``follows`` = the answer): they are the
        machine's appearance links, never a person's statement (no human `same`, nothing a later rule treats as
        vouched), and undoing the answer withdraws them (``_undo_apply``); the State's checks refuse a link a human
        "not the same" or a measured conflict stands against (``changes['skipped']``). On a redo the undone answer's
        follow-up is committed again by ``_redo`` itself."""
        ctx["cur_seen"] = [int(e[1]) for e in act["edges"]]
        eid = self._new_row(ctx, "lookalikes", {"identity": act["identity"], "edges": act["edges"], "action": act,
                                                "version": ctx["version"], "context": ctx["context"]})
        if (ctx.get("context") or {}).get("redo") is not None:
            return eid, "applied", {}
        src = "machine:lookalike"
        payload = {"rule": "lookalike", "edges": act["edges"], "checks": True, "context": {"answer": ctx["answer"]},
                   "no_bridge": False, "follows": ctx["answer"]}
        mid = self._conn.execute(
            "INSERT INTO evidence(ts, author, source, kind, payload, status, result, retracts, follows) "
            "VALUES (?,?,?,?,?,?,?,?,?)", (ctx["ts"], ctx["author"], src, "same", json.dumps(payload), "pending",
                                           None, None, ctx["answer"])).lastrowid
        lst = [(int(a), int(b), float(sc)) for a, b, sc in act["edges"]]
        status, ch, _, _ = self._plan_machine(mid, src, lst, True, False)
        self._conn.execute("UPDATE evidence SET status=?, result=? WHERE id=?",
                           (status, json.dumps(ch, default=_jsonable), mid))
        skipped = [[int(x[0]), int(x[1]), str(x[3])] for x in ch.get("skipped") or []]
        return eid, status, {"machine": int(mid), "skipped": skipped}

    def _apply_edit(self, acts, ctx) -> None:
        handlers = {"verdict": self._do_verdict, "tracklet_not_object": self._do_verdict,
                    "verdict_range": self._do_verdict, "cut": self._do_cut,
                    "one_object": self._do_one_object, "belong": self._do_member, "not_belong": self._do_member,
                    "rename": self._do_rename, "lookalikes": self._do_lookalikes, "looks": self._do_looks}
        if self.BATCH and self._apply_batch(acts, ctx):
            return
        for k, raw in enumerate(acts):
            act = self._check_action(raw, ctx.get("stale", True), ctx)  # after the earlier actions of the edit
            ctx["cur_action"] = act["action"]
            n0 = self._trk["n"]
            eid, status, extra = handlers[act["action"]](ctx, act)
            if ctx["blocked"]:
                ctx["actions"].append({"action": act["action"], "evidence": eid, "status": "blocked"})
                ctx["blocked_at"] = k
                return
            if status is None:
                status = "applied" if self._trk["n"] > n0 or any(x[2] == eid for x in ctx["superseded"]) \
                    or any(e.cut_by == eid for e in (self._edges[i] for i in self._trk["active"])) else "noop"
            ctx["actions"].append({"action": act["action"], "evidence": eid, "status": status})
            ctx["rows"].append((eid, status, extra))
        exact = next((a.get("others") for a in acts if isinstance(a, dict) and a.get("others_exact")), None) \
            if ctx.get("stale", True) else None
        if exact is not None:  # every group the page showed is still a group of this answer (else: stale)
            shown = {g["key"] for o in ctx.get("others") or [] for g in o["groups"]}
            if set(exact) - shown:
                raise Stale(others=sorted(set(exact) - shown))
        self._standing_check(ctx)

    def _standing_check(self, ctx) -> None:
        """After all actions of an answer: its own human `same` links meet the standing measurements (State.standing,
        docs/REDESIGN.md 14 R4) once, whichever identities they are in. Shown as ONE geometry item (none when a geometry
        item of a join is already there: one warning per answer); accept 'geometry' passes it and the answer records
        what it accepted; otherwise the answer is blocked (NeedsAccept)."""
        if ctx["mode"] == "undo" or not self.standing:
            return
        if ctx.get("replay_accepts") is not None:
            # a redo: the state as it was before the undo, nothing more - exactly the pairs the original answer
            # recorded as accepted (none when it recorded none: its measured conflicts stay open, held, and are asked
            # about); the original effect is reproduced without asking again (docs/REDESIGN.md 14.1, 15.1)
            if ctx["replay_accepts"]:
                ctx["accepted_conflicts"] = [list(x) for x in ctx["replay_accepts"]]
            return
        if not any(self._edges[i].kind == "same" and self._edges[i].source == "human"
                   for s in ctx["own"] for i in self._by_ev.get(s, ())):
            return
        for fn in list(self.standing):
            got = fn(self, ctx)
            if not got:
                continue
            ok = ctx["mode"] == "preview" or ctx["accept_all"] or "geometry" in ctx["accept"]
            if not any(i["kind"] == "geometry" for i in ctx["against"]):
                ok = self._resolve(ctx, got["item"], []) is not None
            if not ok:
                ctx["blocked"] = True
                ctx["blocked_at"] = len(ctx["actions"])
                return
            # recorded ONLY for a person's own answer given now with the accept: never for an imported statement
            # (it did not see the measurement)
            if ctx["source"] == "human":
                ctx.setdefault("accepted_conflicts", []).extend(got.get("accepted") or [])

    BATCH = True  # tests switch it off to compare with the sequential plan

    def _apply_batch(self, acts, ctx) -> bool:
        """One answer of N `belong` (or N `not_belong`) statements with the same side b, each side a inside one person
        (a group accept, 'Not P' over a group, the bar over a selection): planned as ONE batch with ONE settle,
        when the plan is provably the one the statements make one after the other. For joins: every check is run
        per statement k against side b's person joined with the statements before it, as sequentially, and what
        fires is resolved in statement k's turn (the same `against` items; a refused one blocks at k, the statements
        before it standing). If a human `different` lies between, a side is not one person, an absorbed person is
        labeled, or side b's person would not keep its id, nothing has been touched and False sends the answer down
        the sequential path. A check marked ``local_in_time`` (it reads only the two groups' common instants) is
        given only the tracklets of the other group that overlap the statement's own time - the same result, read
        from a few tracklets instead of all of a large person's; one with ``quiet_unless`` (the appearance warning:
        None when side a has too few vectors) is not run where that says it is None. Rows, edges and the machine `different` that give
        way are made in the order the sequential path makes them (the same evidence ids, edge ids and undo); then one
        settle, which provably meets no violation (tests_de2/test_batch_plan.py compares both). docs/REDESIGN.md
        12.11"""
        if len(acts) < 2 or any(not isinstance(a, dict) for a in acts):
            return False
        kind = acts[0].get("action")
        if kind not in ("belong", "not_belong") or any(a.get("action") != kind for a in acts):
            return False
        norm = [self._check_action(a, ctx.get("stale", True), ctx) for a in acts]  # belongs never cut: all at once
        tb = norm[0]["b"]["tracklets"]
        if any(n["b"]["tracklets"] != tb for n in norm) or not tb:
            return False
        ident = self._ident
        p = ident.get(tb[0])
        if p is None or any(ident.get(t) != p or not self._eligible(t) for t in tb):
            return False
        sides = []
        for n in norm:
            ta = n["a"]["tracklets"]
            x = ident.get(ta[0]) if ta else None
            if x is None or any(ident.get(t) != x or not self._eligible(t) for t in ta):
                return False
            sides.append(x)
        mdiffs: dict = {}
        moved = set()  # the statements that join a person (the others find it joined already: noop, as one by one)
        fired: dict = {}  # statement -> what a check says against it (resolved in its turn, as one by one)
        if kind == "belong":
            if self._identities[p].label is None and any(self._identities[x].label for x in sides if x != p):
                return False
            weight = {}
            for x in set(sides) | {p}:
                weight[x] = sum(self._tracklets[t].n_ok for t in self._members[x])
            m = _Merger(self)
            rp = m.find(tb[0])
            def spans(tls):  # (ids, t0, t1) with t0 = -1 for a tracklet without an instant
                r = [self._tracklets[t] for t in tls]
                return (np.asarray(tls, np.int64), np.asarray([x.t0 if x.t0 is not None else -1 for x in r]),
                        np.asarray([x.t1 if x.t1 is not None else -1 for x in r]))

            bt, b0, b1 = spans(m.members(rp))  # side b's person joined with the statements so far, sorted
            for k, x in enumerate(sides):
                if x == p or m.find(norm[k]["a"]["tracklets"][0]) == rp:
                    continue  # already one: no check, no change (the sequential path's noop)
                if (weight[x], -x) >= (weight[p], -p):
                    return False
                rk = m.find(norm[k]["a"]["tracklets"][0])
                a_t, b_t = m.members(rk), bt.tolist()
                _, a0, a1 = spans(a_t)
                timed = a0 >= 0
                lo, hi = (int(a0[timed].min()), int(a1[timed].max())) if timed.any() else (1, 0)
                near = bt[(b0 >= 0) & (b0 <= hi) & (b1 >= lo)].tolist()
                for check in list(self.checks) + list(self.warnings):  # _run_checks, one statement at a time
                    quiet = getattr(check, "quiet_unless", None)  # says None from side a alone: not run
                    if quiet is not None and not quiet(self, a_t):
                        continue
                    c = check(self, a_t, near if getattr(check, "local_in_time", False) else b_t)
                    if c:
                        c = _conflict(c.get("kind", "seen_apart"), c.get("evidence", ()), c.get("detail"))
                        fired[k] = {"kind": "geometry", "check": c["kind"], "detail": c.get("detail") or {}}
                        break
                for e in m.differents(rk, rp):
                    if e.source == "human":
                        return False
                    mdiffs.setdefault(e.id, (k, e))
                rp = m.union(rk, rp)
                moved.add(k)
                ids, t0s, t1s = spans(a_t)
                order = np.argsort(np.concatenate([bt, ids]), kind="stable")
                bt, b0, b1 = (np.concatenate(v)[order] for v in ((bt, ids), (b0, t0s), (b1, t1s)))
        elif any(x == p for x in sides):
            return False
        # the plan is the sequential one: make it
        eids, seeds, keeps, blocked = [], set(), [], None
        for k, act in enumerate(norm):
            sa, sb = act["a"], act["b"]
            rel = "same" if kind == "belong" else "different"
            ctx["cur_action"], ctx["cur_seen"] = kind, sa["seen"] + sb["seen"]
            eid = self._new_row(ctx, "member", {"relation": rel, "a": sa, "b": sb, "action": act,
                                                "version": ctx["version"], "context": ctx["context"]})
            if k in fired and self._resolve(ctx, fired[k], []) is None:
                blocked = (k, eid)  # stops here, as one by one: the statements before it stand
                break
            eids.append(eid)
            fa, fb = {}, {}
            for d in sa["seen"]:
                fa.setdefault(int(self._tl_of[d]), d)
            for d in sb["seen"]:
                fb.setdefault(int(self._tl_of[d]), d)
            if kind == "belong":
                anchors = {**fb, **fa}
                tls = list(dict.fromkeys(list(fa) + list(fb)))
                gave = [e for j, e in mdiffs.values() if j == k]
                for e in gave:
                    self._set_active(e, False, eid)
                for t in tls[1:]:
                    self._add_edge("same", anchors[tls[0]], anchors[t], ctx["source"], None, eid)
                seeds |= set(tls) | {x for e in gave for x in (e.ta, e.tb)}
            else:
                for x, dx in fa.items():
                    for y, dy in fb.items():
                        self._add_edge("different", dx, dy, ctx["source"], None, eid)
                seeds |= set(fa) | set(fb)
                before = {t: ident.get(t) for t in list(fa) + list(fb)}
                keeps.append((eid, fa, fb, before))
            self._jk(self._member_st, eid)
            self._member_st[eid] = (rel, np.asarray(sa["seen"], np.int64), np.asarray(sb["seen"], np.int64))
            seeds |= self._voice([eid], eid)[0]
        moved &= set(range(len(eids)))
        tl0 = {k: norm[k]["a"]["tracklets"][0] for k in moved}
        was = {k: ident.get(t) for k, t in tl0.items()}
        if eids and (not self._settle(ctx, eids[-1], seeds) or ctx["blocked"]):
            raise RuntimeError("a batch that settles one by one did not settle at once")
        for eid, fa, fb, before in keeps:  # nothing moved: who keeps which id is what it was (as one by one)
            for x in sorted({i for i in before.values() if i is not None}):
                if x in self._identities:
                    side = "a" if any(ident.get(t) == x for t in fa) else \
                        "b" if any(ident.get(t) == x for t in fb) else None
                    ctx["keeps"].append({"evidence": None if ctx["mode"] == "preview" else eid,
                                         "identity": x, "label": self._identities[x].label, "side": side})
        active = [self._edges[i] for i in self._trk["active"]]
        for k, eid in enumerate(eids):
            changed = k in moved and ident.get(tl0[k]) != was[k]
            status = "applied" if changed or any(x[2] == eid for x in ctx["superseded"]) \
                or any(e.cut_by == eid for e in active) else "noop"
            ctx["actions"].append({"action": kind, "evidence": eid, "status": status})
            ctx["rows"].append((eid, status, {}))
        if blocked:
            ctx["blocked"] = True
            ctx["actions"].append({"action": kind, "evidence": blocked[1], "status": "blocked"})
            ctx["blocked_at"] = blocked[0]
        return True

    def _answer_changes(self, ctx) -> dict:
        """The effect of the attempt so far, from what each tracklet and detection belonged to when it began."""
        trk = self._trk
        parts_d, parts_b = [], []
        if trk["spec"]:
            sd = np.concatenate([d for d, _ in trk["spec"]])
            sb = np.concatenate([b for _, b in trk["spec"]])
            u, first = np.unique(sd, return_index=True)
            parts_d.append(u)
            parts_b.append(sb[first])
            spec = u
        else:
            spec = np.zeros(0, np.int64)
        for t, o in trk["tl"].items():
            if t not in self._tracklets or t >= ctx["next_tl0"]:
                continue
            d = np.asarray(self._dets_of(t), np.int64)
            if len(spec):
                d = d[~np.isin(d, spec)]
            ok = (self._flags[d] & OUT) == 0
            parts_d.append(d)
            parts_b.append(np.where(ok, -1 if o is None else o, -1).astype(np.int64))
        ch = {"merged": [], "split": [], "cut": [list(x) for x in ctx["boundaries"]], "identities": [], "dets": 0,
              "ranges": [], "groups": []}
        if parts_d:
            d = np.concatenate(parts_d)
            before = np.concatenate(parts_b)
            after = self._det_identity(d)
            moved = before != after
            ch["dets"] = int(moved.sum())
            tt = self._t[d].astype(np.int64)
            ranges: dict = {}
            for arr in (before, after):
                sel = moved & (arr >= 0) & (tt >= 0)
                for i in np.unique(arr[sel]).tolist():
                    x = tt[sel & (arr == i)]
                    r = ranges.get(i)
                    ranges[i] = [min(r[0], int(x.min())), max(r[1], int(x.max()))] if r else [int(x.min()),
                                                                                             int(x.max())]
            ch["ranges"] = [[int(i), a, b] for i, (a, b) in sorted(ranges.items())]
            pairs = sorted({(int(o), int(n)) for o, n in zip(before[moved].tolist(), after[moved].tolist())
                            if o >= 0 and n >= 0})
            for o, n in pairs:
                (ch["split"] if o in self._identities else ch["merged"]).append([o, n] if o in self._identities
                                                                                 else [n, o])
            ids = set(np.unique(before[moved]).tolist()) | set(np.unique(after[moved]).tolist())
            ch["identities"] = sorted((ids - {-1}) | set(ctx["labels"]))
            new_ids = sorted({int(n) for n in np.unique(after).tolist()
                              if n >= ctx["next_id0"] and n in self._identities})
            for n in new_ids:
                came = sorted({int(o) for o in np.unique(before[after == n]).tolist() if o >= 0})
                ch["groups"].append({"identity": n, "tracklets": sorted(self._members[n]), "from": came})
        else:
            ch["identities"] = sorted(set(ctx["labels"]))
        return ch

    def _plan_from(self, ctx) -> dict:
        eff = self._answer_changes(ctx)
        cut, back = [], []
        for i, was in sorted(self._trk["active"].items()):
            e = self._edges[i]
            if e.source == "human" or bool(was) == bool(e.active):
                continue
            info = {"id": e.id, "kind": e.kind, "rule": e.source, "ta": e.ta, "tb": e.tb, "score": e.score}
            (cut if was else back).append(info)
        against = [{k: v for k, v in i.items() if k not in ("_others", "_groups")} for i in ctx["against"]]
        for i in against:
            if i["kind"] == "chain":
                i["nodes"] = [self._chain_node(ctx, t) for t in i["tracklets"]]
        cause = ctx["cause"]
        needs_accept = any(i["kind"] == "geometry" or (i["kind"] == "statement" and cause not in [
            x["evidence"] for x in i.get("equivalent") or [{"evidence": i["evidence"]}]]) for i in against)
        # what gave way, one entry per equivalence set (a set that gave way together is ONE earlier answer said
        # several times); statements that gave way on their own (a verdict overridden) are sets of one
        sup = [s for s, _, _ in ctx["superseded"]]
        grouped = [[s for s in g if s in sup] for g in ctx["gave_way"]]
        grouped = [g for g in grouped if g]
        inside = {s for g in grouped for s in g}
        gave_way = grouped + [[s] for s in sup if s not in inside]
        needs_choice = any(i["kind"] == "chain" and not i.get("gives_way") for i in against)
        preview = ctx["mode"] == "preview"
        last = {}
        for o in ctx.get("others") or []:  # the plan each moving statement applied (the last one it computed)
            last[(o["statement"], o["identity"])] = o
        others = [{k: v for k, v in o.items() if k not in ("statement", "follow", "unassoc", "withdrawn")}
                  | {"statement": None if preview else o["statement"]}
                  for o in last.values() if o.get("shown") and o.get("groups")]
        return {"version": ctx["version"], "answer": None if preview else ctx["answer"],
                "actions": [dict(a, evidence=None if preview else a["evidence"]) for a in ctx["actions"]],
                "effect": eff, "machine": {"cut": cut, "reactivated": back}, "against": against,
                "superseded": sup, "gave_way": gave_way, "keeps": ctx["keeps"], "flipped": ctx["flipped"],
                "needs_accept": needs_accept, "needs_choice": needs_choice, "blocked": bool(ctx["blocked"]),
                "others": others, "silent": self._silent_now(ctx)}

    def _silent_now(self, ctx) -> list:
        """[{evidence, tracklets}]: the earlier answers (not this answer's own, still in force) that this answer left
        with nothing to say about a tracklet - every image they saw there is flagged out now (_voice)."""
        out: dict = {}
        for x in ctx.get("silent") or ():
            s = x["evidence"]
            if s in ctx["own"] or s not in self._member_st:
                continue
            rel, sa, sb = self._member_st[s]
            seen = np.r_[sa, sb]
            ok = seen[(self._flags[seen] & SILENT) == 0]
            speaks = set(self._tl_of[ok].tolist())
            tls = [t for t in x["tracklets"] if t not in speaks]
            if tls:
                out.setdefault(s, set()).update(tls)
        return [{"evidence": s, "tracklets": sorted(t)} for s, t in sorted(out.items())]

    def _chain_node(self, ctx, t: int) -> dict:
        """A chain's tracklet as it is INSIDE the answer (a preview is rolled back before a page reads it, and a part
        the answer cuts off exists only inside it): camera, time, size, a few usable detections evenly over its time,
        and ``cut_from`` (the tracklet it was cut from) for a part this answer creates."""
        r = self._tracklets.get(int(t))
        if r is None:
            return {"tracklet": int(t), "camera": None, "t0": None, "t1": None, "n": 0, "dets": [], "cut_from": None}
        d = np.asarray(self._dets_of(int(t)), np.int64)
        ok = d[(self._flags[d] & OUT) == 0] if len(d) else d
        pool = ok if len(ok) else d
        k = min(config.EDIT_CHAIN_DETS, len(pool))
        dets = [int(pool[j]) for j in np.unique(np.linspace(0, len(pool) - 1, k).round().astype(int))] if k else []
        start = self._start_tracklet(ctx, int(t))
        return {"tracklet": int(t), "camera": r.camera, "t0": r.t0, "t1": r.t1, "n": r.n, "dets": dets,
                "cut_from": start if start != int(t) else None}

    def _finish_edit(self, ctx, plan, undo_extra=None) -> "Answer":
        """Write the rows' statuses and results, commit (one SQLite transaction + staged arrays), notify."""
        conn = self._conn
        rows = list(ctx["rows"])
        for eid, status, extra in rows:
            res = dict(extra)
            res["superseded"] = [[s, prev] for s, prev, by in ctx["superseded"] if by == eid]
            if eid == ctx["answer"]:
                res["answer"] = {"effect": plan["effect"], "superseded": plan["superseded"],
                                 "gave_way": plan["gave_way"],
                                 "accept": sorted(map(str, ctx["accept"])) if not ctx["accept_all"] else True,
                                 "give_way": sorted(ctx["give_way"]), "cause": ctx["cause"],
                                 "flipped": plan["flipped"], "against": [
                                     {k: v for k, v in i.items() if k in ("kind", "evidence", "relation", "check")}
                                     for i in plan["against"]]}
                if ctx.get("accepted_conflicts"):  # measured conflicts this answer was accepted across (14, R4):
                    # per pair the two detections of its strongest instant, packed like a range verdict's ids
                    flat = [int(x) for pair in ctx["accepted_conflicts"] for x in pair]
                    res["answer"]["accepted_conflicts_z"] = pack_ints(flat)
                    res["answer"]["accepted_conflicts_n"] = len(flat) // 2
                if undo_extra:
                    res.update(undo_extra)
                if ctx["labels"] or any(lb is not None for lb, _ in self._trk["labels"].values()):  # for undo
                    res["answer"]["labels"] = [[lb, mem] for _, (lb, mem) in sorted(self._trk["labels"].items())]
            conn.execute("UPDATE evidence SET status=?, result=? WHERE id=?",
                         (status, json.dumps(res, default=_jsonable), eid))
        published = False
        try:
            dirty = set(self._dirty)
            touched = self._journal_touched(self._j)
            staged = self._stage_arrays()
            conn.execute("COMMIT")
            published = True
            self._j, self._trk = None, None
            self._publish_arrays(staged)
            self._bump(touched, dirty)
        except BaseException:
            if not published:
                self._abort()
            else:
                self._j, self._trk = None, None
                self._load()  # moves the epoch (everything)
            raise
        eff = plan["effect"]
        changes = {k: eff[k] for k in ("merged", "split", "cut", "identities", "dets", "ranges")}
        changes["detached"] = sorted({t for g in eff["groups"] for t in g["tracklets"]})
        changes.update(groups=eff["groups"], retried=[], answer=ctx["answer"])
        return Answer(ctx["answer"], [eid for eid, _, _ in rows],
                      [Outcome(eid, status, dict(extra), None) for eid, status, extra in rows], changes,
                      eff["groups"], plan["superseded"], plan)

    def _notify(self, answer: "Answer") -> "Answer":
        with self._lock:
            listeners = list(self._listeners)
        outcome = Outcome(answer.answer, "applied", answer.changes, None)
        for fn in listeners:
            try:
                fn(outcome)
            except Exception:  # a listener never breaks an answer that is already committed
                log.exception("state listener failed")
        return answer

    def preview(self, edit, author, give_way=None, context=None, source="human") -> dict:
        """What `edit` would do, computed without changing anything (a dry run, rolled back). See the module
        docstring for the Plan. Direct statements and geometry are shown as giving way (as with accept=True); a chain
        blocks the edit there unless `give_way` names a link."""
        with self._lock:
            return self._preview_locked(self._edit_list(edit), author, give_way, context, source)

    def _preview_locked(self, acts, author, give_way, context, source, stale=True) -> dict:
        ctx = self._ctx("preview", author, True, give_way, context, None, source)
        ctx["stale"] = stale
        self._begin(ctx)
        try:
            self._apply_edit(acts, ctx)
            return self._plan_from(ctx)
        finally:
            self._abort()

    def commit(self, edit, author, accept=False, give_way=None, ts=None, context=None, source="human") -> "Answer":
        """Apply `edit` as ONE answer (all of it or nothing). accept: True, or the evidence ids (and/or 'geometry')
        the person accepted to give way; give_way: evidence ids of the chain links the person named; context:
        {'cause': evidence id of the statement that raised the prompt, ...}. Raises NeedsAccept / NeedsChoice (with
        the fresh plan) when more stands against it than these cover; Stale / EditError for an invalid edit."""
        with self._lock:
            answer = self._commit_locked(self._edit_list(edit), author, accept, give_way, ts, context, source)
        return self._notify(answer)

    def _commit_locked(self, acts, author, accept, give_way, ts, context, source, before=None,
                       after=None, stale=True) -> "Answer":
        ctx = self._ctx("commit", author, accept, give_way, context, ts, source)
        ctx["stale"] = stale
        self._begin(ctx)
        try:
            if before is not None:
                before(ctx)
            self._apply_edit(acts, ctx)
            blocked = ctx["blocked"]
            if after is not None and not blocked:
                after(ctx)
            plan = None if blocked else self._plan_from(ctx)
        except BaseException:
            self._abort()
            raise
        if blocked:
            self._abort()
            plan = self._preview_locked(acts, author, give_way, context, source, stale)
            raise (NeedsChoice if plan["needs_choice"] else NeedsAccept)(plan)
        return self._finish_edit(ctx, plan)

    def undo(self, answer_id: int, author, ts=None, context=None, source="human") -> "Answer":
        """Undo answer `answer_id` in one atomic step: everything it caused is restored (see the module docstring);
        refuses with EditError('edit.undo_blocked', ...) rather than half-undo. Undo of an undo re-applies."""
        with self._lock:
            rows = [self._row_to_evidence(r) for r in self._conn.execute(
                "SELECT * FROM evidence WHERE answer=? ORDER BY id", (int(answer_id),))]
            if not rows:
                raise KeyError(answer_id)
            if rows[0]["kind"] == "undo":
                return self._notify(self._redo(rows[0], author, ts, context, source))
            if any(r["status"] == "retracted" for r in rows):
                raise EditError("edit.already_undone", answer=int(answer_id))
            ctx = self._ctx("undo", author, False, None, context, ts, source)
            self._begin(ctx)
            try:
                eid = self._new_row(ctx, "undo", {"target": int(answer_id), "context": ctx["context"]})
                extra = self._undo_apply(ctx, eid, rows)
                ctx["actions"].append({"action": "undo", "evidence": eid, "status": "applied"})
                ctx["rows"].append((eid, "applied", extra))
                plan = self._plan_from(ctx)
            except BaseException:
                self._abort()
                raise
            answer = self._finish_edit(ctx, plan)
        return self._notify(answer)

    def undo_preview(self, answer_id: int, author, source="human") -> dict:
        """What undo(answer_id) would do, computed without changing anything (the same steps, rolled back): the plan
        (``effect``: detections that change back, ...) plus ``restored`` (statements in force again) and
        ``followups`` (machine follow-up rows it withdraws). Raises exactly what undo would (``edit.undo_blocked``,
        ``edit.already_undone``, KeyError); an undo row itself is not previewed (``edit.unknown_answer``)."""
        with self._lock:
            rows = [self._row_to_evidence(r) for r in self._conn.execute(
                "SELECT * FROM evidence WHERE answer=? ORDER BY id", (int(answer_id),))]
            if not rows:
                raise KeyError(answer_id)
            if rows[0]["kind"] == "undo":
                raise EditError("edit.unknown_answer", answer=int(answer_id))
            if any(r["status"] == "retracted" for r in rows):
                raise EditError("edit.already_undone", answer=int(answer_id))
            ctx = self._ctx("undo", author, False, None, None, None, source)
            self._begin(ctx)
            try:
                eid = self._new_row(ctx, "undo", {"target": int(answer_id), "context": None})
                extra = self._undo_apply(ctx, eid, rows)
                plan = self._plan_from(ctx)
                plan["answer"] = None
                plan["restored"] = [int(x) for x in extra.get("restored") or []]
                plan["followups"] = [int(x) for x in extra.get("followups") or []]
                return plan
            finally:
                self._abort()

    def _caused_by(self, ids) -> list:
        """Answers in force given in reply to one of these statements (context cause), oldest first."""
        out = []
        for aid, payload in self._conn.execute(
                "SELECT answer, payload FROM evidence WHERE answer IS NOT NULL AND kind<>'undo' "
                "AND status IN ('applied','noop') AND payload LIKE '%\"cause\"%' ORDER BY id"):
            if aid in ids:
                continue
            cause = (json.loads(payload or "{}").get("context") or {}).get("cause")
            if cause is not None and int(cause) in ids and aid not in out:
                out.append(int(aid))
        return out

    def followups(self, answer_id: int, live: bool = True) -> list[dict]:
        """Machine commits recorded as the follow-up of an answer (``add_machine_edges(follows=...)``), oldest first;
        live: only those in force."""
        q = "SELECT * FROM evidence WHERE follows=?" + (" AND status IN ('applied','noop')" if live else "")
        with self._lock:
            return [self._row_to_evidence(r) for r in self._conn.execute(q + " ORDER BY id", (int(answer_id),))]

    def _undo_apply(self, ctx, eid, rows) -> dict:
        ids = {r["id"] for r in rows}
        last = max(ids)
        deps = self._caused_by(ids)
        if deps:  # a person answered a prompt this answer raised: that answer goes first
            raise EditError("edit.undo_blocked", why="answered_after", evidence=deps)
        fol, fol_edges, seeds, fol_labels = [], 0, set(), []
        for r in self.followups(rows[0]["answer"]):  # the machine follow-up goes with the answer
            fol_labels += (r["result"] or {}).get("labels") or []
            for i in list(self._by_ev.get(r["id"], ())):
                e = self._edges[i]
                if e.active:
                    self._set_active(e, False, eid)
                    seeds |= {e.ta, e.tb}
                    fol_edges += 1
            self._conn.execute("UPDATE evidence SET status='retracted' WHERE id=?", (r["id"],))
            fol.append(r["id"])
        if seeds:
            self._recompute({t for t in seeds if t in self._tracklets})
        bnds = [b for r in rows if r["kind"] == "tracklet_cut" for b in (r["result"] or {}).get("boundaries", [])]
        followed = {x for r in rows for x in (r["result"] or {}).get("followed", [])}
        for b in reversed(bnds):
            p, c = b["parent"], b["child"]
            dp = self._dets_of(p) if p in self._tracklets else ()
            dc = self._dets_of(c) if c in self._tracklets else ()
            if not len(dp) or not len(dc) or int(dp[-1]) != b["prev"] or int(dc[0]) != b["at"]:
                later = [r[0] for r in self._conn.execute(
                    "SELECT id, result FROM evidence WHERE id>? AND kind IN ('cut','tracklet_cut') "
                    "AND status IN ('applied','noop')", (last,))
                    if any(x.get("parent") in (p, c) or x.get("child") in (p, c)
                           for x in [(json.loads(r[1] or "{}").get("boundary") or {})]
                           + list(json.loads(r[1] or "{}").get("boundaries") or []))]
                raise EditError("edit.undo_blocked", why="cut_changed", tracklets=[p, c], evidence=later)
            deps = sorted({e.evidence for x in (p, c) for e in (self._edges[i] for i in self._adj.get(x, ()))
                           if e.active and e.source == "human" and e.evidence > last and e.evidence not in ids})
            if deps:
                raise EditError("edit.undo_blocked", why="depends_on_cut", tracklets=[p, c], evidence=deps)
        for r in rows:  # the answer's own links, and those it added to earlier statements at a cut
            for i in list(self._by_ev.get(r["id"], ())):
                e = self._edges[i]
                if e.active:
                    self._set_active(e, False, eid)
                    seeds |= {e.ta, e.tb}
        for i in followed:
            e = self._edges.get(i)
            if e is not None and e.active:
                self._set_active(e, False, eid)
                seeds |= {e.ta, e.tb}
        vdets = []
        for r in rows:
            for d in (self._rejects, self._member_st, self._one_obj):
                if r["id"] in d:
                    self._jk(d, r["id"])
                    d.pop(r["id"])
            if r["kind"] == "verdict":
                vdets.append(statement_dets(r["payload"]))
            if r["kind"] == "looks":  # the person's looks are read again without it
                self._touch_seen(r["payload"].get("seen") or [])
            if r["kind"] == "label" and r["status"] == "applied":
                t = int(self._tl_of[r["payload"]["anchor"]])
                i = self._ident.get(t) if t >= 0 else None
                if i is not None and self._identities[i].label == r["payload"]["label"]:
                    self._set_label(i, (r["result"] or {}).get("previous"))
                    ctx["labels"].append(i)
        restored = []
        for r in rows:  # what the answer superseded comes back, with its links
            for s, prev in (r["result"] or {}).get("superseded", []):
                srow = self.evidence(s)
                if srow is None or srow["status"] != "superseded" or srow["superseded_by"] != r["id"]:
                    continue
                self._conn.execute("UPDATE evidence SET status=?, superseded_by=NULL WHERE id=?", (prev, s))
                p = srow["payload"]
                if srow["kind"] in ("reject", "verdict"):
                    self._jk(self._rejects, s)
                    excl = srow["kind"] == "verdict"
                    self._rejects[s] = (statement_dets(p),
                                        VERDICTS[p["verdict"]] if excl else REJECT_BITS[p["reason"]], excl)
                    vdets.append(statement_dets(p))
                elif srow["kind"] == "member":
                    self._jk(self._member_st, s)
                    self._member_st[s] = (p["relation"], np.asarray(p["a"]["seen"], np.int64),
                                          np.asarray(p["b"]["seen"], np.int64))
                elif srow["kind"] == "one_object":
                    self._jk(self._one_obj, s)
                    self._one_obj[s] = np.asarray(p["seen"], np.int64)
                for i in list(self._by_ev.get(s, ())):
                    e = self._edges[i]
                    if not e.active and e.cut_by in ids and i not in followed:
                        self._set_active(e, True, None)
                        seeds |= {e.ta, e.tb}
                restored.append(s)
        gone, credit, rejoined = [], [], []
        for b in reversed(bnds):  # cuts re-join
            p, c = b["parent"], b["child"]
            for i in sorted(self._adj.get(c, ())):
                e = self._edges[i]
                if e.active and (e.other(c) == p or (e.source != "human" and e.evidence > last)):
                    self._set_active(e, False, eid)
                    seeds |= {e.ta, e.tb}
            self._mark_special(self._dets_of(c))
            oc, w = self._rejoin(p, c)
            gone.append(oc)
            credit.append((p, oc, w))
            seeds.add(p)
            seeds.discard(c)
            rejoined.append([p, c])
        if vdets:
            d = np.unique(np.concatenate(vdets))
            new = self._fold_flags(d)
            ch = new != self._flags[d]
            if ch.any():
                self._mark_special(d[ch])
                self._ja(self._flags, d[ch])
                self._flags[d[ch]] = new[ch]
                self._dirty.add("flags")
                tls = {int(t) for t in np.unique(self._tl_of[d[ch]]) if t >= 0}
                for t in sorted(tls):
                    self._refresh_tracklet(t)
                seeds |= tls
        # the flags, the tracklets and the statements in force are as before the answer: every answer that saw images
        # there speaks by them again (_voice) - one the undone verdict had silenced comes back, with its links
        seeds |= self._voice(self._stmts_on({t for t in seeds if t in self._tracklets}) | set(restored), eid)[0]
        seeds = {t for t in seeds if t in self._tracklets}
        # the identity the answer's moves named gets its number back: its rest kept it in the answer (15.1)
        keep_back = set()
        for r in rows:
            pb = (r["payload"] or {}).get("b") or {}
            if r["kind"] != "member" or (r["payload"] or {}).get("relation") != "different" or pb.get("identity") is None:
                continue
            for d in pb.get("seen") or ():
                t = int(self._tl_of[int(d)]) if 0 <= int(d) < self.n_det else -1
                if t >= 0 and self._ident.get(t) == int(pb["identity"]):  # still holding the number it named
                    keep_back.add(t)
        self._recompute(seeds, gone, credit, keep_back)
        m = _Merger(self)  # machine links the answer cut come back where nothing forbids
        back = []
        for r in sorted(ids):
            for i in sorted(self._by_cut.get(r, ())):
                e = self._edges[i]
                if e.active or e.source == "human" or e.ta == e.tb or e.evidence in restored:
                    continue
                r1, r2 = m.find(e.ta), m.find(e.tb)
                if e.kind == "same":
                    if r1 != r2 and self._eligible(e.ta) and self._eligible(e.tb):
                        if m.differents(r1, r2):
                            continue
                        m.union(r1, r2)
                elif r1 == r2:
                    continue
                else:
                    m.extra.add(e.id)
                back.append(e)
        for e in back:
            self._set_active(e, True, None)
            seeds |= {e.ta, e.tb}
        if not self._settle(ctx, eid, seeds, keep=keep_back):
            item = ctx["against"][-1] if ctx["against"] else {}
            raise EditError("edit.undo_blocked", why="contradiction",
                            evidence=list(item.get("_others") or ([item["evidence"]] if item.get("evidence") else [])))
        self._restore_labels(ctx, fol_labels)  # names as before the follow-up, then as before the answer
        self._restore_labels(ctx, ((rows[0]["result"] or {}).get("answer") or {}).get("labels"))
        self._conn.executemany("UPDATE evidence SET status='retracted', superseded_by=NULL WHERE id=?",
                               [(i,) for i in sorted(ids)])
        return {"target": rows[0]["answer"], "restored": restored, "rejoined": rejoined,
                "reactivated": [e.id for e in back], "followups": fol, "followup_edges": fol_edges}

    def _label_groups(self, tracklets) -> list | None:
        """[[label, tracklets]] of the identities of these tracklets, when one of them has a label (else None)."""
        ids = sorted({self._ident.get(t) for t in tracklets if t >= 0} - {None})
        out = [[self._identities[i].label, sorted(self._members[i])] for i in ids]
        return out if any(lb is not None for lb, _ in out) else None

    def _restore_labels(self, ctx, groups) -> None:
        """Names go back with the tracklets: each identity an answer touched had (label, tracklets) before it; the
        identity holding most of those tracklets now gets that label, the others it reached get none."""
        if not groups:
            return
        want: dict = {}
        best: dict = {}
        reached = set()
        for label, mem in groups:
            count = defaultdict(int)
            for t in mem:
                i = self._ident.get(t)
                if i is not None:
                    count[i] += 1
            reached |= set(count)
            if count:
                i = max(count, key=lambda x: (count[x], -x))
                if count[i] > best.get(i, 0):
                    want[i], best[i] = label, count[i]
        moved = {label for label, _ in groups if label is not None}
        for i in sorted(reached):
            if i not in self._identities or self._identities[i].label == want.get(i):
                continue
            if i in want or self._identities[i].label in moved:  # a name this answer had moved goes back
                self._set_label(i, want.get(i))
                ctx["labels"].append(i)

    def _redo(self, urow, author, ts, context, source) -> "Answer":
        """Undo of an undo: the undone answer's actions are committed again (a new answer), anchored on the
        detections they saw; what that answer had superseded gives way again (nothing else)."""
        if urow["status"] != "applied":
            raise EditError("edit.already_redone", answer=int(urow["id"]))
        target = urow["payload"]["target"]
        orig = [self._row_to_evidence(r) for r in self._conn.execute(
            "SELECT * FROM evidence WHERE answer=? ORDER BY id", (target,))]
        acts = []
        for r in orig:
            a = (r["payload"] or {}).get("action")
            if a is not None:
                if a.get("action") == "verdict_range" and r["payload"].get("dets_z"):
                    a = dict(a, _dets_z=r["payload"]["dets_z"])  # what it covered, not what the range spans now
                oth = (r["result"] or {}).get("others")
                if a.get("action") == "not_belong" and oth:  # what followed / became unassigned, as decided then
                    a = dict(a, _others_z={"follow": oth.get("follow_z"), "unassoc": oth.get("unassoc_z")})
                acts.append(a)
        sup = [int(s) for r in orig for s, _ in (r["result"] or {}).get("superseded", [])]
        # the same choices as the answer made: the chain links it named, accept for what it accepted
        named = [s for s in ((orig[0]["result"] or {}).get("answer") or {}).get("give_way") or [] if s in sup]

        fol = [r for r in (self.evidence(i) for i in (urow["result"] or {}).get("followups", [])) if r]

        orig_ans = ((orig[0]["result"] or {}).get("answer") or {}) if orig else {}
        z = orig_ans.get("accepted_conflicts_z")
        flat = unpack_ints(z).tolist() if z else []
        replay = [[int(flat[k]), int(flat[k + 1])] for k in range(0, len(flat) - 1, 2)]

        def mark(ctx):
            ctx["replay_accepts"] = replay  # what THAT answer accepted, nothing more
            self._conn.execute("UPDATE evidence SET status='retracted' WHERE id=?", (urow["id"],))

        def follow(ctx):  # the machine follow-up the undo withdrew is committed again, as the new answer's
            for r in fol:
                p = dict(r["payload"], follows=ctx["answer"])
                lst = [(int(a), int(b), None if s is None else float(s)) for a, b, s in p["edges"]]
                eid = self._conn.execute(
                    "INSERT INTO evidence(ts, author, source, kind, payload, status, result, retracts, follows) "
                    "VALUES (?,?,?,?,?,?,?,?,?)", (ctx["ts"], r["author"], r["source"], "same", json.dumps(p),
                                                   "pending", None, None, ctx["answer"])).lastrowid
                labels = self._label_groups({int(self._tl_of[x]) for e in lst for x in e[:2] if x < self.n_det})
                status, ch, _, _ = self._plan_machine(eid, r["source"], lst, bool(p.get("checks", True)),
                                                      bool(p.get("no_bridge")))
                if labels:
                    ch = dict(ch, labels=labels)
                self._conn.execute("UPDATE evidence SET status=?, result=? WHERE id=?",
                                   (status, json.dumps(ch, default=_jsonable), eid))

        was = dict((orig[0]["payload"] or {}).get("context") or {}) if orig else {}
        return self._commit_locked(acts, author, sup + ["geometry"], named, ts, {**was, **(context or {}),
                                                                             "redo": target},
                                   source, before=mark, after=follow, stale=False)

    def overrides(self, author=None, other_only=False, limit=500) -> list[dict]:
        """The log of supersessions, newest first: {evidence, kind, author, ts (the statement that gave way), by,
        by_author, by_ts, answer, other_author, undone (the overriding answer was undone)}."""
        with self._lock:
            out = []
            for eid, a, ts, status, answer, result in self._conn.execute(
                    "SELECT id, author, ts, status, answer, result FROM evidence WHERE answer IS NOT NULL "
                    "AND kind<>'undo' AND result LIKE '%superseded%' ORDER BY id DESC"):
                for s, _prev in (json.loads(result) or {}).get("superseded", []):
                    r = self._conn.execute("SELECT author, ts, kind FROM evidence WHERE id=?", (s,)).fetchone()
                    item = {"evidence": s, "kind": r[2], "author": r[0], "ts": r[1], "by": eid, "by_author": a,
                            "by_ts": ts, "answer": answer, "other_author": r[0] != a, "undone": status == "retracted"}
                    if (author is None or author in (a, r[0])) and (not other_only or item["other_author"]):
                        out.append(item)
                if len(out) >= limit:
                    break
            return out[:limit]

    # ------------------------------------------------------------------ rebuild / verify
    def _scratch(self):
        """Identities from scratch over eligible tracklets and active `same` edges, ids kept by overlap."""
        uf = UnionFind()
        elig = [t for t in self._tracklets if self._eligible(t)]
        for t in elig:
            uf.add(t)
        for e in self._edges.values():
            if e.active and e.kind == "same" and self._eligible(e.ta) and self._eligible(e.tb):
                uf.union(e.ta, e.tb)
        groups = defaultdict(list)
        for t in elig:
            groups[uf.find(t)].append(t)
        comps = sorted((sorted(g) for g in groups.values()), key=lambda c: c[0])
        ids, nxt, _ = _assign_ids(comps, self._ident.get, lambda t: self._tracklets[t].n_ok, self._next_identity)
        return comps, ids, nxt

    def rebuild(self) -> int:
        """Recompute identities from tracklets and active edges from scratch and store them (no evidence row).
        Returns the number of tracklets whose identity changed (0 when the incremental state was right)."""
        with self._lock:
            comps, ids, nxt = self._scratch()
            new_of = {t: cid for cid, comp in zip(ids, comps) for t in comp}
            changed = [t for t in self._tracklets if self._ident.get(t) != new_of.get(t)]
            try:
                self._conn.execute("BEGIN IMMEDIATE")
                self._next_identity = nxt
                old = dict(self._identities)
                self._identities, self._members = {}, defaultdict(set)
                for t, r in self._tracklets.items():
                    r.identity = self._ident[t] = new_of.get(t)
                for cid, comp in zip(ids, comps):
                    r = old.get(cid) or _Identity()
                    if cid not in old:
                        r.id, r.cls, r.label = cid, config.DEFAULT_CLS, None
                    self._identity_record(r, comp)
                    self._identities[cid] = r
                    self._members[cid] = set(comp)
                self._conn.execute("DELETE FROM identities")
                self._conn.executemany("INSERT INTO identities VALUES (?,?,?,?,?,?,?,?)",
                                       [r.row() for r in self._identities.values()])
                self._conn.executemany("UPDATE tracklets SET identity=? WHERE id=?",
                                       [(new_of.get(t), t) for t in changed])
                self._set_meta("next_identity", nxt)
                self._conn.execute("COMMIT")
            except BaseException:
                if self._conn.in_transaction:
                    self._conn.execute("ROLLBACK")
                self._load()  # moves the epoch (everything)
                raise
            self._bump(None)
            return len(changed)

    def verify(self) -> bool:
        """Assert that the incremental state equals a rebuild from scratch, that memory equals the files, and the
        invariants hold. Raises AssertionError listing the problems."""
        with self._lock:
            bad: list[str] = []
            comps, ids, _ = self._scratch()
            new_of = {t: cid for cid, comp in zip(ids, comps) for t in comp}
            for t in self._tracklets:
                if self._ident.get(t) != new_of.get(t):
                    bad.append(f"tracklet {t}: identity {self._ident.get(t)} != rebuilt {new_of.get(t)}")
            if set(self._identities) != set(ids):
                bad.append(f"identity ids differ from rebuild: {sorted(set(self._identities) ^ set(ids))[:10]}")
            for cid, comp in zip(ids, comps):
                if set(comp) != self._members.get(cid, set()):
                    bad.append(f"identity {cid}: members differ")
            # arrays on disk and per-tracklet statistics
            if not np.array_equal(np.load(self.ws.tracklet_of_npy), self._tl_of):
                bad.append("tracklet_of.npy differs from memory")
            if not np.array_equal(np.load(self.ws.flags_npy), self._flags):
                bad.append("flags.npy differs from memory")
            with np.load(self.ws.det_npz, allow_pickle=False) as z:
                for k, v in self._cols.items():
                    disk = z[k] if k in z.files else np.zeros(len(z["cam"]), v.dtype)
                    if not np.array_equal(disk, v):
                        bad.append(f"det.npz column {k} differs from memory")
            if not (len(self._tl_of) == len(self._flags) == self.n_det == len(self._cam)):
                bad.append("detection arrays of different lengths")
            order, sids, starts, counts = _segments(self._tl_of, self._frame, self._idx)
            stats = _segment_stats(order, starts, counts, self._t, self._frame, self._clear, self._flags)
            if set(sids.tolist()) - set(self._tracklets):
                bad.append("detections in unknown tracklets")
            for i, t in enumerate(sids.tolist()):
                r = self._tracklets.get(t)
                if r is None:
                    continue
                for k in STAT_FIELDS:
                    if getattr(r, k) != int(stats[k][i]):
                        bad.append(f"tracklet {t}: {k} {getattr(r, k)} != {int(stats[k][i])}")
                if not np.array_equal(self._dets_of(t), order[starts[i]:starts[i] + counts[i]]):
                    bad.append(f"tracklet {t}: dets_of differs from the arrays")
            # flags = retired | the fold of the verdicts in force
            v = np.zeros(self.n_det, np.uint8)
            for eid in sorted(self._rejects):
                od, bit, excl = self._rejects[eid]
                if excl:
                    v[od] = np.uint8(bit)
                else:
                    v[od] |= np.uint8(bit)
            want = (self._flags & np.uint8(RETIRED)) | v
            if not np.array_equal(want, self._flags):
                bad.append("flags differ from the applied rejections")
            # identities cache and invariants
            for cid, r in self._identities.items():
                x = _Identity()
                self._identity_record(x, self._members.get(cid, ()))
                for k in ("n", "n_clear", "t0", "t1", "n_tracklets"):
                    if getattr(r, k) != getattr(x, k):
                        bad.append(f"identity {cid}: {k} {getattr(r, k)} != {getattr(x, k)}")
                if r.n <= 0:
                    bad.append(f"identity {cid} has no detection")
            for t, r in self._tracklets.items():
                if not self._eligible(t) and self._ident.get(t) is not None:
                    bad.append(f"tracklet {t} has no unflagged detection but identity {self._ident[t]}")
            for e in self._edges.values():
                if e.ta != self._tl_of[e.a] or e.tb != self._tl_of[e.b]:
                    bad.append(f"edge {e.id}: ta/tb do not follow their anchors")
                if e.ta == e.tb and e.active:  # an undone cut leaves its own inactive `different` inside one
                    bad.append(f"active edge {e.id} inside one tracklet")
                if e.id not in self._adj.get(e.ta, ()) or e.id not in self._adj.get(e.tb, ()):
                    bad.append(f"edge {e.id} missing from adjacency")
                if (e.active and e.kind == "different" and self._ident.get(e.ta) is not None
                        and self._ident.get(e.ta) == self._ident.get(e.tb)):
                    bad.append(f"active different edge {e.id} inside identity {self._ident[e.ta]}")
            # database equals memory
            c = self._conn
            db_tl = {r[0]: r for r in c.execute("SELECT * FROM tracklets")}
            if db_tl != {t: r.row() for t, r in self._tracklets.items()}:
                bad.append("tracklets table differs from memory")
            db_id = {r[0]: r for r in c.execute("SELECT * FROM identities")}
            if db_id != {i: r.row() for i, r in self._identities.items()}:
                bad.append("identities table differs from memory")
            db_e = {r[0]: r for r in c.execute("SELECT * FROM edges")}
            mem_e = {e.id: tuple(getattr(e, k) for k in _Edge.__slots__) for e in self._edges.values()}
            if db_e != mem_e:
                bad.append("edges table differs from memory")
            live = defaultdict(set)
            for eid, kind, status, sup in c.execute("SELECT id, kind, status, superseded_by FROM evidence"):
                if status not in ("applied", "noop", "conflict", "retracted", "superseded"):
                    bad.append(f"evidence {eid}: status {status}")
                if (status == "superseded") != (sup is not None):
                    bad.append(f"evidence {eid}: status {status} with superseded_by {sup}")
                if status in ("applied", "noop"):
                    live[kind].add(eid)
            if set(self._rejects) != live["reject"] | live["verdict"]:
                bad.append("verdicts in force differ from the evidence")
            if set(self._member_st) != live["member"] or set(self._one_obj) != live["one_object"]:
                bad.append("membership / one-object statements in force differ from the evidence")
            for s in sorted(self._member_st):  # links are on exactly where the statement speaks (_voice)
                rel, sa, sb = self._member_st[s]
                sp = [{int(t) for t in self._tl_of[x[(self._flags[x] & SILENT) == 0]].tolist() if t >= 0}
                      for x in (sa, sb)]
                own = [self._edges[i] for i in self._by_ev.get(s, ())
                       if self._edges[i].active and self._edges[i].source == "human"]
                if rel == "same":
                    sp, uf = sp[0] | sp[1], UnionFind()
                    for e in own:
                        if e.ta not in sp or e.tb not in sp:
                            bad.append(f"statement {s}: active link {e.id} at a tracklet it is silent about")
                        else:
                            uf.union(e.ta, e.tb)
                    if len({uf.find(t) for t in sp}) > 1:
                        bad.append(f"statement {s}: the tracklets it speaks for are not linked")
                else:
                    have = set()
                    for e in own:
                        if not ((e.ta in sp[0] and e.tb in sp[1]) or (e.ta in sp[1] and e.tb in sp[0])):
                            bad.append(f"statement {s}: active link {e.id} at a tracklet it is silent about")
                        have.add((min(e.ta, e.tb), max(e.ta, e.tb)))
                    if any(x != y and (min(x, y), max(x, y)) not in have for x in sp[0] for y in sp[1]):
                        bad.append(f"statement {s}: a pair it speaks for has no link")
            if any("silent about" in b or "speaks for" in b for b in bad):
                bad.append("answers that saw only flagged images still speak: run `de2 silent-answers DATASET` "
                           "(dry run), then with --apply")
            live_all = set().union(*live.values()) if live else set()
            for e in self._edges.values():
                if e.active and e.source == "human" and e.evidence not in live_all:
                    bad.append(f"active edge {e.id} of statement {e.evidence} that is not in force")
            if self._tracklets and self._next_tracklet <= max(self._tracklets):
                bad.append("next_tracklet not above every tracklet id")
            if self._identities and self._next_identity <= max(self._identities):
                bad.append("next_identity not above every identity id")
            if bad:
                raise AssertionError("state verification failed:\n" + "\n".join(bad[:50]))
            return True
