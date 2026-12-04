"""Stored absolute paths on another machine: ``DE2_PATH_MAP``.

The engine's files (``source.json``, ``dataset.json``, pipeline manifests and job lines) record absolute paths as the
workstation sees them (``C:\\data_engine_data\\...``, ``G:\\My Drive\\...``). A process that sees the same files under
other names (the de2 container: ``/data_engine_data``, ``/drive/mydrive``) sets ``DE2_PATH_MAP`` and reads them through
``localize`` and writes them through ``canonicalize``, so the files keep ONE form (the workstation's) and a native
process and a container can work on the same workspace.

``DE2_PATH_MAP`` is ``FROM=TO`` entries separated by ``;``, e.g. ``C:\\data_engine_data=/data_engine_data;G:\\My
Drive=/drive/mydrive`` (the same format as data_management's ``FITCAM_PATH_MAP``). Prefixes match case-insensitively
with either slash, longest first. Unset (the workstation), every function here returns its argument unchanged.
"""
from __future__ import annotations

import os
from functools import lru_cache

_BS = "\\"


@lru_cache(maxsize=8)
def _parse(spec: str) -> tuple[tuple[str, str], ...]:
    pairs = []
    for entry in spec.split(";"):
        if "=" not in entry:
            continue
        source, target = (part.strip() for part in entry.split("=", 1))
        if source and target:
            pairs.append((source.replace(_BS, "/").rstrip("/"), target.replace(_BS, "/").rstrip("/") or "/"))
    return tuple(pairs)


def mapping() -> tuple[tuple[str, str], ...]:
    """``((stored prefix, local prefix), ...)`` from ``DE2_PATH_MAP``; empty when unset."""
    return _parse(os.environ.get("DE2_PATH_MAP", "").strip())


def _under(text: str, prefix: str) -> bool:
    low, pre = text.lower(), prefix.lower()
    return low == pre or low.startswith(pre + "/")


def local(value: str) -> str:
    """A stored path as this process opens it (unchanged when no entry matches or no map is set)."""
    pairs = mapping()
    if not pairs or not isinstance(value, str):
        return value
    text = value.replace(_BS, "/")
    for source, target in sorted(pairs, key=lambda p: len(p[0]), reverse=True):
        if _under(text, source):
            return target + text[len(source):]
    return value


def canonical(value: str) -> str:
    """Inverse of ``local``: a path of this process as the files record it (the workstation's form)."""
    pairs = mapping()
    if not pairs or not isinstance(value, str):
        return value
    text = value.replace(_BS, "/") if os.name == "nt" else value
    for source, target in sorted(pairs, key=lambda p: len(p[1]), reverse=True):
        if text == target or text.startswith(target.rstrip("/") + "/"):
            joined = source + text[len(target.rstrip("/")):]
            windows = len(source) > 1 and source[1] == ":"
            return joined.replace("/", _BS) if windows else joined
    return value


def _walk(value, fn):
    if isinstance(value, str):
        return fn(value)
    if isinstance(value, dict):
        return {k: _walk(v, fn) for k, v in value.items()}
    if isinstance(value, list):
        return [_walk(v, fn) for v in value]
    if isinstance(value, tuple):
        return tuple(_walk(v, fn) for v in value)
    return value


def localize(value):
    """``local`` applied to every string in a JSON-like value (a copy; the value itself is untouched)."""
    return _walk(value, local) if mapping() else value


def canonicalize(value):
    """``canonical`` applied to every string in a JSON-like value (a copy)."""
    return _walk(value, canonical) if mapping() else value
