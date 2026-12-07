# SPDX-License-Identifier: Apache-2.0
"""Program texts on their way to the worker: the seed rule and the export form.

A worker runs a program file that ends with one line ``# geofunc-seed: <int>``: the literal
seed its random generators start from.  The host writes that line; a program file without it is
refused by the worker, so no program runs on a default seed.

Standard library only.
"""
from __future__ import annotations

import hashlib
import os
import re

SEED_MAX = 2 ** 32 - 1
SEED_LINE = re.compile(r"^# geofunc-seed: (\d+)\s*$", re.M)
_SAFE_ID = re.compile(r"[A-Za-z0-9_][A-Za-z0-9_.+=@,-]{0,119}")


def seed_for(key) -> int:
    """The seed of sample `key`: the first 32 bits of sha256 of ``str(key)``.

    The seed belongs to the sample, never to the program text: a rewrite that keeps the geometry
    keeps the draws."""
    return int(hashlib.sha256(str(key).encode()).hexdigest()[:8], 16)


def check_seed(seed) -> int:
    if isinstance(seed, bool) or not isinstance(seed, int) or not 0 <= seed <= SEED_MAX:
        raise ValueError(f"seed must be an integer in [0, 2**32 - 1], got {seed!r}")
    return seed


def resolve_seed(seed_key=None, seed=None, default_key=None) -> int:
    """The literal seed of a run: `seed` as given, else ``seed_for(seed_key)``, else
    ``seed_for(default_key)``; both given, or none of the three, is an error."""
    if seed_key is not None and seed is not None:
        raise ValueError("give seed_key or seed, not both")
    if seed is not None:
        return check_seed(seed)
    if seed_key is None:
        seed_key = default_key
    if seed_key is None:
        raise ValueError("no seed: give seed_key= (the sample's key) or seed= (an integer)")
    return seed_for(seed_key)


def export_text(text, seed) -> str:
    """The program file a worker runs: the text unchanged, then the seed line (no line moves)."""
    return text + ("" if text.endswith("\n") else "\n") + f"# geofunc-seed: {check_seed(seed)}\n"


def read_program(program):
    """-> (text, path or None).  A ``os.PathLike`` is a file; a ``str`` that names an existing
    file is that file; any other ``str`` with a newline or a call in it is the program text."""
    if isinstance(program, os.PathLike):
        path = os.fspath(program)
        with open(path, encoding="utf-8") as f:
            return f.read(), path
    if not isinstance(program, str):
        raise TypeError(f"program: a path or the program text, got {type(program).__name__}")
    if "\n" not in program:
        if os.path.isfile(program):
            with open(program, encoding="utf-8") as f:
                return f.read(), program
        if "(" not in program:
            raise FileNotFoundError(f"no program file {program!r}")
    return program, None


def work_id(uid) -> str:
    """The id a worker knows an item by.  It is a file name (workers claim an item by creating a
    file of that name), so an id that is not a plain file name is replaced by a digest of it."""
    uid = str(uid)
    if _SAFE_ID.fullmatch(uid):
        return uid
    return "x" + hashlib.sha1(uid.encode()).hexdigest()[:24]
