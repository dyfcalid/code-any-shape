# SPDX-License-Identifier: Apache-2.0
"""The runtime payload: the files Blender runs.

The host side never imports the payload as a package.  It reads the manifest, hashes the files
and hands the runner to Blender; the registry (standard library only at module level) is
executed from its file under a private module name to list the vocabulary.

Hashes (all sha256):

  runtime hash   over the manifest's ``runtime_files``: ``<relpath>\\0<sha256 of the bytes>\\n``
                 in sorted relpath order -- the code Blender loads.  ``runtime_sha256()``.
  package hash   the same rule over every file of the payload except ``MANIFEST.json``.

``verify()`` checks the payload against its own manifest (every file, both hashes) and the manifest
against ``CHANGES.json`` (its base is this release's baseline, its result this runtime hash).

Standard library only.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import sys
import types

PKG_FORMAT = "geofunc-payload-1"
RUNTIME_DIR = "_runtime"
MANIFEST = "MANIFEST.json"
RUNNER = "geofunc_run.py"
RUNTIME_PKG = "geofunc_rt"                  # the runtime package inside the payload
REGISTRY = RUNTIME_PKG + "/registry.py"
FONTS = "fonts"
CHANGES = "CHANGES.json"
# the baseline of the payload (CHANGES.json "base"): the release and the runtime hash it was built with
BASE_VERSION = "1.0.1"
BASE_RUNTIME_SHA256 = "3a0ad335031965df7e3e3efd8518e9d745ba41fd66eb4a4418bc2e7af0ec80a9"
_REGISTRY_MODULE = "geofunc._vendored_registry"


class PayloadError(RuntimeError):
    """The runtime payload is missing or is not the one this package was built with."""


def root() -> str:
    """The payload directory (it may not exist in a source tree before it is vendored)."""
    return os.path.join(os.path.dirname(os.path.abspath(__file__)), RUNTIME_DIR)


def present(base=None) -> bool:
    base = base or root()
    return os.path.isfile(os.path.join(base, MANIFEST)) and os.path.isfile(os.path.join(base, RUNNER))


def manifest(base=None) -> dict:
    """``MANIFEST.json`` of the payload; ``PayloadError`` when there is none."""
    base = base or root()
    try:
        with open(os.path.join(base, MANIFEST), encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError) as e:
        raise PayloadError(f"no runtime payload at {base} ({type(e).__name__}: {e}); "
                           "an incomplete installation or source tree") from e


def changes(base=None) -> dict:
    """``CHANGES.json`` of the payload (its base runtime package and every change since); {} when absent"""
    try:
        with open(os.path.join(base or root(), CHANGES), encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return {}


def sha256_file(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def list_hash(base, rels) -> str:
    """sha256 over ``<relpath>\\0<sha256 of the file>\\n`` for the sorted relpaths (``-`` for a
    file that is not there)."""
    h = hashlib.sha256()
    for rel in sorted(rels):
        p = os.path.join(base, rel)
        h.update(rel.encode() + b"\0" + (sha256_file(p) if os.path.isfile(p) else "-").encode() + b"\n")
    return h.hexdigest()


def runtime_sha256(base=None) -> str:
    """The runtime hash of the payload as it is on disk (module doc)."""
    base = base or root()
    return list_hash(base, manifest(base)["runtime_files"])


def package_sha256(base=None) -> str:
    """The package hash of the payload as it is on disk (module doc)."""
    base = base or root()
    return list_hash(base, manifest(base)["files"])


def tag(man=None, profile=None) -> str:
    """The package tag ``<profile>-<build date>-<runtime hash 8>-<package hash 8>``; ``profile``: the run's (the bpy
    runtime's gf-1-bpy52), default the manifest's (gf-1)."""
    man = man or manifest()
    day = re.sub(r"\D", "", str(man.get("built", ""))[:10])
    return f"{profile or man.get('profile')}-{day}-{man['runtime_sha256'][:8]}-{man['package_sha256'][:8]}"


def _is_bytecode(rel) -> bool:
    return "__pycache__" in rel.split(os.sep) and rel.endswith((".pyc", ".pyo"))


def verify(base=None) -> dict:
    """Every file of the payload against its own ``MANIFEST.json``.

    ``ok`` is true when every listed file is there with its sha256, nothing else is there, both
    hashes equal the manifest's, and ``CHANGES.json`` agrees: its base is this release's baseline
    (``BASE_*``) and its result is this runtime hash.  Bytecode caches (``__pycache__/*.pyc``,
    written by pip at install time) are counted, not compared: Blender's Python reads the sources
    or a cache that Python itself checks against them.
    """
    base = base or root()
    out = {"root": base, "present": present(base), "ok": False}
    if not out["present"]:
        out["error"] = "no runtime payload (MANIFEST.json / geofunc_run.py missing)"
        return out
    man = manifest(base)
    files = man.get("files") or {}
    bad, missing = [], []
    for rel, sha in files.items():
        p = os.path.join(base, rel)
        if not os.path.isfile(p):
            missing.append(rel)
        elif sha256_file(p) != sha:
            bad.append(rel)
    extra, bytecode = [], 0
    for d, _dirs, names in os.walk(base):
        for name in names:
            rel = os.path.relpath(os.path.join(d, name), base)
            if rel == MANIFEST or rel in files:
                continue
            if _is_bytecode(rel):
                bytecode += 1
            else:
                extra.append(rel)
    rt = list_hash(base, man["runtime_files"])
    pk = list_hash(base, files)
    ch = changes(base)
    cb, cr = ch.get("base") or {}, ch.get("result") or {}
    changes_ok = (bool(ch) and cb.get("version") == BASE_VERSION and cb.get("runtime_sha256") == BASE_RUNTIME_SHA256
                  and cr.get("runtime_sha256") == rt)
    out.update(format=man.get("format"), tag=tag(man), profile=man.get("profile"),
               registry_version=man.get("registry_version"), files=len(files),
               runtime_files=len(man["runtime_files"]), bad=sorted(bad), missing=sorted(missing),
               extra=sorted(extra), bytecode=bytecode, runtime_sha256=rt, package_sha256=pk,
               runtime_sha256_ok=rt == man["runtime_sha256"], package_sha256_ok=pk == man["package_sha256"],
               base=BASE_VERSION, changes=len(ch.get("changes") or ()), changes_ok=changes_ok)
    out["ok"] = (man.get("format") == PKG_FORMAT and not bad and not missing and not extra
                 and out["runtime_sha256_ok"] and out["package_sha256_ok"] and changes_ok)
    return out


def require(base=None) -> dict:
    """``verify()`` or ``PayloadError``: the launcher runs nothing on a payload that does not verify."""
    v = verify(base)
    if not v["ok"]:
        why = v.get("error") or "; ".join(
            f"{k} {v[k][:5]}" for k in ("bad", "missing", "extra") if v.get(k)) or (
            "the hashes are not the manifest's" if not (v.get("runtime_sha256_ok") and v.get("package_sha256_ok"))
            else f"{CHANGES} does not agree (base {BASE_VERSION}, result = this runtime hash)")
        raise PayloadError(f"the runtime payload at {v['root']} does not verify: {why}")
    return v


def runner(base=None) -> str:
    """The file Blender runs with ``--python``."""
    return os.path.join(base or root(), RUNNER)


# ---------------------------------------------------------------------------------- the registry
_REGISTRY = {}


def registry_version(base=None):
    """``REGISTRY_VERSION`` of the vendored registry, read from its source; None without a payload."""
    try:
        with open(os.path.join(base or root(), REGISTRY), encoding="utf-8") as f:
            m = re.search(r'^REGISTRY_VERSION\s*=\s*"([^"]*)"', f.read(), re.M)
    except OSError:
        return None
    return m.group(1) if m else None


def load_registry(base=None, host=True):
    """The vendored registry module, executed from its file under a private name.

    The registry imports only the standard library at module level.  Nothing is added to
    ``sys.path`` and no bytecode is written beside it.  Its generated block,
    ``registry_data/words_v1.literal``, sits beside it.  ``host`` is accepted for compatibility:
    the registry has one part, the module Blender imports.
    """
    path = os.path.join(base or root(), REGISTRY)
    key = (path, bool(host))
    if key not in _REGISTRY:
        try:
            with open(path, encoding="utf-8") as f:
                source = f.read()
        except OSError as e:
            raise PayloadError(f"no vendored registry at {path}") from e
        mod = types.ModuleType(_REGISTRY_MODULE)
        mod.__file__ = path
        sys.modules[_REGISTRY_MODULE] = mod
        try:
            exec(compile(source, path, "exec"), mod.__dict__)  # noqa: S102  (our own vendored file)
        finally:
            sys.modules.pop(_REGISTRY_MODULE, None)
        _REGISTRY[key] = mod
    return _REGISTRY[key]


def _first_sentence(s, limit=200) -> str:
    s = re.sub(r"\s+", " ", str(s or "")).strip()
    m = re.search(r"(?<=[a-z0-9)\]`'\"])\.\s", s)
    if m and m.start() < limit:
        s = s[:m.start() + 1]
    if len(s) > limit:
        s = s[:limit].rsplit(" ", 1)[0] + " ..."
    return s


def _spelling(stage) -> bool:
    """a word's stage is one of the language's spellings (gf<N>); other labels mark words outside the language"""
    return isinstance(stage, str) and re.fullmatch(r"gf[1-4]", stage) is not None


def _admitted(R, language):
    """the words a program of ``language`` may use: a spelling stage, not deleted, not held, a word kind, minus the
    language's ``not_admitted`` table"""
    if language != R.GF4_SPELL:
        raise ValueError(f"geofunc: language {language!r}: only {R.GF4_SPELL!r}")
    out = {w.name for w in R.WORDS.values() if _spelling(w.stage) and w.status != "D" and not w.hold
           and w.kind in ("word", "transitional", "l1", "escape", "namespace")}
    return out - set(R.GF4["not_admitted"])


def _word_kind(R, name):
    """the kind of a word in the language: a transitional word with a ``formal_from`` spelling is a formal word"""
    w = R.WORDS[name]
    if w.kind == "transitional" and w.formal_from is not None and _spelling(w.formal_from):
        return "word"
    return w.kind


def words(language="gf4", profile="gf-1", base=None) -> list:
    """The vocabulary a program may use: one record per admitted word, texture kind and selector.

    Each record: ``name`` (as written after ``gf.``), ``call`` (the signature as a call),
    ``returns``, ``kind`` (word / namespace / escape / texture / selector ...), ``section`` and
    ``layer`` of the language, ``version`` (the operation version the profile runs) and
    ``semantics`` (the registry's description, first sentence).
    """
    R = load_registry(base)
    prof = R.PROFILES[profile]
    admitted = _admitted(R, language)
    out = []
    for w in R.WORDS.values():                       # the registry's own order: by section
        if w.name not in admitted:
            continue
        version = R.resolve_version(prof, w.name)
        rec = w.versions.get(version)
        if not isinstance(rec, dict):
            rec = next((v for _k, v in sorted(w.versions.items(), reverse=True) if isinstance(v, dict)), {})
        kind = _word_kind(R, w.name)
        if w.signature is None or kind == "namespace":
            call = f"gf.{w.name}.<name>(...)"
        else:
            call = f"gf.{w.name}({w.signature})"
        out.append({"name": w.name, "call": call, "signature": w.signature, "returns": w.returns,
                    "kind": kind, "section": w.section, "layer": w.layer, "version": version,
                    "semantics": _first_sentence(rec.get("semantics") or w.doc)})
        kinds = rec.get("kinds") if w.name == "tex" else None
        for k in sorted(kinds or ()):
            out.append({"name": f"tex.{k}", "call": f"gf.tex.{k}({kinds[k].get('signature', '')})",
                        "signature": kinds[k].get("signature", ""), "returns": "Tex", "kind": "texture",
                        "section": w.section, "layer": w.layer, "version": version,
                        "semantics": f"Blender legacy texture {kinds[k].get('type', k)} (for gf.displace)"})
    for s in R.SELECTORS.values():
        out.append({"name": f"sel.{s.name}", "call": f"gf.sel.{s.name}({s.signature})",
                    "signature": s.signature, "returns": "Sel", "kind": "selector", "section": "5.8",
                    "layer": s.layer, "version": None, "semantics": _first_sentence(s.lowering)})
    out.sort(key=lambda r: tuple(int(x) for x in r["section"].split(".")))     # stable: registry order inside
    return out


# ---------------------------------------------------------------------------------------------- fonts
def fonts(base=None) -> dict:
    """The font store of ``gf.text``: faces of ``store.json`` and whether each file is there under
    the name of its sha1 with that content."""
    store = os.path.join(base or root(), FONTS)
    out = {"store": store, "present": os.path.isfile(os.path.join(store, "store.json")), "faces": 0,
           "files": 0, "bad": []}
    if not out["present"]:
        return out
    with open(os.path.join(store, "store.json"), encoding="utf-8") as f:
        faces = json.load(f).get("faces", {})
    out["faces"] = len(faces)
    out["names"] = sorted(faces)
    for name, rec in sorted(faces.items()):
        p = os.path.join(store, "sha1", f"{rec.get('sha1')}.ttf")
        try:
            with open(p, "rb") as f:
                good = hashlib.sha1(f.read()).hexdigest() == rec.get("sha1")
        except OSError:
            good = False
        if not good:
            out["bad"].append(name)
    d = os.path.join(store, "sha1")
    out["files"] = len(os.listdir(d)) if os.path.isdir(d) else 0
    return out

