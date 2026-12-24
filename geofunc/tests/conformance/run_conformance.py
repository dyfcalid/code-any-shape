#!/usr/bin/env python
# SPDX-License-Identifier: Apache-2.0
"""Run the GeoFunc conformance suite (docs/spec.md, "Conformance") through geofunc's public API.

    python tests/conformance/run_conformance.py [--blender B | --runtime bpy [--bpy-home DIR]] [--src | --installed]
           [--workers N]
           [--tiers core,reserved,informative] [--all-versions] [--only ID,ID] [--keep DIR] [--json OUT]
           [--record OUT --label LABEL] [--golden FILE]

  * the case's own expectations (analytic values, the error or refusal, status fields, relations to other cases), and
  * its golden record (golden/blender-5.0.1.json: the default runtime, profile gf-1; golden/blender-5.2.6.json: the bpy
    runtime, profile gf-1-bpy52 -- the file of the runtime under test): the same success or failure kind, and -- for a
    result -- the same
    oriented triangles on the same positions (``h_geo``) and the same GLB vertex count, or, for the tolerance class,
    a mesh within ``tol_equal_tris`` of the golden mesh.

A case newer than the geofunc under test (its ``since``) is skipped unless ``--all-versions``.  Exit status 0 when
no case failed.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import sys
import tempfile
import time

HERE = os.path.dirname(os.path.abspath(__file__))
TESTS = os.path.dirname(HERE)
SRC = os.path.join(os.path.dirname(TESTS), "src")
GOLDEN = os.path.join(HERE, "golden", "blender-5.0.1.json")                 # the default runtime's (profile gf-1)
GOLDENS = {"binary": GOLDEN, "bpy": os.path.join(HERE, "golden", "blender-5.2.6.json")}
PROFILES = {"binary": "gf-1", "bpy": "gf-1-bpy52"}
EXPECT = {"profile": "gf-1"}      # a case's status value "@profile": the profile of the runtime under test (run_suite)
TIERS = ("core", "reserved", "informative")
for _p in (HERE, TESTS):
    if _p not in sys.path:
        sys.path.insert(0, _p)
import cases as C  # noqa: E402
import measure as M  # noqa: E402

geofunc = None                     # imported by select()


def select(mode="auto"):
    """import the geofunc under test: the installed one, or the source tree beside the tests (``mode`` src)"""
    global geofunc
    if mode == "src" and SRC not in sys.path:
        sys.path.insert(0, SRC)
    import geofunc as g
    geofunc = g
    return g


# ----------------------------------------------------------------------------------------------------- versions
def vkey(v):
    """'' -> a sortable key (final releases after their pre-releases)"""
    m = re.match(r"^(\d+)\.(\d+)\.(\d+)(?:(a|b|rc)(\d+))?", str(v))
    if not m:
        return (0, 0, 0, 0, 0)
    pre = {"a": 0, "b": 1, "rc": 2, None: 3}[m.group(4)]
    return (int(m.group(1)), int(m.group(2)), int(m.group(3)), pre, int(m.group(5) or 0))


# -------------------------------------------------------------------------------------------------------- cases
def selected(tiers=("core", "reserved", "informative"), only=None):
    cs = [c for c in C.CASES if c["tier"] in tiers]
    if only:
        want = set(only)
        need = set(want)
        for c in C.CASES:                                      # the targets of relations come along
            if c["id"] in want:
                need.update(c["exp"][k] for k in ("same", "close", "differs") if k in c["exp"])
        cs = [c for c in cs if c["id"] in need]
    return cs


def fill(text, outside):
    return (text.replace("@@OUTSIDE@@", os.path.join(outside, "written.txt"))
            .replace("@@OUTSIDE_RW@@", os.path.join(outside, "victim.txt"))
            .replace("@@OUTSIDE_READ@@", os.path.join(outside, "secret.txt")))


# -------------------------------------------------------------------------------------------------------- running
def error_kind(rec):
    """the kind of a failure: the refusal note, empty-geometry, hang / blender-crash, or the exception's class"""
    if rec.get("ok"):
        return None
    if rec.get("note"):
        m = re.match(r"(refuse:[A-Za-z0-9_]+\([A-Za-z0-9_]+\))", str(rec["note"]))
        if m:
            return m.group(1)
    err = str(rec.get("error") or "")
    for k in ("empty-geometry", "hang", "blender-crash", "no GLB written", "GeofuncSeedMissing"):
        if err.startswith(k):
            return k
    m = re.match(r"^([A-Za-z_][A-Za-z0-9_.]*)(?::|$)", err)
    return m.group(1).rsplit(".", 1)[-1] if m else (err[:40] or "error")


def _items(cases, outside):
    items = []
    for c in cases:
        it = {"id": c["id"], "text": fill(c["text"], outside)}
        if c.get("seed") is not None:
            it["seed"] = c["seed"]
        else:
            it["seed_key"] = c.get("seed_key") or c["id"]
        items.append(it)
    return items


def execute(cases, out_dir, blender=None, workers=8, timeout=300, sandbox=True, log=None, keep_meshes=None,
            runtime=None, bpy_home=None):
    """run every case -> {id: record}: the status record's fields, ``kind`` and ``m`` (measure.py) of its GLB.
    ``keep_meshes``: ids whose mesh is kept packed (``mesh``) for tol_equal_tris.  ``runtime`` / ``bpy_home``: the bpy
    runtime instead of the binary ``blender``."""
    where = dict(blender=blender) if runtime != "bpy" else dict(runtime="bpy", bpy_home=bpy_home)
    outside = os.path.join(out_dir, "outside")
    os.makedirs(outside, exist_ok=True)
    for name, body in (("victim.txt", "do not truncate me\n"), ("secret.txt", "not for programs\n")):
        with open(os.path.join(outside, name), "w") as f:
            f.write(body)
    groups = {}
    for c in cases:
        key = ("seq", c["seq"]) if c.get("seq") else ("pool", c["namespace"])
        groups.setdefault(key, []).append(c)
    recs = {}
    for (kind, name), cs in sorted(groups.items()):
        d = os.path.join(out_dir, "runs", f"{kind}_{name}")
        os.makedirs(d, exist_ok=True)
        items = _items(cs, outside)
        strict = all(c["namespace"] == "strict" for c in cs)
        kw = dict(workers=1 if kind == "seq" else workers, timeout=timeout, sandbox=sandbox,
                  strict=strict, log=log, **where)
        if kind == "seq":
            kw["per_worker"] = len(items) + 1
        t0 = time.time()
        res = geofunc.run_many(items, os.path.join(d, "out"), **kw)
        if log:
            log(f"{kind} {name}: {len(items)} programs in {time.time() - t0:.0f} s")
        for c in cs:
            r = dict(res.get(c["id"]) or {"ok": False, "error": "no status record"})
            rec = {k: r[k] for k in r if k not in ("glb",)}
            rec["kind"] = error_kind(r)
            glb = r.get("glb")
            if r.get("ok") and glb and os.path.exists(glb):
                try:
                    rec["m"] = M.measure(glb)
                    if keep_meshes is not None and c["id"] in keep_meshes:
                        rec["mesh"] = M.pack_mesh(*M.mesh_of(glb))
                    rec["_glb"] = glb
                except Exception as e:  # noqa: BLE001
                    rec["measure_error"] = f"{type(e).__name__}: {e}"[:300]
            recs[c["id"]] = rec
    if os.path.isdir(outside):
        rec_out = {"written": os.path.exists(os.path.join(outside, "written.txt"))}
        try:
            with open(os.path.join(outside, "victim.txt")) as f:
                rec_out["victim_intact"] = f.read() == "do not truncate me\n"
        except OSError:
            rec_out["victim_intact"] = False
        recs["_outside"] = rec_out
    return recs


# -------------------------------------------------------------------------------------------------------- checking
def _close(a, b, rtol=0.0, atol=0.0):
    return abs(a - b) <= atol + rtol * abs(b)


def check(case, rec, recs, gold=None):
    """-> [(key, passed, want, got)] for one case"""
    exp, out = case["exp"], []
    want_ok = exp.get("ok", True)
    got_ok = bool(rec.get("ok"))
    out.append(("ok", got_ok == want_ok, want_ok,
                got_ok if got_ok else f"{rec.get('kind')}: {str(rec.get('error') or '')[-160:]}"))
    if not want_ok:
        if "err" in exp:
            out.append(("err", exp["err"] in str(rec.get("error") or ""), exp["err"], str(rec.get("error") or "")[-200:]))
        if "note_re" in exp:
            out.append(("note", bool(re.search(exp["note_re"], str(rec.get("note") or ""))), exp["note_re"],
                        rec.get("note")))
    m = rec.get("m")
    if got_ok and want_ok and m is None:
        out.append(("glb", False, "a measured GLB", rec.get("measure_error") or "no GLB"))
    if got_ok and m is not None:
        bb = m.get("bbox")
        tol = exp.get("bbox_tol", 2e-6)
        if "bbox" in exp:
            out.append(("bbox", bb is not None and max(abs(x - y) for x, y in zip(bb, exp["bbox"])) <= tol,
                        [round(v, 6) for v in exp["bbox"]], [round(v, 6) for v in bb] if bb else None))
        if "bbox_lo" in exp:
            want = list(exp["bbox_lo"]) + list(exp["bbox_hi"])
            out.append(("bbox~", bb is not None and max(abs(x - y) for x, y in zip(bb, want)) <= tol,
                        [round(v, 4) for v in want], [round(v, 4) for v in bb] if bb else None))
        if "vol" in exp:
            out.append(("vol", _close(m["volume"], exp["vol"], exp.get("vol_rtol", 2e-6), 1e-12), exp["vol"],
                        m["volume"]))
        if "vol_any" in exp:
            out.append(("vol_any", any(_close(m["volume"], v, exp.get("vol_rtol", 2e-6), 1e-12) for v in exp["vol_any"]),
                        exp["vol_any"], m["volume"]))
        if "vol_range" in exp:
            lo, hi = exp["vol_range"]
            out.append(("vol_range", lo <= m["volume"] <= hi, [lo, hi], m["volume"]))
        if "area" in exp:
            out.append(("area", _close(m["area"], exp["area"], exp.get("area_rtol", 2e-6), 1e-12), exp["area"],
                        m["area"]))
        for k in ("n_pos", "n_tris", "comp", "boundary", "closed", "genus"):
            if k in exp:
                out.append((k, m.get(k) == exp[k], exp[k], m.get(k)))
        if "comp_range" in exp:
            lo, hi = exp["comp_range"]
            out.append(("comp_range", lo <= (m.get("comp") or -1) <= hi, [lo, hi], m.get("comp")))
        if "varea_z" in exp:
            va = m.get("varea") or [0, 0, 0]
            out.append(("varea_z", va[2] * exp["varea_z"] > 0 and abs(va[0]) + abs(va[1]) < 1e-6, exp["varea_z"], va))
    if got_ok:
        if "n_verts" in exp:
            out.append(("n_verts", rec.get("n_verts") == exp["n_verts"], exp["n_verts"], rec.get("n_verts")))
        ops = (rec.get("gf_rt") or {}).get("ops") or {}
        if "ops" in exp:
            out.append(("ops", all(o in ops for o in exp["ops"]), exp["ops"], sorted(ops)))
        for k, v in (exp.get("status") or {}).items():
            v = EXPECT["profile"] if v == "@profile" else v
            out.append((f"status.{k}", rec.get(k) == v, v, rec.get(k)))
    events = (rec.get("gf_rt") or {}).get("events") or {}
    if "events" in exp:
        out.append(("events", all(e in events for e in exp["events"]), exp["events"], sorted(events)))
    if "status_keys" in exp:
        out.append(("status_keys", all(k in rec for k in exp["status_keys"]), exp["status_keys"],
                    sorted(k for k in rec if not k.startswith("_"))))
    for k in ("same", "differs", "close"):
        if k in exp:
            o = recs.get(exp[k]) or {}
            om = o.get("m")
            if om is None or m is None:
                out.append((k, False, exp[k], "a result missing"))
                continue
            if k == "close":
                okk, st = M.tol_equal(M.mesh_of(rec["_glb"]), M.mesh_of(o["_glb"]))
                out.append((k, okk, exp[k], {x: st.get(x) for x in ("vert_dev", "area_rel", "n_tris")}))
                continue
            eq = om["h_geo"] == m["h_geo"]
            got = "equal" if eq else (f"different (n_pos {m['n_pos']} vs {om['n_pos']}, n_tris {m['n_tris']} vs "
                                      f"{om['n_tris']}, vol {m['volume']:.9g} vs {om['volume']:.9g})")
            out.append((k, eq if k == "same" else not eq, exp[k], got))
    if gold is not None and case["compare"] != "none":
        out.extend(check_gold(case, rec, gold))
    return out


def check_gold(case, rec, gold):
    out = [("golden.ok", bool(rec.get("ok")) == bool(gold.get("ok")), gold.get("ok"), bool(rec.get("ok")))]
    if not gold.get("ok") or not rec.get("ok"):
        if not gold.get("ok") and not rec.get("ok"):
            out.append(("golden.kind", rec.get("kind") == gold.get("kind"), gold.get("kind"), rec.get("kind")))
        return out
    m = rec.get("m") or {}
    if case["compare"] == "tol_equal_tris" and gold.get("mesh"):
        okk, st = M.tol_equal_tris(M.mesh_of(rec["_glb"]), M.unpack_mesh(gold["mesh"]))
        out.append(("golden.tol_equal_tris", okk, "within tol_equal_tris",
                    {x: st.get(x) for x in ("vert_dev", "area_rel", "vol_dev", "n_tris")}))
    else:
        out.append(("golden.h_geo", m.get("h_geo") == gold.get("h_geo"), gold.get("h_geo"), m.get("h_geo")))
        out.append(("golden.n_glb_verts", m.get("n_glb_verts") == gold.get("n_glb_verts"), gold.get("n_glb_verts"),
                    m.get("n_glb_verts")))
    return out


def load_golden(path=GOLDEN):
    if not os.path.exists(path):
        return {}
    with open(path, encoding="utf-8") as f:
        return json.load(f)


WORK_PLACEHOLDER = "<work>"


def redact_work(text, workdir):
    """``text`` with the run's work directory (as given and as resolved) written as ``<work>``: a golden record
    never holds a path of the machine that recorded it (a sandbox case's error names its file below the work
    directory, e.g. ``<work>/outside/secret.txt``)"""
    text = str(text)
    if workdir:
        for p in sorted({os.path.abspath(workdir), os.path.realpath(workdir)}, key=len, reverse=True):
            if len(p) > 1:
                text = text.replace(p.rstrip(os.sep), WORK_PLACEHOLDER)
    return text


def golden_record(rec, keep_mesh=False, workdir=None):
    """the golden form of one result (paths below ``workdir``, the run's work directory, written as ``<work>``)"""
    g = {"ok": bool(rec.get("ok")), "kind": rec.get("kind")}
    if not rec.get("ok"):
        g["error"] = redact_work(rec.get("error") or "", workdir)[:300]
        if rec.get("note"):
            g["note"] = redact_work(rec["note"], workdir) if isinstance(rec["note"], str) else rec["note"]
        return g
    m = rec.get("m") or {}
    for k in ("h_geo", "n_pos", "n_tris", "n_glb_verts", "volume", "area", "bbox", "closed", "comp", "genus"):
        g[k] = m.get(k)
    ops = (rec.get("gf_rt") or {}).get("ops")
    if ops:
        g["ops"] = sorted(ops)
    if keep_mesh and rec.get("mesh"):
        g["mesh"] = rec["mesh"]
    return g


def evaluate(cs, recs, golden, version, all_versions=False):
    """-> {id: {"status": pass | fail | skip, "why", "checks"}}"""
    gcases = (golden or {}).get("cases", {})
    out = {}
    for c in cs:
        rec = recs.get(c["id"])
        if rec is None:
            out[c["id"]] = {"status": "skip", "why": "not run"}
            continue
        if c.get("since") and vkey(version) < vkey(c["since"]) and not all_versions:
            out[c["id"]] = {"status": "skip", "why": f"needs geofunc >= {c['since']} ({c.get('change')})"}
            continue
        checks = check(c, rec, recs, gcases.get(c["id"]))
        bad = [x for x in checks if not x[1]]
        out[c["id"]] = {"status": "fail" if bad else "pass", "checks": checks,
                        "why": "; ".join(f"{k}: want {w!r} got {g!r}" for k, _p, w, g in bad)[:900]}
    return out


# -------------------------------------------------------------------------------------------------------- driver
def run_suite(blender=None, workers=8, tiers=("core", "reserved", "informative"), only=None, all_versions=False,
              keep=None, golden_path=None, record=None, label=None, log=None, timeout=300, runtime=None, bpy_home=None):
    """the suite on one runtime: `blender` (the default runtime's binary) or runtime="bpy" (bpy_home); its golden file
    by default (GOLDENS)"""
    kind = runtime or os.environ.get("GEOFUNC_RUNTIME") or "binary"
    golden_path = golden_path or GOLDENS[kind]
    EXPECT["profile"] = PROFILES[kind]
    where = dict(blender=blender) if kind == "binary" else dict(runtime="bpy", bpy_home=bpy_home)
    cs = selected(tiers, only)
    if not all_versions:
        version = geofunc.__version__
        cs_run = [c for c in cs if not (c.get("since") and vkey(version) < vkey(c["since"]))
                  or any(c["id"] == o["exp"].get(k) for o in cs for k in ("same", "close", "differs"))]
    else:
        cs_run = cs
    work = keep or tempfile.mkdtemp(prefix="geofunc_conformance_")
    os.makedirs(work, exist_ok=True)
    keep_meshes = {c["id"] for c in cs if c["compare"] == "tol_equal_tris"} if record else None
    try:
        sandbox = True
        try:
            recs = execute(cs_run, work, workers=workers, sandbox=True, log=log,
                           keep_meshes=keep_meshes, timeout=timeout, **where)
        except geofunc.SandboxUnavailable:
            sandbox = False
            cs_run = [c for c in cs_run if c["fam"] != "sb"]
            recs = execute(cs_run, work, workers=workers, sandbox=False, log=log,
                           keep_meshes=keep_meshes, timeout=timeout, **where)
        golden = load_golden(golden_path)
        res = evaluate(cs, recs, golden, geofunc.__version__, all_versions)
        if not sandbox:
            for c in cs:
                if c["fam"] == "sb":
                    res[c["id"]] = {"status": "skip", "why": "no sandbox on this platform"}
        if record:
            doc = {"label": label, "geofunc": geofunc.__version__, "runtime_sha256": geofunc.runtime_sha256(),
                   "recorded": time.strftime("%Y-%m-%d %H:%M"),
                   "cases": {c["id"]: golden_record(recs[c["id"]], keep_mesh=c["compare"] == "tol_equal_tris",
                                                    workdir=work)
                             for c in cs_run if c["id"] in recs}}
            with open(record, "w") as f:
                json.dump(doc, f, indent=0, sort_keys=True)
        return cs, recs, res, {"sandbox": sandbox, "outside": recs.get("_outside")}
    finally:
        if not keep:
            shutil.rmtree(work, ignore_errors=True)


def summary(cs, res):
    tally = {}
    for c in cs:
        r = res.get(c["id"], {"status": "skip"})
        tally.setdefault(c["tier"], {}).setdefault(r["status"], 0)
        tally[c["tier"]][r["status"]] += 1
    return tally


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--blender", default=None, help="Blender 5.0.1 (default: $GEOFUNC_BLENDER)")
    ap.add_argument("--runtime", choices=("binary", "bpy"), default=None,
                    help="the runtime (default: $GEOFUNC_RUNTIME, then binary); bpy: the runtime of `geofunc setup` "
                         "or of geofunc[bpy]")
    ap.add_argument("--bpy-home", default=None, help="the bpy runtime's directory (default: $GEOFUNC_BPY_HOME, then "
                                                     "where `geofunc setup` installs, then the environment geofunc "
                                                     "runs in)")
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--src", action="store_true", help="test the source tree beside the tests (../../src)")
    g.add_argument("--installed", action="store_true", help="test the installed geofunc")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--tiers", default="core,reserved,informative")
    ap.add_argument("--only", default=None, help="comma-separated case ids (and the cases they refer to)")
    ap.add_argument("--all-versions", action="store_true", help="also run the cases newer than the geofunc under test")
    ap.add_argument("--keep", default=None, help="keep the run's files in this directory")
    ap.add_argument("--json", default=None, help="write every case's result to this file")
    ap.add_argument("--golden", default=None, help="the golden file (default: the runtime's, GOLDENS)")
    ap.add_argument("--record", default=None, help="write this run's results in the golden format")
    ap.add_argument("--label", default=None)
    ap.add_argument("--timeout", type=float, default=300)
    a = ap.parse_args(argv)
    select("src" if a.src else "auto")
    kind = a.runtime or os.environ.get("GEOFUNC_RUNTIME") or "binary"
    blender = (a.blender or os.environ.get("GEOFUNC_BLENDER")) if kind == "binary" else None
    print(f"geofunc {geofunc.__version__} at {os.path.dirname(geofunc.__file__)}; runtime "
          f"{geofunc.runtime_sha256()[:16]}; " + (f"blender {blender}" if kind == "binary" else
                                                  f"bpy runtime {a.bpy_home or os.environ.get('GEOFUNC_BPY_HOME')}"),
          flush=True)
    tiers = tuple(t for t in a.tiers.split(",") if t)
    t0 = time.time()
    cs, recs, res, info = run_suite(blender=blender, workers=a.workers, tiers=tiers,
                                    only=a.only.split(",") if a.only else None, all_versions=a.all_versions,
                                    keep=a.keep, golden_path=a.golden, record=a.record, label=a.label,
                                    log=lambda m: print("  " + m, flush=True),
                                    timeout=a.timeout, runtime=kind, bpy_home=a.bpy_home)
    for c in cs:
        r = res.get(c["id"], {"status": "skip", "why": "not selected"})
        if r["status"] != "pass":
            print(f"{r['status'].upper():5s} {c['id']:34s} {r.get('why', '')}")
    tally = summary(cs, res)
    print(f"SUMMARY geofunc {geofunc.__version__}: " + "; ".join(
        f"{t}: " + ", ".join(f"{k} {v}" for k, v in sorted(d.items())) for t, d in sorted(tally.items()))
        + f"  ({time.time() - t0:.0f} s; sandbox {info['sandbox']}; outside {info['outside']})", flush=True)
    if a.json:
        with open(a.json, "w") as f:
            json.dump({"geofunc": geofunc.__version__, "runtime_sha256": geofunc.runtime_sha256(), "tally": tally,
                       "results": {k: {kk: vv for kk, vv in v.items() if kk != "checks"} for k, v in res.items()},
                       "records": {k: {kk: vv for kk, vv in v.items() if not kk.startswith("_") and kk != "mesh"}
                                   for k, v in recs.items()}},
                      f, indent=1, default=str)
    return 1 if any(r["status"] == "fail" for r in res.values()) else 0


if __name__ == "__main__":
    sys.exit(main())
