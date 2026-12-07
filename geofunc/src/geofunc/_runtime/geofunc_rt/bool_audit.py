"""During the program the runtime's word front (runtime._front -> runtime.WORD_HOOK) hands every call of an audited word
to `note_call`: the call site in the program file and REFERENCES to its operands and its result.  Nothing is
evaluated then, so the program builds what it builds in mode exec (the references only keep the values alive until the
program's end, which can move the allocation history of the multi-section bridge loft: its tolerance class).  After
the program's export (the GLB is already written) `measure` realises every recorded body operand and result ONCE and
compares their signed volume and area.  The values are realised together, a batch at a time: each tagged on its faces
and points (store_named_attribute), joined, realised by edge_ops.realize (a fresh object, removed after it is read):
one evaluation computes every node of their common graph once, so a chain of k booleans costs k booleans, not the
k^2 / 2 of one realisation per value; a value that is no node tree (an island / object copy) or a batch that fails is
realised alone.  The verdicts:

  identity    the result IS the body operand (an empty tool list, a one-part union ...): nothing realised
  noop        signed volume and area both within SAME (relative) of the body's: the call changed no geometry.  The
              vertex / face counts may differ (dnv / dnf): a tool flush with a face can leave an imprint and remove
              nothing; the counts say which (0 / 0: the mesh was not touched)
  tiny        both within TINY: a change too small to call one -- never a noop
  changed     anything else
  empty       the result has no face (the body had some)
  body_empty  the body operand has no face
  union only: identity (one part) / disjoint (volume and area = the parts' sums: an assembly) / absorbed (= the
              largest part's: the other parts add nothing) / shrunk (less volume than the largest part) / fused (a
              real union) / many_parts (more than MAX_PARTS parts: not measured)
  skipped     past the measuring budget (MAX_MEASURED measured calls, MAX_SECONDS) -- never guessed
  error       the realisation failed (`e` says why; e.g. a 2-D operand)

The cut / hole / intersect calls are measured first, the unions with what is left of the budget.  The verdicts are
status events `<word>:<verdict>` (registry STATUS_EVENTS classifies them; changed / fused are not events, skipped and
error stay in gf_audit) and the status line's `gf_audit`:

  {"v", "calls", "measured", "skipped", "errors", "sec", "batches", "singles", "verdicts": {"<word>:<verdict>": n},
   "sites": [{"w", "line", "col", "end_line", "end_col", "n", "k": {verdict: n}, "dead"}],
   "recs": [{"s": site index or -1, "k", "dv", "da", "dnv", "dnf" ...}],  "unsited", "dropped", "lines": offset}"""
import sys
import time
from . import _names

VERSION = "bool_audit-2026-11-26b"
WORDS = ("cut", "hole", "intersect", "union")
FIRST = ("cut", "hole", "intersect")       # measured first; the unions after them
SAME = 2e-6            # relative volume AND area difference at or below which a result equals its body operand
TINY = 1e-4            # ... at or below which a change is `tiny`
MAX_RECORDED = 5000    # calls kept per program (references); later calls are only counted (`dropped`)
MAX_MEASURED = 400     # calls measured per program (realisations: about twice as many)
MAX_SECONDS = 120.0    # measuring time per program (checked before each call)
MAX_PARTS = 16         # union parts measured per call
MAX_RECS = 400         # per-call records kept in the status line
BATCH = 48             # distinct values realised together in one evaluation (measure)
BATCH_FACES = 2000000  # ... at most about this many faces per batch, judged by the exported result's face count
ATTR_F, ATTR_P = "gf_audit_face", "gf_audit_point"     # the batch's tags (FACE / POINT int attributes)
EVENT_KINDS = {"cut": ("noop", "identity", "tiny", "empty", "body_empty"),
               "hole": ("noop", "identity", "tiny", "empty", "body_empty"),
               "intersect": ("noop", "identity", "tiny", "empty", "body_empty"),
               "union": ("identity", "disjoint", "absorbed", "shrunk", "empty")}

CALLS = []             # (word, site index, body, parts, out) of this program
SITES = []             # [word, line, col, end_line, end_col] (run-file lines; shifted by STATE["offset"] on output)
_SITE_IX = {}
STATE = {"path": None, "offset": 0, "dropped": 0, "unsited": 0, "result": None, "hook_errors": 0}
_POS = {}              # code object -> its co_positions() list (the run file's code objects of this program)


def begin():
    """before a program: forget the last program's calls (and the references they hold)"""
    CALLS.clear()
    SITES.clear()
    _SITE_IX.clear()
    _POS.clear()
    STATE.update(path=None, offset=0, dropped=0, unsited=0, result=None, hook_errors=0)


def program_file(run_path, text):
    """the file the worker runs (the prelude + the program text + its implicit entry): call sites are read in it and
    reported in the program text's own lines (the offset of the text inside the run file)"""
    STATE["path"] = run_path
    off = 0
    try:
        with open(run_path, encoding="utf-8") as f:
            run_text = f.read()
        i = run_text.find(text) if text else -1
        off = run_text[:i].count("\n") if i >= 0 else None
    except OSError:
        off = None
    STATE["offset"] = off


def _positions(code):
    p = _POS.get(code)
    if p is None:
        try:
            p = list(code.co_positions())
        except Exception:  # noqa: BLE001
            p = []
        _POS[code] = p
    return p


def _site():
    """the index of the call site being executed: the innermost frame of the program file (a helper function or a
    comprehension of the program included), its current instruction's source position; -1 outside the program file"""
    path = STATE["path"]
    f = sys._getframe(2)
    while f is not None:
        if f.f_code.co_filename == path:
            pos = _positions(f.f_code)
            k = f.f_lasti // 2
            ln, eln, col, ecol = pos[k] if 0 <= k < len(pos) else (f.f_lineno, None, None, None)
            key = (ln, col, eln, ecol)
            ix = _SITE_IX.get(key)
            if ix is None:
                ix = _SITE_IX[key] = len(SITES)
                SITES.append(key)
            return ix
        f = f.f_back
    return -1


def _operands(word, args, kw):
    """(body, parts): the body operand (cut / hole: the first argument; union / intersect: the first part) and, for
    union / intersect, the list of parts"""
    if word in ("union", "intersect"):
        parts = args[0] if args else kw.get("parts")
        parts = list(parts) if isinstance(parts, (list, tuple)) else [parts]
        parts = [p for p in parts if p is not None]
        return (parts[0] if parts else None), parts
    return (args[0] if args else kw.get("body")), None


def note_call(word, args, kw, out):
    """runtime.WORD_HOOK: one call of a word has returned `out` (references only; never raises)"""
    if word not in WORDS:
        return
    try:
        s = _site()
        if s < 0:
            STATE["unsited"] += 1
        if len(CALLS) >= MAX_RECORDED:
            STATE["dropped"] += 1
            CALLS.append((word, s, None, None, None))      # counted; nothing kept
            return
        body, parts = _operands(word, args, kw)
        CALLS.append((word, s, body, parts, out))
    except Exception:  # noqa: BLE001  (the audit never becomes the program's error)
        STATE["hook_errors"] += 1


# ============================================================================================= the measurement
def mesh_stats(ob):
    """nv, nf, signed volume (divergence theorem about the vertex mean), area, bbox diagonal of a mesh object"""
    import numpy as np
    me = ob.data
    nv, nf = len(me.vertices), len(me.polygons)
    out = {"nv": nv, "nf": nf, "vol": 0.0, "area": 0.0, "diag": 0.0}
    if not nf:
        return out
    V = np.empty(nv * 3)
    me.vertices.foreach_get("co", V)
    V = V.reshape(-1, 3)
    out["diag"] = float(np.linalg.norm(V.max(0) - V.min(0))) if nv else 0.0
    V = V - V.mean(0)
    me.calc_loop_triangles()
    nt = len(me.loop_triangles)
    T = np.empty(nt * 3, dtype=np.int64)
    me.loop_triangles.foreach_get("vertices", T)
    P = V[T.reshape(-1, 3)]
    cr = np.cross(P[:, 1] - P[:, 0], P[:, 2] - P[:, 0])
    out["area"] = float(0.5 * np.linalg.norm(cr, axis=1).sum())
    out["vol"] = float((P[:, 0] * cr).sum() / 6.0)
    return out


def _rel(a, b, floor=0.0):
    s = max(abs(a), abs(b), floor)
    return abs(a - b) / s if s > 1e-300 else 0.0


def _g(x):
    return float(f"{x:.3g}")


def _vol_floor(a, b):
    """a volume below this is noise for meshes of these areas / sizes (an open sheet has no volume to compare)"""
    return 1e-9 * max(a["area"], b["area"]) * max(a["diag"], b["diag"], 1e-12)


def _verdict(so, sb):
    rec = {"dv": _g(_rel(so["vol"], sb["vol"], _vol_floor(so, sb))), "da": _g(_rel(so["area"], sb["area"])),
           "dnv": so["nv"] - sb["nv"], "dnf": so["nf"] - sb["nf"]}
    if sb["nf"] == 0:
        k = "body_empty"
    elif so["nf"] == 0:
        k = "empty"
    elif rec["dv"] <= SAME and rec["da"] <= SAME:
        k = "noop"
    elif rec["dv"] <= TINY and rec["da"] <= TINY:
        k = "tiny"
    else:
        k = "changed"
    rec["k"] = k
    return rec


def _union_verdict(so, ps):
    sv = sum(abs(p["vol"]) for p in ps)
    sa = sum(p["area"] for p in ps)
    big = max(ps, key=lambda p: abs(p["vol"]))
    fl = _vol_floor(so, big)
    rec = {"np": len(ps), "dvs": _g(_rel(abs(so["vol"]), sv, fl)), "das": _g(_rel(so["area"], sa)),
           "dvm": _g(_rel(abs(so["vol"]), abs(big["vol"]), fl)), "dam": _g(_rel(so["area"], big["area"]))}
    if so["nf"] == 0:
        k = "empty"
    elif rec["dvs"] <= SAME and rec["das"] <= SAME:
        k = "disjoint"
    elif rec["dvm"] <= SAME and rec["dam"] <= SAME:
        k = "absorbed"
    elif abs(so["vol"]) < abs(big["vol"]) * (1 - 1e-3):
        k = "shrunk"
    else:
        k = "fused"
    rec["k"] = k
    return rec


def _realisable_in_batch(eo, v):
    """a GN value realize() would evaluate through a node tree (a core ProcNode) -- not a registered object copy
    (edge_ops' islands / handbacks), a MeshCoder island or spec, or a bpy object"""
    e = eo._REG.get(id(v))
    if e is not None and e[0] is v:
        return False
    try:
        mc = eo.layer("mc")
        if mc._is_island(v) or mc._spec_of(v) is not None:
            return False
    except Exception:  # noqa: BLE001
        return False
    nt = sys.modules.get(_names.CORE + ".nodes.types")
    return nt is not None and isinstance(v, nt.ProcNode)


def _group_stats(ob, n):
    """per value i < n of a joined, realised batch (faces and points tagged ATTR_F / ATTR_P = i): mesh_stats' numbers"""
    import numpy as np
    me = ob.data
    nv, nf = len(me.vertices), len(me.polygons)
    out = [{"nv": 0, "nf": 0, "vol": 0.0, "area": 0.0, "diag": 0.0} for _ in range(n)]
    if nv:
        pa = me.attributes.get(ATTR_P)
        if pa is None or pa.domain != "POINT":
            raise ValueError("the batch lost its point tags")
        pix = np.empty(nv, dtype=np.int64)
        pa.data.foreach_get("value", pix)
        for i, c in zip(*np.unique(pix, return_counts=True)):
            if 0 <= i < n:
                out[int(i)]["nv"] = int(c)
    if not nf:
        return out
    fa = me.attributes.get(ATTR_F)
    if fa is None or fa.domain != "FACE":
        raise ValueError("the batch lost its face tags")
    fix = np.empty(nf, dtype=np.int64)
    fa.data.foreach_get("value", fix)
    V = np.empty(nv * 3)
    me.vertices.foreach_get("co", V)
    V = V.reshape(-1, 3)
    me.calc_loop_triangles()
    nt_ = len(me.loop_triangles)
    T = np.empty(nt_ * 3, dtype=np.int64)
    me.loop_triangles.foreach_get("vertices", T)
    T = T.reshape(-1, 3)
    P = np.empty(nt_, dtype=np.int64)
    me.loop_triangles.foreach_get("polygon_index", P)
    G = fix[P]
    for i, c in zip(*np.unique(fix, return_counts=True)):
        if not 0 <= i < n:
            continue
        o = out[int(i)]
        o["nf"] = int(c)
        Ti = T[G == i]
        if not len(Ti):
            continue
        used = np.unique(Ti)
        Vi = V[used]
        o["diag"] = float(np.linalg.norm(Vi.max(0) - Vi.min(0)))
        Q = (V[Ti] - Vi.mean(0))
        cr = np.cross(Q[:, 1] - Q[:, 0], Q[:, 2] - Q[:, 0])
        o["area"] = float(0.5 * np.linalg.norm(cr, axis=1).sum())
        o["vol"] = float((Q[:, 0] * cr).sum() / 6.0)
    return out


def measure(meshes=None):
    """after the export: every recorded call's verdict (STATE["result"]); never raises.  The values a verdict needs are
    realised together: up to BATCH distinct values per evaluation (fewer when the exported result is large: about
    BATCH_FACES faces per batch, judged by the result's), each tagged on its faces and points, joined and realised
    ONCE -- every node of their common graph is evaluated once (a chain of k booleans: k booleans, not k^2 / 2);
    a value that is no node tree (an island / object copy) or a batch that fails is realised alone (edge_ops.realize)."""
    t0 = time.time()
    res = {"recs": [None] * len(CALLS), "measured": 0, "skipped": 0, "errors": 0, "batches": 0, "singles": 0,
           "batch_fail": 0}
    STATE["result"] = res
    eo = sys.modules.get(_names.mod("edge_ops"))
    stats = {}                                  # id(value) -> (value, stats | Exception)
    try:
        final_nf = sum(len(o.data.polygons) for o in (meshes or ()))
    except Exception:  # noqa: BLE001
        final_nf = 0
    per_batch = max(1, min(BATCH, BATCH_FACES // max(1, final_nf)))

    def single(v):
        ob = eo.realize(v)
        try:
            return mesh_stats(ob)
        finally:
            eo._drop_obj(ob)

    def realise(values):
        """stats of every value not yet known (batched)"""
        todo, seen = [], set()
        for v in values:
            e = stats.get(id(v))
            if (e is None or e[0] is not v) and id(v) not in seen:
                seen.add(id(v))
                todo.append(v)
        batch = [v for v in todo if _realisable_in_batch(eo, v)]
        alone = [v for v in todo if not any(v is b for b in batch)]
        for k in range(0, len(batch), per_batch):
            part = batch[k:k + per_batch]
            if len(part) == 1:
                alone.append(part[0])
                continue
            try:
                geo = eo._pf().nodes.geo
                tagged = [geo.store_named_attribute(geo.store_named_attribute(v, name=ATTR_F, value=i, domain="FACE"),
                                                    name=ATTR_P, value=i, domain="POINT") for i, v in enumerate(part)]
                ob = eo.realize(geo.join_geometry(tagged))
                try:
                    got = _group_stats(ob, len(part))
                finally:
                    eo._drop_obj(ob)
                for v, st in zip(part, got):
                    stats[id(v)] = (v, st)
                res["batches"] += 1
            except Exception:  # noqa: BLE001  (a batch that cannot be built / evaluated: one value at a time)
                res["batch_fail"] += 1
                alone += part
        for v in alone:
            try:
                stats[id(v)] = (v, single(v))
            except Exception as e:  # noqa: BLE001
                stats[id(v)] = (v, e)
            res["singles"] += 1

    def get(v):
        e = stats.get(id(v))
        st = e[1] if e is not None and e[0] is v else None
        if st is None:
            raise RuntimeError("not realised")
        if isinstance(st, Exception):
            raise st
        return st

    order = [i for i, c in enumerate(CALLS) if c[0] in FIRST] + [i for i, c in enumerate(CALLS) if c[0] not in FIRST]
    try:
        # the calls to measure, in order, within the budget of calls; their values realised a group at a time
        plan = []
        for i in order:
            word, _s, body, parts, out = CALLS[i]
            if body is None and out is None and parts is None:
                res["recs"][i] = {"k": "skipped", "why": "dropped"}
            elif body is None:
                res["recs"][i] = {"k": "error", "e": "no body operand"}
            elif out is body:
                res["recs"][i] = {"k": "identity"}
            elif eo is None:
                res["recs"][i] = {"k": "error", "e": "edge_ops not loaded"}
            elif word == "union" and len(parts) > MAX_PARTS:
                res["recs"][i] = {"k": "many_parts", "np": len(parts)}
            elif len(plan) >= MAX_MEASURED:
                res["recs"][i] = {"k": "skipped", "why": "budget"}
            else:
                plan.append(i)
        g = 0
        while g < len(plan):
            if time.time() - t0 > MAX_SECONDS:
                for i in plan[g:]:
                    res["recs"][i] = {"k": "skipped", "why": "budget"}
                break
            group, vals, nvals = [], [], 0
            while g < len(plan) and (not group or nvals < per_batch):
                i = plan[g]
                word, _s, body, parts, out = CALLS[i]
                need = [out] + (list(parts) if word == "union" else [body])
                group.append(i)
                vals += need
                nvals += len(need)
                g += 1
            realise(vals)
            for i in group:
                word, _s, body, parts, out = CALLS[i]
                try:
                    if word == "union":
                        rec = _union_verdict(get(out), [get(p) for p in parts])
                    else:
                        rec = _verdict(get(out), get(body))
                    res["measured"] += 1
                except Exception as e:  # noqa: BLE001
                    rec = {"k": "error", "e": f"{type(e).__name__}: {e}"[:160]}
                res["recs"][i] = rec
        for r in res["recs"]:
            if r is not None and r["k"] == "skipped":
                res["skipped"] += 1
            elif r is not None and r["k"] == "error":
                res["errors"] += 1
    except Exception as e:  # noqa: BLE001
        res["fatal"] = f"{type(e).__name__}: {e}"[:200]
    res["sec"] = round(time.time() - t0, 3)
    return res


# ============================================================================================= the status line
def summary(ok):
    """the program's gf_audit (and its event counts); releases the references; never raises"""
    out = {"v": VERSION, "calls": len(CALLS)}
    events = {}
    try:
        res = STATE["result"]
        off = STATE["offset"]
        out["lines"] = off
        if res is None:
            out.update(measured=0, skipped=len(CALLS), errors=0, sec=0.0,
                       not_measured="program failed" if not ok else "no export")
            recs = [{"k": "skipped", "why": "not_measured"}] * len(CALLS)
        else:
            out.update(measured=res["measured"], skipped=res["skipped"], errors=res["errors"], sec=res["sec"],
                       batches=res.get("batches", 0), singles=res.get("singles", 0))
            if res.get("batch_fail"):
                out["batch_fail"] = res["batch_fail"]
            if "fatal" in res:
                out["fatal"] = res["fatal"]
            recs = [r or {"k": "skipped", "why": "fatal"} for r in res["recs"]]
        verdicts, per_site = {}, {}
        for (word, s, _b, _p, _o), r in zip(CALLS, recs):
            k = r["k"]
            verdicts[f"{word}:{k}"] = verdicts.get(f"{word}:{k}", 0) + 1
            if k in EVENT_KINDS.get(word, ()):
                events[f"{word}:{k}"] = events.get(f"{word}:{k}", 0) + 1
            if s >= 0:
                d = per_site.setdefault(s, {})
                d[k] = d.get(k, 0) + 1
        out["verdicts"] = dict(sorted(verdicts.items()))
        sites = []
        site_word = {}
        for (word, s, _b, _p, _o) in CALLS:
            if s >= 0:
                site_word.setdefault(s, word)
        for s, (ln, col, eln, ecol) in enumerate(SITES):
            k = per_site.get(s, {})
            n = sum(k.values())
            sh = (lambda x: x - off if (x is not None and off is not None) else x)
            sites.append({"w": site_word.get(s), "line": sh(ln), "col": col, "end_line": sh(eln), "end_col": ecol,
                          "n": n, "k": k, "dead": bool(n) and set(k) <= {"noop", "identity"}})
        out["sites"] = sites
        keep = []
        for (word, s, _b, _p, _o), r in zip(CALLS, recs):
            if len(keep) >= MAX_RECS:
                out["recs_cut"] = len(CALLS) - MAX_RECS
                break
            keep.append(dict(r, s=s, w=word))
        out["recs"] = keep
        out["unsited"] = STATE["unsited"]
        out["dropped"] = STATE["dropped"]
        if STATE["hook_errors"]:
            out["hook_errors"] = STATE["hook_errors"]
    except Exception as e:  # noqa: BLE001
        out["audit_error"] = f"{type(e).__name__}: {e}"[:200]
    begin()                                   # the references go now, before the next program's reset
    return out, events
