"""GeoFunc values and the recorded op DAG (spec section 3).

    content hash  sha1 over (op, version, lowering, canonical args): an input value enters as a reference to ITS hash
                  (a Merkle DAG).  For a CLOSED record (every input made by a gf word, every argument a literal) equal
                  hashes = equal recipes, independent of object identity or program order: closed records are
                  content-addressed.  An OPEN record (an `Opaque` argument somewhere in its inputs) is identified only
                  within its program: each opaque object enters as (kind, n) where n is the order in which the
                  program first handed that object to a gf word -- two different gf.gn sockets
                  / callables never share a hash, the same object twice does, and the serial is deterministic for a
                  given program; but two PROGRAMS whose opaque objects differ can still give the same open hash, so a
                  cross-program cache (e.g. a segment cache) must key only on closed records (`OpRecord.closed`,
                  transitively: an open input makes its consumer open)
    literal args  Python scalars / tuples / lists / dicts as written (numpy arrays copied: the record never sees a later
                  in-place write), recorded values as `Ref`, selectors as `LitSel`, everything else `Opaque` (a
                  procfunc field / gf.gn node / gf.x object built outside the gf words: the record is then not
                  `closed` -- the DAG alone does not determine it).  A selector is walked: a callable inside it
                  (gf.sel.where(fn)) or any other non-literal leaf is Opaque too, so such a
                  selector makes its record open (before: every lambda printed as `<<lambda>>`, so two
                  different `where` selectors shared one closed hash)
    payloads      a value is a Ref only while its payload is what the gf word returned: a MUTABLE payload (a list --
                  gf.polygon / gf.rect return CAD piece lists --, a dict, an ndarray, nested) is fingerprinted when it
                  is recorded (element identities, array bytes' sha1) and `lookup` ignores the record once the
                  fingerprint changed (`p += gf.polygon(hole)` in place): the argument is then walked as it is now --
                  for a piece list, its pieces are Opaque and the consumer is open; a mathutils
                  Euler (gf.aim's value) is fingerprinted by its order and component bytes (`e.z += a` in place drops
                  the record; the consumer then records the components)
    lowering      None, or the name of the lowering an implementation chose by PROVENANCE rather than by version
                  (thicken@v0[replay]: a fresh MeshCoder sweep re-run with thickness=); part of the hash
    frame         Blender Z-up for every record (spec 3: MeshCoder's Y-up sandwich is a private v0 detail)

The side table is keyed by id() with a strong reference to the payload (so ids are never recycled inside a program)
and is cleared per program by the executor (geofunc_rt/gf_exec.py reset).  It is runtime bookkeeping of the delegate
state, invisible to program text (the language has no object registry: spec 2 / 3).

Module level: stdlib + numpy only (Blender's bundled Python).
"""
from __future__ import annotations

import hashlib
import json
import math
import numbers
import struct

import numpy as np

TYPES = ("Profile", "Path", "Mesh", "Group", "Points", "Instances", "Volume", "Sel", "Field", "Tex", "Obj", "Py")
FRAME = "Z-up"


# ------------------------------------------------------------------------------------------------ literal leaves
class Ref:
    """an input value: the record of the gf op that produced it"""
    __slots__ = ("hash", "seq", "op", "vtype", "closed")

    def __init__(self, rec):
        object.__setattr__(self, "hash", rec.hash)
        object.__setattr__(self, "seq", rec.seq)
        object.__setattr__(self, "op", rec.op)
        object.__setattr__(self, "vtype", rec.vtype)
        object.__setattr__(self, "closed", rec.closed)

    def __setattr__(self, k, v):
        raise AttributeError("Ref is immutable")

    def __repr__(self):
        return f"<{self.op}#{self.hash[:8]}>"


class Opaque:
    """an argument the DAG cannot reproduce (built outside the gf words).  `n` = the per-program serial of the object
    (the order in which the program first handed it to a gf word; Recorder.lit), None for a leaf that is not an
    object of its own (the depth guard)"""
    __slots__ = ("kind", "n")

    def __init__(self, kind, n=None):
        object.__setattr__(self, "kind", kind)
        object.__setattr__(self, "n", n)

    def __setattr__(self, k, v):
        raise AttributeError("Opaque is immutable")

    def __repr__(self):
        return f"<opaque {self.kind}" + ("" if self.n is None else f" #{self.n}") + ">"


class LitList(tuple):
    """a Python list argument (kept distinct from a tuple: `[a, b]` and `(a, b)` are different texts)"""
    __slots__ = ()

    def __repr__(self):
        return "[" + ", ".join(repr(x) for x in self) + "]"


class LitDict(tuple):
    """a dict argument as sorted (key, value) pairs"""
    __slots__ = ()

    def __repr__(self):
        return "{" + ", ".join(f"{k!r}: {v!r}" for k, v in self) + "}"


class LitArray:
    """a numpy array argument (copied)"""
    __slots__ = ("array", "sha1")

    def __init__(self, a):
        a = np.array(a, copy=True)
        a.setflags(write=False)
        object.__setattr__(self, "array", a)
        object.__setattr__(self, "sha1", hashlib.sha1(
            (str(a.dtype) + str(a.shape)).encode() + np.ascontiguousarray(a).tobytes()).hexdigest())

    def __setattr__(self, k, v):
        raise AttributeError("LitArray is immutable")

    def __repr__(self):
        return f"np.array({self.array.tolist()!r})"


class LitSel:
    """a gf.sel selector (an immutable predicate tree: its repr is its canonical text when every leaf is a literal).
    `opaque` = the Opaque leaves of the tree in walk order (callables of gf.sel.where, any non-literal argument):
    empty for a closed selector (hash unchanged from the first version), else the record is open and the serials
    enter the hash"""
    __slots__ = ("text", "opaque")

    def __init__(self, s, opaque=()):
        object.__setattr__(self, "text", repr(s))
        object.__setattr__(self, "opaque", tuple(opaque))

    def __setattr__(self, k, v):
        raise AttributeError("LitSel is immutable")

    def __repr__(self):
        return self.text


# ------------------------------------------------------------------------------------------------ payload fingerprints
_FP_DEPTH = 8


def payload_fp(x, _depth=0):
    """the fingerprint of a MUTABLE payload, or None for a payload that is not tracked (a procfunc
    socket, a MC Spec, a bpy object ...).  list / tuple -> ("L" | "T", element fingerprints); dict -> ("D", (key,
    value fingerprint) pairs); ndarray -> ("A", dtype, shape, sha1 of the bytes); any other element -> ("O", element)
    (a strong reference, compared by IDENTITY: procfunc sockets overload ==).  A tuple of immutables is not tracked."""
    if _depth > _FP_DEPTH:
        return ("O", x)
    if isinstance(x, np.ndarray):
        return ("A", str(x.dtype), x.shape, hashlib.sha1(np.ascontiguousarray(x).tobytes()).hexdigest())
    if isinstance(x, list):
        return ("L", tuple(_elem_fp(e, _depth) for e in x))
    if isinstance(x, dict):
        return ("D", tuple((k, _elem_fp(v, _depth)) for k, v in x.items()))
    if isinstance(x, tuple) and _depth == 0:
        f = ("T", tuple(_elem_fp(e, _depth) for e in x))
        return f if any(e[0] != "O" for e in f[1]) else None
    if _depth == 0:
        return _euler_fp(x)
    return None


def _euler_fp(x):
    """a mathutils Euler payload (gf.aim's value) is MUTABLE (`e.z += a`, `e[2] = a`): fingerprinted
    by its order and the bytes of its three components, so `lookup` drops gf.aim's record once the program changed the
    Euler in place (the consumer then records the components as they are now).  Any other payload: None (as before)."""
    if type(x).__name__ != "Euler" or not hasattr(x, "order") or not hasattr(x, "freeze"):
        return None
    try:
        return ("E", str(x.order), struct.pack("<3d", *(float(c) for c in x)))
    except Exception:
        return None


def _elem_fp(e, depth):
    if isinstance(e, (list, dict, np.ndarray)) or (isinstance(e, tuple) and any(
            isinstance(y, (list, dict, np.ndarray)) for y in e)):
        if isinstance(e, tuple):
            return ("T", tuple(_elem_fp(y, depth + 1) for y in e))
        return payload_fp(e, depth + 1)
    return ("O", e)


def payload_same(x, fp):
    """True when the payload `x` still has the fingerprint `fp` (None = untracked: always the same)"""
    if fp is None:
        return True
    k = fp[0]
    if k == "O":
        return x is fp[1]
    if k == "A":
        return (isinstance(x, np.ndarray) and str(x.dtype) == fp[1] and x.shape == fp[2]
                and hashlib.sha1(np.ascontiguousarray(x).tobytes()).hexdigest() == fp[3])
    if k == "L":
        return isinstance(x, list) and len(x) == len(fp[1]) and all(payload_same(e, f) for e, f in zip(x, fp[1]))
    if k == "T":
        return isinstance(x, tuple) and len(x) == len(fp[1]) and all(payload_same(e, f) for e, f in zip(x, fp[1]))
    if k == "D":
        return (isinstance(x, dict) and len(x) == len(fp[1])
                and all(kk in x and payload_same(x[kk], f) for kk, f in fp[1]))
    if k == "E":
        return _euler_fp(x) == fp
    return False


# ------------------------------------------------------------------------------------------------ records
class OpRecord:
    """one gf call: immutable after construction.  `closed` is transitive: a record is closed only when none of its
    arguments is Opaque and every input record is closed (so an open record's hash -- program-local, see the module
    docstring -- never hides inside a closed consumer's content address)"""
    __slots__ = ("op", "version", "args", "kwargs", "inputs", "vtype", "hash", "seq", "closed", "frame", "impl",
                 "lowering")

    def __init__(self, op, version, args, kwargs, vtype, seq, impl, lowering=None):
        inputs, closed = [], [True]

        def walk(v):
            if isinstance(v, Ref):
                inputs.append(v.hash)
                if not v.closed:
                    closed[0] = False
            elif isinstance(v, Opaque):
                closed[0] = False
            elif isinstance(v, LitSel):
                if v.opaque:
                    closed[0] = False
            elif isinstance(v, (tuple, list)):
                for x in v:
                    walk(x)
        walk(args)
        walk(tuple(v for _k, v in kwargs))
        key = (op, version, args, kwargs) if lowering is None else (op, version, args, kwargs, {"lowering": lowering})
        h = hashlib.sha1(_canon_str(key).encode()).hexdigest()
        for k, v in (("op", op), ("version", version), ("args", args), ("kwargs", kwargs),
                     ("inputs", tuple(dict.fromkeys(inputs))), ("vtype", vtype), ("hash", h), ("seq", seq),
                     ("closed", closed[0]), ("frame", FRAME), ("impl", impl), ("lowering", lowering)):
            object.__setattr__(self, k, v)

    def __setattr__(self, k, v):
        raise AttributeError("OpRecord is immutable")

    @property
    def label(self):
        """op@version[lowering] (e.g. thicken@v0[replay])"""
        return f"{self.op}@{self.version}" + (f"[{self.lowering}]" if self.lowering else "")

    def __repr__(self):
        return f"<gf.{self.label} #{self.hash[:10]} {self.vtype}>"

    def to_json(self):
        out = {"seq": self.seq, "op": self.op, "version": self.version, "impl": self.impl, "type": self.vtype,
               "hash": self.hash, "inputs": list(self.inputs), "closed": self.closed, "frame": self.frame,
               "args": _canon_obj(self.args), "kwargs": _canon_obj(self.kwargs)}
        if self.lowering:
            out["lowering"] = self.lowering
        return out


class Value(tuple):
    """the typed view of a gf value (spec 3): (type, op, version, args, kwargs, inputs, hash)"""
    __slots__ = ()
    _fields = ("type", "op", "version", "args", "kwargs", "inputs", "hash")

    def __new__(cls, rec):
        return tuple.__new__(cls, (rec.vtype, rec.op, rec.version, rec.args, rec.kwargs, rec.inputs, rec.hash))

    type = property(lambda s: s[0])
    op = property(lambda s: s[1])
    version = property(lambda s: s[2])
    args = property(lambda s: s[3])
    kwargs = property(lambda s: s[4])
    inputs = property(lambda s: s[5])
    hash = property(lambda s: s[6])

    def __repr__(self):
        return f"Value({self.type}, gf.{self.op}@{self.version}, #{self.hash[:10]})"


def _canon_obj(v):
    """a JSON-able canonical form (floats by repr: exact and stable)"""
    if isinstance(v, Ref):
        return {"@ref": v.hash}
    if isinstance(v, Opaque):
        return {"@opaque": v.kind} if v.n is None else {"@opaque": v.kind, "n": v.n}
    if isinstance(v, dict):
        return {str(k): _canon_obj(x) for k, x in v.items()}
    if isinstance(v, LitArray):
        return {"@nd": v.sha1, "dtype": str(v.array.dtype), "shape": list(v.array.shape)}
    if isinstance(v, LitSel):
        return {"@sel": v.text} if not v.opaque else {"@sel": v.text, "opaque": [_canon_obj(o) for o in v.opaque]}
    if isinstance(v, LitDict):
        return {"@dict": [[_canon_obj(k), _canon_obj(x)] for k, x in v]}
    if isinstance(v, LitList):
        return {"@list": [_canon_obj(x) for x in v]}
    if isinstance(v, tuple):
        return [_canon_obj(x) for x in v]
    if isinstance(v, bool) or v is None or isinstance(v, str):
        return v
    if isinstance(v, int):
        return {"@i": str(v)}
    if isinstance(v, float):
        return {"@f": repr(v)}
    return {"@other": repr(v)}


def _canon_str(v):
    return json.dumps(_canon_obj(v), sort_keys=True, separators=(",", ":"))


# ------------------------------------------------------------------------------------------------ recorder
EVENTS_MAX = 500                    # events kept per program; the rest are counted (Recorder.dropped)


class Recorder:
    """the per-program op DAG (cleared by the executor before every program)"""

    def __init__(self):
        self.records = []
        self._by_id = {}            # id(payload) -> (payload, OpRecord, payload_fp at record time)
        self._opaque = {}           # id(object) -> (object, serial): opaque arguments, strong refs (ids never recycle)
        self.events = []            # (op, kind, detail): record failures, opaque inputs, dual / replay ...
        self.dropped = 0            # events past EVENTS_MAX (counted, not kept; status gf_rt.events_dropped)
        self.enabled = True

    def reset(self):
        self.records.clear()
        self._by_id.clear()
        self._opaque.clear()
        self.events.clear()
        self.dropped = 0

    def _opaque_of(self, v, kind):
        """Opaque(kind, n): n = the order in which this program first handed the object `v` to a gf word"""
        e = self._opaque.get(id(v))
        if e is None or e[0] is not v:
            e = (v, len(self._opaque))
            self._opaque[id(v)] = e
        return Opaque(kind, e[1])

    def lookup(self, x):
        """the record of the gf word that returned the payload `x`, while `x` is still what it returned (a mutable
        payload changed in place since has no record: None, event payload_mutated)"""
        e = self._by_id.get(id(x))
        if e is None or e[0] is not x:
            return None
        try:
            same = payload_same(x, e[2])
        except Exception:  # noqa: BLE001  (never an execution error: an unreadable payload counts as changed)
            same = False
        if not same:
            self.event(e[1].op, "payload_mutated", e[1].seq)
            return None
        return e[1]

    def value_of(self, x):
        r = self.lookup(x)
        return None if r is None else Value(r)

    def payloads(self):
        """[(payload, OpRecord)] of every value a gf word returned in this program (in-place changes not checked:
        a label view for tools such as the exporter; content addressing goes through lookup)"""
        return [(e[0], e[1]) for e in list(self._by_id.values())]

    def event(self, op, kind, detail=None):
        if len(self.events) < EVENTS_MAX:
            self.events.append((op, kind, detail))
        else:
            self.dropped += 1

    # -- argument encoding
    def lit(self, v, _depth=0):
        if _depth > 64:
            return self._opaque_of(v, "deep")
        r = self.lookup(v) if not isinstance(v, (bool, numbers.Number, str, type(None))) else None
        if r is not None:
            return Ref(r)
        if v is None or isinstance(v, (bool, str)):
            return v
        if isinstance(v, numbers.Integral):
            return int(v)
        if isinstance(v, numbers.Real):
            return float(v)
        if isinstance(v, np.ndarray):
            return LitArray(v)
        if isinstance(v, tuple):
            return tuple(self.lit(x, _depth + 1) for x in v)
        if isinstance(v, list):
            return LitList(self.lit(x, _depth + 1) for x in v)
        if isinstance(v, dict):
            try:
                items = sorted(v.items(), key=lambda kv: repr(kv[0]))
            except Exception:  # noqa: BLE001
                return self._opaque_of(v, "dict")
            return LitDict((self.lit(k, _depth + 1), self.lit(x, _depth + 1)) for k, x in items)
        tn = type(v).__name__
        if tn == "Sel" and hasattr(v, "op") and hasattr(v, "args"):
            ops = []
            self._sel_leaves(v.args, ops, _depth)
            return LitSel(v, ops)
        if tn in ("Vector", "Euler", "Color", "Quaternion"):      # mathutils values: their components
            try:
                return tuple(float(c) for c in v)
            except Exception:  # noqa: BLE001
                pass
        if tn == "Matrix":                     # a mathutils Matrix (gf.place(matrix=)) by its rows
            try:
                return tuple(tuple(float(c) for c in row) for row in v)
            except Exception:  # noqa: BLE001
                pass
        if tn == "Spec":                                           # a MC curve recipe built outside the gf words
            return self._opaque_of(v, "mc_spec")
        if callable(v):
            return self._opaque_of(v, "callable:" + str(getattr(v, "__name__", tn)))
        return self._opaque_of(v, tn)

    def _sel_leaves(self, args, out, depth):
        """the non-literal leaves of a selector's argument tree as Opaque (a gf.sel.where callable, any object other
        than a literal / a nested selector), in walk order"""
        for a in args:
            if depth > 64:
                out.append(self._opaque_of(a, "deep"))
            elif type(a).__name__ == "Sel" and hasattr(a, "args"):
                self._sel_leaves(a.args, out, depth + 1)
            elif a is None or isinstance(a, (bool, str, numbers.Number)):
                continue
            elif isinstance(a, (tuple, list)):
                self._sel_leaves(a, out, depth + 1)
            elif callable(a):
                out.append(self._opaque_of(a, "callable:" + str(getattr(a, "__qualname__", type(a).__name__))))
            else:
                out.append(self._opaque_of(a, type(a).__name__))

    def record(self, op, version, impl, args, kwargs, out, vtype, lowering=None):
        """append the record of one call (never raises: a recording failure is an event, not an execution error)"""
        try:
            a = tuple(self.lit(x) for x in args)
            k = tuple(sorted((kk, self.lit(v)) for kk, v in kwargs.items()))
            rec = OpRecord(op, version, a, k, vtype, len(self.records), impl, lowering)
        except Exception as e:  # noqa: BLE001
            self.event(op, "record_failed", f"{type(e).__name__}: {e}"[:200])
            return None
        self.records.append(rec)
        if out is not None and not isinstance(out, (bool, numbers.Number, str)):
            try:
                fp = payload_fp(out)
            except Exception:  # noqa: BLE001
                fp = ("O", object())                      # never equal again: the payload has no record
            self._by_id[id(out)] = (out, rec, fp)
        if not rec.closed:
            self.event(op, "opaque_input", rec.seq)
        return rec

    # -- DAG views
    def dag(self):
        """records in program order (the DAG's topological order: an input is always recorded before its consumer)"""
        return list(self.records)

    def summary(self):
        ops = {}
        for r in self.records:
            ops[r.label] = ops.get(r.label, 0) + 1
        return {"n": len(self.records), "closed": all(r.closed for r in self.records), "ops": ops,
                "open_records": sum(1 for r in self.records if not r.closed), "events": len(self.events)}

    def to_json(self):
        return [r.to_json() for r in self.records]


def is_finite_number(v):
    return isinstance(v, numbers.Real) and not isinstance(v, bool) and math.isfinite(float(v))
