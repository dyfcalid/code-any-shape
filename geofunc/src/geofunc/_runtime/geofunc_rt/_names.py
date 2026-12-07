# SPDX-License-Identifier: Apache-2.0
"""The runtime package's module names, derived from this module's own name: the one name
source of every module-name-sensitive site -- sys.modules lookups, import_module arguments, __module__ comparisons,
the island refusal set, the program prelude, the edge-twin import / string rules.  A site keeps its mechanism (a
lookup stays a lookup); only the name it uses comes from here.  Standard library only; imports nothing."""

PKG = __name__.rpartition(".")[0]              # the runtime package (a private top-level package, never a distribution)
if not PKG:
    raise ImportError("_names must be imported as a module of the runtime package")
ROOT = PKG.split(".")[0]
CORE = PKG + "._core"                          # the geofunc core (procfunc 0.35.1 copied + trimmed, BSD-3)
GF_NS = PKG + ".gf_ns"
SHAPE = PKG + ".shape"                         # the dispatch table's ModuleType name (gf_ns._build_shape)


def mod(name):
    """the full name of runtime module `name` ('runtime', 'words.escape', ...)"""
    return PKG + "." + name


# the importable pf-layer modules gf_ns._layer() loads, by short name
LAYER = {"cad": mod("cad"), "asm": mod("asm"), "mc": mod("mc"), "mc_bpylib": mod("mc_bpylib")}
# the island module-value refusal set (words/escape._bad_value): the layer modules, the dispatch table and
# rt_base
LAYER_MODULES = frozenset(tuple(LAYER.values()) + (SHAPE, mod("rt_base")))
