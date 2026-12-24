# SPDX-License-Identifier: Apache-2.0
"""The hash lock of the bpy runtime (geofunc 1.1.0, ``geofunc setup``): every distribution the runtime's environment
holds besides pip, at one version, as one wheel with its SHA-256.

``geofunc setup`` installs exactly these wheels -- ``pip install --require-hashes --only-binary :all: --no-deps
--isolated`` from PyPI, pip's environment variables and configuration files ignored -- into the environment of a
CPython 3.13 (python-build-standalone, its archive's SHA-256 checked: exec/bpyenv.py).  pip itself comes from that
Python (its bundled wheel).  The list is bpy 5.2.6, numpy 2.5.5, the malloc proxy of tbb 2023.2.0 (its own requirement
tcmlib is not installed: only the proxy is used) and bpy's requirements at the versions the runtime was verified with.
Every wheel was downloaded and checked against PyPI's SHA-256 when the lock was made (2026-12-17).

Standard library only.
"""
import hashlib

LOCK = (
    {"name": "bpy", "version": "5.2.6",
     "file": "bpy-5.2.6-cp313-cp313-manylinux_2_28_x86_64.whl",
     "sha256": "8b84fe817b768d90c6065fdb89d6010807e50094b90d6ced3cb863b9567f7cbf"},
    {"name": "numpy", "version": "2.5.5",
     "file": "numpy-2.5.5-cp313-cp313-manylinux_2_27_x86_64.manylinux_2_28_x86_64.whl",
     "sha256": "824025655df929268bfe6b47ed91a00d14209a6f760847cf150be446829e1ce4"},
    {"name": "tbb", "version": "2023.2.0",
     "file": "tbb-2023.2.0-py2.py3-none-manylinux_2_28_x86_64.whl",
     "sha256": "7d80615b6e970f11671fa05b6eaa9483ac864fbfe525ac280271a78b37870b7c"},
    {"name": "attrs", "version": "26.1.0",
     "file": "attrs-26.1.0-py3-none-any.whl",
     "sha256": "c647aa4a12dfbad9333ca4e71fe62ddc36f4e63b2d260a37a8b83d2f043ac309"},
    {"name": "cattrs", "version": "26.2.1",
     "file": "cattrs-26.2.1-py3-none-any.whl",
     "sha256": "a12aaa3453dc8f633a815293179f08b7421ed18d2575c459c3c736f840beac24"},
    {"name": "certifi", "version": "2026.11.20",
     "file": "certifi-2026.11.20-py3-none-any.whl",
     "sha256": "7422df25243767b9877031a2248cb14d09ddac9beee846f4cef3d5c9191d488f"},
    {"name": "charset-normalizer", "version": "3.5.3",
     "file": "charset_normalizer-3.5.3-cp313-cp313-manylinux1_x86_64.manylinux_2_28_x86_64.manylinux_2_5_x86_64.whl",
     "sha256": "656b9744bac4493561d28b56d7d646afd7a8471254ef7004d849aa8368020037"},
    {"name": "cython", "version": "3.3.2",
     "file": "cython-3.3.2-cp313-cp313-manylinux2014_x86_64.manylinux_2_17_x86_64.manylinux_2_28_x86_64.whl",
     "sha256": "83489ca3f20dc6a60394b9fb69342a7589dd9c9daf5c69c4160d18cd8458d77f"},
    {"name": "idna", "version": "3.22",
     "file": "idna-3.22-py3-none-any.whl",
     "sha256": "31a31af1332d71003834bba75d6ace36b5c68932a27e803d745d3fb0e78988e4"},
    {"name": "requests", "version": "2.34.2",
     "file": "requests-2.34.2-py3-none-any.whl",
     "sha256": "2a0d60c172f83ac6ab31e4554906c0f3b3588d37b5cb939b1c061f4907e278e0"},
    {"name": "typing-extensions", "version": "4.16.0",
     "file": "typing_extensions-4.16.0-py3-none-any.whl",
     "sha256": "481caa481374e813c1b176ada14e97f1f67a4539ce9cfeb3f350d78d6370c2e8"},
    {"name": "urllib3", "version": "2.8.1",
     "file": "urllib3-2.8.1-py3-none-any.whl",
     "sha256": "12e17a1ecf5a4b92c85b50e43c624b039033bf0ffadb98f77cd8e53fa57b0435"},
    {"name": "zstandard", "version": "0.26.0",
     "file": "zstandard-0.26.0-cp313-cp313-manylinux2014_x86_64.manylinux_2_17_x86_64.whl",
     "sha256": "11a4300b83d33dc531e33f2680750ed336af385c0b8a28152aa8b05cdfd92e82"},
)


def requirements_text(lock=LOCK) -> str:
    """the lock in pip's hash-checking form: one ``name==version --hash=sha256:...`` line per distribution"""
    return "".join(f"{r['name']}=={r['version']} --hash=sha256:{r['sha256']}\n" for r in lock)


LOCK_SHA256 = hashlib.sha256(requirements_text().encode()).hexdigest()
