# SPDX-License-Identifier: Apache-2.0
"""The host side of execution: finding Blender, the sandbox launcher, the worker pool.

    blender    which Blender binary runs the programs (5.0.1, found by argument / environment / PATH): the default
               runtime, profile gf-1
    bpyrt      the opt-in runtime of geofunc 1.1.0: Blender 5.2.6 as the bpy module, profile gf-1-bpy52 (found by
               argument / $GEOFUNC_BPY_HOME / the place `geofunc setup` installs to / the environment geofunc runs in,
               which `pip install "geofunc[bpy]"` fills; what it must be to be accepted)
    bpyenv     `geofunc setup`: that runtime's Python, bpy, numpy and TBB's malloc proxy, from the hash lock (bpylock)
    runtimes   which of the two runs the programs (runtime= / --runtime / $GEOFUNC_RUNTIME)
    program    the seed rule and the program file a worker runs
    sandbox    the launcher that confines a worker (Landlock, resource limits)
    launcher   run / run_many: workers, time-outs, crash booking, resuming

Standard library only; nothing here imports bpy.
"""
