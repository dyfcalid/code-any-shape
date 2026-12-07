# SPDX-License-Identifier: Apache-2.0
"""The host side of execution: finding Blender, the sandbox launcher, the worker pool.

    blender    which Blender binary runs the programs (5.0.1, found by argument / environment / PATH)
    program    the seed rule and the program file a worker runs
    sandbox    the launcher that confines a worker (Landlock, resource limits)
    launcher   run / run_many: workers, time-outs, crash booking, resuming

Standard library only; nothing here imports bpy.
"""
