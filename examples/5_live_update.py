"""Move bones with the mouse, the face follows after about a second.

Run once to switch it on, run again to switch it off. The calculation runs in
a thread, so Blender stays usable. An add-on can do it the same way.
"""
from concurrent.futures import ThreadPoolExecutor

import bpy

from jawshift.blender import Simulation

pool = ThreadPoolExecutor(1)
running, seen, done = None, None, None


def simulation():
    """Looked up every time: an undo may replace the objects."""
    parts = bpy.data.objects
    bones = [o for o in parts
             if o.type == "MESH" and o.name not in ("Skin", "Cutter")]
    return Simulation(parts["Skin"], bones)


def watch():
    global running, seen, done
    if bpy.app.driver_namespace.get("jawshift_live") is not watch:
        return None                       # switched off
    sim = simulation()
    now = [b.matrix_world.copy() for b in sim.bones]
    if running and running.done():
        finished, running = running, None
        finished.result().apply(sim.skin)  # never change Blender data in a thread
    elif not running and now == seen and now != done:  # moved and at rest
        running, done = pool.submit(sim.task().run), now
    seen = now
    return 0.2                            # look again in 0.2 s


if bpy.app.driver_namespace.pop("jawshift_live", None) is None:
    bpy.app.driver_namespace["jawshift_live"] = watch
    bpy.app.timers.register(watch)
    print("live update on")
else:
    print("live update off")
