"""Calculate one plan with both methods and see where the results differ."""
import math
import time

import bpy
from mathutils import Matrix, Vector

from jawshift.blender import Simulation

parts = bpy.data.objects
skin, maxilla, mandible = parts["Skin"], parts["Maxilla"], parts["Mandible"]
bones = [parts["Skull"], maxilla, mandible, parts["Cervical spine"]]

# Both jaws 4 mm forward and turned 8 degrees around the jaw joints, so that the chin comes up.
joints = Matrix.Translation((0, 0, -12))
turn = joints @ Matrix.Rotation(math.radians(-8), 4, "X") @ joints.inverted()
plan = dict.fromkeys((maxilla, mandible), Matrix.Translation((0, -4, 0)) @ turn)

results = {}
for method in ("voxel", "fem"):
    sim = Simulation(skin, bones, method=method)
    sim.reset()
    start = time.time()
    results[method] = sim.predict(plan)
    results[method].apply(name=f"Face, {method}").value = 0   # compare them with their sliders
    print(f"{method}: {time.time() - start:.0f} s, largest movement {results[method].largest:.1f} mm")

hit, chin, *_ = skin.ray_cast(Vector((0, -500, -70)), Vector((0, 1, 0)))
for method, prediction in results.items():
    print(f"{method}: chin moves {-prediction.offset(chin).y:.1f} mm forward")
