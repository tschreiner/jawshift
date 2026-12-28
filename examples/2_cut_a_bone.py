"""Cut the lower jaw: the front moves, the joints stay in place."""
import bpy

from jawshift.blender import Simulation

parts = bpy.data.objects
skin, mandible = parts["Skin"], parts["Mandible"]
bones = [parts["Skull"], parts["Maxilla"], mandible, parts["Cervical spine"]]

if "Jaw front" in parts:  # the script ran before
    front = parts["Jaw front"]
    sim = Simulation(skin, [*bones, front])
else:
    sim = Simulation(skin, bones)
    # The cutter is an ordinary cube. Any closed mesh works.
    front = sim.cut(mandible, parts["Cutter"], name="Jaw front")

sim.reset()
front.location.y -= 6        # 6 mm forward
front.rotation_euler.x = 0.05  # turns around its own middle

sim.update()
print(sim)
