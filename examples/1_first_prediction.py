"""Move the lower jaw forward and see the face follow."""
import bpy

from jawshift.blender import Simulation

parts = bpy.data.objects
skin, mandible = parts["Skin"], parts["Mandible"]

# List all bones. Those that stay where they are hold the skin in place.
bones = [parts["Skull"], parts["Maxilla"], mandible, parts["Cervical spine"]]
sim = Simulation(skin, bones)

sim.reset()                  # back to the original position
mandible.location.y -= 8     # 8 mm forward: the patient looks along -Y
mandible.location.z += 2     # 2 mm up

prediction = sim.update()
prediction.color()           # shows in Solid view with Color: Attribute

print(sim)
print(f"largest movement of the skin: {prediction.largest:.1f} mm")
# Object Data > Shape Keys > "Predicted face": 0 is before, 1 is after.
