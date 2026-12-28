"""Animate bones and face together, then press Space to play."""
import bpy

from jawshift.blender import Simulation

parts = bpy.data.objects
mandible = parts["Mandible"]
bones = [parts["Skull"], parts["Maxilla"], mandible, parts["Cervical spine"]]
sim = Simulation(parts["Skin"], bones)
sim.reset()

mandible.keyframe_insert("location", frame=1)
mandible.location.y -= 8
mandible.keyframe_insert("location", frame=50)

face = sim.predict().apply()
for frame, value in (1, 0), (50, 1):
    face.value = value
    face.keyframe_insert("value", frame=frame)

bpy.context.scene.frame_end = 75
