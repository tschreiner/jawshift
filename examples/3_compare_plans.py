"""Calculate three plans without moving anything and compare the profile."""
import bpy
from mathutils import Matrix, Vector

from jawshift.blender import Simulation

parts = bpy.data.objects
skin, maxilla, mandible = parts["Skin"], parts["Maxilla"], parts["Mandible"]
bones = [parts["Skull"], maxilla, mandible, parts["Cervical spine"]]
sim = Simulation(skin, bones)
sim.reset()

plans = {
    "Lower jaw 8 mm": {mandible: Matrix.Translation((0, -8, 0))},
    "Upper jaw 4 mm back": {maxilla: Matrix.Translation((0, 4, 0))},
    "Both": {maxilla: Matrix.Translation((0, 2, 0)),
             mandible: Matrix.Translation((0, -5, 0))},
}


def on_profile(height):
    """Foremost point of the face at this height."""
    hit, place, *_ = skin.ray_cast(Vector((0, -500, height)), Vector((0, 1, 0)))
    return place


landmarks = {"upper lip": on_profile(-32), "lower lip": on_profile(-48),
             "chin": on_profile(-70)}

for name, movements in plans.items():
    prediction = sim.predict(movements)
    prediction.apply(name=name).value = 0   # one shape key per plan
    forward = {k: -prediction.offset(p).y for k, p in landmarks.items()}
    print(name, {k: f"{mm:+.1f} mm" for k, mm in forward.items()})
