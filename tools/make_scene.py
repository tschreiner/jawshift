"""Step 2 of the example scene, see make_head.py.

Needs a window, because the file also stores the layout. Use the oldest supported Blender, newer ones
can open the file.
"""
import sys
from pathlib import Path

import bpy
from mathutils import Euler

EXAMPLES = Path(__file__).parents[1] / "examples"
COLORS = {"Skin": (0.80, 0.55, 0.43, 0.45), "Skull": (0.80, 0.76, 0.66, 1), "Maxilla": (0.25, 0.55, 0.85, 1),
          "Mandible": (0.30, 0.68, 0.45, 1), "Cervical spine": (0.62, 0.60, 0.56, 1)}


def objects():
    bpy.data.batch_remove(list(bpy.data.objects))
    scene = bpy.context.scene
    scene.unit_settings.scale_length, scene.unit_settings.length_unit = 0.001, "MILLIMETERS"
    for name, color in COLORS.items():
        bpy.ops.wm.ply_import(filepath=str(Path(sys.argv[-1]) / f"{name}.ply"))
        obj = bpy.context.object
        obj.name = obj.data.name = name
        obj.data.shade_smooth()
        if name != "Skin":
            bpy.ops.object.origin_set(type="ORIGIN_GEOMETRY", center="BOUNDS")
        material = bpy.data.materials.new(name)
        material.diffuse_color = obj.color = color
        obj.data.materials.append(material)
    bpy.ops.mesh.primitive_cube_add(size=1, location=(0, -60, -62))
    cutter = bpy.context.object
    cutter.name, cutter.scale, cutter.display_type, cutter.hide_render = "Cutter", (110, 70, 60), "WIRE", True
    bpy.ops.object.select_all(action="DESELECT")
    for path in sorted(EXAMPLES.glob("*.py")):
        bpy.data.texts.new(path.name).write(path.read_text("utf8"))


def layout():
    """Code on the left, a large 3D view, shape keys on the right."""
    screen = bpy.context.window.workspace.screens[0]

    view = next(a for a in screen.areas if a.type == "VIEW_3D")
    before = set(screen.areas)
    with bpy.context.temp_override(area=view):
        bpy.ops.screen.area_split(direction="VERTICAL", factor=0.47)
    view, code = sorted((view, *(set(screen.areas) - before)), key=lambda a: -a.x)
    code.type = "TEXT_EDITOR"

    space = view.spaces.active
    space.shading.color_type, space.clip_end = "MATERIAL", 5000
    space.overlay.show_floor = space.overlay.show_axis_x = space.overlay.show_axis_y = False
    space.overlay.show_cursor = False
    region = space.region_3d
    region.view_perspective = "PERSP"
    region.view_rotation = Euler((1.45, 0, 0.75)).to_quaternion()
    region.view_location, region.view_distance = (0, 0, -25), 390
    space = code.spaces.active
    space.text, space.top, space.font_size = bpy.data.texts[0], 0, 11
    space.show_line_numbers = space.show_syntax_highlight = space.show_word_wrap = True
    bpy.data.texts[0].cursor_set(0)
    bpy.data.objects["Cutter"].hide_set(True)
    bpy.context.view_layer.objects.active = bpy.data.objects["Skin"]
    next(a for a in screen.areas if a.type == "PROPERTIES").spaces.active.context = "DATA"
    bpy.ops.wm.save_as_mainfile(filepath=str(EXAMPLES / "artificial_head.blend"), compress=True)


def run():
    window = bpy.context.window_manager.windows[0]
    with bpy.context.temp_override(window=window):
        try:
            objects()
            layout()
        finally:
            bpy.ops.wm.quit_blender()


bpy.app.timers.register(run, first_interval=1)
