"""Installs jawshift into the Blender that runs this script.

In Blender: Scripting workspace, open this file, Run Script. Or from a terminal:

    blender --background --python tools/install_in_blender.py [-- more pip arguments]
"""
import subprocess
import sys

import bpy
import numpy

folder = bpy.utils.user_resource("SCRIPTS", path="modules", create=True)
packages = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else ["jawshift"]
# Naming the numpy version of this Blender makes pip choose a scipy that fits to it.
subprocess.run([sys.executable, "-m", "pip", "install", "--upgrade", "--target", folder,
                f"numpy=={numpy.__version__}", *packages], check=True)
if folder not in sys.path:
    sys.path.append(folder)
print("jawshift is ready in", folder)
