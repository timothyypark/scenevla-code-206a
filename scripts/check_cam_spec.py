import importlib.util
import sys

spec = importlib.util.spec_from_file_location("cams_check", "drone_racer/assets/cameras.py")
mod = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = mod
spec.loader.exec_module(mod)
c = mod.AIGP_CAMERA
print(f"AIGP_CAMERA fx {c.fx:.3f} tilt {c.tilt_deg!r}")
