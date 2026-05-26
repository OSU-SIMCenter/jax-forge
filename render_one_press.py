import glob
import os
import re
import pyvista as pv

VTU_ROOT = "jax_forge/lib/data/vtk_one_press_s0000"
OUT_GIF = "jax_forge/lib/data/one_press.gif"
pv.OFF_SCREEN = True

def natural_key(path):
    return [int(n) for n in re.findall(r"\d+", path)]

frames = sorted(glob.glob(os.path.join(VTU_ROOT, "hit_*", "tm_*.vtu")), key=natural_key)
print(f"Found {len(frames)} frames")
if not frames:
    raise SystemExit(f"No .vtu files found under {VTU_ROOT}")

# Global temperature range across all frames, so the color scale is consistent
print("Computing global temperature range...")
tmin, tmax = float("inf"), float("-inf")
for f in frames:
    t = pv.read(f)["Temperature"]
    tmin, tmax = min(tmin, t.min()), max(tmax, t.max())
print(f"Temperature range: {tmin:.1f} to {tmax:.1f}")

plotter = pv.Plotter(off_screen=True, window_size=(1000, 500))
plotter.open_gif(OUT_GIF, loop=0, fps=15)

for i, f in enumerate(frames):
    mesh = pv.read(f)
    # Apply the displacement field to actually see the deformation
    warped = mesh.warp_by_vector("Displacement")
    plotter.clear()
    plotter.add_mesh(warped, scalars="Temperature", show_edges=True,
                     cmap="inferno", clim=[tmin, tmax])
    plotter.camera_position = "xz"
    plotter.write_frame()
    if (i + 1) % 20 == 0:
        print(f"  rendered {i + 1}/{len(frames)} frames")

plotter.close()
print(f"\nGIF saved to {OUT_GIF}")
