"""
Repeats cogging sequences carried out on agility forge in Jax-Forge with Finite Plasticity.

Requires ForgeData repository to be installed in your python environment
"""

from datetime import datetime
import json
import os
import time
# os.environ["CUDA_VISIBLE_DEVICES"] = "1"

from pathlib import Path
import warnings
import gmsh

import meshio
import pyvista as pv
from scipy.spatial.transform import Rotation
import numpy as np
import open3d as o3d

from forge_data.torch_dataset.forge_dataset import ForgeDataset
from jax_forge.lib.sim_handler import SimulationHandler
from jax_forge.lib.mesh_container import MeshContainer
from jax_forge.lib.press_info import PressInfo

from jax_forge.utils.utils import get_jaxforge_root

warnings.filterwarnings("ignore", category=DeprecationWarning)
warnings.filterwarnings("ignore", category=RuntimeWarning)
pv.OFF_SCREEN = True
pv.start_xvfb()


script_dir = Path(__file__).resolve().parent
project_root = script_dir.parent.parent
assets_dir = project_root / "assets"
stock_mesh_path = assets_dir / "0104-00_jaxforge_stock.obj"
json_mesh_path = stock_mesh_path.with_suffix(".json")
timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
data_path = project_root / "data" / "cogging2"
h5_path = data_path / "0106_1130Dogbone.h5"
results_path = project_root / "results" / "cogging2" / timestamp
pv_path = results_path / "pyvista"
debug_raytrace_path = pv_path / "debug" / "raytrace"
results_mesh_path_obj = results_path / "mesh_obj"
results_mesh_path_vtk = results_path / "mesh_vtk"
pv_mesh0_plot_path = pv_path / "debug" / "mesh0"

results_path.mkdir(parents=True, exist_ok=True)
pv_path.mkdir(parents=True, exist_ok=True)
debug_raytrace_path.mkdir(parents=True, exist_ok=True)
results_mesh_path_obj.mkdir(parents=True, exist_ok=True)
results_mesh_path_vtk.mkdir(parents=True, exist_ok=True)
pv_mesh0_plot_path.mkdir(parents=True, exist_ok=True)

# --- Global offsets/variables ---
# Should not exist, but correct some misalignments
a_x_offset = 57.32  # [mm]
a_theta_offset = 0  # [deg]
tool_width_mm = 0.5 * 25.4  # [mm]
timestep = 0
scale_factor = 1/10.0 


def open3d_to_json(o3d_mesh, json_path):
    """
    Jax-Forge expects meshes in a particular json format. Coverts ForgeDataset mesh for jax.
    """
    vertices = np.asarray(o3d_mesh.vertices)
    faces = np.asarray(o3d_mesh.triangles)
    data = {
        "Vertices": vertices.flatten().tolist(),
        "Triangles": faces.flatten().tolist(),
    }
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(data, f)
    # Pull from tensor into numpy
    # Serialize into json


def plot_jax_meshcontainer(MeshContainer):
    pvm = pv.wrap(MeshContainer.obj)
    plotter = pv.Plotter()
    plotter.add_mesh(pvm, show_edges=True)
    plotter.show_grid(grid="back", location="outer", color="lightgrey", font_size=10)
    plotter.add_axes()
    plotter.set_background("white")
    plotter.camera_position = "iso"
    fname = pv_mesh0_plot_path / "mesh_surface.png"
    plotter.screenshot(str(fname))
    plotter.close()
    # plotter.show()

    # Now, show vtk mesh...
    pvm = pv.wrap(MeshContainer.vtk)
    plotter = pv.Plotter()
    plotter.add_mesh(pvm, show_edges=True)
    plotter.show_grid(grid="back", location="outer", color="lightgrey", font_size=10)
    plotter.add_axes()
    plotter.set_background("white")
    plotter.camera_position = "iso"
    fname = pv_mesh0_plot_path / "mesh_volume.png"
    plotter.screenshot(str(fname))
    plotter.close()
    # plotter.show()

    pts = sim_handler.mesh.vtk.points
    pv_pts = pv.PolyData(pts)
    plotter = pv.Plotter()
    plotter.add_mesh(pv_pts, render_points_as_spheres=True, point_size=5)
    plotter.show_grid(grid="back", location="outer", color="lightgrey", font_size=10)
    plotter.add_axes()
    plotter.set_background("white")
    plotter.camera_position = "iso"

    fname = pv_mesh0_plot_path / "mesh_points.png"
    plotter.screenshot(str(fname))
    plotter.close()
    # plotter.show()


def forgedata_to_jax_action2(ForgeSample, pv_mesh):
    """
    Converts forgedata actions into a representation for jax

    NOTE: In Jax-Forge, the `force` variable for sim is really the depth the tools move in from the soft body`s surface.

    """
    action = ForgeSample.a
    mesh = pv_mesh

    action = action.cpu().numpy()
    a_x = float(action[0])
    theta = float(action[1])

    # Since jax uses depth and not radius, we have to look at our part geometry to convert for jax
    part_radius, flag = meshdata_to_radius2(mesh, a_x, theta)
    if flag:
        force = 0.01  # Small force to avoid no-hit situations
    else:
        force = part_radius - action[2]

    if force < 0:
        force = 0.01

    translation_vector = [-a_x, 0, 0]
    quaternion = Rotation.from_euler("x", theta, degrees=True).as_quat()
    return force, translation_vector, quaternion


def meshdata_to_radius2(pv_mesh, a_x, a_theta):
    """
    Casts n rays across the width of the tool (a_x +- tool_width/2), returns largest radius.
    """
    n = 100
    x_start = a_x - (tool_width_mm*scale_factor / 2)
    x_end = a_x + (tool_width_mm*scale_factor / 2)
    x_samples = np.linspace(x_start, x_end, n)

    pv_mesh = pv_mesh.extract_surface()

    radii = []
    all_points = []
    intersection_flags = []  # True if there is no intersection with the part; True a_x is invalid

    for x in x_samples:
        origin = np.array([x, 0, 0])
        end_point = np.array(
            [x, 100 * np.cos(np.radians(a_theta)), 100 * np.sin(np.radians(a_theta))]
        )
        point, _ = pv_mesh.ray_trace(origin, end_point, first_point=True)
        if len(point) == 0:
            radii.append(0.0)
            intersection_flags.append(True)
        else:
            radii.append(np.linalg.norm(point[1:]))
            all_points.append(point)
            intersection_flags.append(False)

    max_radius = max(radii)
    no_intersection_flag = all(
        intersection_flags
    )  # True if there will be no contact with tool at all,

    # [DEBUG] Visualization
    try:
        plotter = pv.Plotter(off_screen=True)
        plotter.add_mesh(pv_mesh)
        if all_points:
            pv_points = pv.PolyData(np.array(all_points))
            plotter.add_mesh(pv_points, color="red", point_size=10)
        plotter.show_grid(
            grid="back", location="outer", color="lightgrey", font_size=10
        )
        filename = debug_raytrace_path / f"sim{timestep:04d}.png"
        plotter.screenshot(str(filename))
        plotter.close()
    except Exception:
        pass

    return max_radius, no_intersection_flag




press_info = PressInfo(name="base", width=tool_width_mm*scale_factor, height=30, direction=[0, 1, 0])

# Use open3d to read obj from Autodesk Inventor, convert to json for jax-forge.
mesh = o3d.io.read_triangle_mesh(str(stock_mesh_path))
open3d_to_json(mesh, json_mesh_path)
stock_mesh = MeshContainer.from_json(json_mesh_path)



#### Hu: Refine mesh before applying actions
surf_json = stock_mesh.serialize_obj()
gmsh.initialize()
gmsh.option.setNumber("General.Verbosity", 0)
stock_mesh_refine = MeshContainer(
    surf_json,
    is_json=True,
    is_surface=True,
    standalone=True,
    tmp_filepath=get_jaxforge_root() / Path("jax_forge/tmp"),  # 你也可以给一个新的 tmp 目录，避免并行覆盖
)

gmsh.option.setNumber("General.Terminal", 1)
gmsh.option.setNumber("General.Verbosity", 4)

stats = stock_mesh_refine.get_volumetric(
    mesh_density=2.0,
    refinement_factor=1.2,
    force_delaunay=False,
)

gmsh.finalize()

print("refined stats:", stats)
# SCALE BLOCK: Testing to see if scaling the mesh down helps convergence
stock_mesh_refine.vtk.points *= scale_factor
if hasattr(stock_mesh_refine, 'obj') and stock_mesh_refine.obj is not None:
    stock_mesh_refine.obj.points *= scale_factor

sim_handler = SimulationHandler(
    press_info=press_info,
    mesh_data=stock_mesh_refine,
    setup_logging=False,
    thermalMechanicalCoupling=False,
)

timestep = 0

# [DEBUG] Visualize the starting mesh to check dimensions
plot_jax_meshcontainer(stock_mesh)

ds = ForgeDataset(str(h5_path))
new_mesh = sim_handler.mesh
print(f"There are {len(ds)} data points in the database.")
if h5_path.name == "0106_1130Dogbone.h5":
    blacklist = {
        # *range(14, 32),
        *range(31 + 17, 31 + 17 + 45),
        *range(31 + 17 + 45 + 17, 31 + 17 + 45 + 17 + 20),
    }
else:
    blacklist = {}
print(f"Blacklist: {blacklist}")
for i in range(0, len(ds)):
    timestep += 1
    if i in blacklist:
        print(f"Skipping Sample {i}: Found in blacklist")
        continue

    print("="*36)
    print(f"Sample {i}")

    forge_sample = ds[i]
    forge_sample.a[0] += a_x_offset
    forge_sample.a[1] += a_theta_offset
    forge_sample.a[2] += -0.0
    forge_sample.a[0] *= scale_factor
    forge_sample.a[1] *= 1
    forge_sample.a[2] *= scale_factor

    d, t, r = forgedata_to_jax_action2(forge_sample, pv_mesh=pv.wrap(new_mesh.obj))

    if d <= 0.01:
        print(f"Skipping Sample {i}: No depth detected (force={d})")
        continue

    if forge_sample.a[0] >= 98:
        print(f"Skipping Sample {i}: a_x is too large")
        continue

    print(f"ForgeSample action: {forge_sample.a}")
    print(f"jax-forge action: {d}, {t}, {r}")

    start_time = time.time()
    new_mesh = sim_handler.execute_simulation_adaptive_step(
        force=d, translation_vector=t, quaternion=r
    )
    end_time = time.time()
    duration = end_time - start_time
    print(f"Adaptive Step Execution Time: {duration:.4f} seconds")

    final_meshes = sim_handler.get_unity_result()


    # TODO: For long action sequences we will need to add remeshing occasionally here.

    # Save mesh block
    try:
        meshio.write(str(results_mesh_path_obj / f"sim{timestep:04d}.obj"), new_mesh.obj)
        meshio.write(str(results_mesh_path_vtk  / f"sim{timestep:04d}.vtu"), new_mesh.vtk)
    except Exception as e:
        print(f"Failed to save meshes at step {timestep}: {e}")

    # Screenshot block
    try:
        pv_mesh = pv.wrap(new_mesh.vtk)
        # surface_mesh = pv_mesh.extract_surface()
        # surface_mesh = surface_mesh.cell_data_to_point_data()
        plotter = pv.Plotter(off_screen=True)
        plotter.add_mesh(pv_mesh,
                         smooth_shading=True,
                         lighting=True,
                         scalars="Von Mises",)
        filename = pv_path / f"sim{timestep:04d}.png"
        plotter.screenshot(str(filename))
        plotter.close()
        print(f"Saved screenshot to {filename}")
    except Exception as e:
        print(f"Failed to save screenshot: {e}")
        continue


    print()
