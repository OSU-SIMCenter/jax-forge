"""
Repeats cogging sequences carried out on agility forge in Jax-Forge with Finite Plasticity.

Requires ForgeData repository to be installed in your python environment
"""

from datetime import datetime
import json
import os
from pathlib import Path
import warnings

import pyvista as pv
from scipy.spatial.transform import Rotation
import numpy as np
import open3d as o3d

from forge_data.torch_dataset.forge_dataset import ForgeDataset
from jax_forge.lib.sim_handler import SimulationHandler
from jax_forge.lib.mesh_container import MeshContainer
from jax_forge.lib.press_info import PressInfo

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
results_path.mkdir(parents=True, exist_ok=True)
pv_path.mkdir(parents=True, exist_ok=True)
debug_raytrace_path.mkdir(parents=True, exist_ok=True)

# --- Global offsets ---
# Should not exist, but correct some misalignments
a_x_offset = 57.32  # [mm]
a_theta_offset = 0  # [deg]
tool_width_mm = 0.5 * 25.4  # [mm]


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
    plotter.show()

    # Now, show vtk mesh...
    pvm = pv.wrap(MeshContainer.vtk)
    plotter = pv.Plotter()
    plotter.add_mesh(pvm, show_edges=True)
    plotter.show_grid(grid="back", location="outer", color="lightgrey", font_size=10)
    plotter.add_axes()
    plotter.show()

    pts = sim_handler.mesh.vtk.points
    pv_pts = pv.PolyData(pts)
    plotter = pv.Plotter()
    plotter.add_mesh(pv_pts, render_points_as_spheres=True, point_size=5)
    plotter.show_grid(grid="back", location="outer", color="lightgrey", font_size=10)
    plotter.add_axes()
    plotter.show()


def forgedata_to_jax_action(ForgeSample):
    """
    Converts forgedata actions into a representation for jax

    TODO: Make another version which uses jax-forge mesh and not forge-data mesh
    """
    action = ForgeSample.a
    mesh = ForgeSample.x

    action = action.cpu().numpy()

    # Since jax uses depth and not radius, we have to look at out part geometry to convert for jax
    part_radius, flag = meshdata_to_radius(mesh, action[0], action[1])
    if flag:
        force = 0.01  # Small force to avoid no-hit situations
    else:
        force = part_radius - action[2]

    # force = 0  # Should be called a depth / radius and not a force
    translation_vector = [float(-action[0]), 0, 0]
    quaternion = Rotation.from_euler("x", float(action[1]), degrees=True).as_quat()
    return force, translation_vector, quaternion


def meshdata_to_radius(MeshData, a_x, a_theta):
    """
    class MeshData(NamedTuple):
        vertices: torch.tensor
        faces: torch.tensor
    """
    verts = MeshData.vertices.cpu().numpy()
    faces_idx = MeshData.faces.cpu().numpy()
    # pyvista expects faces flattened with a leading count per face (e.g. "3 v0 v1 v2")
    faces = np.hstack(
        (
            np.full((faces_idx.shape[0], 1), faces_idx.shape[1], dtype=np.int64),
            faces_idx,
        )
    ).flatten()
    pv_mesh = pv.PolyData(verts, faces)

    origin = np.array([a_x, 0, 0])
    end_point = np.array(
        [a_x, 100 * np.cos(np.radians(a_theta)), 100 * np.sin(np.radians(a_theta))]
    )
    point, _ = pv_mesh.ray_trace(origin, end_point, first_point=True)
    if len(point) == 0:
        no_intersection_flag = True
        radius = 100
    else:
        no_intersection_flag = False
        radius = np.linalg.norm(point[1:])
    # [dbg] show plot of mesh in off-screen mode (safe for headless environments)
    # pv_mesh_point = pv.PolyData(point)
    # try:
    #     plotter = pv.Plotter()
    #     plotter.add_mesh(pv_mesh)
    #     plotter.add_mesh(pv_mesh_point, color="red", point_size=10)
    #     plotter.show_grid(
    #         grid="back", location="outer", color="lightgrey", font_size=10
    #     )
    #     plotter.add_axes()
    #     plotter.show()
    # except Exception:
    #     # If plotting fails (e.g., no display), continue without raising
    #     pass

    return radius, no_intersection_flag


def forgedata_to_jax_action2(ForgeSample, pv_mesh, timestep=0):
    """
    Converts forgedata actions into a representation for jax

    TODO: Make another version which uses jax-forge mesh and not forge-data mesh
    """
    action = ForgeSample.a
    mesh = pv_mesh

    action = action.cpu().numpy()
    theta = action[1]

    # Since jax uses depth and not radius, we have to look at out part geometry to convert for jax
    part_radius, flag = meshdata_to_radius2(mesh, action[0], theta, timestep=timestep)
    if flag:
        force = 0.01  # Small force to avoid no-hit situations
    else:
        force = part_radius - action[2]

    if force < 0:
        force = 0.01

    # force = 0  # Should be called a depth / radius and not a force
    translation_vector = [float(-action[0]), 0, 0]
    quaternion = Rotation.from_euler("x", float(theta), degrees=True).as_quat()
    return force, translation_vector, quaternion


def meshdata_to_radius2(pv_mesh, a_x, a_theta, timestep=0):
    """
    class MeshData(NamedTuple):
        vertices: torch.tensor
        faces: torch.tensor
    """
    origin = np.array([a_x, 0, 0])
    end_point = np.array(
        [a_x, 100 * np.cos(np.radians(a_theta)), 100 * np.sin(np.radians(a_theta))]
    )
    pv_mesh = pv_mesh.extract_surface()
    point, _ = pv_mesh.ray_trace(origin, end_point, first_point=True)
    if len(point) == 0:
        no_intersection_flag = True
        radius = 100
    else:
        no_intersection_flag = False
        radius = np.linalg.norm(point[1:])

    # [dbg]
    pv_mesh_point = pv.PolyData(point)
    try:
        plotter = pv.Plotter(off_screen=True)
        plotter.add_mesh(pv_mesh)
        plotter.add_mesh(pv_mesh_point, color="red", point_size=15)
        plotter.show_grid(
            grid="back", location="outer", color="lightgrey", font_size=10
        )
        filename = debug_raytrace_path / f"sim{timestep:04d}.png"
        plotter.screenshot(str(filename))
        plotter.close()
    except Exception:
        pass

    return radius, no_intersection_flag


os.environ["CUDA_VISIBLE_DEVICES"] = "1"

press_info = PressInfo(name="base", width=tool_width_mm, height=30, direction=[0, 1, 0])

# Use open3d to read obj from Autodesk Inventor, convert to json for jax-forge.
mesh = o3d.io.read_triangle_mesh(str(stock_mesh_path))
open3d_to_json(mesh, json_mesh_path)
stock_mesh = MeshContainer.from_json(json_mesh_path)
sim_handler = SimulationHandler(
    press_info=press_info,
    mesh_data=stock_mesh,
    setup_logging=False,
    thermalMechanicalCoupling=False,
)

timestep = 0

# [DEBUG] Visualize the starting mesh to check dimensions
plot_jax_meshcontainer(stock_mesh)

ds = ForgeDataset(str(h5_path))
new_mesh = sim_handler.mesh
blacklist = {2, 3, *range(14, 32), *range(31+17, 31+17+45), *range(31+17+45+17, 31+17+45+17+20)}
print(f"Blacklist: {blacklist}")
for i in range(1, len(ds)):
    if i in blacklist:
        continue

    print(f"Sample {i}")
    forge_sample = ds[i]
    forge_sample.a[0] += a_x_offset
    forge_sample.a[1] += a_theta_offset
    forge_sample.a[2] += -0.25  # Add depth for vis
    print(f"ForgeSample action: {forge_sample.a}")
    d, t, r = forgedata_to_jax_action2(forge_sample, pv_mesh=pv.wrap(new_mesh.obj), timestep=timestep)
    print(f"jax-forge action: {d}, {t}, {r}")

    # [DEBUG] Plot sim mesh points (safe for headless environments)
    # try:
    # pts = sim_handler.mesh.vtk.points
    # pv_pts = pv.PolyData(pts)
    # plotter = pv.Plotter()
    # plotter.add_mesh(pv_pts, render_points_as_spheres=True, point_size=5)
    # plotter.show_grid(grid="back", location="outer", color="lightgrey", font_size=10)
    # plotter.add_axes()
    # plotter.show()
    # except Exception as e:
    #     print(f"[DEBUG] Could not plot sim mesh points: {e}")

    new_mesh = sim_handler.execute_simulation_adaptive_step(
        force=d, translation_vector=t, quaternion=r
    )
    final_meshes = sim_handler.get_unity_result()

    # TODO: For long action sequences we will need to add remeshing occasionally here.

    # Screenshot block
    try:
        pv_mesh = pv.wrap(new_mesh.vtk)
        plotter = pv.Plotter(off_screen=True)
        plotter.add_mesh(pv_mesh)
        filename = pv_path / f"sim{timestep:04d}.png"
        plotter.screenshot(str(filename))
        plotter.close()
        print(f"Saved screenshot to {filename}")
    except Exception as e:
        print(f"Failed to save screenshot: {e}")
        continue

    timestep += 1
    print()
