"""
Repeats cogging sequences carried out on agility forge in Jax-Forge with Finite Plasticity.

Requires ForgeData repository to be installed in your python environment
"""

from datetime import datetime
import os
from pathlib import Path

import pyvista as pv
from scipy.spatial.transform import Rotation
import numpy as np

from jax_forge.lib.sim_handler import SimulationHandler
from jax_forge.lib.mesh_container import MeshContainer
from jax_forge.utils.utils import get_project_mesh_dict
from jax_forge.lib.press_info import PressInfo
from forge_data.torch_dataset.forge_dataset import ForgeDataset

script_dir = Path(__file__).resolve().parent
project_root = script_dir.parent.parent
assets_dir = project_root / "assets"
timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
data_path = project_root / "data" / "cogging2"
h5_path = data_path / "20251130_Dogbone_Final.h5"
results_path = project_root / "results" / "cogging2" / timestamp
pv_path = results_path / "pyvista"
results_path.mkdir(parents=True, exist_ok=True)
pv_path.mkdir(parents=True, exist_ok=True)


# --- Global offsets ---
# Should not exist, but correct some misalignments
a_x_offset = 57.32  # [mm]
a_theta_offset = -90  # [deg]


def trimesh_to_json(ForgeSample):
    """
    Jax-Forge expects meshes in a particular json format. Coverts ForgeDataset mesh for jax.
    """
    mesh = ForgeSample.x
    vertices = mesh.vertices
    faces = mesh.faces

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

def forgedata_to_jax_action(ForgeSample):
    """
    Converts forgedata actions into a representation for jax
    """
    action = ForgeSample.a
    mesh = ForgeSample.x

    # Since jax uses depth and not radius, we have to look at out part geometry to convert for jax
    part_radius = meshdata_to_radius(mesh, action[0], action[1])
    force = part_radius - action[2]


    force = 0 # Should be called a depth / radius and not a force
    translation_vector = [action[0],0,0]
    quaternion = Rotation.from_euler("x", action[1], degrees=True).as_quat()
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
    faces = np.hstack((np.full((faces_idx.shape[0], 1), faces_idx.shape[1], dtype=np.int64), faces_idx)).flatten()
    pv_mesh = pv.PolyData(verts, faces)

    origin = np.array([a_x, 0, 0])
    end_point = np.array([a_x, 100*np.cos(np.radians(a_theta)), 100*np.sin(np.radians(a_theta))])
    point, _ = pv_mesh.ray_trace(origin, end_point, first_point=True)
    if  len(point) == 0:
        raise ValueError("No intersection found between ray and mesh.")
    
    # [dbg] show plot of mesh in off-screen mode (safe for headless environments)
    pv_mesh_point = pv.PolyData(point)
    try:
        plotter = pv.Plotter()
        plotter.add_mesh(pv_mesh)
        plotter.add_mesh(pv_mesh_point, color='red', point_size=10)
        plotter.show_grid(grid="back", location="outer", color="lightgrey", font_size=10)
        plotter.add_axes()
        plotter.show()
    except Exception:
        # If plotting fails (e.g., no display), continue without raising
        pass

    radius = np.linalg.norm(point[1:])
    return radius

os.environ["CUDA_VISIBLE_DEVICES"] = "1"

press_info = PressInfo(name="base", width=3, height=2, direction=[0, 1, 0])
mesh_dict = get_project_mesh_dict()
proc_mesh_path = mesh_dict["proc_cyl_stock"].get("json_path")

stock_mesh_path = assets_dir / "15-5PH_steel_5-8_3_rod.obj"
# Maybe use o3d to read obj from Autodesk Inventor
# Convert to json for jax-forge

proc_mesh = MeshContainer.from_json(proc_mesh_path)
ds = ForgeDataset(str(h5_path))

sim_handler = SimulationHandler(
    press_info=press_info,
    mesh_data=proc_mesh,
    setup_logging=False,
    thermalMechanicalCoupling=False,
)

x_min = np.round(np.min(sim_handler.mesh.vtk.points[:, 0], axis=-1), 1)
x_max = np.round(np.max(sim_handler.mesh.vtk.points[:, 0], axis=-1), 1)
length = abs(x_max - x_min)
length_hits = int(length // press_info.width)
timestep = 0

# [dbg]
# print("Calling plotters")
# for i in range(1, len(ds)):
#     ds.plot_state_action(i)
    # ds.plot_load_stroke(i)
    # ds.plot_thermal_frame(i)
# print("Done")

# [dbg]
# Visualize the starting mesh to check dimensions
plot_jax_meshcontainer(proc_mesh)



for i in range(1, len(ds)):
    forge_sample = ds[i]
    forge_sample.a[0] += a_x_offset
    forge_sample.a[1] += a_theta_offset
    d, t, r = forgedata_to_jax_action(forge_sample)
    new_mesh = sim_handler.execute_simulation_adaptive_step(
        force=d, translation_vector=t, quaternion=r
    )
    final_meshes = sim_handler.get_unity_result()
    try:
        verts = np.array(final_meshes['Vertices']).reshape(-1, 3)
        tri_indices = np.array(final_meshes['Triangles']).reshape(-1, 3)
        faces = np.hstack((np.full((tri_indices.shape[0], 1), 3), tri_indices)).flatten()
        mesh = pv.PolyData(verts, faces)
        plotter = pv.Plotter(off_screen=True)
        plotter.add_mesh(mesh)
        plotter.add_scalar_bar()
        filename = pv_path / f"sim{timestep:04d}.png"
        plotter.screenshot(str(filename))
        plotter.close()
    except:
        continue
    timestep += 1

goal_mesh_path = get_project_mesh_dict()["target_rect"].get("obj_path")
goal_mesh = pv.read_meshio(goal_mesh_path, file_format="obj")
