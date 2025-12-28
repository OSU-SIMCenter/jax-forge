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
h5_path = data_path / "cogging2.h5"
results_path = project_root / "results" / "cogging2" / timestamp
pv_path = results_path / "pyvista"
results_path.mkdir(parents=True, exist_ok=True)
pv_path.mkdir(parents=True, exist_ok=True)



def trimesh_to_json(ForgeSample):
    """
    Jax-Forge expects meshes in a particular json format. Coverts ForgeDataset mesh for jax.
    """
    mesh = ForgeSample.x
    vertices = mesh.vertices
    faces = mesh.faces

    # Pull from tensor into numpy

    # Serialize into json


def forgedata_to_jax_action(ForgeSample):
    """
    Converts forgedata actions into a representation for jax
    """
    action = ForgeSample.a
    mesh = ForgeSample.x

    # Since jax uses depth and not radius, we have to look at out part geometry to convert for jax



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
    v = MeshData.vertices.cpu().numpy()
    x_coords = v[:, 0]
    y_coords = v[:, 1]
    z_coords = v[:, 2]
    x_mask = np.isclose(x_coords, a_x, atol=1e-3)
    
    if not np.any(x_mask):
        closest_x_val = x_coords[np.argmin(np.abs(x_coords - a_x))]
        x_mask = x_coords == closest_x_val

    slice_y = y_coords[x_mask]
    slice_z = z_coords[x_mask]
    
    slice_angles = np.degrees(np.arctan2(slice_z, slice_y)) % 360
    slice_radii = np.sqrt(slice_y**2 + slice_z**2)
    
    a_theta %= 360
    
    angle_diff = np.abs(slice_angles - a_theta)
    angle_diff = np.minimum(angle_diff, 360 - angle_diff)
    
    closest_vertex_idx = np.argmin(angle_diff)
    
    return slice_radii[closest_vertex_idx]

os.environ["CUDA_VISIBLE_DEVICES"] = "1"

press_info = PressInfo(name="base", width=3, height=2, direction=[0, 1, 0])
mesh_dict = get_project_mesh_dict()
proc_mesh_path = mesh_dict["proc_cyl_stock"].get("json_path")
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

translation_vectors = [
    [x, 0, 0] for x in np.linspace(-x_min, -(x_max - press_info.width), length_hits)
]

timestep = 0

# [dbg]
print("Calling plotters")
for i in range(1, len(ds)):
    ds.plot_state_action(i)
    # ds.plot_load_stroke(i)
    # ds.plot_thermal_frame(i)
print("Done")

for forge_sample in ds:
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
