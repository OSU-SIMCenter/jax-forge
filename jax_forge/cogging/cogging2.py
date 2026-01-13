"""
Repeats cogging sequences carried out on agility forge in Jax-Forge with Finite Plasticity & thermomechanical coupling.

Requires ForgeData repository to be installed in your python environment
"""

from datetime import datetime
import json
import os

# os.environ["CUDA_VISIBLE_DEVICES"] = "1"

from pathlib import Path
import warnings
import gmsh

import meshio
from more_itertools import sample
import pyvista as pv
from scipy.spatial.transform import Rotation
import numpy as np
import matplotlib
import matplotlib.pyplot as plt
import open3d as o3d
import torch

from forge_data.torch_dataset.forge_dataset import ForgeDataset
from jax_forge.lib.sim_handler import SimulationHandler
from jax_forge.lib.mesh_container import MeshContainer
from jax_forge.lib.press_info import PressInfo

from jax_forge.utils.utils import get_jaxforge_root

warnings.filterwarnings("ignore", category=DeprecationWarning)
warnings.filterwarnings("ignore", category=RuntimeWarning)
pv.OFF_SCREEN = True
pv.start_xvfb()
matplotlib.use('Agg')

script_dir = Path(__file__).resolve().parent
project_root = script_dir.parent.parent
assets_dir = project_root / "assets"
stock_mesh_path = assets_dir / "0104-00_jaxforge_stock.obj"
json_mesh_path = stock_mesh_path.with_suffix(".json")
timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
data_path = project_root / "data" / "cogging2"
h5_path = data_path / "0106_dogbone0.h5"
results_path = project_root / "results" / "cogging2" / timestamp
pv_path = results_path / "pyvista"
debug_raytrace_path = pv_path / "debug" / "raytrace"
results_mesh_path_obj = results_path / "mesh_obj"
results_mesh_path_vtk = results_path / "mesh_vtk"
pv_mesh0_plot_path = pv_path / "debug" / "mesh0"
plt_path = results_path / "plots"
temperature_field_path = results_path / "temperature_fields"

results_path.mkdir(parents=True, exist_ok=True)
pv_path.mkdir(parents=True, exist_ok=True)
debug_raytrace_path.mkdir(parents=True, exist_ok=True)
results_mesh_path_obj.mkdir(parents=True, exist_ok=True)
results_mesh_path_vtk.mkdir(parents=True, exist_ok=True)
pv_mesh0_plot_path.mkdir(parents=True, exist_ok=True)
plt_path.mkdir(parents=True, exist_ok=True)
temperature_field_path.mkdir(parents=True, exist_ok=True)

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

def plot_forge_data(datapoint, save_path="forge_plot.png"):

    t = datapoint.t.numpy()
    load = datapoint.load.numpy()
    stroke = datapoint.stroke.numpy()
    t_thermal = datapoint.t_thermal.numpy() # Shape: [5011]
    T0_full = datapoint.T_0_t.numpy()      # Shape: [5011]
    T1_full = datapoint.T_1_t.numpy()      # Shape: [5011]

    T0_synced = np.interp(t, t_thermal, T0_full)
    T1_synced = np.interp(t, t_thermal, T1_full)

    fig, ax1 = plt.subplots(figsize=(10, 6))
    plt.subplots_adjust(right=0.75)

    ax1.set_xlabel("Time [s]", fontsize=12)
    ax1.set_ylabel("Load [kN]", color="tab:blue", fontsize=12)
    line1 = ax1.plot(t, load, color="tab:blue", linewidth=2, label="Load")
    ax1.tick_params(axis="y", labelcolor="tab:blue")
    ax1.grid(True, linestyle="--", alpha=0.7)

    ax2 = ax1.twinx()
    ax2.set_ylabel("Stroke [mm]", color="tab:red", fontsize=12)
    line2 = ax2.plot(t, stroke, color="tab:red", linewidth=2, linestyle="--", label="Stroke")
    ax2.tick_params(axis="y", labelcolor="tab:red")

    ax3 = ax1.twinx()
    ax3.spines.right.set_position(("axes", 1.15))
    ax3.set_ylabel("Temperature [°C]", color="tab:green", fontsize=12)
    line3 = ax3.plot(t, T0_synced, color="tab:green", linewidth=2, linestyle="-.", label="Temp T0")
    ax3.tick_params(axis="y", labelcolor="tab:green")
    line4 = ax3.plot(t, T1_synced, color="tab:green", linewidth=2, linestyle="-", label="Temp T1")

    lines = line1 + line2 + line3 + line4
    labels = [ln.get_label() for ln in lines]
    ax1.legend(lines, labels, loc="upper left")

    plt.title(f"Forge Sample: Load, Stroke & Temperature\n{datapoint.path}", fontsize=14)
    
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close(fig)
    print(f"Plot saved successfully to: {save_path}")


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
    thermalMechanicalCoupling=True,
)

timestep = 0

# [DEBUG] Visualize the starting mesh to check dimensions
plot_jax_meshcontainer(stock_mesh)

ds = ForgeDataset(str(h5_path))
new_mesh = sim_handler.mesh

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

    # Print out fields in ForgeSample
    for key, value in ds[i]._asdict().items():
        if isinstance(value, torch.Tensor):
            print(f"{key}: Tensor(shape={list(value.shape)}, dtype={value.dtype})")
        else:
            print(f"{key}: {value}")

    # Plot the temperature of the tool over time
    # plot_forge_data(ds[i], save_path=str(plt_path / f"forge_sample_{i:04d}.png"))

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

    # Carry out thermal cycle
    T_kelvin = forge_sample.T_1_t.numpy().max() + 273.15
    Power = T_kelvin - 293
    max_length = new_mesh.vtk.points[:, 0].max()
    lower_heating_bound = max_length - (0.2 *max_length)  # Last 10% of part length
    heating_bnd = [lower_heating_bound, max_length]
    if i == 0:
        print("\n\n\n\nExecuting heating step...")
        heated_mesh = sim_handler.execute_simulation_adaptive_step_heating(
            duration=20,
            quaternion=r,
            translation_vector=[0,0,0],
            initial_step_size=10,
            heating_bounds=heating_bnd,
            heating_power=Power
        )
        heated_final_meshes = sim_handler.get_unity_result()
        heating_temperature_result = sim_handler.get_temperature_result()


        # Save vtk of mesh and temperature
        vertices = np.asarray(new_mesh.obj.points)
        indices = new_mesh.obj.cells[0].data  # Shape is (19390, 3)
        padding = np.full((indices.shape[0], 1), 3)
        pv_faces = np.hstack((padding, indices)).ravel()
        mesh = pv.PolyData(vertices, pv_faces)
        mesh.point_data["Temperature"] = np.asarray(heated_final_meshes["Temperatures"]) - 293-20
        mesh.save(str(temperature_field_path / f"sim{timestep:04d}_heated_mesh_result.vtp"))

    print("\n\n\n\nExecuting deformation step...")
    new_mesh = sim_handler.execute_simulation_adaptive_step(
        force=d, translation_vector=t, quaternion=r
    )
    final_meshes = sim_handler.get_unity_result()

    # TODO: For long action sequences we will need to add remeshing occasionally here.

    # Save mesh block
    try:
        meshio.write(str(results_mesh_path_obj / f"sim{timestep:04d}.obj"), new_mesh.obj)
        meshio.write(str(results_mesh_path_vtk  / f"sim{timestep:04d}.vtk"), new_mesh.vtk)
    except Exception as e:
        print(f"Failed to save meshes at step {timestep}: {e}")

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


    print()
