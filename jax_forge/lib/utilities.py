from jax_forge.jax_fem.generate_mesh import box_mesh_gmsh, get_meshio_cell_type, Mesh
from scipy.spatial.transform import Rotation
import pyvista as pv
import jax.numpy as np
import numpy as onp
import re
import sys
import os
import sys
from typing import Dict, List, Tuple
# ------- Global project root path for jax-forge ------ # 
from pathlib import Path

def get_jaxforge_root() -> Path:
    #Replace True with a build flag
    if getattr(sys, 'frozen', False):
        return Path(os.path.dirname(sys.executable) + "/jax-forge/")
    else:
        return Path(__file__).parent.parent.parent

# ------- Mesh Path Definitions -------- #
def get_project_mesh_dict() -> Dict:
    mesh_path = get_jaxforge_root() / "jax_forge" / "meshes"
    obj_mesh_path = mesh_path / "obj"
    json_mesh_path = mesh_path / "json"

    
    mesh_names = ["proc_cyl_stock", 
                       "ref_cyl_stock", 
                       "target_rect", 
                       "target_totempole1"]
    
    descs = ["Basic cylindrical stock with excess length",
             "Reference volume cylindrical stock for volume calculations",
             "Totempole made by Brian, manufactured on the AgilityForge on 02/06/2025 \
                                                            Cyl -> Oct -> Rect Faces",
              "Placeholder for Tie_Rod Geo"]
    mesh_dict = {}
    for i, (name, desc) in enumerate(zip(mesh_names,descs)):
        mesh_dict.update({
             name: {
            "mesh_id" : i,
            "desc" : desc,
            "obj_path" : obj_mesh_path / f"{name}.obj",
            "json_path" : json_mesh_path / f"{name}.json"
            }
        })
    
    return mesh_dict


# -----------------Logging and Data Handling-----------------#


def create_next_run_folder(directory):
    pattern = re.compile(r"^run_(\d+)$")
    items = os.listdir(directory)
    run_folders = [item for item in items if os.path.isdir(os.path.join(directory, item)) and pattern.match(item)]
    run_folders.sort(key=lambda x: int(pattern.match(x).group(1)))
    
    if run_folders:
        last_run_number = int(pattern.match(run_folders[-1]).group(1))
        next_run_number = last_run_number + 1
    else:
        next_run_number = 1
    
    next_run_folder = f"run_{next_run_number:03d}"
    next_run_folder_path = os.path.join(directory, next_run_folder)
    os.makedirs(next_run_folder_path)
    run_folders.append(next_run_folder)

    return run_folders,next_run_folder_path


def setup_data_dir(outputFolder="data/runs"):
    if not os.path.exists(outputFolder):
        os.makedirs(outputFolder)
    _, run_path = create_next_run_folder(outputFolder)
    return run_path


# -----------------Mesh Handling-----------------#


def get_default_meshio_box_mesh(data_dir, ele_type="TET4"):
    return box_mesh_gmsh(
        Nx=4, Ny=4, Nz=4, Lx=2.0, Ly=2.0, Lz=2.0, data_dir=data_dir, ele_type=ele_type
    )

def convert_meshio_to_jaxfem(meshio_mesh, ele_type="TET4"):
    cell_type = get_meshio_cell_type(ele_type)
    return Mesh(meshio_mesh.points, meshio_mesh.cells_dict[cell_type])


def quat_to_eulerxyz(quaternion):
    return Rotation.from_quat(quaternion).as_euler('xyz',degrees=True)

def eulerxyz_to_quat(xyz_degtuple):
    return Rotation.from_euler('xyz',xyz_degtuple,degrees=True).as_quat()


def transform_points(points, quaternion, translation_vector):
    return Rotation.from_quat(quaternion).apply(points) + translation_vector

def untransform_points(points, quaternion, translation_vector):
    return Rotation.from_quat(quaternion).inv().apply(onp.array(points) - translation_vector)
  
def check_inside_rect(points, rect_center, rect_size):
    return onp.array(
        [
            abs(points[:, 0] - rect_center[0]) <= rect_size[0] / 2.0,
            abs(points[:, 1] - rect_center[1]) <= rect_size[1] / 2.0,
        ]
    ).all(axis=0)


def check_inside_box(points, box_center, box_size):
    return onp.array(
        [
            abs(points[:, 0] - box_center[0]) <= box_size[0] / 2.0,
            abs(points[:, 1] - box_center[1]) <= box_size[1] / 2.0,
            abs(points[:, 2] - box_center[2]) <= box_size[2] / 2.0,
        ]
    ).all(axis=0)

def get_tool_mesh(mesh, translation, rotation, press_info, num_presses):
    planes = []
    directions = np.array([0, 1, 2])
    press_dir = np.array(press_info.direction)
    # apply transformation to mesh
    transformed_points = transform_points(mesh.obj.points, rotation, translation)
    # find the directions we want to check against 
    # (if direction is [0,1,0] we want to check indices 0,2 ignoring y)
    directions_to_check = directions[~np.array(press_dir, dtype=bool)]
    points_in_range = transformed_points[
        (transformed_points[:, directions_to_check[0]] >= -1 * press_info.width / 2)
        & (transformed_points[:, directions_to_check[0]] <= press_info.width / 2)
        & (transformed_points[:, directions_to_check[1]] >= -1 * press_info.height / 2)
        & (transformed_points[:, directions_to_check[1]] <= press_info.height / 2)
    ]
    direction_idx = press_info.direction.index(1)
    vals = points_in_range[:, direction_idx]
    max_points = max(vals)
    # get plane mesh
    offset = press_dir * 0.01
    planes.append(
        pv.Plane(
            center=press_dir * max_points + offset,
            direction=press_info.direction,
            i_size=press_info.height,
            j_size=press_info.width,
        )
    )
    if num_presses == 2:
        min_points = min(vals)
        planes.append(
            pv.Plane(
                center=press_dir * min_points - offset,
                direction=press_info.direction,
                i_size=press_info.height,
                j_size=press_info.width,
            )
        )
    # rotate plane
    for plane in planes:
        plane.points = untransform_points(plane.points, rotation, translation)
    return planes

def extract_meshes( 
    combined_meshes: dict, 
    press_info: "PressInfo", 
    translation=[0, 0, 0], 
    rotation=[0, 0, 0, 1], 
    num_presses=1,
    to_pyvista = False
) -> Tuple[List["MeshContainer"], List["MeshContainer"]]:
    
    from jax_forge.lib.mesh_container import MeshContainer
    part_meshes = []
    tool_meshes = []
    steps = len(combined_meshes["Steps"])
    point_arrays = np.array(combined_meshes["Vertices"]).reshape(steps, -1).tolist()
    
    for points_arr in point_arrays:
        mesh = MeshContainer.from_db(vertices=points_arr, 
                                     triangles=combined_meshes["Triangles"],
                                     tmp_filepath = get_jaxforge_root() / "jax_forge" / "tmpviz")
        planes = get_tool_mesh(mesh, translation, rotation, press_info, num_presses)
        
        if to_pyvista:
            part_meshes.append(pv.from_meshio(mesh.obj).extract_surface())
        else:
            part_meshes.append(mesh)
        
        tool_meshes.append(planes)

            
    
    return tool_meshes, part_meshes

# -----------------Boundary Conditions-----------------#


def get_location_function(points, checks):
    points = np.array(points)
    checks = np.array(checks)

    def location_function(point):
        # print("LOCATION FUNCTION")
        # print(checks.shape)
        # print(checks[np.asarray(points==point).all(axis=1).nonzero(size=1)][0])
        return checks[np.asarray(points == point).all(axis=1).nonzero(size=1)][0]

    return location_function


def get_value_function(points, displacements, dim):
    points = np.array(points)
    displacements = np.array(displacements)

    def value_function(point):
        # print("VALUE FUNCTION")
        # print(f"DIMENSION: {dim}")
        # print(displacements.shape)
        # print(displacements[np.asarray(points==point).all(axis=1).nonzero(size=1)][0][dim])
        return displacements[np.asarray(points == point).all(axis=1).nonzero(size=1)][0][dim]

    return value_function


def get_dirichlet_bc_info(points, checks, displacements, vecs=[0, 1, 2]):
    location_functions = [get_location_function(points, checks_vec) for checks_vec in checks]
    value_functions = [get_value_function(points, displacements[vec], vec) for vec in vecs]
    return [location_functions, vecs, value_functions]
