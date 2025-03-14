import re
import os

from jax_forge.jax_fem.generate_mesh import box_mesh_gmsh, get_meshio_cell_type, Mesh

from scipy.spatial.transform import Rotation

import jax.numpy as np
import numpy as onp

# ------- Global project root path for jax-forge ------ # 
from pathlib import Path

def get_project_root() -> Path:
    return Path(__file__).parent.parent

# -----------------Logging and Data Handling-----------------#


def create_next_run_folder(directory):
    pattern = re.compile(r"^run_(\d+)$")
    folders = [item for item in os.listdir(directory) if os.path.isdir(directory, item)]
    run_folders = [folder for folder in folders if pattern.match(folder)]
    if run_folders:
        last_run_number = int(pattern.match(run_folders[-1]).group(1))
        next_run_number = last_run_number + 1
    else:
        next_run_number = 1

    next_run_folder = f"run_{next_run_number:03d}"
    next_run_folder_path = os.path.join(directory, next_run_folder)
    os.makedirs(next_run_folder_path)
    run_folders.append(next_run_folder)

    return run_folders, next_run_folder_path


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
