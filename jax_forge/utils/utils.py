from jax_forge.jax_fem.generate_mesh import box_mesh_gmsh, get_meshio_cell_type, Mesh
from scipy.spatial.transform import Rotation
import pyvista as pv
import trimesh as tm
import jax.numpy as np
import numpy as onp
import math
import re
import os
from typing import Dict, List, Tuple
# ------- Global project root path for jax-forge ------ # 
from pathlib import Path

def get_jaxforge_root() -> Path:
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

def get_tool_mesh(mesh, translation, rotation, press_info, num_presses, ref='tool'):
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

    if ref == 'tool': # rotate the tools
        for plane in planes:
            plane.points = untransform_points(plane.points, rotation, translation)
    

    return planes

def extract_meshes( 
    combined_meshes: dict, 
    press_info: "PressInfo", 
    translation=[0, 0, 0], 
    rotation=[0, 0, 0, 1], 
    num_presses=1,
    to_pyvista = False,
    ref='tool'
) -> Tuple[List["MeshContainer"], List["MeshContainer"]]:
    from jax_forge.lib.mesh_container import MeshContainer # avoids a circular import if this is in the header of the file
    
    part_meshes = []
    tool_meshes = []
    steps = len(combined_meshes["Steps"])
    point_arrays = onp.array(combined_meshes["Vertices"]).reshape(steps, -1).tolist()
    
    for points_arr in point_arrays:
        mesh = MeshContainer.from_db(vertices=points_arr, 
                                     triangles=combined_meshes["Triangles"],
                                     tmp_filepath = get_jaxforge_root() / "jax_forge" / "tmpviz")
        planes = get_tool_mesh(mesh, translation, rotation, press_info, num_presses, ref=ref)

        if ref=='workpiece': #rotate the mesh - otherwise we "unrotate" the presses in "get_tool_mesh" fn
            mesh.obj.points = transform_points(mesh.obj.points, rotation, translation)

        if to_pyvista:
            part_meshes.append(pv.from_meshio(mesh.obj).extract_surface())
        else:
            part_meshes.append(mesh)
        
        tool_meshes.append(planes)

    return tool_meshes, part_meshes

def barycentric_sampling(mesh: pv.PolyData, num_points: int, tri_mask: onp.array = None) -> tuple[onp.array, onp.array, onp.array]:
    '''
    Returns sampled points and their barycentric information.
    
    Returns:
        points: (N, 3) sampled point positions
        triangle_ids: (N,) which triangle each point belongs to (in original mesh indexing)
        barycentric_coords: (N, 3) barycentric coordinates (b0, b1, b2)
    '''
    mesh = mesh.compute_cell_sizes()
    triangles = mesh.regular_faces
    triangle_areas = mesh.cell_data["Area"]
    points = mesh.points
    
    # Store original triangle indices before masking
    original_tri_indices = onp.arange(len(triangles))
    
    if tri_mask is not None:
        triangles = triangles[tri_mask]
        triangle_areas = triangle_areas[tri_mask]
        original_tri_indices = original_tri_indices[tri_mask]
        total_area = onp.sum(triangle_areas)
    else:
        total_area = mesh.area
    
    num_triangles = len(triangle_areas)
    assert num_triangles > 0, "Triangle mask is empty"
    
    point_translations = []
    point_triangle_ids = []  # Indices into masked triangles
    
    for i in range(num_triangles):
        for _ in range(math.floor(triangle_areas[i] / total_area * num_points)):
            point_translations.append([onp.random.random(), onp.random.random()])
            point_triangle_ids.append(i)
    
    for i in range(num_points - len(point_translations)):
        point_translations.append([onp.random.random(), onp.random.random()])
        point_triangle_ids.append(onp.random.randint(0, num_triangles))
    
    # Compute points and barycentric coordinates
    sampled_points = []
    barycentric_coords = []
    global_triangle_ids = []
    
    for i in range(len(point_triangle_ids)):
        tri_id = point_triangle_ids[i]
        idx0, idx1, idx2 = triangles[tri_id]
        
        v0 = points[idx0]
        v1 = points[idx1]
        v2 = points[idx2]
        
        r0, r1 = point_translations[i]
        b0 = 1 - math.sqrt(r0)
        b1 = math.sqrt(r0) * (1 - r1)
        b2 = r1 * math.sqrt(r0)
        
        point = b0 * v0 + b1 * v1 + b2 * v2
        sampled_points.append(point)
        barycentric_coords.append([b0, b1, b2])
        global_triangle_ids.append(original_tri_indices[tri_id])
    
    return onp.array(sampled_points), onp.array(global_triangle_ids), onp.array(barycentric_coords)

def update_barycentric_points(deformed_mesh: pv.PolyData, 
                              triangle_ids: onp.array, 
                              barycentric_coords: onp.array) -> onp.array:
    '''
    Updates point positions based on deformed mesh using stored barycentric coordinates.
    
    Args:
        deformed_mesh: Deformed mesh with same topology as original
        triangle_ids: (N,) triangle indices for each point
        barycentric_coords: (N, 3) barycentric coordinates
    
    Returns:
        (N, 3) updated point positions
    '''
    triangles = deformed_mesh.regular_faces
    vertices = deformed_mesh.points
    
    updated_points = []
    for i in range(len(triangle_ids)):
        tri_id = triangle_ids[i]
        idx0, idx1, idx2 = triangles[tri_id]
        
        v0 = vertices[idx0]
        v1 = vertices[idx1]
        v2 = vertices[idx2]
        
        b0, b1, b2 = barycentric_coords[i]
        point = b0 * v0 + b1 * v1 + b2 * v2
        updated_points.append(point)
    
    return onp.array(updated_points)

def weighted_update_barycentric_points(deformed_mesh: pv.PolyData, 
                              original_mesh: pv.PolyData, 
                               triangle_ids: np.array, 
                               barycentric_coords: np.array) -> np.array:
    '''
    Updates point positions based on weighted vertex displacements.
    Args:
        deformed_mesh: Deformed mesh (t+1)
        original_mesh: Original mesh (t) - ADDED
        triangle_ids: (N,) triangle indices for each point
        barycentric_coords: (N, 3) barycentric coordinates
    Returns:
        (N, 3) updated point positions
    '''
    triangles = original_mesh.regular_faces
    vertices_t = original_mesh.points
    vertices_tp1 = deformed_mesh.points
    
    updated_points = []
    for i in range(len(triangle_ids)):
        tri_id = triangle_ids[i]
        idx0, idx1, idx2 = triangles[tri_id]
        
        # Original positions
        v0_t = vertices_t[idx0]
        v1_t = vertices_t[idx1]
        v2_t = vertices_t[idx2]
        
        # Deformed positions
        v0_tp1 = vertices_tp1[idx0]
        v1_tp1 = vertices_tp1[idx1]
        v2_tp1 = vertices_tp1[idx2]
        
        # Vertex displacements
        d0 = v0_tp1 - v0_t
        d1 = v1_tp1 - v1_t
        d2 = v2_tp1 - v2_t
        
        # Original sampled point position
        b0, b1, b2 = barycentric_coords[i]
        point_t = b0 * v0_t + b1 * v1_t + b2 * v2_t
        
        # Weighted displacement
        point_displacement = b0 * d0 + b1 * d1 + b2 * d2
        
        # New position
        point_tp1 = point_t + point_displacement
        updated_points.append(point_tp1)
    
    return onp.array(updated_points)

def triangle_mask_from_window(mesh: pv.PolyData, center: float, window_length: float, bc_length: float = 0.0) -> np.ndarray:
    '''
    Creates a boolean mask for triangles based on their centroid's x-coordinate.
    
    Args:
        mesh: PyVista PolyData mesh
        center: Center of the window
        window_length: Length of the window
        bc_length: Additional boundary condition length
    
    Returns:
        Boolean array of shape (n_triangles,) indicating which triangles fall in the window
    '''
    # Get triangle centroids
    triangles = mesh.regular_faces
    vertices = mesh.points
    
    # Calculate centroid x-coordinates for each triangle
    triangle_centroids_x = onp.mean(vertices[triangles, 0], axis=1)
    
    lower_bound = center - (window_length / 2 + bc_length / 2)
    upper_bound = center + (window_length / 2 + bc_length / 2)
    
    bounds = [lower_bound, upper_bound]
    
    mask = (triangle_centroids_x >= lower_bound) & (triangle_centroids_x <= upper_bound)
    
    return mask, bounds

def tm_barycentric_sampling(pv_mesh: pv.PolyData, num_points: int, tri_mask: np.array = None) -> tuple[onp.array, onp.array, onp.array]:
    
    if tri_mask is not None:
        faces = pv_mesh.regular_faces[tri_mask]
        original_tri_indices = np.arange(len(pv_mesh.regular_faces))[tri_mask]
    else:
        faces = pv_mesh.regular_faces
        original_tri_indices = np.arange(len(pv_mesh.regular_faces))

    tm_mesh = tm.Trimesh(vertices=pv_mesh.points, faces=faces)
    points, tri_ids_local = tm.sample.sample_surface(tm_mesh, count=1000)
    tri_ids_global = original_tri_indices[tri_ids_local]

    bary_coords = tm.triangles.points_to_barycentric(
                        triangles=tm_mesh.triangles[tri_ids_local],
                        points=points)


    return(points, tri_ids_global, bary_coords)

def tm_update_barycentric_points(deformed_mesh: pv.PolyData, triangle_ids: np.array, bary_coords: np.array):
    deformed_tm = tm.Trimesh(
        vertices=deformed_mesh.points,
        faces=deformed_mesh.regular_faces
    )

    updated_points = tm.triangles.barycentric_to_points(
        triangles=deformed_tm.triangles[triangle_ids],
        barycentric=bary_coords
    )
    return onp.array(updated_points)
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

def plot_vertices(mesh, points: List):
    interpolated_vertices = pv.PolyData(points)
    pl = pv.Plotter()
    pl.add_mesh(interpolated_vertices)
    pl.add_mesh(mesh)
    pl.show()
    