from scipy.spatial.transform import Rotation
from jax_forge.lib.press_info import PressInfo
from jax_forge.lib.mesh_container import MeshContainer
from jax_forge.data_storage.database_handler import DBMS
import csv
from pathlib import Path
import pyvista as pv
import numpy as np
import gmsh
import json

def transform_points(points,quaternion,translation_vector):
    return Rotation.from_quat(quaternion).apply(points)+translation_vector

def untransform_points(points,quaternion,translation_vector):
    return Rotation.from_quat(quaternion).inv().apply(np.array(points)-translation_vector)

def get_tool_mesh(mesh, translation, rotation, press_info: PressInfo, num_presses):
    planes = []
    directions = np.array([0,1,2])
    press_dir = np.array(press_info.direction)
    #apply transformation to mesh
    transformed_points = transform_points(mesh.obj.points, rotation, translation)
    #find the directions we want to check against (if direction is [0,1,0] we want to check indices 0,2 ignoring y)
    directions_to_check = directions[~np.array(press_dir, dtype=bool)]
    points_in_range = transformed_points[  (transformed_points[:,directions_to_check[0]] >= -1 * press_info.width / 2) 
                                         & (transformed_points[:,directions_to_check[0]] <=      press_info.width / 2) 
                                         & (transformed_points[:,directions_to_check[1]] >= -1 * press_info.height / 2) 
                                         & (transformed_points[:,directions_to_check[1]] <=      press_info.height / 2)]
    direction_idx = press_info.direction.index(1)
    vals = points_in_range[:,direction_idx]
    max_points = max(vals)
    #get plane mesh
    offset = press_dir * 0.01
    planes.append(pv.Plane(center=press_dir * max_points + offset,
                     direction=press_info.direction, 
                     i_size=press_info.height,
                     j_size=press_info.width).triangulate())
    if num_presses == 2:
        min_points = min(vals)
        planes.append(pv.Plane(center=press_dir * min_points - offset, 
                        direction=press_info.direction, 
                        i_size=press_info.height, 
                        j_size=press_info.width).triangulate())
    #rotate plane
    for plane in planes:
        plane.points = untransform_points(plane.points, rotation, translation)
    return planes

def extract_meshes(combined_meshes: dict, press_info, translation=[0,0,0], rotation=[0,0,0,1], num_presses = 1):
    print("extracting strike")
    part_meshes = []
    tool_meshes = []
    steps = len(combined_meshes['Steps'])
    point_arrays = np.array(combined_meshes['Vertices']).reshape(steps,-1).tolist()
    for points_arr in point_arrays:
        mesh = MeshContainer({'Vertices':points_arr, 'Triangles':combined_meshes["Triangles"]}, is_surface=True, standalone=True)
        planes = get_tool_mesh(mesh, translation, rotation, press_info, num_presses)
        fname = 'tmp.obj'
        mesh.obj.write(fname)
        pv_mesh = pv.read(fname)
        part_meshes.append(pv_mesh)

        tool_meshes.append(planes)
    return tool_meshes, part_meshes


def find_plane_neighbors(plane):
    """Find neighbors for plane vertices based on their connectivity"""
    neighbors = {}
    points = plane.points
    # Initialize empty neighbor lists for each point
    for i in range(len(points)):
        neighbors[i] = []
    
    # Get face connectivity from the plane
    for cell in plane.faces.reshape(-1, 4):
        if cell[0] == 3:  # triangle face
            for i in range(1, 4):
                for j in range(1, 4):
                    if i != j:
                        neighbors[cell[i]].append(cell[j])
    
    # Remove duplicates
    for i in neighbors:
        neighbors[i] = [int(n) for n in list(set(neighbors[i]))]
    return neighbors
def export_to_csv(planes, meshes, series_id):
    """
    Export plane and mesh data to CSV files, including point movement distances between frames.
    Args:
        planes: List of pyvista plane objects for each frame
        meshes: List of custom mesh container objects for each frame
        series_id: Identifier for the series
    Data format:
        Counter, Node#, Neighbor list, X, Y, Z, Node type, Distance_from_prev_frame
    """
    import csv
    import numpy as np
    from pathlib import Path

    output_dir = Path("data/csv", f"series_{series_id}")
    output_dir.mkdir(exist_ok=True)
    mesh_neighbors = find_plane_neighbors(meshes[0])

    # Store previous frame points
    prev_points = {'plane1': None, 'plane2': None, 'mesh': None}

    def calculate_distance(current_point, prev_point):
            if prev_point is None:
                return (0.0,0.0,0.0),0.0  # First frame has no previous point
            displacement = prev_point - current_point
            distance = np.sqrt(np.sum((displacement) ** 2))
            return tuple(displacement), distance

def write_points_to_csv(writer, points, neighbors, prev_points_key, point_type, counter, counter_start=None):
    current_counter = counter_start if counter_start is not None else counter
    
    for point_idx, point in enumerate(points):
        # Calculate node ID based on the type of point we're writing
        if counter_start is not None:  # This is for mesh points
            node_id = point_idx
        else:  # This is for plane points
            node_id = current_counter
            
        displacement, distance = calculate_distance(
            point, 
            None if prev_points[prev_points_key] is None else prev_points[prev_points_key][point_idx]
        )
        displacement_str = f"{displacement[0]:.6f},{displacement[1]:.6f},{displacement[2]:.6f}"
        
        writer.writerow([
            current_counter,
            node_id,  # Now correctly using node_id
            str(neighbors[point_idx]).replace(' ', ''),
            *point,
            point_type,
            f"{distance:.6f}",
            displacement_str
        ])
        if counter_start is None:
            current_counter += 1
    
    prev_points[prev_points_key] = points.copy()
    return current_counter

    # Process each frame
    for frame_idx, (frame_planes, frame_mesh) in enumerate(zip(planes, meshes)):
        output_file = output_dir / f"frame_{frame_idx}.csv"
        plane1_neighbors = find_plane_neighbors(frame_planes[0])
        plane2_neighbors = find_plane_neighbors(frame_planes[1])
        counter = 0
        with open(output_file, 'w', newline='') as csvfile:
            writer = csv.writer(csvfile)
            writer.writerow(['Counter', 'Node', 'Neighbors', 'X', 'Y', 'Z', 'ID', 'displacement_from_prev_frame','distance_from_prev_frame'])
            
            # Process planes
            write_points_to_csv(writer, frame_planes[0].points, plane1_neighbors, 'plane1', 1, counter)
            write_points_to_csv(writer, frame_planes[1].points, plane2_neighbors, 'plane2', 1, counter)
            
            # Process mesh (using point_idx as counter)
            write_points_to_csv(writer, frame_mesh.points, mesh_neighbors, 'mesh', 2, counter, counter_start=0)

def main():
    #connect to db
    db = DBMS()
    #get all series ids
    series_ids = db.get_series_ids()
    #iterate over all series
    for series_id in series_ids:
        print("getting series ", series_id)
        strikes = db.get_series(series_id)
        tool_meshes = []
        part_meshes = []
        if len(strikes) < 1:
            print("not enough strikes")
            print("--------------------------------")
            return
        for strike in strikes:
            #TODO: change db definition to use json or some other format for these arrays
            tm, pm = extract_meshes(json.loads(strike['result']),
                                    strike['press_object'],
                                    strike['translation'],
                                    strike['rotation'],
                                    num_presses=2)
            tool_meshes.extend(tm)
            part_meshes.extend(pm)
        export_to_csv(tool_meshes, part_meshes, series_id)
        #export to csv
        print("--------------------------------")
        
if __name__ == "__main__":
    gmsh.initialize()
    gmsh.option.setNumber("General.Verbosity", 0)
    main()
    gmsh.finalize()
        