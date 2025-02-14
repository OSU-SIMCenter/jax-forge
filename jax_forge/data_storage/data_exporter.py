from scipy.spatial.transform import Rotation
from jax_forge.lib.press_info import PressInfo
from jax_forge.lib.mesh_container import MeshContainer
from jax_forge.data_storage.database_handler import DBMS
import csv
from pathlib import Path
import pyvista as pv
import numpy as np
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

def calculate_distance(current_point, prev_point):
        if prev_point is None:
            return (0.0,0.0,0.0),0.0  # First frame has no previous point
        displacement = prev_point - current_point
        distance = np.sqrt(np.sum((displacement) ** 2))
        return tuple(displacement), distance

def export_to_csv(db, series_ids):
    """
    Export plane and mesh data to CSV files, including point movement distances between frames.
    Args:
        planes: List of pyvista plane objects for each frame
        meshes: List of custom mesh container objects for each frame
        series_id: Identifier for the series
    Data format:
        Counter, Node#, Neighbor list, X, Y, Z, Node type, Distance_from_prev_frame
    """
    #iterate over all series
        # Look for any series which have no strikes 
    strikes_with_ids = [(id, db.get_series(id)) for id in series_ids]
    valid_series_ids = [id for id, strike in strikes_with_ids if len(strike) != 0]
    dropped_ids = [id for id, strike in strikes_with_ids if len(strike) == 0]
    strikes = [strike for _, strike in strikes_with_ids if len(strike) != 0]
    print(f"Dropped the following Series IDs because they had no corresponding strikes: {dropped_ids}")

    for series_id in valid_series_ids:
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

    output_dir = Path("data/csv", f"series_{series_id}")
    output_dir.mkdir(exist_ok=True)

    # Store previous frame points
    prev_points = {'plane1': None, 'plane2': None, 'mesh': None}



    def write_points_to_csv(writer, points, prev_points_key, point_type, counter, counter_start=None):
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
                node_id,  
                *point,
                point_type,
                displacement_str,
                f"{distance:.6f}"
            ])
            if counter_start is None:
                current_counter += 1
        
        prev_points[prev_points_key] = points.copy()
        return current_counter
    

    # Process each frame
    for frame_idx, (frame_planes, frame_mesh) in enumerate(zip(tool_meshes, part_meshes)):
        output_points = output_dir / f"frame_{frame_idx}_points.csv"
        output_triangles = output_dir / f"frame_{frame_idx}_triangles.csv"
        counter = 0

        # Convert flat triangle lists to tuples
        mesh_triangles = [x[1:4] for x in frame_mesh.faces.reshape(-1,4)]
        
        plane0_triangles = [x[1:4] for x in frame_planes[0].faces.reshape(-1,4)]
        
        plane1_triangles = [x[1:4] for x in frame_planes[0].faces.reshape(-1,4)]
        
        # print(plane0_triangles)

        with open(output_points, 'w', newline='') as csvfile:
            writer = csv.writer(csvfile)
            headers = ['Node', 'X', 'Y', 'Z', 'ID', 
                        'displacement_from_prev_frame', 'distance_from_prev_frame']
            writer.writerow(headers)
            
            # Process planes
            write_points_to_csv(writer, frame_planes[0].points,'plane1', 1, counter)
            write_points_to_csv(writer, frame_planes[1].points, 'plane2', 2, counter)
            # Process mesh (using point_idx as counter)
            write_points_to_csv(writer, frame_mesh.points, 'mesh', 3, counter, counter_start=0)

        # Find the maximum length among the three lists
        max_length = max(len(mesh_triangles), len(plane0_triangles), len(plane1_triangles))
        # Pad shorter lists with None values to match the longest list
        mesh_padded = mesh_triangles + [None] * (max_length - len(mesh_triangles))
        plane0_padded = plane0_triangles + [None] * (max_length - len(plane0_triangles))
        plane1_padded = plane1_triangles + [None] * (max_length - len(plane1_triangles))

        # Write to CSV
        with open(output_triangles, 'w', newline='') as f:
            writer = csv.writer(f)
            # Write header
            writer.writerow(['Mesh Triangles', 'Plane0 Triangles', 'Plane1 Triangles'])
            
            # Write data rows
            for row in zip(mesh_padded, plane0_padded, plane1_padded):
                # Convert None values to empty strings
                row_cleaned = [str(x) if x is not None else '' for x in row]
                writer.writerow(row_cleaned)


def series_to_dict(db,series_ids):
    """
    Returns a dict of database series formatted for input with Sam's GNN
    Args:
        db: the database object which contains the series ids
        series_ids: List of series ids you want to convert
    """
    # Look for any series which have no strikes 
    strikes_with_ids = [(id, db.get_series(id)) for id in series_ids]
    valid_series_ids = [id for id, strike in strikes_with_ids if len(strike) != 0]
    dropped_ids = [id for id, strike in strikes_with_ids if len(strike) == 0]
    strikes = [strike for _, strike in strikes_with_ids if len(strike) != 0]
    print(f"Dropped the following Series IDs because they had no corresponding strikes: {dropped_ids}")

    series_dict = {}

    for series_id in valid_series_ids:
        print("Processing series:", series_id)
        strikes = db.get_series(series_id)

        series_dict[series_id] = {"tool0" : {"points" : [], "triangles": [], "displacements" : [], "distances": []},
                                  "tool1" : {"points" : [], "triangles": [], "displacements" : [], "distances": []},
                                  "part" : {"points" : [], "triangles": [], "displacements" : [], "distances": []}}

        # Initialize previous points as None for first frame
        prev_tool0_points = None
        prev_tool1_points = None
        prev_part_points = None

        for strike in strikes:
            # print("Extracting all strikes from series")
            tm, pm = extract_meshes(json.loads(strike['result']),
                                    strike['press_object'],
                                    strike['translation'],
                                    strike['rotation'],
                                    num_presses=2)
            
            tool_meshes.extend(tm)
            part_meshes.extend(pm)
                    
            tool0_points = np.array(tm[0][0].points)
            tool1_points = np.array(tm[0][1].points)
            part_points = np.array(pm[0].points)
            #Get the triangles of all the pv.PolyData() meshes    
            tool0_triangles = [x.tolist() for x in [x[1:4] for x in tm[0][0].faces.reshape(-1,4)]]
            tool1_triangles = [x.tolist() for x in [x[1:4] for x in tm[0][1].faces.reshape(-1,4)]]
            part_triangles = [x.tolist() for x in [x[1:4] for x in pm[0].faces.reshape(-1,4)]]

            # Calculate displacements and distances for each point
            tool0_displacements = []
            tool0_distances = []
            tool1_displacements = []
            tool1_distances = []
            part_displacements = []
            part_distances = []

            # Process tool0
            for i, point in enumerate(tool0_points):
                displacement, distance = calculate_distance(point, prev_tool0_points[i] if prev_tool0_points is not None else None)
                tool0_displacements.append(displacement)
                tool0_distances.append(distance)

            # Process tool1
            for i, point in enumerate(tool1_points):
                displacement, distance = calculate_distance(point, prev_tool1_points[i] if prev_tool1_points is not None else None)
                tool1_displacements.append(displacement)
                tool1_distances.append(distance)

            # Process part
            for i, point in enumerate(part_points):
                displacement, distance = calculate_distance(point, prev_part_points[i] if prev_part_points is not None else None)
                part_displacements.append(displacement)
                part_distances.append(distance)


            # Update series_dict for this specific series
            series_dict[series_id]["tool0"]["points"].append(tool0_points.tolist())
            series_dict[series_id]["tool0"]["triangles"].append(tool0_triangles)
            series_dict[series_id]["tool0"]["displacements"].append(tool0_displacements)
            series_dict[series_id]["tool0"]["distances"].append(tool0_distances)

            series_dict[series_id]["tool1"]["points"].append(tool1_points.tolist())
            series_dict[series_id]["tool1"]["triangles"].append(tool1_triangles)
            series_dict[series_id]["tool1"]["displacements"].append(tool1_displacements)
            series_dict[series_id]["tool1"]["distances"].append(tool1_distances)

            series_dict[series_id]["part"]["points"].append(part_points.tolist())
            series_dict[series_id]["part"]["triangles"].append(part_triangles)
            series_dict[series_id]["part"]["displacements"].append(part_displacements)
            series_dict[series_id]["part"]["distances"].append(part_distances)

            # Update previous points for next iteration
            prev_tool0_points = tool0_points
            prev_tool1_points = tool1_points
            prev_part_points = part_points

    return series_dict

def export_to_dict(db, series_ids):
    """
    Export plane and mesh data to a dictionary structure organized by tools and part.
    
    Args:
        db: Database object containing the series data
        series_ids: List of series identifiers to process
    
    Returns:
        dict: A dictionary structure containing series data:
        {
            series_id: {
                "tool0": {
                    "points": [[x, y, z], ...],  # List of points per frame
                    "triangles": [[v1, v2, v3], ...],  # List of triangle vertices
                    "displacements": [[dx, dy, dz], ...],  # List of displacement vectors
                    "distances": [d, ...]  # List of scalar distances
                },
                "tool1": {
                    # Same structure as tool0
                },
                "part": {
                    # Same structure as tool0
                }
            }
        }
    """
    # Filter out series with no strikes
    strikes_with_ids = [(id, db.get_series(id)) for id in series_ids]
    valid_series_ids = [id for id, strike in strikes_with_ids if len(strike) != 0]
    dropped_ids = [id for id, strike in strikes_with_ids if len(strike) == 0]
    print(f"Dropped the following Series IDs because they had no corresponding strikes: {dropped_ids}")
    
    series_dict = {}
    
    for series_id in valid_series_ids:
        print("Processing series", series_id)
        strikes = db.get_series(series_id)
        
        if len(strikes) < 1:
            print("Not enough strikes")
            continue
            
        # Initialize series data structure
        series_data = {
            "tool0": {"points": [], "triangles": [], "displacements": [], "distances": []},
            "tool1": {"points": [], "triangles": [], "displacements": [], "distances": []},
            "part": {"points": [], "triangles": [], "displacements": [], "distances": []}
        }
        
        # Process all strikes in the series
        tool_meshes = []
        part_meshes = []
        
        for strike in strikes:
            tm, pm = extract_meshes(json.loads(strike['result']),
                                  strike['press_object'],
                                  strike['translation'],
                                  strike['rotation'],
                                  num_presses=2)
            tool_meshes.extend(tm)
            part_meshes.extend(pm)
        
        # Store previous frame points for displacement calculation
        prev_points = {
            'tool0': None,
            'tool1': None,
            'part': None
        }
        
        def process_points(points, prev_points_key):
            """Process points for a single component (tool0, tool1, or part)."""
            current_points = points.tolist()  # Convert to list for JSON serialization
            
            # Calculate displacements and distances
            if prev_points[prev_points_key] is None:
                # First frame
                displacements = [(0.0, 0.0, 0.0)] * len(points)
                distances = [0.0] * len(points)
            else:
                displacements = []
                distances = []
                for curr, prev in zip(points, prev_points[prev_points_key]):
                    displacement, distance = calculate_distance(curr, prev)
                    displacements.append(displacement)
                    distances.append(distance)
            
            prev_points[prev_points_key] = points.copy()
            return current_points, displacements, distances
        
        # Process each frame
        for frame_idx, (frame_planes, frame_mesh) in enumerate(zip(tool_meshes, part_meshes)):
            # Process tool0
            points, disps, dists = process_points(frame_planes[0].points, 'tool0')
            series_data["tool0"]["points"].append(points)
            series_data["tool0"]["triangles"].append([x.tolist() for x in [x[1:4] for x in frame_planes[0].faces.reshape(-1, 4)]])
            series_data["tool0"]["displacements"].append(disps)
            series_data["tool0"]["distances"].append(dists)
            
            # Process tool1
            points, disps, dists = process_points(frame_planes[1].points, 'tool1')
            series_data["tool1"]["points"].append(points)
            series_data["tool1"]["triangles"].append([x.tolist() for x in [x[1:4] for x in frame_planes[1].faces.reshape(-1, 4)]])
            series_data["tool1"]["displacements"].append(disps)
            series_data["tool1"]["distances"].append(dists)
            
            # Process part
            points, disps, dists = process_points(frame_mesh.points, 'part')
            series_data["part"]["points"].append(points)
            series_data["part"]["triangles"].append([x.tolist() for x in [x[1:4] for x in frame_mesh.faces.reshape(-1, 4)]])
            series_data["part"]["displacements"].append(disps)
            series_data["part"]["distances"].append(dists)
        
        series_dict[series_id] = series_data
    
    return series_dict



        
if __name__ == "__main__":
    # gmsh.initialize()
    # gmsh.option.setNumber("General.Verbosity", 0)
    # main()
    # gmsh.finalize()

            #connect to db
    db = DBMS()
    #get all series ids
    series_ids = db.get_series_ids()
    series_ids = series_ids[0:10]

    # export_to_csv(db,series_ids=series_ids)
    export_to_dict(db,series_ids=series_ids)
    # data = series_to_dict(db,series_ids=series_ids)
    # print(data["series"])

    