

from jax_forge.lib.mesh_container import MeshContainer
from jax_forge.data_storage.database_handler import DBMS
from jax_forge.utils.utils import get_tool_mesh
import csv
import os
from pathlib import Path
import pyvista as pv
import numpy as np
import json


def transform_points(points, quaternion, translation_vector):
    return Rotation.from_quat(quaternion).apply(points) + translation_vector


def untransform_points(points, quaternion, translation_vector):
    return Rotation.from_quat(quaternion).inv().apply(np.array(points) - translation_vector)


def get_tool_mesh(mesh, translation, rotation, press_info: PressInfo, num_presses):
    planes = []
    directions = np.array([0, 1, 2])
    press_dir = np.array(press_info.direction)
    # apply transformation to mesh
    transformed_points = transform_points(mesh.obj.points, rotation, translation)
    # find the directions we want to check against (if direction is [0,1,0] we want to check indices 0,2 ignoring y)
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
        ).triangulate()
    )
    if num_presses == 2:
        min_points = min(vals)
        planes.append(
            pv.Plane(
                center=press_dir * min_points - offset,
                direction=press_info.direction,
                i_size=press_info.height,
                j_size=press_info.width,
            ).triangulate()
        )
    # rotate plane
    for plane in planes:
        plane.points = untransform_points(plane.points, rotation, translation)
    return planes




def extract_meshes(
    combined_meshes: dict, press_info, translation=[0, 0, 0], rotation=[0, 0, 0, 1], num_presses=1
):
    part_meshes = []
    tool_meshes = []
    steps = len(combined_meshes["Steps"])
    point_arrays = np.array(combined_meshes["Vertices"]).reshape(steps, -1).tolist()
    for points_arr in point_arrays:
        mesh = MeshContainer(
            {"Vertices": points_arr, "Triangles": combined_meshes["Triangles"]},
            is_surface=True,
            standalone=True,
        )
        planes = get_tool_mesh(mesh, translation, rotation, press_info, num_presses)
        fname = "tmp.obj"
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


def calculate_disps_and_dists(point_list1, point_list2):
    disps = []
    dists = []
    for i in range(len(point_list1)):
        disp = point_list1[i] - point_list2[i]
        disps.append(disp)
        dist = np.sqrt(np.sum(disp) ** 2)
        dists.append(dist)

    return (disps, dists)


def write_combined_points_to_csv(mesh_data, step_num, strike_num, output_dir):
    """
    Write point data from all meshes to a single CSV for a specific timestep

    Args:
        mesh_data: List of tuples (points, displacements, distances, mesh_id)
        step_num: Current simulation step number
        strike_num: Current strike number
        output_dir: Directory to save CSV files
    """
    # Create output directory if it doesn't exist
    Path(output_dir).mkdir(parents=True, exist_ok=True)

    # Generate filename
    filename = f"strike_{strike_num}_step_{step_num}_points.csv"
    filepath = os.path.join(output_dir, filename)

    # Write data to CSV
    with open(filepath, "w", newline="") as f:
        writer = csv.writer(f)
        # Write headers
        writer.writerow(
            [
                "Node",
                "X",
                "Y",
                "Z",
                "ID",
                "displacement_from_prev_frame",
                "distance_from_prev_frame",
            ]
        )

        # Keep track of global node index
        global_node_idx = 0

        # Write data for each mesh
        for points, displacements, distances, mesh_id in mesh_data:
            for point, disp, dist in zip(points, displacements, distances):
                writer.writerow(
                    [
                        global_node_idx,  # Global node number
                        point[0],
                        point[1],
                        point[2],  # X,Y,Z coordinates
                        mesh_id,  # ID (tool1, tool2, or part)
                        f"({disp[0]:.6f}, {disp[1]:.6f}, {disp[2]:.6f})",  # Displacement vector
                        f"{dist:.6f}",  # Distance scalar
                    ]
                )
                global_node_idx += 1


def series_to_csv_writer(db, series_ids,out_path=None):

    strikes_with_ids = [(id, db.get_strikes_by_series(id)) for id in series_ids]
def series_to_csv_writer(db, series_ids,out_path=None):

    strikes_with_ids = [(id, db.get_strikes_by_series(id)) for id in series_ids]

    valid_series_ids = [id for id, strike in strikes_with_ids if len(strike) != 0]
    dropped_ids = [id for id, strike in strikes_with_ids if len(strike) == 0]
    if dropped_ids:
        print(
            f"Dropped the following Series IDs because they had no corresponding strikes: {dropped_ids}"
        )

    if out_path:
        output_dir = out_path
    else:
        output_dir = "data/csv"
    

    if out_path:
        output_dir = out_path
    else:
        output_dir = "data/csv"
    
    for id in valid_series_ids:
        strikes = db.get_strikes_by_series(id)
        series_dir = Path(output_dir,f"series_{id}")
        series_dir.mkdir(parents=True, exist_ok=True)
        output_triangles = series_dir / f"series_triangles.csv"

        strikes = db.get_strikes_by_series(id)
        series_dir = Path(output_dir,f"series_{id}")
        series_dir.mkdir(parents=True, exist_ok=True)
        output_triangles = series_dir / f"series_triangles.csv"

        for strike_idx, strike in enumerate(strikes):
            strike_results = json.loads(strike["result"])
            num_hits = len(strike_results["Steps"])
            tm, pm = extract_meshes(
                strike_results,
                strike["press_object"],
                strike["translation"],
                strike["rotation"],
                num_presses=2,
            )

            for step_num in range(num_hits):
                # Store previous frame points

                tool1_points = tm[step_num][0].points
                tool2_points = tm[step_num][1].points
                part_points = pm[step_num].points
                # Convert flat triangle lists to tuples - technically we do not need to do this at each strike
                # but we may need to do it in this loop later to account for remeshing and computational cost is not too high
                tool1_triangles = [x[1:4] for x in tm[step_num][0].faces.reshape(-1, 4)]
                tool2_triangles = [x[1:4] for x in tm[step_num][1].faces.reshape(-1, 4)]
                part_triangles = [x[1:4] for x in pm[step_num].faces.reshape(-1, 4)]

                # if not first substep calc distance
                if step_num > 0:
                    tool1_disps, tool1_dists = calculate_disps_and_dists(
                        tool1_points, tm[step_num - 1][0].points
                    )
                    tool2_disps, tool2_dists = calculate_disps_and_dists(
                        tool2_points, tm[step_num - 1][1].points
                    )
                    part_disps, part_dists = calculate_disps_and_dists(
                        part_points, pm[step_num - 1].points
                    )

                else:
                    tool1_disps, tool1_dists = [(0.0, 0.0, 0.0) for _ in tool1_points], [
                        (0) for _ in tool1_points
                    ]
                    tool2_disps, tool2_dists = [(0.0, 0.0, 0.0) for _ in tool2_points], [
                        (0) for _ in tool2_points
                    ]
                    part_disps, part_dists = [(0.0, 0.0, 0.0) for _ in part_points], [
                        (0) for _ in part_points
                    ]

                point_data = [
                    (tool1_points, tool1_disps, tool1_dists, "1"),
                    (tool2_points, tool2_disps, tool2_dists, "1"),
                    (part_points, part_disps, part_dists, "2"),
                ]


                write_combined_points_to_csv(point_data, step_num, strike_idx, series_dir)


                write_combined_points_to_csv(point_data, step_num, strike_idx, series_dir)


            # Pad triangle lists for writing to 1 csv file for simplicity
            max_length = max(len(part_triangles), len(tool1_triangles), len(tool2_triangles))
            part_padded = part_triangles + [None] * (max_length - len(part_triangles))
            tool1_padded = tool1_triangles + [None] * (max_length - len(tool1_triangles))
            tool2_padded = tool2_triangles + [None] * (max_length - len(tool2_triangles))
            # Write out the triangles once since we arent remeshing
            with open(output_triangles, "w", newline="") as f:
                writer = csv.writer(f)
                # Write header
                writer.writerow(["Part Triangles", "Plane0 Triangles", "Plane1 Triangles"])

                # Write data rows
                for row in zip(part_padded, tool1_padded, tool2_padded):
                    # Convert None values to empty strings
                    row_cleaned = [str(x) if x is not None else "" for x in row]
                    writer.writerow(row_cleaned)


if __name__ == "__main__":

    db = DBMS()
    # get all series ids
    series_ids = db.get_series_ids()
    series_ids = series_ids[0:2]
    series_to_csv_writer(db, series_ids=series_ids,out_path=None)
    series_to_csv_writer(db, series_ids=series_ids,out_path=None)

