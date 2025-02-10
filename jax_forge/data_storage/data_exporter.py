
from scipy.spatial.transform import Rotation
from jax_forge.lib.press_info import PressInfo
from jax_forge.lib.mesh_tools import MeshContainer
from jax_forge.data_storage.database_handler import DBMS
import pyvista as pv
import numpy as np
import os
import gmsh
import meshio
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
                     j_size=press_info.width))
    if num_presses == 2:
        min_points = min(vals)
        planes.append(pv.Plane(center=press_dir * min_points - offset, 
                        direction=press_info.direction, 
                        i_size=press_info.height, 
                        j_size=press_info.width))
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

        part_meshes.append(mesh)
        tool_meshes.append(planes)
    return tool_meshes, part_meshes


def find_neighbors(mesh, type):
    neighbors = {}
    #find all points that are connected
    for i in range(len(mesh.points)):
        neighbors[i] = []
    
    for c in mesh.cells_dict[type]:
        cell = c.data
        for i in range(len(cell)):
            for j in range(len(cell)):
                if i != j:
                    neighbors[cell[i]].append(cell[j])
    #remove duplicates
    for i in range(len(mesh.points)):
        neighbors[i] = list(set(neighbors[i]))
    return neighbors

def export_to_csv(planes, meshes, series_id):
    '''
    each plane is in pyvista format
    each mesh is in custom mesh container format

    data format will be (counter), node#, neighbor list, x , y, z, Node type
    '''
    #get neighbors (since werDBMS("database_local.ini")e not remeshing, these stay the same for each frame)
    pv.save_meshio("temp.obj", planes[0])
    p = meshio.read("temp.obj")
    plane_neighbors = find_neighbors(p, 'quad')
    mesh_neighbors = find_neighbors(meshes[0].vtk, 'tetra')
    os.makedirs(f"series_{series_id}")
    for i in range(len(planes)):
        fname = f"series_{series_id}/frame_{i}.csv"
        with open(fname, "w") as file:
            #header
            file.write(",Node,Neighbors,X,Y,Z,ID\n")

            #tool
            counter = 0
            for node in planes[i][0].points:
                neighbors = plane_neighbors[counter]
                file.write(f"{counter},{counter},{neighbors},{node[0]},{node[1]},{node[2]},1\n")
                counter += 1
            for node in planes[i][1].points:
                neighbors = plane_neighbors[counter]
                file.write(f"{counter},{counter},{neighbors},{node[0]},{node[1]},{node[2]},1\n")
                counter += 1
            #part
            counter = 0
            for node in meshes[i].vtk.points:
                neighbors = mesh_neighbors[counter]
                file.write(f"{counter},{counter},{neighbors},{node[0]},{node[1]},{node[2]},2\n")
                counter += 1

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
        export_to_csv(tool_meshes, part_meshes, series_id[0])
        #export to csv
        print("--------------------------------")
        
if __name__ == "__main__":
    gmsh.initialize()
    main()
    gmsh.finalize()
        