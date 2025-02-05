from jax_forge.data_storage.database_handler import DBMS
from jax_forge.lib.mesh_tools import MeshContainer
from jax_forge.lib.press_info import PressInfo
from scipy.spatial.transform import Rotation
import pyvista as pv
import numpy as np
import os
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
    point_arrays = np.array(combined_meshes['Vertices']).reshape(combined_meshes['Steps'],-1).tolist()
    for points_arr in point_arrays:
        mesh = MeshContainer({'Vertices':points_arr, 'Triangles':combined_meshes["Triangles"]}, is_surface=True, standalone=True)
        planes = get_tool_mesh(mesh, translation, rotation, press_info, num_presses)

        part_meshes.append(mesh)
        tool_meshes.append(planes)
    return tool_meshes, part_meshes
        
def create_gif(meshes, planes,name="animation.gif", num_presses = 1):
    plotter = pv.Plotter(off_screen=True)

    def plot_frame(index,plotter):
        fname = "temp.obj"
        # Read the .obj file
        meshes[index].obj.write(fname)

        mesh = pv.read(fname)
        os.remove(fname)    
        # Add the mesh to the plotter
        plotter.add_mesh(mesh, show_edges=True, color='purple')
        for plane in planes[index]:
            plotter.add_mesh(plane, show_edges=True, color='blue')
        plotter.show_axes()
        plotter.show_grid()
        plotter.render()
        plotter.write_frame()  
        plotter.clear()
    #delay in ms
    plotter.open_gif(name)
    for i in range(len(meshes)):
        for _ in range(2):
            plot_frame(i, plotter)
    plotter.close()

def get_all():
    #connect to db
    db = DBMS()
    for series_id in db.get_series_ids():
        if not os.path.exists(series_id[0]+'.gif'):
            visualize_series(series_id[0],db)

def visualize_series(series_id, db):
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
        m = strike[0].replace("'",'"')
        translation = json.loads(strike[1])
        rotation = json.loads(strike[2])
        press = db.get_presses(strike[3])

        tm, pm = extract_meshes(json.loads(m), press, list(map(float, translation)), list(map(float, rotation)), num_presses=2)
        tool_meshes.extend(tm)
        part_meshes.extend(pm)
    print("creating gif")
    create_gif(part_meshes, tool_meshes, series_id+'.gif', num_presses = 2)
    print("--------------------------------")
        
if __name__ == "__main__":
    gmsh.initialize()
    gmsh.option.setNumber("General.Verbosity", 0)
    get_all()
    gmsh.finalize()
