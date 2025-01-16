from jax_forge.data_storage.database_handler import DBMS
from jax_forge.lib.mesh_tools import MeshContainer
from scipy.spatial.transform import Rotation
import pyvista as pv
import numpy as np
import os
import gmsh
import meshio
import json

SERIES_ID = '90d4042e-94e8-4662-b838-ecbef81f5be2'

def transform_points(points,quaternion,translation_vector):
    return Rotation.from_quat(quaternion).apply(points)+translation_vector

def untransform_points(points,quaternion,translation_vector):
    return Rotation.from_quat(quaternion).inv().apply(np.array(points)-translation_vector)

def get_tool_mesh(mesh, translation, rotation):
    #apply transformation to mesh
    transformed_points = transform_points(mesh.obj.points, rotation, translation)
    #get highest z point in range of part (1,1) for now
    points_in_range = transformed_points[(transformed_points[:,0] >= -0.5) 
                                         & (transformed_points[:,0] <= 0.5) 
                                         & (transformed_points[:,1] >= -0.5) 
                                         & (transformed_points[:,1] <= 0.5)]
    z_vals = points_in_range[:,2]
    max_z = max(z_vals)
    #get plane mesh
    plane = pv.Plane(center=[0,0,max_z], direction=[0,0,1], i_size=1, j_size=1)
    #rotate plane
    plane.points = untransform_points(plane.points, rotation, translation)
    return plane

def extract_meshes(combined_meshes: dict, translation=[0,0,0], rotation=[0,0,0,1]):
    print("extracting strike")
    part_meshes = []
    tool_meshes = []
    point_arrays = np.array(combined_meshes['Vertices']).reshape(combined_meshes['Steps'], -1).tolist()
    for points_arr in point_arrays:
        mesh = MeshContainer({'Vertices':points_arr, 'Triangles':combined_meshes["Triangles"]}, is_surface=True, standalone=True)
        plane = get_tool_mesh(mesh, translation, rotation)

        part_meshes.append(mesh)
        tool_meshes.append(plane)
    return tool_meshes, part_meshes
        
def create_gif(meshes, planes,name="animation.gif",):
    plotter = pv.Plotter(off_screen=True)

    def plot_frame(index,plotter):
        fname = "temp.obj"
        # Read the .obj file
        meshes[index].obj.write(fname)

        mesh = pv.read(fname)
        os.remove(fname)    
        # Add the mesh to the plotter
        plotter.add_mesh(mesh, show_edges=True, color='purple')
        plotter.add_mesh(planes[index], show_edges=True, color='blue')
        plotter.show_axes()
        plotter.show_grid()
        plotter.render()
        plotter.write_frame()  
        plotter.clear()
    #delay in ms
    plotter.open_gif(name)
    for i in range(len(meshes)):
        plot_frame(i, plotter)
    plotter.close()

def main():
    #connect to db
    db = DBMS()
    series_id = SERIES_ID
    if SERIES_ID is None:
        print("Enter the series id to view: ")
        series_id = int(input())
    print("getting series ", series_id)
    strikes = db.get_series(series_id)
    tool_meshes = []
    part_meshes = []
    if len(strikes) < 2:
        print("not enough strikes")
        print("--------------------------------")
        return
    for strike in strikes:
        m = strike[0].replace("'",'"')
        translation = strike[1].replace("[",'').replace("]",'').split(',')
        rotation = strike[2].replace("[",'').replace("]",'').split(',')
        tm, pm = extract_meshes(json.loads(m), list(map(float, translation)), list(map(float, rotation)))
        tool_meshes.extend(tm)
        part_meshes.extend(pm)
    print("creating gif")

    #export to csv
    create_gif(part_meshes, tool_meshes, series_id+'.gif')
    print("--------------------------------")
        
if __name__ == "__main__":
    gmsh.initialize()
    gmsh.option.setNumber("General.Verbosity", 0)
    main()
    gmsh.finalize()
