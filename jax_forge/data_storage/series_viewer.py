from jax_forge.data_storage.database_handler import DBMS
from jax_forge.lib.mesh_container import MeshContainer
from jax_forge.lib.press_info import PressInfo
from scipy.spatial.transform import Rotation
import pyvista as pv
import numpy as np
import os
import json
from pathlib import Path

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

def create_combined(meshes,planes,name='animation.gif', plot_presses = True,out_path="data/gifs"):
    out_path = os.path.join(out_path, name)

    # Create custom layout
    shape = (2, 2)  # 2 by 2 grid
    # Make top row larger than bottom row
    row_weights = [1.5, 1]
    # Make left column larger than right column
    col_weights = [1.5, 1]
    # Groups define the subplots
    groups = [
        (0, 0),  # Isometric view in top-left
        (0, 1),  # X view in top-right
        (1, 0),  # Y view in bottom-left
        (1, 1),  # Z view in bottom-right
    ]
    
    plotter = pv.Plotter(shape=shape, row_weights=row_weights, col_weights=col_weights, 
                        groups=groups, window_size=(1200, 1000), off_screen=True,border=True)
    plotter.open_gif(out_path)
    # Calculate global bounds from all meshes
    print("Calculating global bounds...")
    all_bounds = []
    part_meshes = []
    for part in meshes:
        fname = 'tmp.obj'
        part.obj.write(fname)
        mesh = pv.read(fname)
        os.remove(fname)  
        part_meshes.append(mesh)
        all_bounds.append(mesh.bounds)
  
    # Get the min/max bounds across all frames
    global_bounds = np.array(all_bounds)
    min_bounds = np.min(global_bounds[:, ::2], axis=0)  # Get min x,y,z
    max_bounds = np.max(global_bounds[:, 1::2], axis=0)  # Get max x,y,z
    global_center = (min_bounds + max_bounds) / 2
    
    # Calculate camera distance based on global bounds
    diagonal = np.linalg.norm(max_bounds - min_bounds)
    camera_distance = diagonal * 1.5  # Adjust this multiplier as needed


    def plot_frame(part_mesh, press_mesh, plotter, frame_number, total_frames):
        # Create frame counter text
        frame_text = f"Frame: {frame_number}/{total_frames}"

        # Set up each view using subplot indices (0,0), (0,1), (1,0), (1,1)
        # Isometric view
        plotter.subplot(0,0)
        plotter.show_grid()
        plotter.view_isometric()
        plotter.camera.position = (global_center[0] + camera_distance/1.3,
                            global_center[1] + camera_distance/1.3,
                            global_center[2] + camera_distance/1.3)
        plotter.camera.focal_point = global_center
        plotter.add_text('Isometric', position='upper_left', font_size=10)
        plotter.add_text(frame_text, position='upper_right', font_size=10)
        plotter.add_mesh(part_mesh, show_edges=True,show_scalar_bar=False)

        # Side view (looking down X)
        plotter.subplot(0, 1)
        plotter.view_yz()
        plotter.camera.position = (global_center[0] + camera_distance*1.3, global_center[1], global_center[2])
        plotter.camera.focal_point = global_center
        plotter.add_text('Side (X)', position='upper_left', font_size=10)
        plotter.add_mesh(part_mesh, show_edges=True,show_scalar_bar=False)


        # Front view (looking down Y)
        plotter.subplot(1,0)
        plotter.view_xz()
        plotter.camera.position = (global_center[0], global_center[1] + camera_distance, global_center[2])
        plotter.camera.focal_point = global_center
        plotter.add_text('Front (Y)', position='upper_left', font_size=10)
        plotter.add_mesh(part_mesh, show_edges=True,show_scalar_bar=False)

        # Top view (looking down Z)
        plotter.subplot(1,1)
        plotter.view_xy()
        plotter.camera.position = (global_center[0], global_center[1], global_center[2] + camera_distance)
        plotter.camera.focal_point = global_center
        plotter.add_text('Top (Z)', position='upper_left', font_size=10)
        plotter.add_mesh(part_mesh, show_edges=True,show_scalar_bar=False)


        # Set consistent zoom for all views
        for i in range(2):
            for j in range(2):
                plotter.subplot(i, j)
                plotter.set_focus(global_center)
                plotter.reset_camera_clipping_range()


        # Add press points if requested
        if plot_presses and press_mesh:
            for i in range(2):
                for j in range(2):
                    plotter.subplot(i, j)
                    plotter.add_mesh(press_mesh[0], color='green', opacity=0.7, point_size=10)
                    plotter.add_mesh(press_mesh[1], color='green', opacity=0.7, point_size=10)
            
        # Render and save frame
        plotter.render()
        plotter.write_frame()
        
        # Clear all subplots
        for i in range(2):
            for j in range(2):
                plotter.subplot(i, j)
                actors_to_remove = list(plotter.renderer.actors.values())
                for actor in actors_to_remove:
                    plotter.renderer.remove_actor(actor)
          
    # Iterate through all files
    total_frames = len(part_meshes)
    for idx, mesh in enumerate(part_meshes):
        print(f"Processing frame {idx+1}/{total_frames}")
        plot_frame(mesh, planes[idx], plotter, idx+1, total_frames)


    plotter.close()

def get_all(db):
    for series_id in db.get_series_ids():
        if not os.path.exists(series_id+'.gif'):
            visualize_series(series_id,db)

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
        tm, pm = extract_meshes(json.loads(strike['result']),
                                strike['press_object'],
                                strike['translation'],
                                strike['rotation'],
                                num_presses=2)
        tool_meshes.extend(tm)
        part_meshes.extend(pm)
    print("creating gif")
    create_combined(part_meshes, tool_meshes, series_id+'.gif')
    print("--------------------------------")

# Get all GIF GUIDs from the directory
def get_existing_gif_guids(gif_directory):
    gif_guids = set()
    for file in Path(gif_directory).glob('*.gif'):
        # Remove .gif extension to get the GUID
        guid = file.stem
        gif_guids.add(guid)
    return gif_guids

# Function to process missing GUIDs
def process_missing_guids(db_guids, existing_gif_guids):
    missing_guids = list(set(db_guids) - existing_gif_guids)
    return missing_guids



        
if __name__ == "__main__":
    db = DBMS(db_path="/Users/josh/coding_projects/local_forging_db/database.db")
    series_ids = db.get_series_ids()


    gif_directory = '/Users/josh/coding_projects/rl_proj/jax-forgeRL/data/gifs'
    existing_guids = get_existing_gif_guids(gif_directory)
    missing_guids = process_missing_guids(series_ids, existing_guids)
    print(missing_guids)
    # gmsh.initialize()
    # gmsh.option.setNumber("General.Verbosity", 0)
    # get_all(db)
    # gmsh.finalize()
    #Josh Local DB Path
    # test_guid = "32b24003-33fd-4796-ae6c-42c68e98aa5f"

    [visualize_series(series_id=series_id,db=db) for series_id in missing_guids]