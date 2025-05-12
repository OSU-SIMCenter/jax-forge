import pyvista as pv
import meshio
import numpy as np
import os
import glob
import gmsh
import json
from jax_forge.lib.sim_handler import SimulationHandler
from jax_forge.lib.mesh_container import MeshContainer

def simple_mesh_plot(geo_path=None,mesh=None):
    if geo_path is not None:
        vtk_mesh = pv.read(geo_path)
        vtk_mesh.set_active_scalars('sol')
    
    if mesh is not None:
        vtk_mesh = pv.PolyData()
        vtk_mesh.points = mesh.points
        for cell_type, cells in mesh.cells_dict.items():
            cell_size = len(cells[0])    
            faces = np.hstack([[cell_size] + list(face) for face in cells])
        vtk_mesh.faces = faces 
    
    pl = pv.Plotter()
    pl.add_mesh(mesh,color='blue',style='wireframe')
    pl.show() 

def surface_mesh_plot(geo_path=None,surface_mesh=None):
    """
    Plots a surface mesh along with its computed normals.

    Parameters:
    - surface_mesh (pyvista.PolyData): The surface mesh with normals already computed.
    """
    if geo_path:
        surface_mesh = pv.read(geo_path)
    plotter = pv.Plotter()
    
    # Add the surface mesh to the plot
    plotter.add_mesh(surface_mesh, color='lightblue', show_edges=True, edge_color='black')
    
    # Check if normals are computed and add them to the plot
    if 'Normals' in surface_mesh.point_data:
        # Create arrows for the normals
        arrows = surface_mesh.glyph(orient='Normals', scale_factor=0.1)
        plotter.add_mesh(arrows, color='red')
    else:
        print("No normals found in the surface mesh point data.")
    
    # Add grid and axes for better orientation
    plotter.show_grid()
    plotter.show_axes()
    
    # Display the plot
    plotter.show()  

def create_gif(in_path, out_path, name="animation.gif", plot_presses=False, use_temperature=False):
    out_path = os.path.join(out_path, name)
    
    # Get both VTK and NPZ files
    vtk_files = [f for f in os.listdir(in_path) if f.endswith('.vtu')]
    temp_vtk_files = [f for f in os.listdir(in_path+"/temperature") if f.endswith('.vtu')] if os.path.exists(in_path+"/temperature") else []
    npz_files = [f for f in os.listdir(in_path) if f.endswith('.npz')]
    print(npz_files)
    vtk_files.sort()
    temp_vtk_files.sort()
    npz_files.sort()
    
    plotter = pv.Plotter(off_screen=True)
    
    def plot_frame(vtk_file, npz_file, plotter, temp_vtk_file=None):
        # Read and process the main mesh
        mesh = pv.read(os.path.join(in_path, vtk_file))
        if use_temperature and temp_vtk_file:
            temp = pv.read(os.path.join(in_path+"/temperature", temp_vtk_file))
            mesh['temperature'] = temp['sol']
            mesh.set_active_scalars('temperature')
        else:
            mesh.set_active_scalars('sol')
        modified_mesh = mesh.copy()
        modified_mesh.points += mesh['sol']
        plotter.add_mesh(modified_mesh, show_edges=True)
        
        # Load and plot press points if NPZ file exists
        if plot_presses:
            faces = np.array([4,0,1,2,3])
            press_data = np.load(os.path.join(in_path, npz_file))
            press_1_points = press_data['presses'][0]
            press_1_mesh = pv.PolyData(press_1_points,faces=faces)
            plotter.add_mesh(press_1_mesh, color='lightblue', opacity=0.7, point_size=10)
            press_2_points = press_data['presses'][1]
            press_2_mesh = pv.PolyData(press_2_points,faces=faces)
            plotter.add_mesh(press_2_mesh, color='lightblue', opacity=0.7, point_size=10)
            
            press_data.close()
        
        plotter.show_axes()
        plotter.show_grid()
        plotter.view_isometric(negative=False)
        plotter.render()
        plotter.write_frame()
        plotter.clear()
    
    plotter.open_gif(out_path)
    
    # Iterate through files
    for i in range(len(vtk_files)):
        vtk_file = vtk_files[i]
        npz_file = vtk_file.replace('.vtu', '.npz')
        temp_vtk_file = temp_vtk_files[i] if temp_vtk_files else None
        if npz_file in npz_files:
            plot_frame(vtk_file, npz_file, plotter, temp_vtk_file)
        else:
            plot_frame(vtk_file, None, plotter, temp_vtk_file)
    
    plotter.close()

def create_combined_gif(run_folders, out_path, name="sequence.gif", plot_presses=False):
    """
    Create a combined GIF from multiple run folders with multiple viewing angles.
    Shows isometric view and views along each axis.
    
    Parameters:
    run_folders (list): List of paths to the run folders
    out_path (str): Output directory path
    name (str): Name of the output GIF file
    plot_presses (bool): Whether to plot press points
    """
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
    # Get all files from each run folder and sort them
    all_vtk_files = []
    all_npz_files = []
    
    for run_folder in run_folders:
        vtk_files = [os.path.join(run_folder, f) 
                    for f in os.listdir(run_folder) 
                    if f.endswith('.vtu')]
        npz_files = [os.path.join(run_folder, f) 
                    for f in os.listdir(run_folder) 
                    if f.endswith('.npz')]
        
        vtk_files.sort()
        npz_files.sort()
        
        all_vtk_files.extend(vtk_files)
        all_npz_files.extend(npz_files)

    # Calculate global bounds from all meshes
    print("Calculating global bounds...")
    all_bounds = []
    for vtk_file in all_vtk_files:
        mesh = pv.read(vtk_file)
        mesh.set_active_scalars('sol')
        modified_mesh = mesh.copy()
        modified_mesh.points += mesh['sol']
        all_bounds.append(modified_mesh.bounds)
    
    # Get the min/max bounds across all frames
    global_bounds = np.array(all_bounds)
    min_bounds = np.min(global_bounds[:, ::2], axis=0)  # Get min x,y,z
    max_bounds = np.max(global_bounds[:, 1::2], axis=0)  # Get max x,y,z
    global_center = (min_bounds + max_bounds) / 2
    
    # Calculate camera distance based on global bounds
    diagonal = np.linalg.norm(max_bounds - min_bounds)
    camera_distance = diagonal * 1.5  # Adjust this multiplier as needed


    def plot_frame(vtk_file, npz_file, plotter, frame_number, total_frames):
        # Read and process the main mesh
        mesh = pv.read(vtk_file)
        mesh.set_active_scalars('sol')
        modified_mesh = mesh.copy()
        modified_mesh.points += mesh['sol']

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
        plotter.add_mesh(modified_mesh, show_edges=True,show_scalar_bar=False)

        # Side view (looking down X)
        plotter.subplot(0, 1)
        plotter.view_yz()
        plotter.camera.position = (global_center[0] + camera_distance*1.3, global_center[1], global_center[2])
        plotter.camera.focal_point = global_center
        plotter.add_text('Side (X)', position='upper_left', font_size=10)
        plotter.add_mesh(modified_mesh, show_edges=True,show_scalar_bar=False)


        # Front view (looking down Y)
        plotter.subplot(1,0)
        plotter.view_xz()
        plotter.camera.position = (global_center[0], global_center[1] + camera_distance, global_center[2])
        plotter.camera.focal_point = global_center
        plotter.add_text('Front (Y)', position='upper_left', font_size=10)
        plotter.add_mesh(modified_mesh, show_edges=True,show_scalar_bar=False)

        # Top view (looking down Z)
        plotter.subplot(1,1)
        plotter.view_xy()
        plotter.camera.position = (global_center[0], global_center[1], global_center[2] + camera_distance)
        plotter.camera.focal_point = global_center
        plotter.add_text('Top (Z)', position='upper_left', font_size=10)
        plotter.add_mesh(modified_mesh, show_edges=True,show_scalar_bar=False)


        # Set consistent zoom for all views
        for i in range(2):
            for j in range(2):
                plotter.subplot(i, j)
                plotter.set_focus(global_center)
                plotter.reset_camera_clipping_range()


        # Add press points if requested
        if plot_presses and npz_file:
            faces = np.array([4,0,1,2,3])
            press_data = np.load(npz_file)
            
            for i in range(2):
                for j in range(2):
                    plotter.subplot(i, j)
                    
                    press_1_points = press_data['presses'][0]
                    press_1_mesh = pv.PolyData(press_1_points, faces=faces)
                    plotter.add_mesh(press_1_mesh, color='lightblue', opacity=0.7, point_size=10)
                    
                    press_2_points = press_data['presses'][1]
                    press_2_mesh = pv.PolyData(press_2_points, faces=faces)
                    plotter.add_mesh(press_2_mesh, color='lightblue', opacity=0.7, point_size=10)
            
            press_data.close()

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
    total_frames = len(all_vtk_files)
    for idx, vtk_file in enumerate(all_vtk_files):
        print(f"Processing frame {idx+1}/{total_frames}: {os.path.basename(vtk_file)}")
        npz_file = vtk_file.replace('.vtu', '.npz')
        if npz_file in all_npz_files:
            plot_frame(vtk_file, npz_file, plotter, idx+1, total_frames)
        else:
            plot_frame(vtk_file, None, plotter, idx+1, total_frames)

    plotter.close()

def compare_misc_meshes():
    #Next, create a mesh object. #TODO define mesh specs allowed (.stl, .vtk, .json etc.)
    # file_pattern = f"**/TotemPole.obj"
    # files = glob.glob(file_pattern, recursive=True)
    # mesh_path = files[0]
    # mesh = pv.read(mesh_path)

   
    file_pattern = f"**/cylindrical/large.json"
    files = glob.glob(file_pattern, recursive=True)
    mesh_path = files[0]
    with open(mesh_path, 'r') as file:
        gmsh.initialize()
        gmsh.option.setNumber("General.Verbosity", 0)
        mesh = MeshContainer(json.load(file), is_surface=True, is_json=True)
        gmsh.finalize()
    
    mesh = pv.from_meshio(mesh.vtk)
    pl = pv.Plotter()
    pl.add_mesh(mesh,color='blue',style='wireframe')


    next_mesh_path = "jax-forge/jax_forge/sample_mesh/scaled_totempole.obj"
    with open(next_mesh_path, 'r') as file:
        gmsh.initialize()
        gmsh.option.setNumber("General.Verbosity", 0)
        mesh = MeshContainer(meshio.read(next_mesh_path), is_surface=True, is_json=False)
        gmsh.finalize()
    
    mesh = pv.from_meshio(mesh.vtk)
    
    pl.add_mesh(mesh,color='red',style='wireframe')
    pl.show()

def scale_mesh_to_mesh():
    # Read TotemPole mesh
    file_pattern = f"**/TotemPole.obj"
    files = glob.glob(file_pattern, recursive=True)
    # Scale TotemPole Mesh to Large Cylinder Mesh
    # Read in Mesh with Pyvista
    totem_mesh = pv.read("/Users/josh/coding_projects/rl_proj/jax-forgeRL/jax-forge/jax_forge/sample_mesh/TotemPole copy.obj")
    current_volume = totem_mesh.volume
  
    
    # Read in target mesh 
    file_pattern = f"**/cylindrical/large.json"
    files = glob.glob(file_pattern, recursive=True)
    mesh_path = files[0]
    with open(mesh_path, 'r') as file:
        gmsh.initialize()
        gmsh.option.setNumber("General.Verbosity", 0)
        cyl_mesh = MeshContainer(json.load(file), is_surface=True, is_json=True)
        gmsh.finalize()
    cyl_mesh = pv.from_meshio(cyl_mesh.vtk)

    # pl = pv.Plotter()
    # pl.add_mesh(mesh,color='red',style='wireframe')
    # pl.show()

    target_volume = cyl_mesh.volume
    print("Starting volume:",current_volume,target_volume)
    scale_factor = (target_volume / current_volume) ** (1/3)
    totem_mesh.points = totem_mesh.points * scale_factor
    print("Final volume:",totem_mesh.volume)

    # align meshes on x-axis
    totem_mesh.points[:,0] -= np.min(totem_mesh.points[:,0]) - np.min(cyl_mesh.points[:,0])


    pv.save_meshio("jax-forge/jax_forge/sample_mesh/scaled_totempole.obj",totem_mesh)


if __name__ == "__main__":
    # base_path = 'data/runs'
    # run_folders = [
    #     os.path.join(base_path, f'run_{i:03d}') 
    #     for i in range(1,24+1)  # This will include runs 072, 073, 074
    # ]
    # print("found runs", run_folders)
    # create_combined_gif(run_folders, base_path,name="test.gif", plot_presses=True)

 

    # pl.add_mesh(vtk_mesh,color='red',style='wireframe')
    # pl.show() 

    scale_mesh_to_mesh()
    compare_misc_meshes()
    # simple_mesh_plot(mesh=mesh.vtk)
    