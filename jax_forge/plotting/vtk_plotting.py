import pyvista as pv
import numpy as np
import os

def simple_mesh_plot(geo_path=None,mesh=None):

    assert mesh or geo_path is not None
    if geo_path:
        vtk_mesh = pv.read(geo_path)
        vtk_mesh.set_active_scalars('sol')
        sol_points = vtk_mesh['sol']
    if mesh:
        vtk_mesh = pv.PolyData()
        vtk_mesh.points = mesh.points
        for cell_type, cells in mesh.cells_dict.items():
            cell_size = len(cells[0])    
            faces = np.hstack([[cell_size] + list(face) for face in cells])
        vtk_mesh.faces = faces 
        sol_points = mesh.point_data['sol']
    
    modified_mesh = vtk_mesh.copy()
    modified_mesh.points+=sol_points
    modified_mesh.plot(show_edges=True,  
            show_axes=True,   
            show_grid=True,   
            color='white')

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


def create_gif(in_path, out_path, name="animation.gif",plot_presses=False):
    out_path = os.path.join(out_path, name)
    
    # Get both VTK and NPZ files
    vtk_files = [f for f in os.listdir(in_path) if f.endswith('.vtu')]
    npz_files = [f for f in os.listdir(in_path) if f.endswith('.npz')]
    print(npz_files)
    vtk_files.sort()
    npz_files.sort()
    
    plotter = pv.Plotter(off_screen=True)
    
    def plot_frame(vtk_file, npz_file, plotter):
        # Read and process the main mesh
        mesh = pv.read(os.path.join(in_path, vtk_file))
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
    for vtk_file in vtk_files:
        npz_file = vtk_file.replace('.vtu', '.npz')
        if npz_file in npz_files:
            plot_frame(vtk_file, npz_file, plotter)
        else:
            plot_frame(vtk_file, None, plotter)
    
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
    
    # Create subplot layout with 2x2 grid
    plotter = pv.Plotter(shape=(2, 2), off_screen=True)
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

    def setup_subplot(plotter, index, camera_position, title):
        """Helper function to set up each subplot with consistent settings"""
        plotter.subplot(index)
        plotter.show_axes()
        plotter.show_grid()
        plotter.camera_position = camera_position
        plotter.add_text(title, position='upper_left', font_size=10)

    def plot_frame(vtk_file, npz_file, plotter):
        # Read and process the main mesh
        mesh = pv.read(vtk_file)
        mesh.set_active_scalars('sol')
        modified_mesh = mesh.copy()
        modified_mesh.points += mesh['sol']

        # Set up each view
        # Isometric view
        setup_subplot(plotter, 0, 'isometric', 'Isometric')
        plotter.add_mesh(modified_mesh, show_edges=True)

        # Top view (looking down Z)
        setup_subplot(plotter, 1, 'xy', 'Top (Z)')
        plotter.add_mesh(modified_mesh, show_edges=True)

        # Front view (looking down Y)
        setup_subplot(plotter, 2, 'xz', 'Front (Y)')
        plotter.add_mesh(modified_mesh, show_edges=True)

        # Side view (looking down X)
        setup_subplot(plotter, 3, 'yz', 'Side (X)')
        plotter.add_mesh(modified_mesh, show_edges=True)

        # Add press points if requested
        if plot_presses and npz_file:
            faces = np.array([4,0,1,2,3])
            press_data = np.load(npz_file)
            
            for subplot_idx in range(4):
                plotter.subplot(subplot_idx)
                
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
        for i in range(4):
            plotter.subplot(i)
            plotter.clear()

    # Iterate through all files
    for vtk_file in all_vtk_files:
        npz_file = vtk_file.replace('.vtu', '.npz')
        if npz_file in all_npz_files:
            plot_frame(vtk_file, npz_file, plotter)
        else:
            plot_frame(vtk_file, None, plotter)

    plotter.close()

if __name__ == "__main__":
    base_path = 'data/runs'
    run_folders = [
        os.path.join(base_path, f'run_{i:03d}') 
        for i in range(1, 5+1)  # This will include runs 072, 073, 074
    ]
    create_combined_gif(run_folders, base_path,name="test.gif", plot_presses=True)