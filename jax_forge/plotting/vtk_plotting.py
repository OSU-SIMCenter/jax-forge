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

if __name__ == "__main__":
    #folder_path = 'demos/plasticity/data/vtk'
    in_path = 'data/runs/run_072'
    out_path = in_path
    create_gif(in_path,out_path,plot_presses=True)

# for vtk_file in vtk_files:
#     mesh = pv.read(os.path.join(folder_path,vtk_file))
#     sol_values = mesh['sol']
#     print(mesh.points)
#     print(sol_values)
#     print("Original Points Statistics:")
#     print("Range X:", np.ptp(mesh.points[:, 0]))
#     print("Range Y:", np.ptp(mesh.points[:, 1]))
#     print("Range Z:", np.ptp(mesh.points[:, 2]))

#     print("Sol Data Statistics:")
#     print("Range X:", np.ptp(sol_values[:, 0]))
#     print("Range Y:", np.ptp(sol_values[:, 1]))
#     print("Range Z:", np.ptp(sol_values[:, 2]))
    
#     break
