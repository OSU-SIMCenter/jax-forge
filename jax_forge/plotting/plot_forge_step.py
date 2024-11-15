import os
import pyvista as pv
import numpy as np

def create_gif(in_path, out_path, press_coordinates=None, name="animation.gif", negative=False):
    out_path = os.path.join(out_path, name)
    vtk_files = [f for f in os.listdir(in_path) if f.endswith('.vtu') or f.endswith('.vtk')]
    vtk_files.sort()
    plotter = pv.Plotter(off_screen=True)

    def plot_frame(vtk_file, plotter, press_coords=None):
        mesh = pv.read(os.path.join(in_path, vtk_file))
        mesh.set_active_scalars('sol')
        modified_mesh = mesh.copy()
        modified_mesh.points += mesh['sol']
        plotter.add_mesh(modified_mesh, show_edges=True)
        
        # Create press mesh from coordinates
        if press_coords.any():
            press_mesh = pv.PolyData(press_coords)
            press_mesh = press_mesh.delaunay_2d()
            plotter.add_mesh(press_mesh, color='red', opacity=0.5)
        
        plotter.show_axes()
        plotter.show_grid()
        plotter.view_isometric(negative=negative)
        plotter.render()
        plotter.write_frame()
        plotter.clear()

    plotter.open_gif(out_path)
    for i, vtk_file in enumerate(vtk_files):
        if press_coordinates.any():
            if i < len(press_coordinates):
                plot_frame(vtk_file, plotter, press_coordinates[i])
            else:
                print(f"Warning: No press coordinates for frame {i+1}")
                plot_frame(vtk_file, plotter, press_coordinates[-1])
        else:
           plot_frame(vtk_file, plotter)
    plotter.close()
