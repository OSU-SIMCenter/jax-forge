import os
import pyvista as pv
import numpy as np
from database_handler import DBMS
from simulation_wrapper.mesh_tools import MeshContainer

#simple range check
def create_gif(meshes,name="animation.gif",):
    plotter = pv.Plotter(off_screen=True)

    def plot_frame(index,plotter):
        fname = "temp.obj"
        # Read the .obj file
        meshes[index].write(fname)
        mesh = pv.read(fname)
        os.remove(fname)    
        # Add the mesh to the plotter
        plotter.add_mesh(mesh, show_edges=True, color='purple')
        plotter.show_axes()
        plotter.show_grid()
        plotter.render()
        plotter.write_frame()  
        plotter.clear()
    #delay in ms
    plotter.open_gif(name)
    for i in range(len(meshes)):
        for _ in range(6):
            plot_frame(i, plotter)
    plotter.close()

def main():
    # Create a database handler
    db = DBMS("database_local.ini")
    print("Enter the series id to view: ")
    series_id = int(input())
    jsons = db.get_series(series_id)
    meshes = []
    for json in jsons:
        mesh = MeshContainer(json[0], is_json=True, is_surface=False)
        meshes.append(mesh.obj)
    create_gif(meshes)

if __name__ == "__main__":
    main()
