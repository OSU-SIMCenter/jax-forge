import os
import numpy as np
from jax_forge.data_storage.database_handler import DBMS
from jax_forge.lib.mesh_tools import MeshContainer
import json as j
import pyvista as pv
import vtk

SERIES_ID = '90d4042e-94e8-4662-b838-ecbef81f5be2'

pv.global_theme.background = 'white'
pv.global_theme.show_edges = True
pv.OFF_SCREEN = True

#simple range check
def create_gif(meshes,name="animation.gif",):
    print('creating anim')
    print()
    plotter = pv.Plotter(off_screen=True)
    plotter._theme = None

    def plot_frame(index, p):
        fname = "temp.obj"
        try:
            meshes[index].write(fname)
            mesh = pv.read(fname)
            # Create mapper and actor
            mapper = vtk.vtkPolyDataMapper()
            mapper.SetInputData(mesh)
            actor = vtk.vtkActor()
            actor.SetMapper(mapper)
            actor.GetProperty().SetColor(1, 1, 1)  # White color
            actor.GetProperty().SetEdgeVisibility(True)
            
            # Add actor to renderer
            p.renderer.AddActor(actor)
            p.show_axes()
            p.show_grid()
            p.render()
            p.write_frame()
            # Remove actor after rendering
            p.renderer.RemoveActor(actor)
        finally:
            if os.path.exists(fname):
                os.remove(fname)
    #delay in ms
    plotter.open_gif(name)
    for i in range(len(meshes)):
        print('plotting mesh')
        for _ in range(6):
            plot_frame(i, plotter)
    plotter.close()

def main():
    # Create a database handler
    db = DBMS("database_local.ini")
    series_id = SERIES_ID
    if SERIES_ID is None:
        print("Enter the series id to view: ")
        series_id = int(input())
    jsons = db.get_series(series_id)
    meshes = []
    for json in jsons:
        
        parsed = json[0].replace("\'", '\"')
        mesh = MeshContainer(j.loads(parsed), is_json=True, is_surface=True)
        meshes.append(mesh.obj)
    create_gif(meshes)

if __name__ == "__main__":
    main()
