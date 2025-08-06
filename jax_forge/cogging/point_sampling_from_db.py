from jax_forge.lib.sim_handler import SimulationHandler
from jax_forge.lib.mesh_container import MeshContainer
from jax_forge.data_storage.database_handler import DBMS
from jax_forge.lib.utilities import get_jaxforge_root,get_project_mesh_dict


from scipy.spatial.transform import Rotation
import numpy as np
import json
import gmsh
import uuid
import glob
import yaml
import pyvista as pv
import time
import random
import math

db = DBMS(db_path=get_jaxforge_root() / "data_storage" / "database.db", new=False)

# We want to use the press definitions in the database.
# Helps us reconstruct the hit later

# pv_mesh = pv.read("../meshes/obj/proc_cyl_stock.obj")
# pl = pv.Plotter()
# pl.add_mesh(pv_mesh)
# pl.show()

#Perform the heating step #TODO integrate with Thomas' heating code:
#Will use dummy data for now.

def vector_lerp(a, b, t: float):
    return [(1 - t) * a[0] + t * b[0], (1 - t) * a[1] + t * b[1], (1 - t) * a[2] + t * b[2]]

def get_point_coordinates(vertices, triangles, point_translations, point_triangle_ids):
    coordinates = []

    for i in range(len(point_triangle_ids)):
        idx0, idx1, idx2 = triangles[point_triangle_ids[i]], triangles[point_triangle_ids[i]+1], triangles[point_triangle_ids[i]+2]

        v0 = [vertices[idx0 * 3], vertices[idx0 * 3 + 1], vertices[idx0 * 3 + 2]]
        v1 = [vertices[idx1 * 3], vertices[idx1 * 3 + 1], vertices[idx1 * 3 + 2]]
        v2 = [vertices[idx2 * 3], vertices[idx2 * 3 + 1], vertices[idx2 * 3 + 2]]

        r0 = point_translations[i // 3][0]
        r1 = point_translations[i // 3][1]

        b0 = 1 - math.sqrt(r0)
        b1 = math.sqrt(r0) * (1 - r1)
        b2 = r1 * math.sqrt(r0)

        coordinates.append([b0*v0[0]+b1*v1[0]+b2*v2[0], b0*v0[1]+b1*v1[1]+b2*v2[1], b0*v0[2]+b1*v1[2]+b2*v2[2]])

        #coordinates.append(vector_lerp(vector_lerp(v0, v1, point_translations[i // 3][0]), v2, point_translations[i  // 3][1]))

    print("Plotting " + str(len(coordinates)) + " points")
    return coordinates


#Result is not initialized until a hit is done
#Replace this later
strikes = db.get_strikes_by_series("")

num_hits = len(strikes)

final_meshes = json.loads(strikes[0]["result"])

total_points = 10000

tmp_mesh = MeshContainer.from_db(final_meshes["Vertices"], final_meshes["Triangles"])
pv_mesh = pv.from_meshio(tmp_mesh.obj)
pv_mesh = pv_mesh.compute_cell_sizes()
triangle_areas = pv_mesh.cell_data["Area"]
triangle_count = len(triangle_areas)
print(pv_mesh.area)

point_translations = []
point_triangle_ids = []
point_coordinates = []
vertices = final_meshes["Vertices"]
triangles = final_meshes["Triangles"]

for i in range(0, len(triangles), 3):
    for j in range(math.floor(triangle_areas[i // 3] / pv_mesh.area * total_points)):
        point_translations.append([random.random(), random.random()])

        point_triangle_ids.append(i)

for i in range(total_points - len(point_translations)):
    point_translations.append([random.random(), random.random()])
    point_triangle_ids.append(random.randint(1, len(triangles) // 3 - 1) * 3)


pl = pv.Plotter()

for i in range(num_hits):
    
    final_meshes = json.loads(strikes[i]["result"])
    tmp_mesh = MeshContainer.from_db(final_meshes["Vertices"], final_meshes["Triangles"])
    vertices = final_meshes["Vertices"]
    triangles = final_meshes["Triangles"]
    pv_mesh = pv.from_meshio(tmp_mesh.obj)

    print("Showing plot")
    point_coordinates = get_point_coordinates(vertices, triangles, point_translations, point_triangle_ids)
    # plot_vertices(pv_mesh, point_coordinates)
    
    interpolated_vertices = pv.PolyData(point_coordinates)
    pl = pv.Plotter(window_size=(2560, 1440))
    pl.add_mesh(interpolated_vertices, color="black")
    pl.add_mesh(pv_mesh, show_edges=True)
    pl.show(auto_close=False)
    pl.close()
    
    

    
    # pl.add_mesh(pv_mesh)
# Plot the series using database informtion
# visualize_series(series_id, db)
