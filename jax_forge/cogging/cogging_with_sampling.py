from jax_forge.lib.sim_handler import SimulationHandler
from jax_forge.lib.mesh_container import MeshContainer
from jax_forge.data_storage.database_handler import DBMS
from jax_forge.lib.utilities import get_jaxforge_root,get_project_mesh_dict, plot_vertices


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


yaml_path = "../../configs/cogging.yml"

with open(yaml_path, "r") as f:
    configs = yaml.safe_load(f)


db = DBMS(db_path=get_jaxforge_root() / "data_storage" / "database.db", new=False)
series_id = str(uuid.uuid4())
player_id = str(uuid.uuid4())

print(series_id)
# We want to use the press definitions in the database.
# Helps us reconstruct the hit later
press_id = 2
press_info = db.get_presses(press_id)
print(f"Building press with (w x h) {press_info.width, press_info.height}")

mesh_dict = get_project_mesh_dict()
proc_mesh_path = mesh_dict["proc_cyl_stock"].get('json_path')
proc_mesh = MeshContainer.from_json(proc_mesh_path)
db.start_series(
                series_id=series_id, 
                start_mesh=proc_mesh.serialize_obj(), 
                target_mesh_id=mesh_dict["target_rect"].get("mesh_id"),
                player_id=player_id,
)


# Last, create a simulation handler
sim_handler = SimulationHandler(press_info=press_info, mesh_data=proc_mesh)


# pv_mesh = pv.read("../meshes/obj/proc_cyl_stock.obj")
# pl = pv.Plotter()
# pl.add_mesh(pv_mesh)
# pl.show()
    

x_min = np.round(np.min(sim_handler.mesh.vtk.points[:, 0], axis=-1), 1)
x_max = np.round(np.max(sim_handler.mesh.vtk.points[:, 0], axis=-1), 1)
length = abs(x_max - x_min)
length_hits = int(length // press_info.width)
print(f"Starting length of the cylinder is: {length}")

# TODO adjust translation vectors after each hit? (after each set of translation hits) to account for deformed length
# Note this doesn't seem like an issue for now
# Reverse the translation vectors to start at the "gripped end first"
translation_vectors = [[x, 0, 0] for x in np.linspace(x_min, x_max - press_info.width, length_hits)][::-1]
print(f"Performing the following translations in xyz {translation_vectors}")
# alternating sequence of degrees e.g. 90,45,180,135
degrees = [90 * (n - 1) for x in range(1, 2) for n in (2 * x + 1, 2 * x)]
print(f"Performing the following rotations in xyz {[(d, 0, 0) for d in degrees]}")
rotations = [Rotation.from_euler("xyz", (d, 0, 0), degrees=True).as_quat() for d in degrees]
depths = [0.1]
total_hits = len(translation_vectors) * len(rotations) * len(depths)
print(f"Performing {total_hits} deformations.")

#Perform the heating step #TODO integrate with Thomas' heating code:
#Will use dummy data for now.

def vector_lerp(a, b, t: float):
    return [(1 - t) * a[0] + t * b[0], (1 - t) * a[1] + t * b[1], (1 - t) * a[2] + t * b[2]]


#Result is not initialized until a hit is done
#Replace this later
new_mesh = sim_handler.execute_simulation_adaptive_step(force=0.0001, translation_vector=0, quaternion=rotations[0])
final_meshes = sim_handler.get_unity_result()

total_points = 10000

pl = pv.Plotter()
tmp_mesh = MeshContainer.from_db(final_meshes["Vertices"], final_meshes["Triangles"])
pv_mesh = pv.read("../tmp/tmp.obj")
pv_mesh = pv_mesh.compute_cell_sizes()
triangle_areas = pv_mesh.cell_data["Area"]
triangle_count = len(triangle_areas)
print(pv_mesh.area)

point_translations = []
point_coordinates = []
vertices = final_meshes["Vertices"]
triangles = final_meshes["Triangles"]
for j in range(5):
    for i in range(0, len(triangles), 3):
        point_translations.append([random.random(), random.random()])

        idx0, idx1, idx2 = triangles[i], triangles[i+1], triangles[i+2]

        v0 = [vertices[idx0 * 3], vertices[idx0 * 3 + 1], vertices[idx0 * 3 + 2]]
        v1 = [vertices[idx1 * 3], vertices[idx1 * 3 + 1], vertices[idx1 * 3 + 2]]
        v2 = [vertices[idx2 * 3], vertices[idx2 * 3 + 1], vertices[idx2 * 3 + 2]]    
        point_coordinates.append(vector_lerp(vector_lerp(v0, v1, point_translations[(j * len(triangles) + i) // 3][0]), v2, point_translations[(j * len(triangles) + i)  // 3][1]))

plot_vertices(pv_mesh, point_coordinates)

for d in depths:
    for t in translation_vectors:
        for r in rotations:
            # new_mesh = sim_handler.execute_simulation_adaptive_step(force=d, translation_vector=t, quaternion=r)
            final_meshes = sim_handler.get_unity_result()

            db.record_strike(position=list(t), rotation=list(r), 
                             result=final_meshes, press_id=press_id,
                            )
            
            pl = pv.Plotter()
            tmp_mesh = MeshContainer.from_db(final_meshes["Vertices"], final_meshes["Triangles"])
            pv_mesh = pv.read("../tmp/tmp.obj")
            pl.add_mesh(pv_mesh)
            pl.show()
# Plot the series using database informtion
# visualize_series(series_id, db)
