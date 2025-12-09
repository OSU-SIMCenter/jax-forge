import os
os.environ["CUDA_VISIBLE_DEVICES"] = "1"

print("This is new finite plasticity...")
from jax_forge.lib.sim_handler import SimulationHandler
from jax_forge.lib.mesh_container import MeshContainer
from jax_forge.data_storage.database_handler import DBMS
from jax_forge.utils.utils import get_jaxforge_root,get_project_mesh_dict

from jax_forge.data_storage.series_viewer import visualize_series_parallel

import pyvista as pv

from scipy.spatial.transform import Rotation
import numpy as np
import json
import gmsh
import uuid
import glob
import yaml




# yaml_path = "jax-forge/configs/cogging.yml"
yaml_path = get_jaxforge_root() / "configs" / "cogging.yml"

with open(yaml_path, "r") as f:
    configs = yaml.safe_load(f)


db = DBMS(db_path=get_jaxforge_root() / "data" / "heated_cogging.db", new=False)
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
                player_type="SIM"
)
    
# Last, create a simulation handler
sim_handler = SimulationHandler(press_info=press_info, mesh_data=proc_mesh, setup_logging=False, thermalMechanicalCoupling=False)

x_min = np.round(np.min(sim_handler.mesh.vtk.points[:, 0], axis=-1), 1)
x_max = np.round(np.max(sim_handler.mesh.vtk.points[:, 0], axis=-1), 1)
length = abs(x_max - x_min)
length_hits = int(length // press_info.width)

print(f"x_min: {x_min}, x_max: {x_max}")

print(f"Starting length of the cylinder is: {length}")

# TODO adjust translation vectors after each hit? (after each set of translation hits) to account for deformed length
# Note this doesn't seem like an issue for now
# Reverse the translation vectors to start at the "gripped end first"
# translation_vectors = [[x, 0, 0] for x in np.linspace(x_min, x_max - press_info.width, length_hits)][::-1]

# ### Hu: Debug -- Always do not touch sample for [np.float64(-5.3), 0, 0]
# translation_vectors = translation_vectors[:-1]


translation_vectors = [[x, 0, 0] for x in np.linspace(-x_min, -(x_max - press_info.width), length_hits)]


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

#Perform the cogging operation

for d in depths:
    for t in translation_vectors:
        for r in rotations:
            print("Hitting information: d: {0}, t: {1}, r: {2}".format(d, t, r))

            new_mesh = sim_handler.execute_simulation_adaptive_step(force=d, translation_vector=t, quaternion=r)

            final_meshes = sim_handler.get_unity_result()
            temperatures = {"temp" : list(np.random.random(size=np.array(final_meshes["Vertices"]).shape))}
            db.record_heating(position=list(t), power=np.random.randint(0,100), duration=np.random.randint(0,100),
                              temperatures=temperatures)
            
            
            db.record_strike(position=list(t), rotation=list(r), 
                             result=final_meshes, press_id=press_id,
                             temperatures=temperatures)
            
goal_mesh_path = get_project_mesh_dict()["target_rect"].get("obj_path")
goal_mesh = pv.read_meshio(goal_mesh_path,file_format='obj')
pv.start_xvfb() # needed if running without a display server
visualize_series_parallel(series_id, db, max_workers=24, goal_mesh=goal_mesh, 
                          out_path=get_jaxforge_root() / "data/gifs")
