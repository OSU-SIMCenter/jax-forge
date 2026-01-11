import os
# os.environ["CUDA_VISIBLE_DEVICES"] = "1"
from pathlib import Path
from typing import Dict, List, Tuple

from jax_forge.lib.sim_handler import SimulationHandler
from jax_forge.lib.mesh_container import MeshContainer
from jax_forge.data_storage.database_handler import DBMS
# from jax_forge.lib.utilities import get_jaxforge_root,get_project_mesh_dict
# from jax_forge.utils.utils import get_jaxforge_root, get_project_mesh_dict

from jax_forge.data_storage.series_viewer import visualize_series_parallel

import pyvista as pv

from scipy.spatial.transform import Rotation
import numpy as np
import json
import gmsh
import uuid
import glob
import yaml

def get_jaxforge_root() -> Path:
    return Path(__file__).parent.parent.parent
# ------- Mesh Path Definitions -------- #
def get_project_mesh_dict() -> Dict:
    mesh_path = get_jaxforge_root() / "jax_forge" / "meshes"
    obj_mesh_path = mesh_path / "obj"
    json_mesh_path = mesh_path / "json"

    
    mesh_names = ["proc_cyl_stock", 
                       "ref_cyl_stock", 
                       "target_rect", 
                       "target_totempole1"]
    
    descs = ["Basic cylindrical stock with excess length",
             "Reference volume cylindrical stock for volume calculations",
             "Totempole made by Brian, manufactured on the AgilityForge on 02/06/2025 \
                                                            Cyl -> Oct -> Rect Faces",
              "Placeholder for Tie_Rod Geo"]
    mesh_dict = {}
    for i, (name, desc) in enumerate(zip(mesh_names,descs)):
        mesh_dict.update({
             name: {
            "mesh_id" : i,
            "desc" : desc,
            "obj_path" : obj_mesh_path / f"{name}.obj",
            "json_path" : json_mesh_path / f"{name}.json"
            }
        })
    
    return mesh_dict


# yaml_path = "jax-forge/configs/cogging.yml"
yaml_path = get_jaxforge_root() / "configs/cogging.yml"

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
                player_type="SIM"
)
    
# Last, create a simulation handler
## SET THERMALMECHANICALCOUPLING TO TRUE
sim_handler = SimulationHandler(press_info=press_info, mesh_data=proc_mesh, setup_logging=True, thermalMechanicalCoupling=True)

x_min = np.round(np.min(sim_handler.mesh.vtk.points[:, 0], axis=-1), 1)
x_max = np.round(np.max(sim_handler.mesh.vtk.points[:, 0], axis=-1), 1)
length = abs(x_max - x_min)
length_hits = int(length // press_info.width)
print(f"Starting length of the cylinder is: {length}")

# TODO adjust translation vectors after each hit? (after each set of translation hits) to account for deformed length
# Note this doesn't seem like an issue for now
# Reverse the translation vectors to start at the "gripped end first"
# translation_vectors = [[x, 0, 0] for x in np.linspace(x_min, x_max - press_info.width, length_hits)][::-1]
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
operation = 0


# depths = [depths[0]]
# translation_vectors = [translation_vectors[0]]
# rotations = [rotations[0]]


for d in depths:
    for t in translation_vectors:
        for r in rotations:
            operation = operation + 1
            print("*************************")
            print("Operation:", operation)
            print("Hitting information: d: {0}, t: {1}, r: {2}".format(d, t, r))
            print("*************************")
            ## IMPORTANT: In order to run the heating simulation you need to set the thermalMechanicalCoupling flag to True in the
            # initialization of the simulation handler

            # runs heating simulation, right now, heating power is the number of degrees in Kelvin
            # above room temperature (293 Kelvin), it incrementally increases the temperature of all the nodes
            # in the heating_bounds to this temperature over the duration of the simulation EXCEPT,
            # it shifts the heating bounds based on the translation vector, the default center of the heating bounds is set at 0
            # (this can be seen by the bounds being symmetric about 0, -0.5 to 0.5)
            # it SUBTRACTS the x dimension of the translation vector from each bound.

            #### Hu: heating_power - targeted heating detal_T above room temperature
            print("Execute_simulation_adaptive_step_heating ... ")
            heated_mesh = sim_handler.execute_simulation_adaptive_step_heating(
                duration=100,
                quaternion=r,
                translation_vector=t,
                initial_step_size=10,
                heating_bounds=[-0.5,0.5],
                heating_power=100
            )

            # first unity result
            # print("self.mesh_temperature_field.size", sim_handler.mesh_temperature_field.size) # Hu: 16942
            heated_final_meshes = sim_handler.get_unity_result()


            # dictionary of list of temperature fields (and time_steps) for each step,
            # same format as mesh points but 1 value per node
            # units are Kelvin (0 is NOT room temperature, 0 is absolute 0)
            # {"Temperatures": LIST_OF_TEMPERATURE_FIELDS,
            #    "Times": LIST_OF_TIME_STEPS}
            # If there were no temperature fields it returns {"Temperatures": -1, "Times": -1}
            heating_temperature_result = sim_handler.get_temperature_result()
            # print("heating_temperature_result")
            # print(type(heating_temperature_result))
            # print(len(heating_temperature_result))

            print("Execute_simulation_adaptive_step...")
            new_mesh = sim_handler.execute_simulation_adaptive_step(force=d, translation_vector=t, quaternion=r)
            final_meshes = sim_handler.get_unity_result()
            
            # SECOND TEMPERATURE RESULT FROM STRIKE
            strike_temperature_result = sim_handler.get_temperature_result()
            # print("Strike temp:")
            # print(type(heating_temperature_result))
            # print(len(heating_temperature_result))

            # print(strike_temperature_result)

            heating_temperatures = {"temp" : heating_temperature_result["Temperatures"]}
            strike_temperatures = {"temp": strike_temperature_result["Temperatures"]}
            db.record_heating(position=list(t), power=100, duration=100,
                              temperatures=heating_temperatures)
            db.record_strike(position=list(t), rotation=list(r), 
                             result=final_meshes, press_id=press_id,
                             temperatures=strike_temperatures)




# goal_mesh_path = get_project_mesh_dict()["target_rect"].get("obj_path")
# goal_mesh = pv.read_meshio(goal_mesh_path,file_format='obj')
# pv.start_xvfb() # needed if running without a display server
# visualize_series_parallel(series_id, db, max_workers=24, goal_mesh=goal_mesh, 
#                           out_path=get_jaxforge_root() / "data/gifs")