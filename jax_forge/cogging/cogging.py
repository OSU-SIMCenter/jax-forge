from jax_forge.lib.sim_handler import SimulationHandler #import main engine that runs forging simulation
from jax_forge.lib.mesh_container import MeshContainer #import the 3d mesh that represents the metal billet
from jax_forge.data_storage.database_handler import DBMS #imprted database manager for storing and retrieving simulation results
from jax_forge.utils.utils import get_jaxforge_root,get_project_mesh_dict #import utility functions for finding files and project data
from jax_forge.data_storage.series_viewer import visualize_series_parallel #import tool for visualizing simulation results



from scipy.spatial.transform import Rotation #handles 3d rotations mathematically, which makes sense since cogging invovles rotating the billet between press strokes
import pyvista as pv #3d visualization library, used to render and inspect the mesh/geometry of the billet
import numpy as np #backbone of all scientific python; handles arrays, matrices, and math operations efficiently
import json #for reading configuration files
import gmsh #a powerful mesh generation tool; takes geometric shape and divides it into thousands of small elements so the simulation can calculate what happens at each point
import uuid #generated unique IDs, probably used to label each simulation run so results do not get mixed up
import glob #for searching and finding files on the computer by pattern
import yaml #for reading configuration files in yaml format, which is more human-readable than json and often used for settings and parameters



yaml_path = get_jaxforge_root() / "configs/cogging.yml" #find the yaml config file that contains parameters for the cogging simulation, such as press dimensions, material properties, and simulation settings

with open(yaml_path, "r") as f: #open the yaml file in read mode and assign it to variable f, which we can then use to read the contents of the file. The "with" statement ensures that the file is properly closed after we are done reading it, even if an error occurs. This is a common pattern for working with files in Python, as it helps prevent resource leaks and ensures that file handles are not left open unintentionally.  
    configs = yaml.safe_load(f) #load the yaml file into a python dictionary called configs, which we can then use to access the parameters for our simulation. This allows us to easily change settings without modifying the code, and keeps our parameters organized in one place.


db = DBMS(db_path=get_jaxforge_root() / "data" / "heated_cogging.db", new=False) #initialize the database manager, which will handle storing and retrieving simulation results. We specify the path to the database file, which is located in the "data" directory of the project and is called "heated_cogging.db". The "new=False" argument indicates that we want to use an existing database rather than creating a new one, which allows us to keep track of multiple simulation runs and their results over time.
series_id = str(uuid.uuid4()) #generate a unique ID for this simulation run, which we can use to label the results in the database and keep them organized. This is important because we may want to run multiple simulations with different parameters, and we need a way to distinguish between them when we analyze the results later. By using a UUID (Universally Unique Identifier), we can ensure that each simulation run has a unique identifier that will not conflict with any other runs, even if they are executed simultaneously or on different machines.
player_id = str(uuid.uuid4()) #generate a unique ID for the "player" of the simulation, which in this case is the code that is running the simulation. This allows us to track which simulations were run by which players, and can be useful for analyzing results or debugging issues later on. By using a UUID, we can ensure that each player has a unique identifier that will not conflict with any other players, even if they are running simulations simultaneously or on different machines.

print(series_id)
# We want to use the press definitions in the database.
# Helps us reconstruct the hit later
press_id = 2 # TODO we should have a more robust way to manage press definitions, but for now we can just hardcode the ID of the press we want to use. This assumes that the press with ID 2 already exists in the database and has the correct parameters for our simulation. In the future, we may want to add functionality to create new press definitions or select from a list of available presses, rather than relying on hardcoded IDs.
press_info = db.get_presses(press_id) # retrieve the press information from the database using the press ID. This will give us access to the parameters of the press, such as its dimensions, force capabilities, and other relevant information that we will need to run the simulation accurately. By storing this information in the database, we can easily manage and update our press definitions without having to modify the code directly.
print(f"Building press with (w x h) {press_info.width, press_info.height}") # print out the dimensions of the press that we will be using for the simulation, which can help us verify that we have the correct press information and understand the scale of the simulation. The width and height of the press will affect how the billet is deformed during the cogging process, so it's important to have this information readily available as we set up and run our simulation.

mesh_dict = get_project_mesh_dict() # retrieve a dictionary of mesh information for the project, which contains details about the various meshes we will be using in our simulation. This may include paths to mesh files, mesh IDs, and other relevant information that we can use to load and manipulate the meshes as needed during the simulation. By organizing this information in a dictionary, we can easily access the specific meshes we need for different parts of the simulation without having to hardcode file paths or other details directly into the code.
proc_mesh_path = mesh_dict["proc_cyl_stock"].get('json_path') #
proc_mesh = MeshContainer.from_json(proc_mesh_path)
db.start_series(
                series_id=series_id, 
                start_mesh=proc_mesh.serialize_obj(), 
                target_mesh_id=mesh_dict["target_rect"].get("mesh_id"),
                player_id=player_id, 
                player_type="SIM"
)
    
# Last, create a simulation handler
sim_handler = SimulationHandler(press_info=press_info, mesh_data=proc_mesh)

x_min = np.round(np.min(sim_handler.mesh.vtk.points[:, 0], axis=-1), 1)
x_max = np.round(np.max(sim_handler.mesh.vtk.points[:, 0], axis=-1), 1)
print(x_min, x_max)
length = abs(x_max - x_min)
length_hits = int(length // press_info.width)
print(f"Starting length of the cylinder is: {length}")

# TODO adjust translation vectors after each hit? (after each set of translation hits) to account for deformed length
# Note this doesn't seem like an issue for now
# Reverse the translation vectors to start at the "gripped end first"
translation_vectors = [[x, 0, 0] for x in np.linspace(-x_min, -(x_max - press_info.width), length_hits)]
print(f"Performing the following translations in xyz {translation_vectors}")
# raise()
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
            new_mesh = sim_handler.execute_simulation_adaptive_step(force=d, translation_vector=t, quaternion=r)
            final_meshes = sim_handler.get_unity_result()
            temperatures = {"temp" : list(np.random.random(size=np.array(final_meshes["Vertices"]).shape))}
            db.record_heating(position=list(t), power=np.random.randint(0,100), duration=np.random.randint(0,100),
                              temperatures=temperatures)

            db.record_strike(position=list(t), rotation=list(r), 
                             result=final_meshes, press_id=press_id,
                             temperatures=temperatures)
# Plot the series using database informtion
goal_mesh_path = get_project_mesh_dict()["target_rect"].get("obj_path")
goal_mesh = pv.read_meshio(goal_mesh_path,file_format='obj')
pv.start_xvfb() # needed if running without a display server
visualize_series_parallel(series_id, db, max_workers=24, goal_mesh=goal_mesh, 
                          out_path=get_jaxforge_root() / "data/gifs")