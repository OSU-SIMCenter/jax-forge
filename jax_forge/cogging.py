from jax_forge.lib.sim_handler import SimulationHandler
from jax_forge.lib.mesh_tools import MeshContainer
from jax_forge.data_storage.database_handler import DBMS
from jax_forge.data_storage.series_viewer import visualize_series
from scipy.spatial.transform import Rotation
import numpy as np
import json
import gmsh
import uuid

db = DBMS()
series_id = str(uuid.uuid4())
#We want to use the press definitions in the database.
#Helps us reconstruct the hit later
press_id = 2
press_info = db.get_presses(press_id)

#Next, create a mesh object. #TODO define mesh specs allowed (.stl, .vtk, .json etc.)
mesh_path ='jax-forge/jax_forge/sample_mesh/cylindrical/large.json'
with open(mesh_path, 'r') as file:
    gmsh.initialize()
    gmsh.option.setNumber("General.Verbosity", 0)
    mesh = MeshContainer(json.load(file), is_surface=True, is_json=True)
    gmsh.finalize()
    #Once the part is loaded start a series in the db
    print('Starting series:',series_id)
    db.start_series(series_id, file.read(),0)

# Last, create a simulation handler
sim_handler = SimulationHandler(press_info=press_info, mesh_data=mesh, setup_logging=True) # setting this to true is breaking things for some users

x_min = np.round(np.min(sim_handler.mesh.vtk.points[:,0],axis=-1),1)
x_max = np.round(np.max(sim_handler.mesh.vtk.points[:,0],axis=-1),1)
length = abs(x_max - x_min)
length_hits = int(length // press_info.width)
print(f"Length of the cylinder is: {length}")

#TODO adjust translation vectors after each hit? (after each set of translation hits) to account for deformed length
translation_vectors = [[x,0,0] for x in np.linspace(x_min,x_max-press_info.width,length_hits)]

# rotations = [[1,0,0,0],
#               [sin(pi/8),0,0,cos(pi/8)]]
#TODO change this to quaternions e.g ^
degrees = [45*(n-1) for x in range(1,3) for n in (2*x+1,2*x)] #90,45,180,135
rotations = [Rotation.from_euler('xyz',(d,0,0),degrees=True).as_quat() for d in degrees]
depths = [0.2,0.1]
total_hits = len(translation_vectors) * len(rotations) * len(depths)
print(f"Performing {total_hits} deformations.")
for d in depths:
    for r in rotations:
        for t in translation_vectors[::-1]:
            new_mesh = sim_handler.execute_simulation_adaptive_step(force=d, translation_vector=t, quaternion=r)
            final_meshes = sim_handler.get_unity_result()
            db.record_action(list(t), list(r), final_meshes, press_id)
#Plot the series using database informtion
visualize_series(series_id, db)


