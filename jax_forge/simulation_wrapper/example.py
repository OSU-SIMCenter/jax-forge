from sim_handler import SimulationHandler
from mesh_tools import MeshContainer
from hammer import Hammer
import json

#------------------------SETUP--------------------------------

#First, create a hammer object. For now this just stores the dimensions of a
#rectangular plane, but in the future it may be generalized to be an arbitrary geometry.
hammer = Hammer('base',2,2)

#Next we can create a mesh object.
mesh = None
with open('jax_forge/simulation_wrapper/sample_mesh_definitions/rectangular/large.json', 'r') as file:
    mesh = MeshContainer(json.load(file), is_surface=True, is_json=True)

# Create a simulation handler
sim_handler = SimulationHandler(hammer=hammer, mesh_data=mesh)

#------------------------RUN--------------------------------
'''
Once the simulation has been setup, you can run the simulation as many times as you want.
The handler will take in the total displacement you want, the translation and the rotation of the part
and will return the new mesh data.
'''

translation = [0, 0, 0]
rotation = [0, 0, 0, 1]

new_mesh = sim_handler.execute_simulation_adaptive_step(
    0.5, 
    translation_vector=translation, 
    quaternion=rotation)

print('plotting...')
sim_handler.plot_results()