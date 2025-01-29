from jax_forge.lib.sim_handler import SimulationHandler
from jax_forge.lib.mesh_tools import MeshContainer
from jax_forge.lib.press_info import PressInfo
from jax_forge.plotting.vtk_plotting import create_gif
import numpy
import json
import gmsh

#------------------------SETUP--------------------------------

#First, create a hammer object. For now this just stores the dimensions of a
#rectangular plane, but in the future it may be generalized to be an arbitrary geometry.
press_info = PressInfo(name='base',width=0.5,height=0.5,direction=[0,1,0])

gmsh.initialize()
#Next, create a mesh object. #TODO define mesh specs allowed (.stl, .vtk, .json etc.)
mesh_path ='jax_forge/sample_mesh/cylindrical/large.json'
with open(mesh_path, 'r') as file:
    mesh = MeshContainer(json.load(file), is_surface=True, is_json=True)

# Last, create a simulation handler
sim_handler = SimulationHandler(press_info=press_info, mesh_data=mesh, setup_logging=True)
gmsh.finalize()
#------------------------RUN--------------------------------
'''
Once the simulation has been setup, you can run the simulation as many times as you want.
The handler will take in the total displacement you want, the translation and the rotation of the part
and will return the new mesh data.
'''

translation = [0, 0.5, 0]
rotation = [0, 0, 0, 1]

new_mesh = sim_handler.execute_simulation_adaptive_step(
    0.1, 
    translation_vector=translation, 
    quaternion=rotation)

print('plotting...')
create_gif(in_path=sim_handler.data_dir,out_path=sim_handler.data_dir)
