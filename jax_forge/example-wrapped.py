from jax_forge.lib.sim_handler import SimulationHandler
from jax_forge.lib.mesh_tools import MeshContainer
from jax_forge.lib.press_info import PressInfo
import json
import gmsh

gmsh.initialize
#------------------------SETUP--------------------------------

#First, create a hammer object. For now this just stores the dimensions of a
#rectangular plane, but in the future it may be generalized to be an arbitrary geometry.
press_info = PressInfo(name='base',size_x=2,size_y=2,direction=[0,1,0])


gmsh.initialize()
#Next, create a mesh object. #TODO define mesh specs allowed (.stl, .vtk, .json etc.)
mesh_path ='jax_forge/sample_mesh/cylindrical/large.json'
with open(mesh_path, 'r') as file:
    mesh = MeshContainer(json.load(file), is_surface=True, is_json=True)

# Last, create a simulation handler
sim_handler = SimulationHandler(press_info=press_info, mesh_data=mesh, setup_logging=False)
gmsh.finalize()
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