from jax_forge.lib.sim_handler import SimulationHandler
from jax_forge.lib.mesh_tools import MeshContainer
from jax_forge.lib.press_info import PressInfo
from jax_forge.plotting.vtk_plotting import create_gif
import pyvista as pv
import json
import gmsh


press_info = PressInfo(name='base',width=1,height=5,direction=[0,1,0])

gmsh.initialize()
#Next, create a mesh object. #TODO define mesh specs allowed (.stl, .vtk, .json etc.)
mesh_path ='jax_forge/sample_mesh/cylindrical/large.json'
with open(mesh_path, 'r') as file:
    mesh = MeshContainer(json.load(file), is_surface=True, is_json=True)

# Last, create a simulation handler
sim_handler = SimulationHandler(press_info=press_info, mesh_data=mesh, setup_logging=True)
gmsh.finalize()

import numpy as np
from math import cos, sin, pi, sqrt
x_min = np.round(np.min(sim_handler.mesh.vtk.points[:,0],axis=-1),1)
x_max = np.round(np.max(sim_handler.mesh.vtk.points[:,0],axis=-1),1)
length = abs(x_max - x_min)
num_hits = int(length // press_info.width)
print(f"Length of the cylinder is: {length}")
print(f"Calulated num hits:  {num_hits}")

translation_vectors = [[x,0,0] for x in np.linspace(x_min,x_max-1,num_hits)]

from scipy.spatial.transform import Rotation

# rotations = [[1,0,0,0],
#               [sin(pi/8),0,0,cos(pi/8)]]
#TODO change this to quaternions
rotations =  [Rotation.from_euler('xyz',(45,0,0),degrees=True).as_quat(),
              Rotation.from_euler('xyz',(45*2,0,0),degrees=True).as_quat(),
              Rotation.from_euler('xyz',(45*3,0,0),degrees=True).as_quat()]
              

for rotation in rotations:
    for hit in translation_vectors:

        new_mesh = sim_handler.execute_simulation_adaptive_step(
            0.2, 
            translation_vector=hit, 
            quaternion=rotation)

        print('plotting...')
        create_gif(in_path=sim_handler.data_dir,out_path=sim_handler.data_dir,plot_presses=True)
