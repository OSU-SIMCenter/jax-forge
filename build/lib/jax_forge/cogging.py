from jax_forge.lib.sim_handler import SimulationHandler
from jax_forge.lib.mesh_tools import MeshContainer
from jax_forge.lib.press_info import PressInfo
import json
import gmsh
from scipy.spatial.transform import Rotation



press_info = PressInfo(name='base',width=1,height=3,direction=[0,1,0])

gmsh.initialize()
#Next, create a mesh object. #TODO define mesh specs allowed (.stl, .vtk, .json etc.)
mesh_path ='jax_forge/sample_mesh/cylindrical/large.json'
with open(mesh_path, 'r') as file:
    mesh = MeshContainer(json.load(file), is_surface=True, is_json=True)

# Last, create a simulation handler
sim_handler = SimulationHandler(press_info=press_info, mesh_data=mesh, setup_logging=True) # setting this to true is breaking things for some users
gmsh.finalize()

import numpy as np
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
        for t in translation_vectors:
            new_mesh = sim_handler.execute_simulation_adaptive_step(force=d, translation_vector=t, quaternion=r)

        # print('plotting...')
        # create_gif(in_path=sim_handler.data_dir,out_path=sim_handler.data_dir,plot_presses=True)
