from jax_forge.simulation_library.create_press import create_flat_rect_press
from jax_forge.simulation_library.plasticity_sim import PlasticitySim
from jax_forge.simulation_library.thermal_mechanical_sim import ThermalMechanicalSim
import jax_forge.simulation_library.utilities as u
import numpy as onp

'''
Creates a generalized press simulation. 
The quaternion and translation represent the orientation 
and position of the press relative to a part with no rotation and translation
'''
def create_press_simulation(problem,
                            press_size, # [width, height]
                            press_dir, # [x, y, z]
                            hit_depth, # hit depth for each press
                            mesh,
                            surface_inds,
                            data_dir, # put false if you don't want output
                            quaternion = [0.,0.,0.,1.],
                            translation_vector = [0.,0.,0.],
                            step_size=0.05,
                            thermalMechanicalCoupling=False):
    press_dir = onp.array(press_dir)/onp.linalg.norm(press_dir)
    press_dir = press_dir.tolist()
    mesh_points_tf = u.transform_points(mesh.points,quaternion,translation_vector)
    press0 = create_flat_rect_press(press_size,
                                   [step_size*i for i in press_dir],
                                   mesh_points_tf,
                                   quaternion,
                                   translation_vector,
                                   vecs=[0,1,2],
                                   tolerance=1e-6)
    press1 = create_flat_rect_press(press_size,
                                   [-step_size*i for i in press_dir],
                                   mesh_points_tf,
                                   quaternion,
                                   translation_vector,
                                   vecs=[0,1,2],
                                   tolerance=1e-6)
    num_steps = int(hit_depth/step_size) if not step_size == 0 else 25
    if thermalMechanicalCoupling:
        return ThermalMechanicalSim(problem,[press0,press1],surface_inds,data_dir),num_steps
    return PlasticitySim(problem,[press0,press1],data_dir),num_steps

def create_press_simulation_old(problem,
                                press_size, # [width, height]
                                press_dir, # [x, y, z]
                                hit_depth, # hit depth for each press
                                mesh,
                                surface_inds,
                                data_dir, # put false if you don't want output
                                quaternion = [0.,0.,0.,1.],
                                translation_vector = [0.,0.,0.],
                                step_size=0.05,
                                thermalMechanicalCoupling=False):
    press_dir = onp.array(press_dir)/onp.linalg.norm(press_dir)
    press_dir = press_dir.tolist()
    mesh_points_tf = u.transform_points(mesh.points,quaternion,translation_vector)
    press = create_flat_rect_press(press_size,
                                   [0.,0.,-step_size],
                                   mesh_points_tf,
                                   quaternion,
                                   translation_vector,
                                   vecs=[0,1,2],
                                   tolerance=1e-6)
    table = create_flat_rect_press([100.,100.],
                                   [0.,0.,1.],
                                   mesh_points_tf,
                                   quaternion,
                                   translation_vector,
                                   vecs=[0,1,2],
                                   tolerance=1e-6)
    table.update_displacement([0.,0.,0.])
    num_steps = int(hit_depth/step_size) if not step_size == 0 else 25
    if thermalMechanicalCoupling:
        return ThermalMechanicalSim(problem,[press,table],surface_inds,data_dir),num_steps
    return PlasticitySim(problem,[press,table],data_dir),num_steps
