from simulation_library.plasticity import Plasticity
from simulation_library.create_press import create_flat_rect_zpress,create_flat_rect_press,create_transformed_flat_rect_zpress
from simulation_library.plasticity_sim import PlasticitySim
import simulation_library.utilities as u

import numpy as onp

def create_flat_rect_zpress_simulation(press_size,hit_depth,mesh,data_dir,step_size=0.05):
    problem = Plasticity(mesh,vec=3,dim=3)
    press = create_flat_rect_zpress(press_size,-step_size,mesh.points,vecs=[0,1,2],tolerance=1e-6)
    table = create_flat_rect_zpress([10.,10.],1.,mesh.points,vecs=[0,1,2],tolerance=1e-6,isTable=True)
    num_steps = int(hit_depth/step_size)

    return PlasticitySim(problem,[press,table],data_dir),num_steps

def create_transformed_flat_rect_zpress_simulation(problem,press_size,hit_depth,mesh,quaternion,translation_vector,data_dir,step_size=0.05):
    mesh_points_tf = u.transform_points(mesh.points,quaternion,translation_vector)
    press = create_transformed_flat_rect_zpress(press_size,-step_size,mesh_points_tf,quaternion,translation_vector,vecs=[0,1,2],tolerance=1e-6)
    table = create_transformed_flat_rect_zpress([100.,100.],1.,mesh_points_tf,quaternion,translation_vector,vecs=[0,1,2],tolerance=1e-6)
    table.update_displacement([0.,0.,0.])
    num_steps = int(hit_depth/step_size)

    return PlasticitySim(problem,[press,table],data_dir),num_steps

def create_flat_rect_press_simulation(press_size,displacement,hit_depth,mesh,data_dir,center=True,offset=[0.,0.]):
    problem = Plasticity(mesh,vec=3,dim=3)
    press = create_flat_rect_press(press_size,displacement,mesh.points,[0,1,2],center,offset,tolerance=1e-6)
    table = create_flat_rect_zpress([10.,10.],1.,mesh.points,vecs=[0,1,2],tolerance=1e-6,isTable=True)
    num_steps = int(hit_depth/onp.linalg.norm(displacement))

    return PlasticitySim(problem,[press,table],data_dir),num_steps
