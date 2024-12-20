import sys
import os
import numpy as onp

# Add the parent directory of the submodule to the Python path
# jaxfem_path = "AIMS_JAXFEM"
# sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), jaxfem_path)))


# project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
# sys.path.append(project_root)

import logging,warnings,time,meshio
from scipy.spatial.transform import Rotation

import simulation_library.utilities as ju
import simulation_library.create_simulation as cs
from   plotting.plot_forge_step import create_gif
#from jax_fem.generate_mesh import Mesh
from meshio import Mesh



#run the simulation for 1 "hit" - the number of steps is determined by the step size provided
#can input square press face, a (-z) magnitude,a translation, a rotation (quat), an input geometry
def simulate_deformation(press_size,displacement,hit_depth,input_mesh=None,
                         quaternion=None,translation_vector=None,offset=None,
                         data_dir=None,step_size=0.01,gif=True):

    sim_info = {}
    sim_info['res_val'] = []
    sim_info['blew_up'] = []
    #ensure mesh is a Meshio mesh
    assert isinstance(input_mesh, Mesh), f"Expected meshio.Mesh, but got {type(input_mesh)}"

    
    result_mesh = input_mesh.copy()
    input_mesh.points = ju.transform_points(input_mesh.points,quaternion,translation_vector)
    jaxfem_mesh = ju.convert_meshio_to_jaxfem(input_mesh,ele_type='TET4')


    simulation,num_steps = cs.create_flat_rect_press_simulation(press_size,displacement,hit_depth,
                                                                jaxfem_mesh,data_dir,offset=offset)
    
    press_points = [onp.copy(simulation.presses[0].points)]
    


    logging.disable(logging.CRITICAL)
    warnings.filterwarnings("ignore",message="Optimal rotation is not uniquely or poorly\
                             defined for the given sets of vectors.")


    for i in range(num_steps):
 
        '''the current behaviour is that the simulation update
        handles whether or not to save each update - we need to pull this out 
        to allow for an argument to be passed into the simulation'''

        save_path = simulation.update()
        press_points.append(onp.copy(simulation.presses[0].points))

        sim_info['res_val'].append(simulation.res_vals[-1])

        if simulation.res_vals[-1] > 1:
            #print("SIMULATION BLEW UP")
            print(f"RES_VAL: {simulation.res_vals[-1]}")
            sim_info['blew_up'].append(True)
            break
        sim_info['blew_up'].append(False)
    #if we want to save the press dimensions used in the simulation - useful for recreating animations after the fact
    #file_path = os.path.join(data_dir, 'press_points.npy')
    #onp.save(file_path, onp.array(press_points))
    
    press_points = onp.array(press_points)
    print(press_points,press_points.shape,type(press_points))
    if gif == True:
        create_gif(in_path=data_dir,out_path=data_dir,press_coordinates=press_points,negative=True)
    
    #input_mesh.points = ju.untransform_points(input_mesh.points,quaternion,translation_vector)

    # apply solution displacements to original meshio_mesh
    
    result_mesh.points += simulation.sol_list[0]
    #result_mesh.points = ju.untransform_points(result_mesh.points,quaternion,translation_vector)
    print(save_path)
    return(result_mesh,sim_info,save_path)

    #result_mesh.points = ju.transform_points(result_mesh.points,quaternion,translation_vector)

if __name__ == "__main__":
    

    #initialize the simulation
    data_dir = ju.setup_data_dir(outputFolder='data/runs')
    print(f"saving next results in {data_dir}")
    meshio_mesh = ju.get_default_meshio_box_mesh(data_dir,ele_type='TET4')
    
    #Constants for the RL Agent
    press_size = [2.2,2.2] # Press size, centered at x=0,y=0
    displacement = [-0.0,-0.0,-0.01]
    hit_depth = 0.3
    offset = [1.0,1.0]
    
    #Parameters for the RL Agent
    quaternion = list(Rotation.from_euler('z',0,degrees=True).as_quat())
    #quaternion = None
    #translation_vector = [-1,-1,-1]
    translation_vector = [0,0,0]
    
    #print(type(meshio_mesh),type(jaxfem_mesh))

    #step the simulation
    out_mesh,sim_info,save_path = simulate_deformation(press_size,displacement,hit_depth,
                                    input_mesh = meshio_mesh,
                                    quaternion=quaternion,
                                    translation_vector=translation_vector,
                                    offset=offset,
                                    data_dir=data_dir,
                                    step_size=0.01,
                                    gif=True)
    
    print(out_mesh,type(out_mesh))
