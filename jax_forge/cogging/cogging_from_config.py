from jax_forge.lib.sim_handler import SimulationHandler
from jax_forge.lib.mesh_container import MeshContainer
from jax_forge.data_storage.database_handler import DBMS
from jax_forge.data_storage.series_viewer import visualize_series_parallel
from scipy.spatial.transform import Rotation
import numpy as np
import pyvista as pv
import json
from io import StringIO
import gmsh
import uuid
import glob
import yaml
import math
from tqdm import tqdm
import meshio

# def init_meshes(ref_mesh: pv.PolyData,proc_mesh: pv.PolyData):
#     #initialize the meshes for cogging and align them with a "reference" mesh
#     # for establishing safe boundaries

#     return(safe_x_mi)

def init_run(db):
    series_id = str(uuid.uuid4())
    player_id = str(uuid.uuid4())
    print(series_id)
    # We want to use the press definitions in the database.
    # Helps us reconstruct the hit later
    press_id = 2
    press_info = db.get_presses(press_id)
    print(f"Building press with (w x h) {press_info.width, press_info.height}")    

    #load the "safety" mesh for finding minimum translation
    ref_mesh_path = "**/cylindrical/refstock.obj"
    files = glob.glob(ref_mesh_path, recursive=True)
    ref_mesh_path = files[0]

    with open(ref_mesh_path, "r") as file:
        gmsh.initialize()
        gmsh.option.setNumber("General.Verbosity", 0)
        ref_mesh = MeshContainer(meshio.read(file,"obj"), is_surface=True, is_json=False)
        gmsh.finalize()
        print("Starting series:", series_id)
    
    #load the starting mesh for cogging (note: it is longer than the ref mesh)
    start_mesh_path = "**/cylindrical/procstock.obj"
    files = glob.glob(start_mesh_path, recursive=True)
    start_mesh_path = files[0]
    with open(start_mesh_path, "r") as file:
        gmsh.initialize()
        gmsh.option.setNumber("General.Verbosity", 0)
        proc_mesh = MeshContainer(meshio.read(file,"obj"), is_surface=True, is_json=False)
        gmsh.finalize()

    #load the starting mesh for cogging (note: it is longer than the ref mesh)
    target_mesh_path = "/Users/josh/coding_projects/rl_proj/jax-forgeRL/jax-forge/jax_forge/sample_mesh/rectangular/pv_rect2.obj"
    files = glob.glob(target_mesh_path, recursive=True)
    target_mesh_path = files[0]
    with open(target_mesh_path, "r") as file:
        gmsh.initialize()
        gmsh.option.setNumber("General.Verbosity", 0)
        target_mesh = MeshContainer(meshio.read(file,"obj"), is_surface=True, is_json=False)
        gmsh.finalize()


    print("Starting series:", series_id)
    
    db.start_series(
                    series_id=series_id, 
                    start_mesh=proc_mesh.serialize_obj(), 
                    target_mesh=target_mesh.serialize_obj(),
                    player_id=player_id, 
                    player_type="SIM"
    )
    
    
    # Last, create a simulation handler
    min_safe_x = np.min(ref_mesh.vtk.points[:,0])
    sim_handler = SimulationHandler(press_info=press_info, mesh_data=proc_mesh)

 
    return (series_id, sim_handler, press_id, min_safe_x)


def execute_runs(db, configs, specific_sequence=None, goal_mesh=None, plotting=False):

    # Run multiple sequences - different geometries
    keys_to_process = [specific_sequence] if specific_sequence else list(configs.keys())
    print(f"Processing the following sequences:{keys_to_process}")
    series_ids = []
    for key in keys_to_process:
        print(f"starting sequence: {key}")
        # Setup simulation
        series_id, sim_handler, press_id, min_safe_x = init_run(db)
        series_ids.append(series_id)
        press_w = sim_handler.press_info.width
        mesh_points = sim_handler.mesh.vtk.points
        x_min = np.round(np.min(mesh_points[:, 0], axis=-1), 1)
        x_max = np.round(np.max(mesh_points[:, 0], axis=-1), 1)
        start_length = abs(x_max - x_min)
    
        sequence = configs[key]["position_configs"]

        # Calculate initial total deformations
        # # step over by press width (20-30% overlap)
        overlap_factor = 0.30
        length_hits = math.ceil(start_length / (1-overlap_factor)*press_w)
        total_steps = length_hits * sum(len(strike["depths"]) * len(strike["rotations"] * 2) for strike in sequence)

 

        # flip order for tool vs part convention
        translations_queue = [x for x in np.linspace(-min_safe_x, -x_max,  length_hits)]
        step_size = translations_queue[1] - translations_queue[0]

        steps_completed = 0
        total_rotation_depth_steps = length_hits * sum(
            len(strike["depths"]) * len(strike["rotations"]) for strike in sequence
        )
        # Create progress bar for rotation-depth combinations
        pbar = tqdm(total=total_rotation_depth_steps, desc="Deformation Progress")

        print(f"\nRunning sequence: {key}")
        print(f"Total rotation-depth combinations: {total_rotation_depth_steps}")

        while translations_queue:
            strike_pos = translations_queue.pop(0)
            t = [strike_pos, 0, 0]

            for strike in sequence:
                rotations = [Rotation.from_euler("xyz", tuple(rot), degrees=True).as_quat() \
                             for rot in strike["rotations"]]
                depths = strike["depths"]
                for d in depths:
                    for r in rotations:
                        _ = sim_handler.execute_simulation_adaptive_step(force=d, translation_vector=t, quaternion=r)
                        final_meshes = sim_handler.get_unity_result()
                        db.record_action(list(t), list(r), final_meshes, press_id)
                        # Update progress after completing a rotation-depth combination
                        steps_completed += 1
                        pbar.update(1)
                        pbar.set_postfix(
                            {"Combinations": f"{steps_completed}/{total_rotation_depth_steps}", "Position": f"{-t[0]:.2f}"}
                        )
            print(f"finished hit for {series_id}")
            mesh_points = sim_handler.mesh.vtk.points
            x_min = np.round(np.min(mesh_points[:, 0], axis=-1), 1)
            x_max = np.round(np.max(mesh_points[:, 0], axis=-1), 1)
            
            # add another hit if 50% of the press would remain on the part
            if len(translations_queue) == 0 and (x_max + strike_pos) >= press_w * 0.75:  
                new_strike_pos = strike_pos + step_size
                translations_queue.append(new_strike_pos)
                print(f"Adding strike at x = {new_strike_pos}")

      
        pbar.close()
        print(f"\nSequence {key} completed. Total simulation steps: {steps_completed}")
    
    if plotting:
        visualize_series_parallel(series_id, db,max_workers=24,goal_mesh=goal_mesh,out_path="data/gifs")


if __name__ == "__main__":
    config_cog_path = "**/configs/cogging.yml"
    files = glob.glob(config_cog_path, recursive=True)
    config_cog_path = files[0]
    with open(config_cog_path, "r") as f:
        configs = yaml.safe_load(f)

    db = DBMS(db_path="jax-forge/jax_forge/data_storage/safe_stock_cogging.db",new=False)
    goal_mesh = pv.read("/Users/josh/coding_projects/rl_proj/jax-forgeRL/jax-forge/jax_forge/sample_mesh/rectangular/pv_rect2.obj")

    execute_runs(db,configs,specific_sequence="cyl_to_rect",
                 goal_mesh=goal_mesh,plotting=True)
    
    # series_id = "5f662c69-e86a-445e-b619-4cc89b5a55c0"
    # visualize_series_parallel(series_id, db,max_workers=24,goal_mesh=goal_mesh,out_path="data/gifs")