from jax_forge.lib.sim_handler import SimulationHandler
from jax_forge.lib.mesh_container import MeshContainer
from jax_forge.data_storage.database_handler import DBMS

from jax_forge.data_storage.series_viewer import visualize_series_parallel
from jax_forge.lib.utilities import get_jaxforge_root,get_project_mesh_dict
from jax_forge.lib.utilities import eulerxyz_to_quat
import pyvista as pv
import numpy as np

import uuid
import glob
import yaml
import math
from tqdm import tqdm


def init_run(db):
    series_id = str(uuid.uuid4())
    player_id = str(uuid.uuid4())
    print(series_id)
    # We want to use the press definitions in the database.
    # Helps us reconstruct the hit later
    press_id = 2
    press_info = db.get_presses(press_id)
    print(f"Building press with (w x h) {press_info.width, press_info.height}")    

    mesh_dict = get_project_mesh_dict()
    ref_mesh_path = mesh_dict["ref_cyl_stock"].get('json_path')    
    proc_mesh_path = mesh_dict["proc_cyl_stock"].get('json_path')


    # target_mesh_path = mesh_dict["target_rect"].get('path')

    ref_mesh = MeshContainer.from_json(ref_mesh_path)
    proc_mesh = MeshContainer.from_json(proc_mesh_path)
    # target_mesh = MeshContainer.from_obj(target_mesh_path)
    # NOTE - in this cogging simulation we don't actually have a target mesh
    # but its nice to keep track of the goal we had in mind for downstream usecases

    print("Starting series:", series_id)
    
    db.start_series(
                    series_id=series_id, 
                    start_mesh=proc_mesh.serialize_obj(), 
                    target_mesh_id=mesh_dict["target_rect"].get("mesh_id"),
                    player_id=player_id, 
                    player_type="SIM"
    )
    
    
    # Last, create a simulation handler
    min_safe_x = np.min(ref_mesh.vtk.points[:,0])
    sim_handler = SimulationHandler(press_info=press_info, mesh_data=proc_mesh)

    return (series_id, sim_handler, press_id, min_safe_x)


def execute_runs(db, configs, specific_sequence=None, goal_mesh=None, plotting=False, add_noise=False):
    print(f"Building press with (w x h) {press_info.width, press_info.height}")

    # Next, create a mesh object. #TODO define mesh specs allowed (.stl, .vtk, .json etc.)
    file_pattern = "**/cylindrical/large.json"
    files = glob.glob(file_pattern, recursive=True)
    mesh_path = files[0]
    with open(mesh_path, "r") as file:
        gmsh.initialize()
        gmsh.option.setNumber("General.Verbosity", 0)
        mesh = MeshContainer(json.load(file), is_surface=True, is_json=True)
        gmsh.finalize()
        # Once the part is loaded start a series in the db
        print("Starting series:", series_id)
        db.start_series(series_id, file.read(), 0)

    # Last, create a simulation handler
    sim_handler = SimulationHandler(press_info=press_info, mesh_data=mesh)
    # length_hits = int(length // press_info.width)
    # print(f"Starting length of the cylinder is: {length}")
    return (series_id, sim_handler, press_id)


def execute_runs(db, configs, specific_sequence=None):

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

            # Add noise to translation if enabled
            if add_noise:
                # Generate noise proportional to magnitude for each component
                t_n_scale = 0.05
                t_n_width = abs(np.array(t))*t_n_scale
                translation_noise = np.random.normal(-t_n_width, t_n_width)
                t = list(np.array(t) + translation_noise)

            for strike in sequence:
                rotations = [list(rot) for rot in strike["rotations"]]
                depths = strike["depths"]
                for d in depths:
                    if add_noise:
                        d_n_scale = 1.0
                        d_n_width = abs(d) * d_n_scale
                        depth_noise = np.random.normal(0,d_n_width)
                        d = d + depth_noise
                    for r in rotations:
                        if add_noise:
                            r_n_width = 180*0.025
                            angle_noise = np.random.normal(-r_n_width, r_n_width) #gen noise randomly up to 2.5% of 180 degrees
                            r[0] = r[0] + angle_noise
                            
                        r = eulerxyz_to_quat(r)
                            
                        try:
                            out_mesh = sim_handler.execute_simulation_adaptive_step(force=d, translation_vector=t, quaternion=r)
                            final_meshes = sim_handler.get_unity_result()
                            print(f"translation {t}, rotation{r}, depth {d}")
                            
                            db.record_strike(list(t), list(r), final_meshes, press_id)
                            # Update progress after completing a rotation-depth combination
                            steps_completed += 1
                            pbar.update(1)
                            pbar.set_postfix(
                                {"Combinations": f"{steps_completed}/{total_rotation_depth_steps}", "Position": f"{-t[0]:.2f}"}
                            )
                        except ValueError: # the noise in the action most likely caused the press to "miss"
                            continue
            print(f"finished hit for {series_id}")
            mesh_points = sim_handler.mesh.vtk.points
            x_min = np.round(np.min(mesh_points[:, 0], axis=-1), 1)
            x_max = np.round(np.max(mesh_points[:, 0], axis=-1), 1)

            # add another hit if 50% of the press would remain on the part
            if len(translations_queue) == 0 and (x_max + strike_pos) >= press_w * 0.90:  
                new_strike_pos = strike_pos + step_size
                translations_queue.append(new_strike_pos)
                print(f"Adding strike at x = {new_strike_pos}")

      
        pbar.close()
        print(f"\nSequence {key} completed. Total simulation steps: {steps_completed}")
    
    if plotting:
        visualize_series_parallel(series_id, db,max_workers=24,goal_mesh=goal_mesh,out_path="data/rand_cogging")


if __name__ == "__main__":
    config_cog_path = get_jaxforge_root() / "configs" / "cogging.yml"
    with open(config_cog_path, "r") as f:
        configs = yaml.safe_load(f)
    db_path = get_jaxforge_root() / "data" / "tianhong_data" /  "tianhong_dataset.db"
    db = DBMS(db_path=db_path,new=False)
    # goal_mesh_path = get_project_mesh_dict()["target_rect"].get("obj_path")
    # goal_mesh = MeshContainer.from_obj(goal_mesh_path)
    goal_mesh = None
    # pv.start_xvfb()
    for i in range(100):
        execute_runs(db,configs,specific_sequence=None,
                    goal_mesh=goal_mesh,plotting=False, add_noise=True)
    
    # series_id = "5f662c69-e86a-445e-b619-4cc89b5a55c0"
    # visualize_series_parallel(series_id, db,max_workers=24,goal_mesh=goal_mesh,out_path="data/gifs")
