from jax_forge.lib.sim_handler import SimulationHandler
from jax_forge.lib.mesh_container import MeshContainer
from jax_forge.data_storage.database_handler import DBMS
from jax_forge.data_storage.series_viewer import visualize_series
from scipy.spatial.transform import Rotation
import numpy as np
import json
import gmsh
import uuid
import glob
import yaml
import math
from tqdm import tqdm
import meshio


def init_run(db):
    series_id = str(uuid.uuid4())
    player_id = str(uuid.uuid4())
    print(series_id)
    # We want to use the press definitions in the database.
    # Helps us reconstruct the hit later
    press_id = 2
    press_info = db.get_presses(press_id)
    print(f"Building press with (w x h) {press_info.width, press_info.height}")

    # Next, create a mesh object. #TODO define mesh specs allowed (.stl, .vtk, .json etc.)
    file_pattern = "**/cylindrical/large.json"
    files = glob.glob(file_pattern, recursive=True)
    mesh_path = files[0]
    mesh_path = "/local/scratch/coding_projects/jax-forgeRL/jax-forge/jax_forge/sample_mesh/cylindrical/pv_roundstock.obj"
    with open(mesh_path, "r") as file:
        gmsh.initialize()
        gmsh.option.setNumber("General.Verbosity", 0)
        mesh = MeshContainer(meshio.read(file,"obj"), is_surface=True, is_json=False)
        gmsh.finalize()
        # Once the part is loaded start a series in the db
        print("Starting series:", series_id)
        db.start_series(series_id, start_mesh=file.read(), target_mesh_id=0,
                        player_id=player_id, player_type="SIM", scoring_id=None)

    # Last, create a simulation handler
    sim_handler = SimulationHandler(press_info=press_info, mesh_data=mesh)
    # length_hits = int(length // press_info.width)
    # print(f"Starting length of the cylinder is: {length}")
    return (series_id, sim_handler, press_id)


def execute_runs(db, configs, specific_sequence=None):

    # Run multiple sequences - different geometries
    keys_to_process = [specific_sequence] if specific_sequence else list(configs.keys())
    print(f"Processing the following sequences:{keys_to_process}")
    for key in keys_to_process:
        # Setup simulation
        series_id, sim_handler, press_id = init_run(db)
        press_w = sim_handler.press_info.width
        mesh_points = sim_handler.mesh.vtk.points
        x_min = np.round(np.min(mesh_points[:, 0], axis=-1), 1)
        x_max = np.round(np.max(mesh_points[:, 0], axis=-1), 1)
        start_length = abs(x_max - x_min)

        sequence = configs[key]["position_configs"]

        # Calculate initial total deformations
        overlap_factor = 0.30
        length_hits = math.ceil(start_length / (1-overlap_factor)*press_w)
        total_steps = length_hits * sum(len(strike["depths"]) * len(strike["rotations"] * 2) for strike in sequence)

        # step over by press width (20-30% overlap)
 

        # flip order for tool vs part convention
        translations_queue = [[x, 0, 0] for x in np.linspace(x_min, x_max - press_w * 0.75, length_hits)][::-1]
        last_growth_checkpoint = start_length

        steps_completed = 0
        total_rotation_depth_steps = length_hits * sum(
            len(strike["depths"]) * len(strike["rotations"] * 2) for strike in sequence
        )
        # Create progress bar for rotation-depth combinations
        pbar = tqdm(total=total_rotation_depth_steps, desc="Deformation Progress")

        print(f"\nRunning sequence: {key}")
        print(f"Total rotation-depth combinations: {total_rotation_depth_steps}")

        while translations_queue:
            t = translations_queue.pop(0)
            strike_rpos = t[0]
            x_press_min = strike_rpos - 0.5 * press_w
            x_press_max = strike_rpos + 0.5 * press_w
        
            if x_press_max <= x_min:
                strike_rpos += (x_press_max - x_min) + press_w * 0.50
                print("press at max length - bumping")
                break

            t = [strike_rpos, 0, 0]
            for strike in sequence:
                rotations = [Rotation.from_euler("xyz", tuple(rot), degrees=True).as_quat() \
                             for rot in strike["rotations"]*2]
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
            current_length = abs(x_max - x_min)
            growth = current_length / start_length
            print(f"\nPart starting length was: {start_length}", f"current part length is {current_length}")

            if (current_length - last_growth_checkpoint) >= press_w * 0.50:  # add another hit if 50% of the press would remain on the part
                new_point = [-(x_max), 0, 0]  # flip sign for tool vs. part translation
                translations_queue.append(new_point)
                last_growth_checkpoint = current_length
                # Calculate and add new steps to total
                new_steps = sum(len(strike["depths"]) * len(strike["rotations"]) for strike in sequence)
                pbar.total += new_steps

                print(f"Added new deformation point. Growth factor: {growth:.2f}")
                print(f"Part starting length: {start_length}")
                print(f"Current part length: {current_length}")

        pbar.close()
        print(f"\nSequence {key} completed. Total simulation steps: {steps_completed}")
        visualize_series(series_id, db)


if __name__ == "__main__":
    yaml_path = "/local/scratch/coding_projects/jax-forgeRL/jax-forge/configs/cogging.yml"
    with open(yaml_path, "r") as f:
        configs = yaml.safe_load(f)
    import pyvista as pv
    pv.start_xvfb()
    db = DBMS(db_path="/local/scratch/coding_projects/jax-forgeRL/jax-forge/jax_forge/data_storage/new_database.db",new=True)
    execute_runs(db,configs,specific_sequence="one_shot_seq")

    # visualize_series(series_id="9d36b9b5-1562-4714-bb0b-9100481fb821",db=db)