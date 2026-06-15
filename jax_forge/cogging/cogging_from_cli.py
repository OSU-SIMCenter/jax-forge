'''
Run explicitly programmed cogging sequences (useful for testing learned policies). To run heurisitically generated policies see heuristic_cogging.py
'''
from jax_forge.lib.sim_handler import SimulationHandler
from jax_forge.lib.mesh_container import MeshContainer
from jax_forge.data_storage.database_handler import DBMS

from jax_forge.data_storage.series_viewer import visualize_series_parallel
from jax_forge.utils.utils import get_jaxforge_root, get_project_mesh_dict
from jax_forge.utils.utils import eulerxyz_to_quat
import pyvista as pv
import numpy as np

import uuid
import yaml
import argparse
from pathlib import Path
from tqdm import tqdm


def init_run(db):
    series_id = str(uuid.uuid4())
    player_id = str(uuid.uuid4())
    print(f"Initializing run series ID: {series_id}")
    
    press_id = 2
    press_info = db.get_presses(press_id)
    print(f"Building press with (w x h) {press_info.width, press_info.height}")    

    mesh_dict = get_project_mesh_dict()
    ref_mesh_path = mesh_dict["ref_cyl_stock"].get('json_path')    
    proc_mesh_path = mesh_dict["proc_cyl_stock"].get('json_path')

    ref_mesh = MeshContainer.from_json(ref_mesh_path)
    proc_mesh = MeshContainer.from_json(proc_mesh_path)

    db.start_series(
        series_id=series_id, 
        start_mesh=proc_mesh.serialize_obj(), 
        target_mesh_id=mesh_dict["target_rect"].get("mesh_id"),
        player_id=player_id, 
        player_type="SIM"
    )
    
    min_safe_x = np.min(ref_mesh.vtk.points[:, 0])
    sim_handler = SimulationHandler(press_info=press_info, mesh_data=proc_mesh)

    return (series_id, sim_handler, press_id, min_safe_x)


def execute_runs(db, configs, sequence_name=None, goal_mesh=None, plotting=False, add_noise=False, gif_path=None):
    keys_to_process = [sequence_name] if sequence_name else list(configs.keys())
    print(f"Processing the following explicit sequences: {keys_to_process}")
    
    for key in keys_to_process:
        # Setup simulation
        series_id, sim_handler, press_id, min_safe_x = init_run(db)
        sequence = configs[key]["position_configs"]

        print(f"\nRunning Explicit Policy Sequence: {key}")
        pbar = tqdm(total=len(sequence), desc="Explicit Policy Progress")
        steps_completed = 0

        for strike in sequence:
            # 1. Parse translation vector directly
            t = list(strike["translation"])

            if add_noise:
                t_n_scale = 0.05
                t_n_width = abs(np.array(t)) * t_n_scale
                t = list(np.array(t) + np.random.normal(-t_n_width, t_n_width))

            # 2. Parse quaternion directly (no Euler conversion needed)
            r_quat = list(strike["rotation"])
            
            if add_noise:
                # Approximate noise on the first quaternion component for parity
                r_quat[0] = r_quat[0] + np.random.normal(-180 * 0.025, 180 * 0.025)

            # 3. Parse displacement value (disp)
            d = float(strike["disp"])
            
            if add_noise:
                d = d + np.random.normal(0, abs(d) * 1.0)
                
            # Execute simulation step
            try:
                out_mesh = sim_handler.execute_simulation_adaptive_step(
                    force=d, translation_vector=t, quaternion=r_quat
                )
                final_meshes = sim_handler.get_unity_result()
                print(f"translation {t}, rotation {r_quat}, depth {d}")
                
                db.record_strike(list(t), list(r_quat), final_meshes, press_id)
            except ValueError:
                # Progress the loop even if a noisy action causes a simulation miss
                pass
            
            steps_completed += 1
            pbar.update(1)
            pbar.set_postfix({"Steps": f"{steps_completed}/{len(sequence)}"})
        
        pbar.close()
        print(f"\nExplicit sequence {key} completed. Total simulation steps executed: {steps_completed}")
        
        if plotting:
            assert gif_path is not None
            visualize_series_parallel(series_id, db, max_workers=24, goal_mesh=goal_mesh, out_path=gif_path)


if __name__ == "__main__":
    default_config_path = get_jaxforge_root() / "configs" / "cogging.yml"
    default_db_path = get_jaxforge_root() / "data" / "database.db"
    
    parser = argparse.ArgumentParser(description="Run explicit RL or programmed sequence cogging simulation.")
    
    parser.add_argument(
        "--config_path", "-c", 
        type=str, 
        default=str(default_config_path),
        help="Path to the YAML configuration file containing the sequence."
    )
    parser.add_argument(
        "--db_path", "-d", 
        type=str, 
        default=str(default_db_path),
        help="Path where the output SQLite database should be created/updated."
    )
    # Changed short-flag to '-n' to avoid duplicate '-d' collision; used store_true for clean boolean parsing
    parser.add_argument(
        "--new_db", "-n",
        action="store_true",
        help="Create a fresh database if flag is provided, otherwise updates existing database in place."
    )
    
    parser.add_argument(
        "--gif_path", "-g",
        help="Where to save the visualization of the sequence"
    )
    
    args = parser.parse_args()
    
    config_path = Path(args.config_path)
    db_path = Path(args.db_path)
    gif_path = Path(args.gif_path)

    # Read from user-defined CLI config path
    with open(config_path, "r") as f:
        configs = yaml.safe_load(f)
    
    # Pass user-defined database initialization criteria
    db = DBMS(db_path=db_path, new=args.new_db)
    goal_mesh = None

    pv.start_xvfb()
    
    if configs:
        sequence_key = list(configs.keys())[0]
        execute_runs(db, configs, sequence_name=sequence_key,
                     goal_mesh=goal_mesh, plotting=True, add_noise=False, gif_path=args.gif_path)
    else:
        print("Provided configuration file is empty!")

'''
python cogging_from_cli.py --config_path="/local/scratch/groves/jax-forgeRL/logs/ppo-optuna-2048-pointnet-extractor-omega/evals/best_actions.yml",
  --db_path="/local/scratch/groves/jax-forgeRL/logs/ppo-optuna-2048-pointnet-extractor-omega/evals/test_db.db", 
  --new_db=True, 
  --gif_path="/local/scratch/groves/jax-forgeRL/logs/ppo-optuna-2048-pointnet-extractor-omega/evals/test_gif.gif"
''' 