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

def init_run(db):
    series_id = str(uuid.uuid4())
    print(series_id)
    #We want to use the press definitions in the database.
    #Helps us reconstruct the hit later
    press_id = 2
    press_info = db.get_presses(press_id)
    print(f"Building press with (w x h) {press_info.width,press_info.height}")

    #Next, create a mesh object. #TODO define mesh specs allowed (.stl, .vtk, .json etc.)
    file_pattern = f"**/cylindrical/large.json"
    files = glob.glob(file_pattern, recursive=True)
    mesh_path = files[0]
    with open(mesh_path, 'r') as file:
        gmsh.initialize()
        gmsh.option.setNumber("General.Verbosity", 0)
        mesh = MeshContainer(json.load(file), is_surface=True, is_json=True)
        gmsh.finalize()
        #Once the part is loaded start a series in the db
        print('Starting series:',series_id)
        db.start_series(series_id, file.read(),0)

    # Last, create a simulation handler
    sim_handler = SimulationHandler(press_info=press_info, mesh_data=mesh)
    # length_hits = int(length // press_info.width)
    # print(f"Starting length of the cylinder is: {length}")
    return(series_id,sim_handler,press_id)

def execute_runs(db,configs,specific_sequence = None):

    keys_to_process = [specific_sequence] if specific_sequence else list(configs.keys())
    for key in keys_to_process:
        series_id, sim_handler, press_id = init_run(db)
        sequence = configs[key]['position_configs']
        print(f"running sequence: {key}")
        for strike in sequence:
            x_min = np.round(np.min(sim_handler.mesh.vtk.points[:,0],axis=-1),1)
            x_max = np.round(np.max(sim_handler.mesh.vtk.points[:,0],axis=-1),1)
            length = abs(x_max - x_min)
            strike_rpos = x_min + strike['relative_position']*length
            x_press_min = strike_rpos-0.5*sim_handler.press_info.width
            if x_press_min <= x_min:
                strike_rpos += (x_min-x_press_min) + 0.25
            t = [-strike_rpos,0,0]
            rotations =  [Rotation.from_euler('xyz', tuple(rot), degrees=True).as_quat() for rot in  strike['rotations']*2]
            depths = strike['depths']
            for d in depths:
                for r in rotations:
                    new_mesh = sim_handler.execute_simulation_adaptive_step(force=d, translation_vector=t, quaternion=r)
                    final_meshes = sim_handler.get_unity_result()
                    db.record_action(list(t), list(r), final_meshes, press_id)
    visualize_series(series_id, db)

if __name__ == "__main__":
    yaml_path = "/Users/josh/coding_projects/rl_proj/jax-forgeRL/jax-forge/configs/cogging.yml"
    with open(yaml_path, 'r') as f:
        configs = yaml.safe_load(f)
    db = DBMS()
    execute_runs(db,configs,specific_sequence="cyl_to_oct")







