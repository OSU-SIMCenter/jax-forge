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


def main():

    db = DBMS()
    series_id = str(uuid.uuid4())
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

    x_min = np.round(np.min(sim_handler.mesh.vtk.points[:, 0], axis=-1), 1)
    x_max = np.round(np.max(sim_handler.mesh.vtk.points[:, 0], axis=-1), 1)
    length = abs(x_max - x_min)
    length_hits = int(length // press_info.width)
    print(f"Starting length of the cylinder is: {length}")

    # TODO adjust translation vectors after each hit? (after each set of translation hits) 
    # to account for deformed length Note this doesn't seem like an issue for now
    # Reverse the translation vectors to start at the "gripped end first"
    translation_vectors = [
        [x, 0, 0] for x in np.linspace(x_min, x_max - press_info.width, length_hits)
    ][::-1]
    print(f"Performing the following translations in xyz {translation_vectors}")
    # alternating sequence of degrees e.g. 90,45,180,135
    degrees = [90 * (n - 1) for x in range(1, 3) for n in (2 * x + 1, 2 * x)]
    print(f"Performing the following rotations in xyz {[(d, 0, 0) for d in degrees]}")
    rotations = [Rotation.from_euler("xyz", (d, 0, 0), degrees=True).as_quat() for d in degrees]
    depths = [0.1]
    total_hits = len(translation_vectors) * len(rotations) * len(depths)
    print(f"Performing {total_hits} deformations.")

    for d in depths:
        for t in translation_vectors:
            for r in rotations:
                _ = sim_handler.execute_simulation_adaptive_step(
                    force=d, translation_vector=t, quaternion=r
                )
                final_meshes = sim_handler.get_unity_result()
                db.record_action(list(t), list(r), final_meshes, press_id)
    # Plot the series using database informtion
    visualize_series(series_id, db)


if __name__ == "__main__":
    main()
