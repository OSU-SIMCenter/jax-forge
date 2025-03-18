from jax_forge.lib.sim_handler import SimulationHandler
from jax_forge.lib.mesh_container import MeshContainer
from jax_forge.data_storage.database_handler import DBMS
from jax_forge.data_storage.series_viewer import visualize_series
import json
import gmsh
import uuid


def main():
    # ------------------------SETUP--------------------------------
    # First, get one of the press objects from the database
    # if not using the database, the following line can be used to manually create a press
    # press_info = PressInfo(name='base',size_x=2,size_y=2,direction=[0,1,0])
    db = DBMS()
    part_id = str(uuid.uuid4())
    press_id = 0
    press_info = db.get_presses(press_id)

    gmsh.initialize()
    # Next, create a mesh object. #TODO define mesh specs allowed (.stl, .vtk, .json etc.)
    mesh_path = "jax_forge/sample_mesh/cylindrical/large.json"
    with open(mesh_path, "r") as file:
        mesh = MeshContainer(json.load(file), is_surface=True, is_json=True)
        # Once we have a mesh we start a series in the database
        db.start_series(part_id, file.read(), 0)  # zero means no target part

    # Last, create a simulation handler
    sim_handler = SimulationHandler(press_info=press_info, mesh_data=mesh, setup_logging=False)
    gmsh.finalize()
    # ------------------------RUN--------------------------------
    """
    Once the simulation has been setup, you can run the simulation as many times as you want.
    The handler will take in the total displacement you want, the translation and the rotation of the part
    and will return the new mesh data.
    """

    translation = [0, 0, 0]
    rotation = [0, 0, 0, 1]

    new_mesh = sim_handler.execute_simulation_adaptive_step(
        0.5, translation_vector=translation, quaternion=rotation
    )

    # Once our hit is complete, we can record the information
    result = sim_handler.get_unity_result()
    db.record_action(translation, rotation, result, press_id)

    # From here we repeat the process and when were done we can create an animation for the series
    visualize_series(part_id, db)


if __name__ == "__main__":
    main()
