import jax_forge.utils.utils as ju #import utility functions for finding files and project data, such as the root directory of the project and a dictionary of mesh information. This helps us keep our code organized and allows us to easily access important data without hardcoding file paths or other details directly into the code.
import logging #for logging information during the simulation, which can be useful for debugging and analyzing results. By setting up logging, we can control the level of detail that is output during the simulation and keep track of important events or issues that may arise.
import warnings #for handling warnings that may occur during the simulation, such as issues with convergence or other numerical problems. By filtering or ignoring certain warnings, we can focus on the most relevant information and avoid being overwhelmed by less important messages that may not require immediate attention.
import time #for tracking the time taken for different parts of the simulation, which can help us optimize our code and understand where bottlenecks may be occurring. By measuring the time taken for each step of the simulation, we can identify areas that may need improvement and make informed decisions about how to optimize our code for better performance.
import threading #for running certain parts of the code in parallel, such as setting up the next simulation while the current one is still running. This can help improve the overall efficiency of our code and allow us to make better use of available resources by performing multiple tasks simultaneously.
import atexit #for registering functions to be called when the program exits, which can be useful for cleaning up resources or performing other necessary tasks before the program terminates. By using atexit, we can ensure that important cleanup actions are taken care of even if the program is interrupted or encounters an error, helping to prevent resource leaks and maintain the integrity of our data.

from jax_forge.lib.press import Press #import the Press class, which represents the forging press used in the simulation. This class likely contains information about the dimensions, force capabilities, and other relevant parameters of the press, as well as methods for applying forces and updating the state of the press during the simulation.
from jax_forge.lib.plasticity_sim import PlasticitySim #import the PlasticitySim class, which is responsible for running the plasticity simulation based on the problem defined in the SimulationHandler. This class likely contains methods for updating the simulation state, applying boundary conditions, and calculating the results of each simulation step.
from jax_forge.lib.plasticity import Plasticity #import the Plasticity class, which defines the plasticity problem that we are solving in the simulation. This class likely contains information about the material properties, constitutive models, and other relevant parameters that govern how the material behaves under deformation during the forging process.
from jax_forge.lib.thermal_mechanical import ThermalMechanical #import the ThermalMechanical class, which defines the thermal-mechanical coupling problem that we may be solving in the simulation. This class likely contains information about both the mechanical behavior of the material and its thermal properties, allowing us to simulate how temperature changes affect the deformation of the material during the forging process.
from jax_forge.lib.thermal_mechanical_sim import ThermalMechanicalSim #import the ThermalMechanicalSim class, which is responsible for running the thermal-mechanical simulation based on the problem defined in the SimulationHandler. This class likely contains methods for updating the simulation state, applying boundary conditions, and calculating the results of each simulation step while accounting for both mechanical deformation and thermal effects.
from jax_forge.lib.mesh_container import MeshContainer #import the MeshContainer class, which is used to represent and manipulate the 3D mesh of the metal billet in our simulation. This class likely contains methods for loading meshes from files, extracting surface information, and serializing the mesh data for use in the simulation and for visualization purposes.
from jax_forge.lib.press_info import PressInfo #import the PressInfo class, which is used to store and manage information about the forging press, such as its dimensions, force capabilities, and other relevant parameters. This class likely provides a structured way to access and update press information throughout the simulation, allowing us to easily manage different press configurations and their effects on the forging process.


import numpy as onp #import numpy as onp, which is the standard alias for the NumPy library. This library is essential for handling arrays, matrices, and mathematical operations efficiently in Python, and is widely used in scientific computing and simulations. By importing it as "onp", we can distinguish it from any other libraries that may also use the "np" alias, such as JAX's NumPy implementation (jax.numpy), which we may be using for our simulation calculations.


class SimulationHandler:
    def __init__(
        self,
        mesh_data=None,
        press_info=None,
        thermalMechanicalCoupling=False,
        setup_logging=False,
    ):
        # All paramaters necessary but option at the time of construction
        # Mesh data and hammer is required to be set before simulation can be run
        self.mesh: MeshContainer = mesh_data
        self.press_info: PressInfo = press_info
        self.thermalMechanicalCoupling = thermalMechanicalCoupling
        self.setup_logging = setup_logging
        if mesh_data:
            self.__setup_jax()
        atexit.register(self.__wait_for_setup)

    def __setup_logging(self):
        logging.disable(logging.CRITICAL)
        self.data_dir = ju.setup_data_dir(outputFolder="data/runs") if self.setup_logging else None
        warnings.filterwarnings(
            "ignore",
            message="Optimal rotation is not uniquely or poorly defined \
                for the given sets of vectors.",
        )

    def __setup_jax(self):
        self.problem = None
        self.jax_mesh = ju.convert_meshio_to_jaxfem(self.mesh.vtk, ele_type="TET4")
        if self.thermalMechanicalCoupling:
            self.problem = ThermalMechanical(
                [self.jax_mesh, self.jax_mesh],
                vec=[3, 1],
                dim=3,
                ele_type=["TET4", "TET4"],
                gauss_order=None,
                dirichlet_bc_info=None,
            )
        else:
            self.problem = Plasticity(self.jax_mesh, vec=3, dim=3)

    def __wait_for_setup(self):
        if self.mesh is None:
            return
        while self.problem is None:
            time.sleep(0.1)

    def set_mesh(self, mesh_data: "MeshContainer"):
        self.mesh = mesh_data
        self.__setup_jax()

    def get_unity_result(self) -> dict:
        if not hasattr(self, 'unity_result') or self.unity_result is None:
            json = self.mesh.serialize_obj()
            return {
                "Vertices": json["Vertices"],
                "Triangles": json["Triangles"],
                "Steps": 1,
            }
        return self.unity_result

    def swap_press(self, press_info: PressInfo):
        self.press_info = press_info

    def get_custom_plasticity_dirichlet_bc_info(self):
        # vecs = [x,y,z]
        # dimension(s) bcs is/are applied to
        #
        # displacements = [[[x,y,z],[x,y,z],[x,y,z]...(num_points)],
        #                  [[x,y,z],[x,y,z],[x,y,z]...(num_points)],
        #                  [[x,y,z],[x,y,z],[x,y,z]...(num_points)]]
        # there is not really a great reason to have 3 rows for this,
        # so all three of the rows above should be the same
        #
        # checks = [[true,false,true,false...(num_points)],
        #           [false,true,true,false...(num_points)],
        #           [true,false,false,false...(num_points)]]
        # determines if the point at the index should have the boundary condition applied to it,
        # rows may be different if bcs are applied to different dimensions (x,y,or z)
        vecs = [0, 1, 2]
        displacements = onp.zeros(
            (len(vecs), self.mesh.vtk.points.shape[0], self.mesh.vtk.points.shape[1])
        )  # 3 x num_points x 3
        checks = onp.repeat(
            onp.isclose(self.mesh.vtk.points[..., 0], min(self.mesh.vtk.points[..., 0]), atol=1e-5)[
                onp.newaxis, ...
            ],
            len(vecs),
            axis=0,
        )  # 3 x num_points
        return [checks, vecs, displacements]

    def get_custom_thermal_dirichlet_bc_info(self):
        # vecs = [temp]
        # temperature_differences = [t1,t2,t3...(num_points)]
        # difference from base/room temperature, 0 = no change (room temp)
        # checks = [false,true,false,false...(num_points)]
        vecs = [0]
        temperature_differences = onp.zeros((1, self.mesh.vtk.points.shape[0], 1))
        checks = onp.full((1, self.mesh.vtk.points.shape[0]), False)
        checks[0][onp.unique(self.mesh.extract_faces())] = True
        return [checks, vecs, temperature_differences]

    def execute_simulation(
        self,
        force: float,
        quaternion: "list[float]",
        translation_vector: "list[float]",
        step_size: float = 0.01,
    ) -> "MeshContainer":

        self.__setup_logging()
        self.__wait_for_setup()

        flattened_vertices_obj = []
        presses = [
            Press(self.mesh, translation_vector, quaternion, force, self.press_info),
            Press(self.mesh, translation_vector, quaternion, -force, self.press_info),
        ]
        if isinstance(self.problem, ThermalMechanical):
            simulation = ThermalMechanicalSim(
                self.problem,
                presses,
                self.mesh,
                self.data_dir,
                self.get_custom_plasticity_dirichlet_bc_info(),
                self.get_custom_thermal_dirichlet_bc_info(),
            )
        elif isinstance(self.problem, Plasticity):
            simulation = PlasticitySim(
                self.problem,
                presses,
                self.data_dir,
                self.get_custom_plasticity_dirichlet_bc_info(),
            )
        num_steps = force // step_size if not step_size == 0 else 25
        for i in range(num_steps):
            print(f"STEP {i+1}")
            simulation.update(dirichlet_bc_info=True)
            res_val = simulation.res_vals[-1]
            if res_val > 1:
                break
            # update mesh
            self.mesh.vtk.points = self.jax_mesh.points + simulation.sol_list[0]
            self.mesh.__get_surface()
            flattened_vertices_obj.extend(self.mesh.serialize_obj()["Vertices"])
        result_surface_mesh = self.mesh.serialize_obj()
        self.unity_result = {
            "Vertices": flattened_vertices_obj,
            "Triangles": result_surface_mesh["Triangles"],
            "Steps": i + 1,
        }
        # start setting up next problem
        threading.Thread(target=self.__setup_jax, daemon=True).start()
        return self.mesh

    # TODO we should change force -> displacement (?) -
    # we will eventually want to actually allow a true Force
    def execute_simulation_adaptive_step(
        self,
        force: float,
        quaternion: "list[float]",
        translation_vector: "list[float]",
        initial_step_size: float = 0.03,
    ) -> MeshContainer:
        # --------------------------SETUP--------------------------
        self.__setup_logging()
        self.__wait_for_setup()


        min_step_size: float = 1e-4
        max_step_size: float = 0.1
        growth_factor: float = 1.5

        shrink_factor: float = 0.5
        timeout: int = 300

        step_size = initial_step_size

        flattened_vertices = []
        displacements = []
        #TODO - should Press objects be in self.presses so we can access them via sim_handler.presses ?
        presses = [
            Press(self.mesh, translation_vector, quaternion, force, self.press_info),
            Press(self.mesh, translation_vector, quaternion, -force, self.press_info),
        ]

        if isinstance(self.problem, ThermalMechanical):
            simulation = ThermalMechanicalSim(
                self.problem,
                presses,
                self.mesh,
                self.data_dir,
                self.get_custom_plasticity_dirichlet_bc_info(),
                self.get_custom_thermal_dirichlet_bc_info(),
            )
        elif isinstance(self.problem, Plasticity):
            simulation = PlasticitySim(
                self.problem,
                presses,
                self.data_dir,
                self.get_custom_plasticity_dirichlet_bc_info(),
            )
        # --------------------------SIMULATION--------------------------
        start_time = time.time()
        i = 0
        covered_displacement = 0
        second_chance = False
        while time.time() - start_time < timeout:
            print(f"STEP {i+1}")

            print(step_size)


            # base cases
            if covered_displacement + step_size > force:
                step_size = force - covered_displacement
                simulation.presses[0].update_displacement_magnitude(step_size)
                simulation.presses[1].update_displacement_magnitude(step_size)
            if covered_displacement >= (force - 0.00001):
                break
            # simulation step
            simulation.update()
            try:
                simulation.update()
            except Exception as e:
                print(e)
                step_size *= shrink_factor

                if step_size < min_step_size:
                    if second_chance:
                        print("Step size too small, stopping simulation.")
                        return {"Vertices": [-1.0], "Triangles": [-1], "Steps": [-1]}
                    second_chance = True
                    step_size = min_step_size

                simulation.presses[0].update_displacement_magnitude(step_size)
                simulation.presses[1].update_displacement_magnitude(step_size)
                continue
            # handle simulation results
            res_val = simulation.res_vals[-1]
            if res_val > 1:
                print("SIMULATION BLEW UP")
                # reduce step size
                # print(f"RES_VAL: {res_val}")
                step_size *= shrink_factor
                if step_size < min_step_size:
                    if second_chance:
                        print("Step size too small, stopping simulation.")
                        return {"Vertices": [-1.0], "Triangles": [-1], "Steps": [-1]}
                    second_chance = True
                # print(f"Reducing step size to {step_size}")
                simulation.presses[0].update_displacement_magnitude(step_size)
                simulation.presses[1].update_displacement_magnitude(step_size)
                continue
            covered_displacement += step_size
            displacements.append(step_size)
            second_chance = False
            if res_val < 1 and step_size < max_step_size - 0.0001:
                step_size *= growth_factor
                # print(f"Increasing step size to {step_size}")
                # increase step size
                simulation.presses[0].update_displacement_magnitude(step_size)
                simulation.presses[1].update_displacement_magnitude(step_size)

            # update mesh
            self.mesh.vtk.points = self.jax_mesh.points + simulation.sol_list[0]
            self.mesh.get_surface()
            flattened_vertices.extend(self.mesh.serialize_obj()["Vertices"])
            i += 1

        result_surface_mesh = self.mesh.serialize_obj()
        self.unity_result = {
            "Vertices": flattened_vertices,
            "Triangles": result_surface_mesh["Triangles"],
            "Steps": displacements,
        }
        # start setting up next problem
        threading.Thread(target=self.__setup_jax, daemon=True).start()

        return self.mesh
