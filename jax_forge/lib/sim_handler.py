import jax_forge.lib.utilities as ju
import logging
import warnings
import time
import threading
import atexit

from jax_forge.lib.press import Press
from jax_forge.lib.plasticity_sim import PlasticitySim
from jax_forge.lib.plasticity import Plasticity
from jax_forge.lib.thermal_mechanical import ThermalMechanical
from jax_forge.lib.thermal_mechanical_sim import ThermalMechanicalSim

from jax_forge.lib.mesh_container import MeshContainer
from jax_forge.lib.press_info import PressInfo


import numpy as onp


class SimulationHandler:
    def __init__(
        self,
        mesh_data=None,
        press_info=None,
        thermalMechanicalCoupling=False,
        setup_logging=False,
        mesh_temperature_field=onp.array([])
    ):
        # All paramaters necessary but option at the time of construction
        # Mesh data and hammer is required to be set before simulation can be run
        self.mesh: MeshContainer = mesh_data
        self.press_info: PressInfo = press_info
        self.thermalMechanicalCoupling = thermalMechanicalCoupling
        self.setup_logging = setup_logging
        self.mesh_temperature_field = mesh_temperature_field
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
                gauss_order=[1,1],
                dirichlet_bc_info=None,
            )
        else:
            self.problem = Plasticity(self.jax_mesh, vec=3, dim=3, gauss_order=1)

    def __wait_for_setup(self):
        if self.mesh is None:
            return
        while self.problem is None:
            time.sleep(0.1)

    def set_mesh(self, mesh_data: "MeshContainer"):
        self.mesh = mesh_data
        self.__setup_jax()

    def get_unity_result(self) -> dict:
        if self.unity_result is None:
            json = self.mesh.serialize_obj()
            return {
                "Vertices": json["Vertices"],
                "Triangles": json["Triangles"],
                "Steps": 1,
            }
        return self.unity_result
    
    def get_temperature_result(self) -> dict:
        if self.temperature_result is None:
            return {
                "Temperatures": -1,
                "Times": -1
            }
        return self.temperature_result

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

    def get_custom_thermal_dirichlet_bc_info(self, bounds = None, temp_diff = 0):
        # vecs = [temp]
        # temperature_differences = [t1,t2,t3...(num_points)]
        # difference from base/room temperature, 0 = no change (room temp)
        # checks = [false,true,false,false...(num_points)]
        vecs = [0]
        if bounds:
            checks = onp.repeat(
                onp.isclose(self.mesh.vtk.points[..., 0], (bounds[0]+bounds[1])/2., atol=abs(bounds[0]-bounds[1])/2.)[
                    onp.newaxis, ...
                ],
                len(vecs),
                axis=0,
            )
            temperature_differences = onp.zeros(checks.shape)[..., onp.newaxis]
            if not self.mesh_temperature_field.size == 0:
                temperature_differences[vecs, ...] = self.mesh_temperature_field
            filtered_checks = ((temperature_differences[...,0]<temp_diff)*checks)!=0
            temperature_differences[vecs, filtered_checks[0]] = temp_diff
        else:
            checks = onp.full((1, self.problem.mesh[1].points.shape[0]), False)
            temperature_differences = onp.zeros(checks.shape)[..., onp.newaxis]
            if not self.mesh_temperature_field.size == 0:
                temperature_differences[vecs, ...] = self.mesh_temperature_field
            # checks[0][onp.unique(self.mesh.extract_faces())] = True
        
        return [checks, vecs, temperature_differences]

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

        self.unity_result = None
        self.temperature_result = None

        min_step_size: float = 1e-5
        max_step_size: float = 0.05
        growth_factor: float = 1.5
        shrink_factor: float = 0.5
        timeout: int = 300

        step_size = initial_step_size
        time_scale = 20.0/0.05
        time_step = time_scale * step_size

        flattened_vertices = []
        displacements = []
        temperature_fields = []
        time_steps = []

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
            simulation.update_timestep(time_step)
            simulation.custom_thermal_dirichlet_bc_info = None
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
            # base cases
            if covered_displacement + step_size > force:
                step_size = force - covered_displacement
                time_step = time_scale * step_size
                simulation.presses[0].update_displacement_magnitude(step_size)
                simulation.presses[1].update_displacement_magnitude(step_size)
                if isinstance(self.problem, ThermalMechanical): simulation.update_timestep(time_step)
            if covered_displacement >= (force - 0.00001):
                break
            # simulation step
            # print(step_size)
            try:
                simulation.update()
            except Exception as e:
                print(e)
                step_size *= shrink_factor
                time_step = time_scale * step_size
                simulation.presses[0].update_displacement_magnitude(step_size)
                simulation.presses[1].update_displacement_magnitude(step_size)
                if isinstance(self.problem, ThermalMechanical): simulation.update_timestep(time_step)
                continue
            # handle simulation results
            res_val = simulation.res_vals[-1]
            if res_val > 1:
                print("SIMULATION BLEW UP")
                # reduce step size
                # print(f"RES_VAL: {res_val}")
                step_size *= shrink_factor
                time_step = time_scale * step_size
                if step_size < min_step_size:
                    if second_chance:
                        print("Step size too small, stopping simulation.")
                        return {"Vertices": [-1.0], "Triangles": [-1], "Steps": [-1]}
                    second_chance = True
                # print(f"Reducing step size to {step_size}")
                simulation.presses[0].update_displacement_magnitude(step_size)
                simulation.presses[1].update_displacement_magnitude(step_size)
                if isinstance(self.problem, ThermalMechanical): simulation.update_timestep(time_step)
                continue
            covered_displacement += step_size
            displacements.append(step_size)
            time_steps.append(time_step)
            if isinstance(self.problem, ThermalMechanical):
                temperature_fields.append(simulation.sol_list[1]+self.problem.T0)
            second_chance = False
            if res_val < 1 and step_size < max_step_size - 0.0001:
                step_size *= growth_factor
                time_step = time_scale * step_size
                # print(f"Increasing step size to {step_size}")
                # increase step size
                simulation.presses[0].update_displacement_magnitude(step_size)
                simulation.presses[1].update_displacement_magnitude(step_size)
                if isinstance(self.problem, ThermalMechanical): simulation.update_timestep(time_step)

            # update mesh
            self.mesh.vtk.points = self.jax_mesh.points + simulation.sol_list[0]
            self.mesh.get_surface()
            flattened_vertices.extend(self.mesh.serialize_obj()["Vertices"])

            # update temperature field
            if isinstance(self.problem, ThermalMechanical):
                self.mesh_temperature_field = simulation.sol_list[1]

            i += 1

        result_surface_mesh = self.mesh.serialize_obj()
        self.unity_result = {
            "Vertices": flattened_vertices,
            "Triangles": result_surface_mesh["Triangles"],
            "Steps": displacements,
        }
        if isinstance(self.problem, ThermalMechanical):
            self.temperature_result = {
                "Temperatures": temperature_fields,
                "Times": time_steps
            }
        # start setting up next problem
        threading.Thread(target=self.__setup_jax, daemon=True).start()

        return self.mesh
    
    def execute_simulation_adaptive_step_heating(
        self,
        duration: float,
        quaternion: "list[float]",
        translation_vector: "list[float]",
        initial_step_size: float = 10.0,
        heating_bounds: "list[float]" = [],
        heating_power: float = 0
    ) -> MeshContainer:
        # --------------------------SETUP--------------------------
        self.__setup_logging()
        self.__wait_for_setup()

        self.unity_result = None
        self.temperature_result = None

        min_step_size: float = 1e-5
        max_step_size: float = 20.0
        growth_factor: float = 1.5
        shrink_factor: float = 0.5
        timeout: int = 60

        step_size = initial_step_size

        flattened_vertices = []
        displacements = []
        temperature_fields = []
        time_steps = []

        simulation = ThermalMechanicalSim(
            self.problem,
            [],
            self.mesh,
            self.data_dir,
            self.get_custom_plasticity_dirichlet_bc_info(),
            self.get_custom_thermal_dirichlet_bc_info(),
        )
        simulation.update_timestep(step_size)
        translated_bounds = [x-translation_vector[0] for x in heating_bounds]
        # --------------------------SIMULATION--------------------------
        start_time = time.time()
        i = 0
        covered_displacement = 0
        second_chance = False
        while time.time() - start_time < timeout:
            print(f"STEP {i+1}")
            # base cases
            if covered_displacement + step_size > duration:
                step_size = duration - covered_displacement
                simulation.update_timestep(step_size)
            if covered_displacement >= (duration - 0.00001):
                break
            # simulation step
            # print(step_size)
            heating_temp = heating_power * (covered_displacement+step_size)/duration
            simulation.custom_thermal_dirichlet_bc_info = self.get_custom_thermal_dirichlet_bc_info(translated_bounds,heating_temp)
            try:
                simulation.update()
            except Exception as e:
                print(e)
                step_size *= shrink_factor
                simulation.update_timestep(step_size)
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
                simulation.update_timestep(step_size)
                continue
            covered_displacement += step_size
            displacements.append(0)
            temperature_fields.append(simulation.sol_list[1]+self.problem.T0)
            time_steps.append(step_size)
            second_chance = False
            if res_val < 1 and step_size < max_step_size - 0.0001:
                step_size *= growth_factor
                # print(f"Increasing step size to {step_size}")
                # increase step size
                simulation.update_timestep(step_size)

            # update mesh
            self.mesh.vtk.points = self.jax_mesh.points + simulation.sol_list[0]
            self.mesh.get_surface()
            flattened_vertices.extend(self.mesh.serialize_obj()["Vertices"])

            # update temperature field
            self.mesh_temperature_field = simulation.sol_list[1]

            i += 1

        result_surface_mesh = self.mesh.serialize_obj()
        self.unity_result = {
            "Vertices": flattened_vertices,
            "Triangles": result_surface_mesh["Triangles"],
            "Steps": displacements,
        }
        self.temperature_result = {
                "Temperatures": temperature_fields,
                "Times": time_steps
            }
        # start setting up next problem
        threading.Thread(target=self.__setup_jax, daemon=True).start()

        return self.mesh

    def execute_simulation(
        self,
        force: float,
        quaternion: "list[float]",
        translation_vector: "list[float]",
        step_size: float = 0.01,
        heating_bounds: "list[float]" = None,
        heating_power: float = 0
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
                self.get_custom_thermal_dirichlet_bc_info(heating_bounds, heating_power),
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
            if i == 1 and isinstance(self.problem, ThermalMechanical): simulation.custom_thermal_dirichlet_bc_info = None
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
        heating_bounds: "list[float]" = None,
        heating_temperature_diff: float = 0
    ) -> MeshContainer:
        # --------------------------SETUP--------------------------
        self.__setup_logging()
        self.__wait_for_setup()


        min_step_size: float = 1e-2
        max_step_size: float = 0.1
        growth_factor: float = 1.5

        shrink_factor: float = 0.5
        timeout: int = 300

        step_size = initial_step_size

        flattened_vertices = []
        displacements = []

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
                self.get_custom_thermal_dirichlet_bc_info(heating_bounds, heating_temperature_diff),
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
    
    def execute_simulation_adaptive_step_heating(
        self,
        duration: float,
        quaternion: "list[float]",
        translation_vector: "list[float]",
        initial_step_size: float = 0.5,
        heating_bounds: "list[float]" = None,
        heating_temperature_diff: float = 0
    ) -> MeshContainer:
        # --------------------------SETUP--------------------------
        self.__setup_logging()
        self.__wait_for_setup()

        min_step_size: float = 1e-5
        max_step_size: float = 20.0
        growth_factor: float = 1.5
        shrink_factor: float = 0.5
        timeout: int = 60

        step_size = initial_step_size

        flattened_vertices = []
        displacements = []

        simulation = ThermalMechanicalSim(
            self.problem,
            [],
            self.mesh,
            self.data_dir,
            self.get_custom_plasticity_dirichlet_bc_info(),
            self.get_custom_thermal_dirichlet_bc_info(heating_bounds, heating_temperature_diff),
        )
        simulation.update_timestep(step_size)
        # --------------------------SIMULATION--------------------------
        start_time = time.time()
        i = 0
        covered_displacement = 0
        second_chance = False
        while time.time() - start_time < timeout:
            print(f"STEP {i+1}")
            if i == 1: simulation.custom_thermal_dirichlet_bc_info = None
            # base cases
            if covered_displacement + step_size > duration:
                step_size = duration - covered_displacement
                simulation.update_timestep(step_size)
            if covered_displacement >= (duration - 0.00001):
                break
            # simulation step
            try:
                simulation.update()
            except Exception as e:
                print(e)
                step_size *= shrink_factor
                simulation.update_timestep(step_size)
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
                simulation.update_timestep(step_size)
                continue
            covered_displacement += step_size
            displacements.append(step_size)
            second_chance = False
            if res_val < 1 and step_size < max_step_size - 0.0001:
                step_size *= growth_factor
                # print(f"Increasing step size to {step_size}")
                # increase step size
                simulation.update_timestep(step_size)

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
