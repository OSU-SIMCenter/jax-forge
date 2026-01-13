import jax_forge.lib.utilities as ju
import logging
import warnings
import time
import threading
import atexit

import os

from jax_forge.lib.press import Press
from jax_forge.lib.plasticity_sim import PlasticitySim
from jax_forge.lib.plasticity import Plasticity
from jax_forge.lib.thermal_mechanical import ThermalMechanical
from jax_forge.lib.thermal_mechanical_sim import ThermalMechanicalSim

from jax_forge.lib.mesh_container import MeshContainer
from jax_forge.lib.press_info import PressInfo

from jax_forge.jax_fem.solver import solver
from jax_forge.lib.utilities import get_dirichlet_bc_info
from jax_forge.jax_fem.utils import save_sol

import numpy as onp


class SimulationHandler:
    def __init__(
        self,
        mesh_data=None,
        press_info=None,
        thermalMechanicalCoupling=True,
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
        self.solver = solver
        self.wait = False
        self.unity_result = None
        self.temperature_result = None
        if mesh_data:
            self.wait = True
            self._setup_jax()
        atexit.register(self.__wait_for_setup)

    def __setup_logging(self):
        logging.disable(logging.CRITICAL)
        self.data_dir = ju.setup_data_dir(outputFolder="data/runs") if self.setup_logging else None

        print("## data_dir ##", self.data_dir)

        warnings.filterwarnings(
            "ignore",
            message="Optimal rotation is not uniquely or poorly defined \
                for the given sets of vectors.",
        )

    def _setup_jax(self):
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
        
        # start setting up next problem
        threading.Thread(target=self.__run_initial_step, daemon=True).start()

    def __run_initial_step(self):
        # solver_options = {
        #     'petsc_solver': {
        #         'ksp_type': 'gmres',
        #         'pc_type': 'eisenstat',    # Eisenstat preconditioner - cheaper than full ILU
        #         'ksp_gmres_restart': 30,   # Smaller restart value for memory efficiency
        #         'ksp_rtol': 1e-4,
        #         'ksp_max_it': 1000,
        #         'ksp_monitor': None
        #     }
        # }
        solver_options = {'jax_solver': {'precond': True}}
        # solver_options = {'amgx_solver':{}}
        points = self.mesh.vtk.points
        pbcs = self.get_custom_plasticity_dirichlet_bc_info()
        tbcs = self.get_custom_thermal_dirichlet_bc_info(bounds=[-100,100])
        self.problem.fe_u.update_Dirichlet_boundary_conditions(get_dirichlet_bc_info(points,pbcs[0],pbcs[2],pbcs[1]))
        self.problem.fe_T.update_Dirichlet_boundary_conditions(get_dirichlet_bc_info(points,tbcs[0],tbcs[2],tbcs[1]))
        _,_ = self.solver(self.problem, solver_options)
        print("Done with precompilation")
        self.wait = False

    def __wait_for_setup(self):
        if self.mesh is None:
            return
        while self.wait:
            time.sleep(0.1)

    def set_mesh(self, mesh_data: "MeshContainer"):
        self.mesh = mesh_data
        self.wait = True
        self._setup_jax()

    def get_unity_result(self) -> dict:
        if self.unity_result is None:
            json = self.mesh.serialize_obj()
            surface_inds = onp.unique(self.mesh.extract_faces().flatten())
            if not self.mesh_temperature_field.size == 0:
                current_temperature_field = self.mesh_temperature_field.reshape(-1)+293.
            else:
                current_temperature_field = onp.full((self.mesh.vtk.points.shape[0]),293.)
            surface_temperature_field = current_temperature_field[surface_inds].tolist()


            return {
                "Vertices": json["Vertices"],
                "Triangles": json["Triangles"],
                "Steps": [0],
                "Temperatures": surface_temperature_field,
                "Pressure": 0, # my stand in pressure value goes from 0 to 100
                                # feel free to change this, but message Jonah if you do
                "StressField": -1,
            }
        return self.unity_result
    
    def get_temperature_result(self) -> dict:
        if self.temperature_result is None:
            if not self.mesh_temperature_field.size == 0:
                temp_field = (self.mesh_temperature_field.reshape(-1)+293.).tolist()
            else:
                temp_field = onp.full((self.mesh.vtk.points.shape[0]),293.).tolist()
            return {
                "Temperatures": temp_field,
                "Times": [0]
            }
        return self.temperature_result


    


    def swap_press(self, press_info: PressInfo):
        self.press_info = press_info

    def get_custom_plasticity_dirichlet_bc_info(self, compliant=False):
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
        if compliant:
            checks[1,...] = False
            checks[2,...] = False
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
        initial_step_size: float = None,
    ) -> MeshContainer:
        # --------------------------SETUP--------------------------
        self.__setup_logging()
        self.__wait_for_setup()
        print(f"Force being sent to press class: {force}")
        presses = [
            Press(self.mesh, translation_vector, quaternion, force, self.press_info),
            Press(self.mesh, translation_vector, quaternion, -force, self.press_info),
        ]

        mesh_width = onp.linalg.norm(presses[0].points[0]-presses[1].points[0])
        force = mesh_width*force/2.

        max_step_size: float = mesh_width*0.1
        growth_factor: float = 1.5
        shrink_factor: float = 0.4
        timeout: int = 60

        if initial_step_size is None: initial_step_size = mesh_width*0.01
        if initial_step_size:
            step_size = min(initial_step_size, max_step_size, force)
        else:
            step_size = min(max_step_size, force)

        ### Hu: minimum allowed step size
        min_step_size = step_size*(shrink_factor**3.1)
        time_scale = 85./force #27.5
        time_step = time_scale * step_size

        flattened_vertices = []
        displacements = []
        temperature_fields = []
        time_steps = []
        press_force = 0.
        max_press_force = 0.

        if isinstance(self.problem, ThermalMechanical):
            simulation = ThermalMechanicalSim(
                self.problem,
                presses,
                self.mesh,
                self.data_dir,
                self.get_custom_plasticity_dirichlet_bc_info(compliant=False),
                self.get_custom_thermal_dirichlet_bc_info(),
                self.solver,
                cool_factor=16.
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
        simulation.presses[0].update_displacement_magnitude(step_size)
        simulation.presses[1].update_displacement_magnitude(step_size)


        # --------------------------SIMULATION--------------------------
        start_time = time.time()
        i = 0
        covered_displacement = 0
        exceeded = False
        succeeded = False
        second_chance = False
        err_count = 0
        res_count = 0
        while time.time() - start_time < timeout:
            # base cases
            if covered_displacement >= (force - 0.00001) or step_size < min_step_size or (succeeded and exceeded):
                break
            print(f"STEP {i+1}")
            print("step_size", step_size)
            if covered_displacement + step_size > force:
                step_size = force - covered_displacement
                time_step = time_scale * step_size
                simulation.presses[0].update_displacement_magnitude(step_size)
                simulation.presses[1].update_displacement_magnitude(step_size)
                if isinstance(self.problem, ThermalMechanical): simulation.update_timestep(time_step)
            # simulation step
            # print(step_size)
            try:
                ## Hu: update(self, custom_plasticity_dirichlet_bc_info=None, custom_thermal_dirichlet_bc_info=None)
                res_val = simulation.update()
                err_count = 0
            except Exception as e:
                if err_count > 9:
                    break
                err_count += 1
                print(e)
                step_size *= shrink_factor
                time_step = time_scale * step_size
                simulation.presses[0].update_displacement_magnitude(step_size)
                simulation.presses[1].update_displacement_magnitude(step_size)
                if isinstance(self.problem, ThermalMechanical): simulation.update_timestep(time_step)
                continue
            # handle simulation results
            if res_val >= 0.3:
                print("SIMULATION BLEW UP")
                if res_count > 9:
                    break
                res_count += 1
                shrink = True
            else:
                shrink = False
            # Hu: delete this judgement
            # else:
            #     press_force = abs(sum(simulation.press_forces)/len(simulation.press_forces))
            #     max_press_force = max(max_press_force,press_force)
            #     if press_force > 0.9:
            #         print("MAX FORCE EXCEEDED")
            #         if succeeded: break
            #         exceeded = True
            #         shrink = True
            #     else: shrink = False
            if shrink:
                # reduce step size
                # print(f"RES_VAL: {res_val}")
                step_size *= shrink_factor
                time_step = time_scale * step_size
                if step_size < min_step_size:
                    second_chance = True
                    if second_chance:
                        break
                print(f"Reducing step size to {step_size}")
                simulation.presses[0].update_displacement_magnitude(step_size)
                simulation.presses[1].update_displacement_magnitude(step_size)
                if isinstance(self.problem, ThermalMechanical): simulation.update_timestep(time_step)
                continue
            covered_displacement += step_size
            displacements.append(step_size)
            time_steps.append(time_step)
            succeeded = True
            second_chance = False
            res_count = 0
            if step_size < max_step_size - 0.0001:
                step_size *= growth_factor
                time_step = time_scale * step_size
                print(f"Increasing step size to {step_size}")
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
                temperature_fields.extend(((simulation.sol_list[1]+self.problem.T0).reshape(-1)).tolist())
            i += 1

        if step_size < min_step_size: print("Step size too small")
        print("COVERED")
        print(covered_displacement)
        print()

        print("Computing von Mises stress...")
        int_vars_stress = self.problem.internal_vars
        sol = simulation.sol_list
        sigma = self.problem.compute_stress(sol[0], int_vars_stress)
        sigmas_corr = sigma.mean(axis=1)
        ## Hu: (num_cells, 3, 3)
        von_mises = self.problem.compute_von_mises(sigmas_corr)
        print(f"Covered displacement: {covered_displacement}")

        ## Hu: For debugging...
        # crt_file_path = os.path.dirname(__file__)
        # vtk_dir = os.path.join(crt_file_path, 'debug')
        # print("vtk_dir", vtk_dir)
        # vtk_path = os.path.join(vtk_dir, f"vM.vtu")
        # save_sol(self.problem.fes[0], sol[1], vtk_path, point_infos=[('u', sol[0])], cell_infos=[('Stress: von Mises', von_mises)])


        if isinstance(self.problem, ThermalMechanical):
            surface_inds = onp.unique(self.mesh.extract_faces().flatten())
            current_temperature_field = ((simulation.sol_list[1]+self.problem.T0).reshape(-1))
            surface_temperature_field = current_temperature_field[surface_inds].tolist()

        result_surface_mesh = self.mesh.serialize_obj()
        self.unity_result = {
            "Vertices": flattened_vertices,
            "Triangles": result_surface_mesh["Triangles"],
            "Steps": displacements,
            "Temperatures": surface_temperature_field if isinstance(self.problem, ThermalMechanical) else [],
            "Pressure": max(min(100*max_press_force/0.9,100.),0.), # my stand in pressure value goes from 0 to 100
                            # feel free to change this, but message Jonah if you do
            "StressField": simulation.stress_fields if isinstance(self.problem, ThermalMechanical) else [],
        }
        if isinstance(self.problem, ThermalMechanical):
            self.temperature_result = {
                "Temperatures": temperature_fields,
                "Times": time_steps,
            }
        # start setting up next problem
        self.wait = True
        threading.Thread(target=self._setup_jax, daemon=True).start()

        return self.mesh

        

    def execute_simulation_adaptive_step_heating(
        self,
        duration: float,
        quaternion: "list[float]",
        translation_vector: "list[float]",
        initial_step_size: float = None,
        heating_bounds: "list[float]" = [],
        heating_power: float = 0
    ) -> MeshContainer:
        # --------------------------SETUP--------------------------
        self.__setup_logging()
        self.__wait_for_setup()

        max_step_size: float = 15.1
        growth_factor: float = 1.5
        shrink_factor: float = 0.5
        timeout: int = 30  # TODO: Revert back from debug to default of 30

        if initial_step_size:
            step_size = min(initial_step_size, max_step_size, duration)
        else:
            step_size = min(max_step_size, duration)
        min_step_size = step_size*(shrink_factor**2.1)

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
            self.solver
        )

        print("Execute simulation adaptive step heating...")
        simulation.update_timestep(step_size)
        translated_bounds = [x-translation_vector[0] for x in heating_bounds]
        # --------------------------SIMULATION--------------------------
        start_time = time.time()
        i = 0
        covered_displacement = 0
        second_chance = False
        cool_step = False
        err_count = 0
        res_count = 0

        while time.time() - start_time < timeout:
            if covered_displacement >= (duration - 0.00001):
                if cool_step: break
                cool_step = True
            print(f"STEP {i+1}")
            print("step_size", step_size)
            # base cases
            if covered_displacement + step_size > duration:
                step_size = duration - covered_displacement
                simulation.update_timestep(step_size)
            # simulation step
            # print(step_size)

            #### Hu: Heating Process
            if not cool_step:
                heating_temp = heating_power * (covered_displacement+step_size)/duration
                simulation.custom_thermal_dirichlet_bc_info = self.get_custom_thermal_dirichlet_bc_info(translated_bounds,heating_temp)
                simulation.set_temperature_field(simulation.custom_thermal_dirichlet_bc_info[2][0])
            else:
                simulation.update_timestep(max_step_size*3.)
                simulation.custom_thermal_dirichlet_bc_info = self.get_custom_thermal_dirichlet_bc_info()
                simulation.set_temperature_field(simulation.custom_thermal_dirichlet_bc_info[2][0])
            try:
                res_val = simulation.update()
                err_count = 0
            except Exception as e:
                if err_count > 9:
                    break
                err_count += 1
                print(e)
                step_size *= shrink_factor
                simulation.update_timestep(step_size)
                continue
            # handle simulation results
            if res_val >= 0.3:
                if res_count > 9:
                    break
                res_count += 1
                print("SIMULATION BLEW UP")
                # reduce step size
                # print(f"RES_VAL: {res_val}")
                step_size *= shrink_factor
                if step_size < min_step_size:
                    if second_chance:
                        print("Step size too small, stopping simulation.")
                        break
                    second_chance = True
                # print(f"Reducing step size to {step_size}")
                simulation.update_timestep(step_size)
                continue
            covered_displacement += step_size
            displacements.append(0)
            time_steps.append(step_size)
            second_chance = False
            res_count = 0
            if step_size < max_step_size - 0.0001:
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
            temperature_fields.extend(((simulation.sol_list[1]+self.problem.T0).reshape(-1)).tolist())
            i += 1
        result_surface_mesh = self.mesh.serialize_obj()

        surface_inds = onp.unique(self.mesh.extract_faces().flatten())
        current_temperature_field = ((simulation.sol_list[1]+self.problem.T0).reshape(-1))
        surface_temperature_field = current_temperature_field[surface_inds].tolist()

        self.unity_result = {
            "Vertices": flattened_vertices,
            "Triangles": result_surface_mesh["Triangles"],
            "Steps": displacements,
            "Temperatures": surface_temperature_field,
            "Pressure": 0., # my stand in pressure value goes from 0 to 100
                            # feel free to change this, but message Jonah if you do
            "StressField": simulation.stress_fields,
        }
        self.temperature_result = {
                "Temperatures": temperature_fields,
                "Times": time_steps,
            }
        # start setting up next problem
        self.wait = True
        threading.Thread(target=self._setup_jax, daemon=True).start()

        return self.mesh
    