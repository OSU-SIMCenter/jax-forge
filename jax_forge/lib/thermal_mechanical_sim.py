import numpy as onp
import jax.numpy as np
from jax_forge.jax_fem.solver import solver
from jax_forge.jax_fem.utils import save_sol
import os
import time

from jax_forge.lib.utilities import get_dirichlet_bc_info
from jax_forge.lib.press import Press
from jax_forge.lib.thermal_mechanical import ThermalMechanical
from jax_forge.lib.mesh_container import MeshContainer

import copy

# import jax

class ThermalMechanicalSim:
    def __init__(
        self,
        problem: "ThermalMechanical",
        presses: "list[Press]",
        mesh: "MeshContainer",
        data_dir: "str|None",
        custom_plasticity_dirichlet_bc_info: "list|None",
        custom_thermal_dirichlet_bc_info: "list|None",
        solver,
        cool_factor = 16.
    ):
        self.problem = problem
        self.presses = presses
        self.surface_inds = onp.unique(mesh.extract_faces().flatten())
        self.data_dir = data_dir
        self.dt = 0.1
        self.step = 0
        self.custom_plasticity_dirichlet_bc_info = custom_plasticity_dirichlet_bc_info
        self.custom_thermal_dirichlet_bc_info = custom_thermal_dirichlet_bc_info
        self.sol_list = [
            onp.zeros((len(problem.mesh[0].points), problem.vec[0])),
            self.custom_thermal_dirichlet_bc_info[2][0],
        ]
        # self.problem.set_params(self.sol_list)
        self.problem.set_temp_params(self.sol_list)

        self.prev_sol_list = [onp.copy(self.sol_list[0]), onp.copy(self.sol_list[1])]

        self.solver = solver
        self.press_checks = [onp.array([]), onp.array([])]
        self.checks = None
        self.cool_factor = cool_factor

        self.press_forces = []
        self.stress_fields = []

    def get_plasticity_dirichlet_bc_info_and_predicted_displacements(
        self, custom_plasticity_dirichlet_bc_info=None
    ):
        predicted_displacements = onp.copy(self.sol_list[0])
        combined_displacements = onp.repeat(predicted_displacements[onp.newaxis, ...], 3, axis=0)
        combined_checks = onp.zeros(combined_displacements[..., 0].shape, dtype=bool)
        for i,press in enumerate(self.presses):
            checks, displacements = press.get_checks_and_displacements(
                self.problem, [self.sol_list[0]], [self.prev_sol_list[0]]
            )
            checks[onp.delete(onp.arange(checks.shape[0]),self.surface_inds)] = False
            self.press_checks[i] = checks
            combined_displacements[press.vecs] += displacements
            combined_checks[press.vecs] = onp.array(
                [
                    combined_checks[press.vecs],
                    onp.repeat(checks[onp.newaxis, ...], len(press.vecs), axis=0),
                ]
            ).any(axis=0)

        # print("BEFORE")
        # print(combined_displacements)
        # print(combined_checks)

        if custom_plasticity_dirichlet_bc_info:
            custom_checks, custom_vecs, custom_displacements = custom_plasticity_dirichlet_bc_info
            for vec in custom_vecs:
                combined_displacements[vec, custom_checks[vec]] = custom_displacements[vec, custom_checks[vec]]
            combined_checks[custom_vecs] = onp.array(
                [combined_checks[custom_vecs], custom_checks[custom_vecs]]
            ).any(axis=0)

        for vec in [0, 1, 2]:
            predicted_displacements[combined_checks[vec], vec] = combined_displacements[vec, combined_checks[vec], vec]

        self.checks = combined_checks

        return (
            get_dirichlet_bc_info(
                self.problem.mesh[0].points, combined_checks, combined_displacements
            ),
            predicted_displacements,
        )

    def get_thermal_dirichlet_bc_info_and_predicted_temperature_differences(
        self, custom_thermal_dirichlet_bc_info=None
    ):
        predicted_temperature_differences = onp.copy(self.sol_list[1])
        temperature_differences = onp.repeat(predicted_temperature_differences[onp.newaxis, ...], 1, axis=0)
        checks = onp.full((1, self.problem.mesh[1].points.shape[0]), False)

        if custom_thermal_dirichlet_bc_info:
            custom_checks, custom_vecs, custom_temperature_differences = custom_thermal_dirichlet_bc_info
            temperature_differences[custom_vecs, custom_checks[0]] = custom_temperature_differences[custom_vecs, custom_checks[0]]
            checks[custom_vecs] = onp.array([checks[custom_vecs], custom_checks[custom_vecs]]).any(axis=0)

        predicted_temperature_differences[checks[0]] = temperature_differences[0, checks[0]]


        return (
            get_dirichlet_bc_info(
                self.problem.mesh[1].points, checks, temperature_differences, vecs=[0]
            ),
            predicted_temperature_differences,
        )


    def update(
        self, custom_plasticity_dirichlet_bc_info=None, custom_thermal_dirichlet_bc_info=None
    ):
        save_path = (
            os.path.join(self.data_dir, f"u_{self.step+1:03d}.vtu") if self.data_dir else None
        )

        temp_prob = copy.deepcopy(self.problem)
        temp_sol_list = copy.deepcopy(self.sol_list)
        temp_prev_sol_list = copy.deepcopy(self.prev_sol_list)

        try:
            if not custom_plasticity_dirichlet_bc_info: custom_plasticity_dirichlet_bc_info = self.custom_plasticity_dirichlet_bc_info
            plasticity_dirichlet_bc_info, predicted_displacements = (
                self.get_plasticity_dirichlet_bc_info_and_predicted_displacements(
                    custom_plasticity_dirichlet_bc_info
                )
            )
            
            ### Hu: Cooling Pre-Correction
            print("Cooling Pre-Correction...")
            self.sol_list[1][self.surface_inds] *= 0.98**(self.dt/self.cool_factor)   ### Hu: Surface
            self.sol_list[1][self.checks[0]] *= 0.97**(self.dt/self.cool_factor)      ### Hu: Heating area
            self.set_temperature_field(self.sol_list[1])


            if not custom_thermal_dirichlet_bc_info: custom_thermal_dirichlet_bc_info = self.custom_thermal_dirichlet_bc_info
            thermal_dirichlet_bc_info, predicted_temperature_differences = (
                self.get_thermal_dirichlet_bc_info_and_predicted_temperature_differences(
                    custom_thermal_dirichlet_bc_info
                )
            )

            dirichlet_bc_info = [plasticity_dirichlet_bc_info, thermal_dirichlet_bc_info]
            initial_guess = [predicted_displacements, predicted_temperature_differences]

            tstart = time.time()


            #### Hu: Activation of thermal plasticity 
            problem, sol_list, res_val, avg_stress = self.run_simulation_step(
                self.problem, dirichlet_bc_info, initial_guess
            )
            print(f"Simulation: {time.time()-tstart}")

            if res_val < 0.3:
                self.problem = problem
                self.prev_sol_list = [onp.copy(self.sol_list[0]), onp.copy(self.sol_list[1])]
                self.sol_list = [onp.array(sol_list[0]), onp.array(sol_list[1])]
                self.sol_list[1][self.surface_inds] *= 0.99**(self.dt/self.cool_factor)
                self.sol_list[1][self.checks[0]] *= 0.99**(self.dt/self.cool_factor)
                # self.set_temperature_field(self.sol_list[1])
                # self.problem.update_stress_strain(self.sol_list)
                int_vars = problem.internal_vars
                scales = np.arange(0.05, 1.02, 0.05)
                scale = scales[0]   
                rho_ini = np.array([1.,1.,1.,1.])
                problem.set_params([int_vars, scale, self.sol_list[0], rho_ini, self.sol_list[1]])

                if len(self.presses) > 0:
                    self.press_forces = self.compute_press_forces(self.problem.mesh[0].points + self.sol_list[0])
                    enough_force = abs(sum(self.press_forces)/len(self.press_forces)) <= 0.9
                else:
                    enough_force = True
                if enough_force:
                    for press in self.presses:
                        press.update()
                    if save_path:
                        print("Saving sol...", save_path)
                        save_sol(problem.fes[0],sol_list[0],save_path)
                        save_path_temp = os.path.join(os.path.dirname(save_path), "temperature", f"t_{self.step+1:03d}.vtu")
                        save_sol(problem.fes[1],sol_list[1],save_path_temp)
                    self.step += 1
                    # self.stress_fields.extend(self.problem.internal_vars[3].flatten().tolist())
                else:
                    self.problem = temp_prob
                    self.sol_list = temp_sol_list
                    self.prev_sol_list = temp_prev_sol_list
            else:
                self.problem = temp_prob
                self.sol_list = temp_sol_list
                self.prev_sol_list = temp_prev_sol_list
            return res_val
        except Exception as e:
            print(e)
            self.problem = temp_prob
            self.sol_list = temp_sol_list
            self.prev_sol_list = temp_prev_sol_list
            return 10.

    def run_simulation_step(self, problem, dirichlet_bc_info, initial_guess):
        # [F_old, Be_old, alpha_old, shape_grads_center, ugrad0, thetas, T_old, dt]
        print("Running finite plasticity...")
        int_vars = problem.internal_vars

        ### Hu: TODO: leave for force boundary conditions
        scales = np.arange(0.05, 1.02, 0.05)
        scale = scales[0]   
        rho_ini = np.array([1.,1.,1.,1.])


        prev_sol_list = [onp.copy(self.sol_list[0]), onp.copy(self.sol_list[1])]


        problem.fes[0].update_Dirichlet_boundary_conditions(dirichlet_bc_info[0])
        problem.fes[1].update_Dirichlet_boundary_conditions(dirichlet_bc_info[1])

        problem.set_params([int_vars, scale, prev_sol_list[0], rho_ini, prev_sol_list[1]])
        # solver_options = {
        #     'petsc_solver': {
        #         'ksp_type': 'gmres',
        #         'pc_type': 'eisenstat',    # Eisenstat preconditioner - cheaper than full ILU
        #         'ksp_gmres_restart': 30,   # Smaller restart value for memory efficiency
        #         'ksp_rtol': 1e-4,
        #         'ksp_max_it': 1000,
        #         'ksp_monitor': None
        #     },
        #     'initial_guess': initial_guess
        # }
        # solver_options = {'petsc_solver': {'ksp_type': 'bcgsl', 'pc_type': 'ilu'}, 'initial_guess': initial_guess, 'line_search_flag': False}
        solver_options = {'jax_solver': {'precond': True}, 'initial_guess': initial_guess, 'line_search_flag': True}
        # solver_options = {"amgx_solver":{}, 'initial_guess': initial_guess}

        sol_list, res_val = self.solver(problem, solver_options)


        # [F_old, Be_old, alpha_old, shape_grads_center, ugrad0, thetas, T_old, dt]
        int_vars = problem.internal_vars
        a1, a2, a3, a4, a5, a6, a7, a8 = int_vars
        sol_u, sol_T = sol_list

        int_vars_u = problem.update_int_vars_gp(sol_u, int_vars)
        _, _, _, _, a5_updated, _ = int_vars_u  # ugrad0

        int_vars_copy =(a1, a2, a3, a4, a5_updated, a6, a7, a8)  #a5_updated
        problem.set_params([int_vars_copy, scale, sol_list[0], rho_ini, sol_list[1]])


        # ln_epsilons = problem.compute_log_strain(sol_u, int_vars_copy).mean(axis=1)
        # sigmas_corr = problem.compute_stress(sol_u, int_vars_copy).mean(axis=1)
        # von_mises = problem.compute_von_mises(sigmas_corr)
        # save_sol(problem.fes[0], sol_list[1], vtk_path, point_infos=[('u', sol_list[0])], cell_infos=[('Stress: von Mises', von_mises)])

        if len(self.presses) > 0:
            updated_points = problem.mesh[0].points + sol_list[0]
            end_checks = onp.isclose(updated_points[..., 0], min(updated_points[..., 0]), atol=1e-5)
            sol_list[0] -= sol_list[0][end_checks].mean(axis=0)
        
        return problem, sol_list, res_val, None
    
    def update_timestep(self, dt):
        self.dt = dt
        self.problem.set_timestep(dt)

    def set_temperature_field(self, temperature_field):
        self.sol_list[1] = temperature_field
        self.prev_sol_list[1] = onp.copy(temperature_field) 

        # self.problem.set_params(self.sol_list)
        self.problem.set_temp_params(self.sol_list)


    def compute_nodal_areas(self, mesh_points):
        cell_points = np.take(mesh_points,self.problem.fe_u.cells,axis=0)
        face_points = np.take(cell_points,self.problem.fe_u.face_inds,axis=1)
        
        face_cps = np.cross(face_points[:,:,1,:]-face_points[:,:,0,:],
                            face_points[:,:,2,:]-face_points[:,:,0,:])
        face_areas = np.linalg.norm(face_cps,axis=-1)/2.

        face_inds = np.take(self.problem.fe_u.cells,self.problem.fe_u.face_inds,axis=1)
        face_areas *= np.isin(face_inds,self.surface_inds).all(axis=-1)

        nodal_areas = np.zeros(len(mesh_points))
        nodal_areas = nodal_areas.at[face_inds].add(face_areas[:,:,None]/3.)

        return nodal_areas
    
    def compute_press_forces(self, mesh_points):
        # nodal_stresses = self.problem.compute_nodal_stresses()
        sigmas_corr = self.problem.compute_stress(self.sol_list[0], self.problem.internal_vars)

        # print("sigmas_corr", sigmas_corr.shape)
        # print("num_quads", self.problem.fe_u.num_quads)

        nodal_stresses = self.problem.compute_nodal_stresses(sigmas_corr)

        nodal_areas = self.compute_nodal_areas(mesh_points)
        press_forces = []

        # def calc_snorm(sigma):
        #     s_dev = sigma - 1./3.*np.trace(sigma)*np.eye(3)
        #     return np.sqrt(3./2.*np.sum(s_dev*s_dev))

        for i,press in enumerate(self.presses):
            norm = onp.linalg.norm(press.displacement)
            norm_vec = onp.array(press.displacement)/norm if not norm == 0. else onp.array([0.,0.,0.])

            # print("NODAL STRESSES")
            # snorms = jax.vmap(calc_snorm)(nodal_stresses)
            # print(snorms[self.press_checks[i]])

            press_traction_vectors = (nodal_stresses*self.press_checks[i][:,None,None]) @ norm_vec
            press_force = (onp.dot(press_traction_vectors,norm_vec)*nodal_areas).sum()

            press_forces.append(press_force.item())
        print("FORCE")
        #print(press_forces)
        print(abs(sum(press_forces)/len(press_forces)))
        return press_forces

        