import numpy as onp
import jax.numpy as np
from jax_forge.jax_fem.solver import solver
from jax_forge.jax_fem.utils import save_sol
import os
import time

from jax_forge.utils.utils import get_dirichlet_bc_info
from jax_forge.lib.press import Press
from jax_forge.lib.plasticity import Plasticity

import copy


class PlasticitySim:
    def __init__(
        self,
        problem: "Plasticity",
        presses: "list[Press]",
        data_dir: "str|None",
        custom_dirichlet_bc_info: "list|None",
    ):
        self.problem = problem   ### new problem -- f_bar plasticity
        self.presses = presses
        self.data_dir = data_dir
        self.sol_list = [onp.zeros(problem.mesh[0].points.shape)]
        self.prev_sol_list = [onp.copy(self.sol_list[0])]
        self.res_vals = []
        # self.avg_stresses = []
        self.step = 0
        self.custom_dirichlet_bc_info = custom_dirichlet_bc_info

    def get_dirichlet_bc_info_and_predicted_displacements(self, custom_dirichlet_bc_info=None):
        predicted_displacements = onp.copy(self.sol_list[0])
        combined_displacements = onp.repeat(predicted_displacements[onp.newaxis, ...], 3, axis=0)
        combined_checks = onp.zeros(combined_displacements[..., 0].shape, dtype=bool)
        for press in self.presses:
            checks, displacements = press.get_checks_and_displacements(
                self.problem, self.sol_list, self.prev_sol_list
            )
            predicted_displacements += displacements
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

        if custom_dirichlet_bc_info:

            custom_checks = custom_dirichlet_bc_info[0]
            custom_vecs = custom_dirichlet_bc_info[1]
            custom_displacements = custom_dirichlet_bc_info[2]
            combined_displacements_custom_vecs = combined_displacements[custom_vecs]
            combined_displacements_custom_vecs[custom_checks[custom_vecs]] = custom_displacements[
                custom_checks[custom_vecs]
            ]
            combined_displacements[custom_vecs] = combined_displacements_custom_vecs
            combined_checks[custom_vecs] = onp.array(
                [combined_checks[custom_vecs], custom_checks[custom_vecs]]
            ).any(axis=0)

        # print("HERE")
        # print(combined_checks)
        # print(combined_displacements)

        # print("COMBINED_CHECKS")
        # any_checks = combined_checks.any(axis=0)
        # print(onp.sum(any_checks))
        # print(onp.sum(combined_checks,axis=1))
        # print("PREDICTED_DISPLACEMENTS")
        # print(predicted_displacements)
        # print(predicted_displacements[any_checks])
        # print((predicted_displacements-self.sol_list[0])[any_checks])
        # print("COMBINED_DISPLACEMENTS")
        # print(combined_displacements[combined_checks])
        # print((combined_displacements-self.sol_list[0])[combined_checks])

        return (
            get_dirichlet_bc_info(
                self.problem.mesh[0].points, combined_checks, combined_displacements
            ),
            predicted_displacements,
        )

    def run_simulation_step(self, problem, dirichlet_bc_info, initial_guess, save_path=None):

        ### Original Solver
        # problem.fe.update_Dirichlet_boundary_conditions(dirichlet_bc_info)
        # solver_options = {
        #     "petsc_solver": {"ksp_type": "cg", "pc_type": "jacobi"},
        #     "initial_guess": initial_guess,
        # }
        # solver_options = {
        #     "petsc_solver": {
        #         "ksp_type": "gmres",
        #         "pc_type": "eisenstat",  # Eisenstat preconditioner - cheaper than full ILU
        #         "ksp_gmres_restart": 30,  # Smaller restart value for memory efficiency
        #         "ksp_rtol": 1e-4,
        #         "ksp_max_it": 1000,
        #         "ksp_monitor": None,
        #     },
        #     "initial_guess": initial_guess,
        # }

        # # solver_options = {'petsc_solver': {}, 'initial_guess': initial_guess}
        # # solver_options = {'initial_guess': initial_guess}
        # sol_list, res_val = solver(problem, solver_options=solver_options)
        # print("Hu: Update stress and strain")
        # problem.update_stress_strain(sol_list[0])
        # # avg_stress = problem.compute_avg_stress()

        # a1~a6
        # self.F_old, self.Be_old, self.alpha_old, self.shape_grads_center, self.ugrad_center, self.thetas
        int_vars = problem.internal_vars
        ### Hu: TODO: leave for force boundary conditions
        scales = np.arange(0.05, 1.02, 0.05)
        scale = scales[0]   

        rho_ini = np.array([1.,1.,1.,1.])

        # (1676, 3)
        # print("initial_guess", initial_guess.shape) 
        # print(type(initial_guess))
        

        problem.fe.update_Dirichlet_boundary_conditions(dirichlet_bc_info)
        # problem.set_params([int_vars, scale, sol, rho_ini])
        problem.set_params([int_vars, scale, np.array(initial_guess), rho_ini])


        solver_options = {
            "petsc_solver": {"ksp_type": "cg", "pc_type": "jacobi"},
            "initial_guess": initial_guess,
        }
        solver_options = {
            "petsc_solver": {
                "ksp_type": "gmres",
                "pc_type": "eisenstat",  # Eisenstat preconditioner - cheaper than full ILU
                "ksp_gmres_restart": 30,  # Smaller restart value for memory efficiency
                "ksp_rtol": 1e-4,
                "ksp_max_it": 1000,
                "ksp_monitor": None,
            },
            "initial_guess": initial_guess,
        }

        # solver_options = {'petsc_solver': {}, 'initial_guess': initial_guess}
        # solver_options = {'initial_guess': initial_guess}
        sol_list, res_val = solver(problem, solver_options=solver_options)


        # self.F_old, self.Be_old, self.alpha_old, self.shape_grads_center, self.ugrad_center, self.thetas
        a1, a2, a3, a4, a5, a6 = int_vars
        int_vars = problem.update_int_vars_gp(sol_list[0], int_vars)
        _, _, _, _, a5_updated, _ = int_vars

        problem.set_params([int_vars, scale, np.array(initial_guess), rho_ini])


        if save_path:
            save_sol(problem.fe, sol_list[0], save_path, presses=self.presses)
        return problem, sol_list, res_val, None


    
    def update(self, custom_dirichlet_bc_info=None):
        save_path = (
            os.path.join(self.data_dir, f"u_{self.step+1:03d}.vtu") if self.data_dir else None
        )
        # print("save_path", save_path)

        start1 = time.time()
        if custom_dirichlet_bc_info:
            dirichlet_bc_info, predicted_displacements = (
                self.get_dirichlet_bc_info_and_predicted_displacements(custom_dirichlet_bc_info)
            )
        else:
            ## return (get_dirichlet_bc_info(self.problem.mesh[0].points, combined_checks, combined_displacements),
            ## predicted_displacements,)
            dirichlet_bc_info, predicted_displacements = (
                self.get_dirichlet_bc_info_and_predicted_displacements(
                    self.custom_dirichlet_bc_info
                )
            )
        print(f"DirichletBCInfo time: {time.time()-start1}")

        start2 = time.time()
        ## Hu: run_simulation_step(self, problem, dirichlet_bc_info, initial_guess, save_path=None)
        problem, sol_list, res_val, avg_stress = self.run_simulation_step(
            copy.deepcopy(self.problem), dirichlet_bc_info, predicted_displacements, save_path
        )
        print(f"Simulation time: {time.time()-start2}")

        if res_val <= 1:
            self.problem = problem
            self.prev_sol_list = onp.copy(self.sol_list)
            self.sol_list = onp.array(sol_list)
            for press in self.presses:
                press.update()
            self.step += 1

        self.res_vals.append(res_val)
        # self.avg_stresses.append(avg_stress)
