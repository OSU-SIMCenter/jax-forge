import numpy as onp
from jax_forge.jax_fem.solver import solver
from jax_forge.jax_fem.utils import save_sol
import os
import time

from jax_forge.utils.utils import get_dirichlet_bc_info
from jax_forge.lib.press import Press
from jax_forge.lib.thermal_mechanical import ThermalMechanical
from jax_forge.lib.mesh_container import MeshContainer

import copy


class ThermalMechanicalSim:
    def __init__(
        self,
        problem: "ThermalMechanical",
        presses: "list[Press]",
        mesh: "MeshContainer",
        data_dir: "str|None",
        custom_plasticity_dirichlet_bc_info: "list|None",
        custom_thermal_dirichlet_bc_info: "list|None",
    ):
        self.problem = problem
        self.presses = presses
        self.surface_inds = onp.unique(mesh.extract_faces())
        self.data_dir = data_dir
        self.sol_list = [
            0 * onp.ones((len(problem.mesh[0].points), problem.vec[0])),
            0 * onp.ones((len(problem.mesh[1].points), problem.vec[1])),
        ]
        self.prev_sol_list = [onp.copy(self.sol_list[0]), onp.copy(self.sol_list[1])]
        self.res_vals = []
        # self.avg_stresses = []
        self.dt = 0.1
        self.step = 0
        self.custom_plasticity_dirichlet_bc_info = custom_plasticity_dirichlet_bc_info
        self.custom_thermal_dirichlet_bc_info = custom_thermal_dirichlet_bc_info

    def get_plasticity_dirichlet_bc_info_and_predicted_displacements(
        self, custom_plasticity_dirichlet_bc_info=None
    ):
        predicted_displacements = onp.copy(self.sol_list[0])
        combined_displacements = onp.repeat(predicted_displacements[onp.newaxis, ...], 3, axis=0)
        combined_checks = onp.zeros(combined_displacements[..., 0].shape, dtype=bool)
        for press in self.presses:
            checks, displacements = press.get_checks_and_displacements(
                self.problem, [self.sol_list[0]], [self.prev_sol_list[0]]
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

        if custom_plasticity_dirichlet_bc_info:
            custom_checks = custom_plasticity_dirichlet_bc_info[0]
            custom_vecs = custom_plasticity_dirichlet_bc_info[1]
            custom_displacements = custom_plasticity_dirichlet_bc_info[2]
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
        # print(combined_checks.shape)
        # print(onp.sum(combined_checks,axis=1))
        # any_checks = combined_checks.any(axis=0)
        # print(onp.sum(any_checks))
        # print("COMBINED_DISPLACEMENTS")
        # print(combined_displacements.shape)
        # print(combined_displacements[combined_checks])
        # print((combined_displacements-self.sol_list[0])[combined_checks])
        # print("PREDICTED_DISPLACEMENTS")
        # print(predicted_displacements.shape)
        # print(predicted_displacements)
        # print(predicted_displacements[any_checks])
        # print((predicted_displacements-self.sol_list[0])[any_checks])

        return (
            get_dirichlet_bc_info(
                self.problem.mesh[0].points, combined_checks, combined_displacements
            ),
            predicted_displacements,
        )

    def get_thermal_dirichlet_bc_info_and_predicted_temperature_differences(
        self, custom_thermal_dirichlet_bc_info=None
    ):
        checks = onp.full((1, self.problem.mesh[1].points.shape[0]), False)
        checks[0][self.surface_inds] = True
        temperature_differences = onp.zeros(checks.shape)[..., onp.newaxis]

        if custom_thermal_dirichlet_bc_info:
            custom_checks = custom_thermal_dirichlet_bc_info[0]
            custom_vecs = custom_thermal_dirichlet_bc_info[1]
            custom_temperature_differences = custom_thermal_dirichlet_bc_info[2]
            temperature_differences[0][custom_checks[0]] = custom_temperature_differences[0][
                custom_checks[0]
            ]
            checks[0][custom_checks[0]] = custom_checks[0][custom_checks[0]]

        predicted_temperature_differences = onp.copy(self.sol_list[1])
        predicted_temperature_differences[checks[0]] = temperature_differences[0][checks[0]]

        # print("CHECKS")
        # print(checks.shape)
        # print(onp.sum(checks))
        # print("TEMPERATURE_DIFFS")
        # print(temperature_differences.shape)
        # print(temperature_differences[0][checks[0]][...,0])
        # print("PREDICTED_TEMPERATURE_DIFFS")
        # print(predicted_temperature_differences.shape)
        # print(predicted_temperature_differences[...,0])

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

        start1 = time.time()
        if custom_plasticity_dirichlet_bc_info:
            plasticity_dirichlet_bc_info, predicted_displacements = (
                self.get_plasticity_dirichlet_bc_info_and_predicted_displacements(
                    custom_plasticity_dirichlet_bc_info
                )
            )
        else:
            plasticity_dirichlet_bc_info, predicted_displacements = (
                self.get_plasticity_dirichlet_bc_info_and_predicted_displacements(
                    self.custom_plasticity_dirichlet_bc_info
                )
            )
        if custom_thermal_dirichlet_bc_info:
            thermal_dirichlet_bc_info, predicted_temperature_differences = (
                self.get_thermal_dirichlet_bc_info_and_predicted_temperature_differences(
                    custom_thermal_dirichlet_bc_info
                )
            )
        else:
            thermal_dirichlet_bc_info, predicted_temperature_differences = (
                self.get_thermal_dirichlet_bc_info_and_predicted_temperature_differences(
                    self.custom_thermal_dirichlet_bc_info
                )
            )
        dirichlet_bc_info = [plasticity_dirichlet_bc_info, thermal_dirichlet_bc_info]
        initial_guess = [predicted_displacements, predicted_temperature_differences]
        print(f"DirichletBCInfo: {time.time()-start1}")

        start2 = time.time()
        problem, sol_list, res_val, avg_stress = self.run_simulation_step(
            copy.deepcopy(self.problem), dirichlet_bc_info, initial_guess, save_path
        )
        print(f"Simulation: {time.time()-start2}")

        if res_val <= 1:
            self.problem = problem
            self.prev_sol_list = [onp.copy(self.sol_list[0]), onp.copy(self.sol_list[1])]
            self.sol_list = [onp.array(sol_list[0]), onp.array(sol_list[1])]
            for press in self.presses:
                press.update()
            self.step += 1

        self.res_vals.append(res_val)
        # self.avg_stresses.append(avg_stress)

    def run_simulation_step(self, problem, dirichlet_bc_info, initial_guess, save_path=None):
        problem.set_params([self.sol_list[0], self.sol_list[1], self.dt])
        problem.fes[0].update_Dirichlet_boundary_conditions(dirichlet_bc_info[0])
        problem.fes[1].update_Dirichlet_boundary_conditions(dirichlet_bc_info[1])
        # Original CG/jacobi block (only works for symmetric positive-definite systems):
        # solver_options = {"petsc_solver": {"ksp_type": "cg", "pc_type": "jacobi"}, "initial_guess": initial_guess}
        # Switched to GMRES/eisenstat to match plasticity_sim, which handles non-symmetric systems from cogging:
        solver_options = {
            "petsc_solver": {
                "ksp_type": "gmres",
                "pc_type": "eisenstat",
                "ksp_gmres_restart": 30,
                "ksp_rtol": 1e-4,
                "ksp_max_it": 1000,
                "ksp_monitor": None,
            },
            "initial_guess": initial_guess,
        }
        # solver_options = {'petsc_solver': {'ksp_type': 'bcgsl', 'pc_type': 'ilu'}, 'initial_guess': initial_guess}
        # solver_options = {'jax_solver': {'precond': True}, 'initial_guess': initial_guess}
        # solver_options = {'petsc_solver': {}, 'initial_guess': initial_guess}
        # solver_options = {'initial_guess': initial_guess}
        sol_list, res_val = solver(problem, solver_options)
        # problem.update_stress_strain(sol_list[0])
        # avg_stress = problem.compute_avg_stress()
        if save_path:
            save_sol(problem.fes[0], sol_list[0], save_path)
        return problem, sol_list, res_val, None
