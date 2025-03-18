import jax
import jax.numpy as np

from jax_forge.jax_fem.problem import Problem


# Define the coupling problems.
class ThermalMechanical(Problem):

    def custom_init(self):
        self.fe_u = self.fes[0]
        self.fe_T = self.fes[1]

        # Define parameters
        self.T0 = 293.0  # ambient temperature
        E = 70e3
        nu = 0.3
        self.mu = E / (2.0 * (1.0 + nu))
        self.lmbda = E * nu / ((1 + nu) * (1 - 2 * nu))
        rho = 2700.0  # density
        alpha = 2.31e-5  # thermal expansion coefficient
        self.kappa = alpha * (2 * self.mu + 3 * self.lmbda)
        self.C = 910e-6 * rho  # specific heat per unit volume at constant strain
        self.k = 237e-6  # thermal conductivity

    def set_params(self, params):
        sol_u_old, sol_dT_old, dt = params
        self.internal_vars = [
            self.fe_u.sol_to_grad(sol_u_old),
            self.fe_T.convert_from_dof_to_quad(sol_dT_old),
            dt * np.ones(self.num_cells),
        ]

    def get_universal_kernel(self):

        def strain(u_grad):
            return 0.5 * (u_grad + u_grad.T)

        def stress(u_grad, dT):

            epsilon = 0.5 * (u_grad + u_grad.T)
            sigma = (
                self.lmbda * np.trace(epsilon) * np.eye(self.dim)
                + 2 * self.mu * epsilon
                - self.kappa * dT * np.eye(self.dim)
            )

            return sigma

        def universal_kernel(
            cell_sol_flat, x, cell_shape_grads, cell_JxW, cell_v_grads_JxW, u_grads_old, T_old, dt
        ):
            # cell_sol_flat: (num_nodes*vec + ...,)
            # cell_sol_list: [(num_nodes, vec), ...]
            # x: (num_quads, dim)
            # cell_shape_grads: (num_quads, num_nodes + ..., dim)
            # cell_JxW: (num_vars, num_quads)
            # cell_v_grads_JxW: (num_quads, num_nodes + ..., 1, dim)

            # Split
            cell_sol_list = self.unflatten_fn_dof(cell_sol_flat)
            cell_sol_u, cell_sol_T = cell_sol_list
            cell_shape_grads_list = [
                cell_shape_grads[:, self.num_nodes_cumsum[i]: self.num_nodes_cumsum[i + 1], :]
                for i in range(self.num_vars)
            ]
            cell_shape_grads_u, cell_shape_grads_T = cell_shape_grads_list
            cell_v_grads_JxW_list = [
                cell_v_grads_JxW[:, self.num_nodes_cumsum[i]: self.num_nodes_cumsum[i + 1], :, :]
                for i in range(self.num_vars)
            ]
            cell_v_grads_JxW_u, cell_v_grads_JxW_T = cell_v_grads_JxW_list
            _, cell_JxW_T = cell_JxW[0], cell_JxW[1]

            # Handles the term 'C * (T_crt-T_old)/dt * Q * dx'
            # (1, num_nodes, vec) * (num_quads, num_nodes, 1) -> (num_quads, vec)
            T = np.sum(cell_sol_T[None, :, :] * self.fe_T.shape_vals[:, :, None], axis=1)
            # (num_quads, 1, num_vec) * (num_quads, num_nodes, 1) * (num_quads, 1, 1) 
            # -> (num_nodes, vec)
            val1 = (
                self.C
                / dt
                * np.sum(
                    (T - T_old)[:, None, :]
                    * self.fe_T.shape_vals[:, :, None]
                    * cell_JxW_T[:, None, None],
                    axis=0,
                )
            )

            # Handles the term 'kappa * T0 * tr((epsilon_crt-epsilon_old)/dt) * Q * dx'
            # (num_quads, vec, dim)
            epsilon_old = jax.vmap(strain)(u_grads_old)
            u_grads = np.sum(
                cell_sol_u[None, :, :, None] * cell_shape_grads_u[:, :, None, :], axis=1
            )
            epsilon = jax.vmap(strain)(u_grads)
            # (num_quads,)
            dtr_dt = np.trace((epsilon - epsilon_old) / dt, axis1=1, axis2=2)
            # (num_quads, 1) * (num_quads, num_nodes) * (num_quads, 1) 
            # -> (num_nodes,) -> (num_nodes, vec)
            val2 = (
                self.kappa
                * self.T0
                * np.sum(dtr_dt[:, None] * self.fe_T.shape_vals * cell_JxW_T[:, None], axis=0)[
                    :, None
                ]
            )

            # Handles the term 'k * inner(grad(T_crt),grad(Q)) * dx'
            # (1, num_nodes, vec, 1) * (num_quads, num_nodes, 1, dim) 
            # -> (num_quads, num_nodes, vec, dim)
            # -> (num_quads, vec, dim)
            T_grads = np.sum(
                cell_sol_T[None, :, :, None] * cell_shape_grads_T[:, :, None, :], axis=1
            )
            # (num_quads, 1, vec, dim) * (num_quads, num_nodes, 1, dim) ->  (num_nodes, vec)
            val3 = np.sum(self.k * T_grads[:, None, :, :] * cell_v_grads_JxW_T, axis=(0, -1))

            # Handles the term 'inner(sigma,grad(v)) * dx'
            u_physics = jax.vmap(stress)(u_grads, T)
            # (num_quads, 1, vec, dim) * (num_quads, num_nodes, 1, dim) ->  (num_nodes, vec)
            val4 = np.sum(u_physics[:, None, :, :] * cell_v_grads_JxW_u, axis=(0, -1))

            weak_form = [val4, val1 + val2 + val3]

            return jax.flatten_util.ravel_pytree(weak_form)[0]

        return universal_kernel
