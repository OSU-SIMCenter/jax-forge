import jax
import jax.numpy as np

from jax_forge.jax_fem.problem import Problem

# yield_stress_temps =    np.array([20, 100, 200, 300, 400, 500, 600, 700, 800, 900, 1000, 1100])-20.
# yield_stress_reducs =   np.array([1.00, 0.95, 0.85, 0.75, 0.65, 0.50, 0.30, 0.15, 0.08, 0.05, 0.02, 0.01])

# modulus_temps =     np.array([20, 100, 200, 300, 400, 500, 600, 700, 800, 900, 1000, 1100])-20.
# modulus_reducs =    np.array([1.00, 0.98, 0.95, 0.91, 0.85, 0.78, 0.70, 0.60, 0.45, 0.30, 0.15, 0.07])

# yield_stress_temps = np.array([20, 100, 200, 300, 400, 500, 600, 700, 800, 900, 1000, 1100]) - 20.
# yield_stress_reducs = np.array([1.00, 0.96, 0.88, 0.75, 0.60, 0.43, 0.35, 0.20, 0.08, 0.02, 0.0035, 0.003])

# modulus_temps = yield_stress_temps.copy()
# modulus_reducs = np.array([1.00, 0.985, 0.96, 0.89, 0.78, 0.60, 0.50, 0.30, 0.12, 0.04, 0.01, 0.01])

yield_stress_temps = np.array([20, 100, 200, 300, 400, 500, 600, 700, 800, 900, 1000, 1100, 1200, 1300, 1400])
yield_stress_reducs = np.array([210, 200, 185, 170, 160, 145, 130, 110, 75, 40, 20, 10, 5, 2, 1])/210.

modulus_temps = np.array([20, 90, 150, 200, 260, 320, 370, 430, 480, 540, 590, 650, 700, 760, 820, 900, 1000, 1100, 1200, 1300, 1400])
modulus_reducs = np.array([195, 194, 189, 185, 181, 176, 172, 164, 162, 157, 153, 148, 143, 137, 131, 125, 115, 100, 80, 50, 20])/195.

# Define the coupling problems.
class ThermalMechanical(Problem):

    def custom_init(self):
        self.fe_u = self.fes[0]
        self.fe_T = self.fes[1]

        self.S = 9.842519675 # unity/meters

        # Define parameters
        self.T0 = 293.0  # ambient temperature, K
        self.E = 193.e3 / (self.S**2) # young's modulus, MPa
        self.sig0 = 170. / (self.S**2)
        self.nu = 0.3
        #self.mu = self.E / (2.0 * (1.0 + self.nu))
        #self.lmbda = self.E * self.nu / ((1 + self.nu) * (1 - 2 * self.nu))
        rho = 8000. / (self.S**3) # density, kg/m^3
        #alpha = 17.5e-6  # thermal expansion coefficient, (m/m)/K
        #self.kappa = alpha * (2 * self.mu + 3 * self.lmbda)
        self.C = 500.e-6 * rho  # specific heat per unit volume at constant strain, MJ/kg-K
        self.k = 15.9e-6 / self.S # thermal conductivity, MW/m-K

        self.dt = 0.1

        # MODIFIED FOR PLASTICITY
        self.epsilons_old = np.zeros((len(self.fe_u.cells), self.fe_u.num_quads, self.fe_u.vec, self.dim))
        self.sigmas_old = np.zeros_like(self.epsilons_old)
        self.internal_vars = [
            np.zeros_like(self.epsilons_old),
            np.zeros((len(self.fe_T.cells), self.fe_T.num_quads, self.fe_T.vec)),
            self.dt * np.ones(self.num_cells),
            self.sigmas_old,
            self.epsilons_old,
        ]

    def set_params(self, params):
        sol_u_old, sol_dT_old = params
        self.internal_vars = [
            self.fe_u.sol_to_grad(sol_u_old),
            self.fe_T.convert_from_dof_to_quad(sol_dT_old),
            self.dt * np.ones(self.num_cells),
            self.sigmas_old,
            self.epsilons_old,
        ]

    def set_timestep(self, dt):
        self.dt = dt
        self.internal_vars[2] = self.dt * np.ones(self.num_cells)

    def get_stress_return_map(self):
        # Override base class method.
        _, _, stress_return_map_temp = self.get_maps() # , _, _, _
        return stress_return_map_temp

    def get_maps(self):
        def safe_sqrt(x):
            # np.sqrt is not differentiable at 0
            safe_x = np.where(x > 0., np.sqrt(x), 0.)
            return safe_x

        def safe_divide(x, y):
            return np.where(y == 0., 0., x/y)

        def strain(u_grad):
            epsilon = 0.5*(u_grad + u_grad.T)
            return epsilon

        def stress(epsilon, T_cell):
            E = modulus_temp(T_cell)
            nu = self.nu
            mu = E / (2. * (1. + nu))
            lmbda = E * nu / ((1 + nu) * (1 - 2 * nu))
            sigma = lmbda*np.trace(epsilon)*np.eye(self.dim) + 2*mu*epsilon
            return sigma
        
        def modulus_temp(T):
            return np.interp(T,modulus_temps,modulus_reducs)*self.E
        
        def yield_stress_temp(T):
            return np.interp(T,yield_stress_temps,yield_stress_reducs)*self.sig0

        def stress_return_map(u_grad, sigma_old, epsilon_old):
            # sig0 = 250.
            # epsilon_crt = strain(u_grad)
            # epsilon_inc = epsilon_crt - epsilon_old
            # sigma_trial = stress(epsilon_inc) + sigma_old
            # s_dev = sigma_trial - 1./self.dim*np.trace(sigma_trial)*np.eye(self.dim)
            # s_norm = safe_sqrt(3./2.*np.sum(s_dev*s_dev))
            # f_yield = s_norm - sig0
            # f_yield_plus = np.where(f_yield > 0., f_yield, 0.)
            # sigma = sigma_trial - safe_divide(f_yield_plus*s_dev, s_norm)
            # return sigma
            pass

        def stress_return_map_temp(u_grad, sigma_old, epsilon_old, T_cell):
            # Assume T_cells and strain_rate are defined in the scope
            # sig0 = 250.
            epsilon_crt = strain(u_grad)
            epsilon_inc = epsilon_crt - epsilon_old
            sigma_trial = stress(epsilon_inc,T_cell) + sigma_old
            s_dev = sigma_trial - 1./self.dim*np.trace(sigma_trial)*np.eye(self.dim)
            s_norm = safe_sqrt(3./2.*np.sum(s_dev*s_dev))
            sig0 = yield_stress_temp(T_cell)  # Calculate sig0 for each cell
            f_yield = s_norm - sig0
            f_yield_plus = np.where(f_yield > 0., f_yield, 0.)
            sigma = sigma_trial - safe_divide(f_yield_plus*s_dev, s_norm)
            return sigma

        # def von_mises_strain(epsilon):
        #     a11 = epsilon[0, 0]
        #     a22 = epsilon[1, 1]
        #     a33 = epsilon[2, 2]
        #     epsilon_vm = np.sqrt(0.5 * ((a11 - a22) ** 2 + (a22 - a33) ** 2 + (a33 - a11) ** 2))
        #     return epsilon_vm

        # def plastic_strain(epsilon_vm, T_cell):
        #     # E = 165.e3
        #     sig0 = sig0_temperature(T_cell)  # Calculate sig0 for each cell
        #     epsilon_p = epsilon_vm - (sig0/self.E)
        #     return epsilon_p

        # def von_mises_stress(sigma):
        #     b11 = sigma[0, 0]
        #     b22 = sigma[1, 1]
        #     b33 = sigma[2, 2]
        #     sigma_vm = np.sqrt(0.5 * ((b11 - b22) ** 2 + (b22 - b33) ** 2 + (b33 - b11) ** 2))
        #     return sigma_vm

        return strain, stress_return_map, stress_return_map_temp #, von_mises_strain, von_mises_stress, plastic_strain

    def get_universal_kernel(self):
        
        # def strain(u_grad):
        #     return 0.5*(u_grad + u_grad.T)
        
        stress_map = self.get_stress_return_map()

        # def stress(u_grad, dT):

        #     epsilon = 0.5 * (u_grad + u_grad.T)
        #     sigma = (
        #         self.lmbda * np.trace(epsilon) * np.eye(self.dim)
        #         + 2 * self.mu * epsilon
        #         - self.kappa * dT * np.eye(self.dim)
        #     )

        #     return sigma

        def universal_kernel(
            cell_sol_flat, x, cell_shape_grads, cell_JxW, cell_v_grads_JxW, u_grads_old, T_old, dt, sigmas_old, epsilons_old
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
            # epsilon_old = jax.vmap(strain)(u_grads_old)
            u_grads = np.sum(
                cell_sol_u[None, :, :, None] * cell_shape_grads_u[:, :, None, :], axis=1
            )
            # epsilon = jax.vmap(strain)(u_grads)
            # (num_quads,)
            # dtr_dt = np.trace((epsilon - epsilon_old) / dt, axis1=1, axis2=2)
            # (num_quads, 1) * (num_quads, num_nodes) * (num_quads, 1) 
            # -> (num_nodes,) -> (num_nodes, vec)
            # val2 = (
            #     self.kappa
            #     * self.T0
            #     * np.sum(dtr_dt[:, None] * self.fe_T.shape_vals * cell_JxW_T[:, None], axis=0)[
            #         :, None
            #     ]
            # )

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
            u_physics = jax.vmap(stress_map)(u_grads, sigmas_old, epsilons_old, T)
            # (num_quads, 1, vec, dim) * (num_quads, num_nodes, 1, dim) ->  (num_nodes, vec)
            val4 = np.sum(u_physics[:, None, :, :] * cell_v_grads_JxW_u, axis=(0, -1))

            #weak_form = [val4, val1 + val2 + val3]
            weak_form = [val4, val1 + val3]

            return jax.flatten_util.ravel_pytree(weak_form)[0]

        return universal_kernel
    
    def stress_strain_fns(self):
        strain, stress_return_map, stress_return_map_temp = self.get_maps() # , von_mises_strain, von_mises_stress, plastic_strain
        vmap_strain = jax.vmap(jax.vmap(strain))
        vmap_stress_return_map = jax.vmap(jax.vmap(stress_return_map))
        vmap_stress_return_map_temp = jax.vmap(jax.vmap(stress_return_map_temp))
        # vmap_von_mises_strain = jax.vmap(jax.vmap(von_mises_strain))
        # vmap_plastic_strain = jax.vmap(jax.vmap(plastic_strain))
        # vmap_von_mises_stress = jax.vmap(jax.vmap(von_mises_stress))
        return vmap_strain, vmap_stress_return_map, vmap_stress_return_map_temp # , vmap_von_mises_strain, vmap_von_mises_stress, vmap_plastic_strain

    def update_stress_strain(self, sol_list):
        u_grads = self.fe_u.sol_to_grad(sol_list[0])
        T_vals = self.fe_T.convert_from_dof_to_quad(sol_list[1])
        vmap_strain, vmap_stress_rm, vmap_stress_rm_temp = self.stress_strain_fns() # , vmap_von_mises_strain, vmap_von_mises_stress, vmap_plastic_strain

        self.sigmas_old = vmap_stress_rm_temp(u_grads, self.sigmas_old, self.epsilons_old, T_vals)
        self.epsilons_old = vmap_strain(u_grads)

        self.internal_vars = [
            u_grads,
            T_vals,
            self.dt * np.ones(self.num_cells),
            self.sigmas_old,
            self.epsilons_old,
        ]

        # self.von_mises_strains = vmap_von_mises_strain(self.epsilons_old)
        # self.plastic_strains = vmap_plastic_strain(self.von_mises_strains, T_array)
        # self.von_mises_stresses = vmap_von_mises_stress(self.sigmas_old)
        
        # self.internal_vars = [self.sigmas_old, self.epsilons_old]

        # Compare von_mises_strains with critical_strain and store the results
        # self.von_mises_comparison = self.von_mises_strains > critical_strain_cells[:, None]
        # Find the indices of cells where any node exceeds the critical strain
        # self.cells_exceeding_critical_strain = np.any(self.von_mises_comparison, axis=1)

        # self.von_mises_comparison is a boolean array of shape (1600,)
        # True indicates the cell has at least one node exceeding the critical strain
        # if np.any(self.von_mises_comparison):
        #     print("Recrystallization is started.")
        # return self.von_mises_strains, self.plastic_strains, self.von_mises_stresses

    def compute_avg_stress(self):
        # For post-processing only: Compute volume averaged stress.
        # (num_cells*num_quads, vec, dim) * (num_cells*num_quads, 1, 1) -> (vec, dim)
        sigma = np.sum(self.sigmas_old.reshape(-1, self.fe_u.vec, self.dim) * self.fe_u.JxW.reshape(-1)[:, None, None], 0)
        vol = np.sum(self.fe_u.JxW)
        avg_sigma = sigma/vol
        return avg_sigma
    
    def compute_nodal_stresses(self):
        nodal_stresses = np.zeros((len(self.fe_u.mesh.points),3,3))
        nodal_stresses = nodal_stresses.at[self.fe_u.mesh.cells].add(self.sigmas_old.mean(axis=1)[:,None,...])
        nodal_stresses /= np.unique(self.fe_u.mesh.cells,return_counts=True)[1][:,None,None]
        return nodal_stresses
    
    def compute_nodal_strains(self):
        nodal_stresses = np.zeros((len(self.fe_u.mesh.points),3,3))
        nodal_stresses = nodal_stresses.at[self.fe_u.mesh.cells].add(self.epsilons_old.mean(axis=1)[:,None,...])
        nodal_stresses /= np.unique(self.fe_u.mesh.cells,return_counts=True)[1][:,None,None]
        return nodal_stresses
