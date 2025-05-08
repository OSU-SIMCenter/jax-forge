import jax
import jax.numpy as np
from jax_forge.jax_fem.problem import Problem


# Define constitutive relationship.
class Plasticity(Problem):
    # The function 'get_tensor_map' overrides base class method. Generally, JAX-FEM
    # solves -div(f(u_grad,alpha_1,alpha_2,...,alpha_N)) = b. Here, we have
    # f(u_grad,alpha_1,alpha_2,...,alpha_N) = sigma_crt(u_crt_grad, epsilon_old, sigma_old),
    # reflected by the function 'stress_return_map'
    def custom_init(self):
        # Override base class method.
        # Initializing total strain and stress.
        self.fe = self.fes[0]
        self.epsilons_old = np.zeros((self.fe.num_cells, self.fe.num_quads, self.fe.vec, self.dim))
        self.sigmas_old = np.zeros_like(self.epsilons_old)
        self.internal_vars = [self.sigmas_old, self.epsilons_old]

    def get_tensor_map(self):
        # Override base class method.
        _, stress_return_map, _, _, _, _ = self.get_maps()
        return stress_return_map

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

        def stress(epsilon):
            E = 165.e3
            nu = 0.3
            mu = E/(2.*(1. + nu))
            lmbda = E*nu/((1+nu)*(1-2*nu))
            sigma = lmbda*np.trace(epsilon)*np.eye(self.dim) + 2*mu*epsilon
            return sigma

        def sig0_temperature(T):
            sig0_temp = ((-10**(-6))*(T)**3) + (0.0026*(T)**2) - (2.0757*T) + (704.81)
            return sig0_temp

        def stress_return_map(u_grad, sigma_old, epsilon_old):
            sig0 = 250.
            epsilon_crt = strain(u_grad)
            epsilon_inc = epsilon_crt - epsilon_old
            sigma_trial = stress(epsilon_inc) + sigma_old
            s_dev = sigma_trial - 1./self.dim*np.trace(sigma_trial)*np.eye(self.dim)
            s_norm = safe_sqrt(3./2.*np.sum(s_dev*s_dev))
            f_yield = s_norm - sig0
            f_yield_plus = np.where(f_yield > 0., f_yield, 0.)
            sigma = sigma_trial - safe_divide(f_yield_plus*s_dev, s_norm)
            return sigma

        def stress_return_map_temp(u_grad, sigma_old, epsilon_old, T_cell):
            # Assume T_cells and strain_rate are defined in the scope
            # sig0 = 250.
            epsilon_crt = strain(u_grad)
            epsilon_inc = epsilon_crt - epsilon_old
            sigma_trial = stress(epsilon_inc) + sigma_old
            s_dev = sigma_trial - 1./self.dim*np.trace(sigma_trial)*np.eye(self.dim)
            s_norm = safe_sqrt(3./2.*np.sum(s_dev*s_dev))
            sig0 = sig0_temperature(T_cell)  # Calculate sig0 for each cell
            f_yield = s_norm - sig0
            f_yield_plus = np.where(f_yield > 0., f_yield, 0.)
            sigma = sigma_trial - safe_divide(f_yield_plus*s_dev, s_norm)
            return sigma

        def von_mises_strain(epsilon):
            a11 = epsilon[0, 0]
            a22 = epsilon[1, 1]
            a33 = epsilon[2, 2]
            epsilon_vm = np.sqrt(0.5 * ((a11 - a22) ** 2 + (a22 - a33) ** 2 + (a33 - a11) ** 2))
            return epsilon_vm

        def plastic_strain(epsilon_vm, T_cell):
            E = 165.e3
            sig0 = sig0_temperature(T_cell)  # Calculate sig0 for each cell
            epsilon_p = epsilon_vm - (sig0/E)
            return epsilon_p

        def von_mises_stress(sigma):
            b11 = sigma[0, 0]
            b22 = sigma[1, 1]
            b33 = sigma[2, 2]
            sigma_vm = np.sqrt(0.5 * ((b11 - b22) ** 2 + (b22 - b33) ** 2 + (b33 - b11) ** 2))
            return sigma_vm

        return strain, stress_return_map, stress_return_map_temp, von_mises_strain, von_mises_stress, plastic_strain

    def stress_strain_fns(self):
        strain, stress_return_map, stress_return_map_temp, von_mises_strain, von_mises_stress, plastic_strain = self.get_maps()
        vmap_strain = jax.vmap(jax.vmap(strain))
        vmap_stress_return_map = jax.vmap(jax.vmap(stress_return_map))
        vmap_stress_return_map_temp = jax.vmap(jax.vmap(stress_return_map_temp))
        vmap_von_mises_strain = jax.vmap(jax.vmap(von_mises_strain))
        vmap_plastic_strain = jax.vmap(jax.vmap(plastic_strain))
        vmap_von_mises_stress = jax.vmap(jax.vmap(von_mises_stress))
        return vmap_strain, vmap_stress_return_map, vmap_stress_return_map_temp, vmap_von_mises_strain, vmap_von_mises_stress, vmap_plastic_strain

    def update_stress_strain(self, sol):
        u_grads = self.fe.sol_to_grad(sol)
        vmap_strain, vmap_stress_rm, vmap_stress_rm_temp, vmap_von_mises_strain, vmap_von_mises_stress, vmap_plastic_strain = self.stress_strain_fns()
        self.sigmas_old = vmap_stress_rm_temp(u_grads, self.sigmas_old, self.epsilons_old, T_array)
        self.epsilons_old = vmap_strain(u_grads)
        self.von_mises_strains = vmap_von_mises_strain(self.epsilons_old)
        self.plastic_strains = vmap_plastic_strain(self.von_mises_strains, T_array)
        self.von_mises_stresses = vmap_von_mises_stress(self.sigmas_old)
        self.internal_vars = [self.sigmas_old, self.epsilons_old]

        # Compare von_mises_strains with critical_strain and store the results
        self.von_mises_comparison = self.von_mises_strains > critical_strain_cells[:, None]
        # Find the indices of cells where any node exceeds the critical strain
        self.cells_exceeding_critical_strain = np.any(self.von_mises_comparison, axis=1)

        # self.von_mises_comparison is a boolean array of shape (1600,)
        # True indicates the cell has at least one node exceeding the critical strain
        if np.any(self.von_mises_comparison):
            print("Recrystallization is started.")
        return self.von_mises_strains, self.plastic_strains, self.von_mises_stresses

    def compute_avg_stress(self):
        # For post-processing only: Compute volume averaged stress.
        # (num_cells*num_quads, vec, dim) * (num_cells*num_quads, 1, 1) -> (vec, dim)
        sigma = np.sum(self.sigmas_old.reshape(-1, self.fe.vec, self.dim) * self.fe.JxW.reshape(-1)[:, None, None], 0)
        vol = np.sum(self.fe.JxW)
        avg_sigma = sigma/vol
        return avg_sigma
