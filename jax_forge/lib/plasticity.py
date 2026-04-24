import jax
import jax.numpy as np
from jax_forge.jax_fem.experimental.safe_grad import safe_sqrt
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
        self.F_old = np.repeat(
            np.repeat(np.eye(self.dim)[None, None, :, :], len(self.fe.cells), axis=0),
            self.fe.num_quads, axis=1)
        self.Be_old = np.array(self.F_old)
        self.alpha_old = np.zeros((len(self.fe.cells), self.fe.num_quads))
        self.internal_vars = [self.F_old, self.Be_old, self.alpha_old]

    def get_tensor_map(self):
        # Override base class method.
        _, stress_return_map = self.get_maps()
        print(self.get_maps())
        return stress_return_map

    def get_maps(self):
        def safe_sqrt(x):
            # np.sqrt is not differentiable at 0
            safe_x = np.where(x > 0.0, np.sqrt(x), 0.0)
            return safe_x

        def safe_divide(x, y):
            return np.where(y == 0.0, 0.0, x / y)

        def strain(u_grad):
            epsilon = 0.5 * (u_grad + u_grad.T)
            return epsilon

        def stress(epsilon):
            E = 70.0e3
            nu = 0.3
            mu = E / (2.0 * (1.0 + nu))
            lmbda = E * nu / ((1 + nu) * (1 - 2 * nu))
            sigma = lmbda * np.trace(epsilon) * np.eye(self.dim) + 2 * mu * epsilon
            return sigma

        def stress_return_map(u_grad, F_old, Be_old, alpha_old):
            sig0 = 250.0
            F = np.eye(self.dim) + u_grad
            F_old_inv = np.linalg.inv(F_old)
            f = F @ F_old_inv
            Be_trial = f @ Be_old @ f.T
            J = np.linalg.det(F)
            Be_dev = J**(-2.0/3.0) * Be_trial
            s_trial = mu * (Be_dev - 1.0/self.dim * np.trace(Be_dev) * np.eye(self.dim))
            s_norm = safe_sqrt(3.0/2.0 * np.sum(s_trial * s_trial))
            f_yield = s_norm - sig0
            f_yield_plus = np.where(f_yield > 0.0, f_yield, 0.0)
            delta_gamma = safe_divide(f_yield_plus, 2.0*mu + 2.0/3.0)
            n = safe_divide(s_trial, s_norm)
            s = s_trial - 2.0*mu*delta_gamma*n
            p = lmbda * np.log(J) / J
            sigma = s/J + p*np.eye(self.dim)
            return sigma

        return strain, stress_return_map

    def stress_strain_fns(self):
        strain, stress_return_map = self.get_maps()
        vmap_strain = jax.vmap(jax.vmap(strain))
        vmap_stress_return_map = jax.vmap(jax.vmap(stress_return_map))
        return vmap_strain, vmap_stress_return_map

    def update_stress_strain(self, sol):
        u_grads = self.fe.sol_to_grad(sol)
        vmap_strain, vmap_stress_rm = self.stress_strain_fns()
        self.sigmas_old = vmap_stress_rm(u_grads, self.F_old, self.Be_old, self.alpha_old)
        self.F_old = jax.vmap(jax.vmap(lambda u_grad: np.eye(self.dim) + u_grad))(u_grads)
        self.internal_vars = [self.F_old, self.Be_old, self.alpha_old]

    def compute_avg_stress(self):
        # For post-processing only: Compute volume averaged stress.
        # (num_cells*num_quads, vec, dim) * (num_cells*num_quads, 1, 1) -> (vec, dim)
        sigma = np.sum(
            self.sigmas_old.reshape(-1, self.fe.vec, self.dim)
            * self.fe.JxW.reshape(-1)[:, None, None],
            0,
        )
        vol = np.sum(self.fe.JxW)
        avg_sigma = sigma / vol
        return avg_sigma
