import jax
import jax.numpy as np
import numpy as onp

from jax_forge.jax_fem.problem import Problem


# yield_stress_temps = np.array([20, 100, 200, 300, 400, 500, 600, 700, 800, 900, 1000, 1100, 1200, 1300, 1400])
# yield_stress_reducs = np.array([210, 200, 185, 170, 160, 145, 130, 110, 75, 40, 20, 10, 5, 2, 1])/210.

# modulus_temps = np.array([20, 90, 150, 200, 260, 320, 370, 430, 480, 540, 590, 650, 700, 760, 820, 900, 1000, 1100, 1200, 1300, 1400])
# modulus_reducs = np.array([195, 194, 189, 185, 181, 176, 172, 164, 162, 157, 153, 148, 143, 137, 131, 125, 115, 100, 80, 50, 20])/195.


### HU: 15-5PH -- 20~600 are correct (317)
yield_stress_temps = np.array([20, 200, 300, 400, 500, 600, 700, 800, 900, 1000, 1100, 1200, 1300, 1400])
yield_stress_reducs = np.array([1172, 1048, 965, 869, 634, 317, 280, 250, 130, 90, 45, 22, 11, 5])/1172.

### HU: 15-5PH -- 20~600 are correct (0.914)
modulus_temps = np.array([20, 100, 200, 300, 400, 500, 600, 700, 800, 900, 1000, 1100, 1200, 1300, 1400])
modulus_reducs = np.array([1., 0.996, 0.978, 0.963, 0.947, 0.930, 0.914, 0.9, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2, 0.1])


## HU: 15-5PH -- 20~600 are based on ChatGPT, waiting for calibration
Q_temps = np.array([20, 100, 200, 300, 400, 500, 600, 700, 800, 900, 1000, 1100, 1200, 1300, 1400])
Q_reducs = np.array([150., 120., 80., 40., 15., 1., 1., 1., 1., 1., 1., 1., 1., 1., 1.])/150.0

## HU: 15-5PH -- 20~600 are based on ChatGPT, waiting for calibration
b_temps = np.array([20, 100, 200, 300, 400, 500, 600, 700, 800, 900, 1000, 1100, 1200, 1300, 1400])
b_reducs = np.array([25., 20., 12., 8., 4., 1., 1., 1., 1., 1., 1., 1., 1., 1., 1.])/25.


# Define the coupling problems.
class ThermalMechanical(Problem):

    def custom_init(self):
        self.fe_u = self.fes[0]
        self.fe_T = self.fes[1]

        self.S = 9.842519675 # unity/meters

        # Define parameters
        self.T0 = 293.0  # ambient temperature, K
        self.E = 196.e3 / (self.S**2) # young's modulus, MPa
        self.sig0 = 1172. / (self.S**2) # yield stress, MPa
        self.nu = 0.272
        

        ### Hu: Refernce -- https://www.spacematdb.com/spacemat/manudatasheets/15-5_PH_Data_Sheet.pdf
        rho = 7800. / (self.S**3) # density, kg/m^3
        self.alpha_expansion = 11.3e-6  # thermal expansion coefficient, (m/m)/K
        self.mu = self.E / (2.0 * (1.0 + self.nu))
        self.lmbda = self.E * self.nu / ((1 + self.nu) * (1 - 2 * self.nu))
        self.kappa = self.alpha_expansion * (2 * self.mu + 3 * self.lmbda)


        ### Hu: Reference -- https://asm.matweb.com/search/SpecificMaterial.asp?bassnum=MQM15AF
        self.C = 420.e-6 * rho  # specific heat per unit volume at constant strain, MJ/kg-K
        self.k = 17.8e-6 / self.S # thermal conductivity, MW/m-K

        self.dt = 0.1


        self.Chi = 0.85
        self.Q = 150./ (self.S**2)     # Hardening saturation RT
        self.b = 25.      # Hardening rate RT

        # self.yield_stress_temps = np.array([20, 100, 200, 300, 400, 500, 600, 700, 800, 900, 1000, 1100, 1200, 1300, 1400])
        # self.yield_stress_reducs = np.array([210, 200, 185, 170, 160, 145, 130, 110, 75, 40, 20, 10, 5, 2, 1])/210.

        # self.modulus_temps = np.array([20, 90, 150, 200, 260, 320, 370, 430, 480, 540, 590, 650, 700, 760, 820, 900, 1000, 1100, 1200, 1300, 1400])
        # self.modulus_reducs = np.array([195, 194, 189, 185, 181, 176, 172, 164, 162, 157, 153, 148, 143, 137, 131, 125, 115, 100, 80, 50, 20])/195.



        # MODIFIED FOR Finite PLASTICITY
        # Deformation gradient (identity initially)
        self.F_old = np.repeat(np.repeat(np.eye(self.dim)[None, None, :, :], len(self.fe_u.cells), axis=0),
                               self.fe_u.num_quads, axis=1)

        # Elastic left Cauchy-Green tensor (identity initially)
        self.Be_old = np.array(self.F_old)
        
        # Accumulated plastic strain (scalar, zero initially)
        self.alpha_old = np.zeros((len(self.fe_u.cells), self.fe_u.num_quads))
        
        # Shape function gradients at element center for F-bar method
        # (num_cells, num_quads, num_nodes, dim)
        self.shape_grads_center = self.fe_u.shape_grads_center
        self.ugrad_center = np.zeros_like(self.F_old)
        
        self.fe_u.flex_inds = np.arange(len(self.fe_u.cells))
        
        # Material parameters per cell (11 parameters, currently using only 4)
        full_params = np.ones((self.fe_u.num_cells, 11))
        self.thetas = np.repeat(full_params[:, None, :], self.fe_u.num_quads, axis=1)

        # [-2]: dT_old
        # [-1]: dt

        self.internal_vars = [self.F_old, self.Be_old, self.alpha_old, self.shape_grads_center, 
                             self.ugrad_center, self.thetas, np.zeros((len(self.fe_T.cells), self.fe_T.num_quads)),
                             self.dt * np.ones((self.fe_T.num_cells, self.fe_T.num_quads))]

        self.nodes_to_compare = None
        self.target_displacement = None


    ## [a1, a2, a3, a4, a5, thetas, T_old, dt]
    def set_params(self, params):
        print("Update sol_u_old and sol_dT_old ...")
        int_vars, scale, sol, rho_ini, sol_dT_old = params

        scale = jax.lax.stop_gradient(scale)
        int_vars = jax.lax.stop_gradient(int_vars)
        sol = jax.lax.stop_gradient(sol)

        self.scale = scale
        a1, a2, a3, a4, a5, a6, a7, a8 = int_vars
        # p_mag = self.pressure_mag * np.ones((len(self.boundary_inds_list[0]), self.fes[0].num_face_quads))

        ### Hu: TODO: This unnecessary right now
        # scales = scale * np.ones((len(self.boundary_inds_list[0]), self.fes[0].num_face_quads))
        scales = scale * onp.ones((len(self.fes[0].cells), self.fes[0].num_quads))

        # self.update_nanson_scale(sol)
        # sol_quad_surface = self.fes[0].convert_from_dof_to_face_quad(sol, self.boundary_inds_list[0])
        # norm_quad_surface = self.fes[0].get_physical_surface_norm(sol_quad_surface, self.boundary_inds_list[0])
        # self.internal_vars_surfaces = [[scales, norm_quad_surface]]

        full_params = np.ones((self.fe_u.num_cells, len(rho_ini)))
        full_params = full_params.at[self.fe_u.flex_inds].set(rho_ini)
        self.thetas = np.repeat(full_params[:, None, :], self.fe_u.num_quads, axis=1)


        self.internal_vars = [a1, a2, a3, a4, a5, self.thetas,
                             self.fe_T.convert_from_dof_to_quad(sol_dT_old),
                             self.dt * np.ones((self.fe_T.num_cells, self.fe_T.num_quads))]

    def set_temp_params(self, params):
        sol_u_old, sol_dT_old = params
        self.internal_vars[-2] = self.fe_T.convert_from_dof_to_quad(sol_dT_old)
    

    def set_timestep(self, dt):
        self.dt = dt
        self.internal_vars[-1] = self.dt * np.ones((self.fe_T.num_cells, self.fe_T.num_quads))


    def get_maps(self):
        """Define constitutive model and post-processing functions"""
        def modulus_temp(T):
                T = np.asarray(T).reshape(())
                return np.interp(T, modulus_temps, modulus_reducs)*self.E
        
        def yield_stress_temp(T):
            T = np.asarray(T).reshape(())
            return np.interp(T, yield_stress_temps, yield_stress_reducs)*self.sig0

        
        # def get_partial_tensor_map(F_old, be_old, alpha_old, shape_grads_center, ugrad0, theta):
        def get_partial_tensor_map(F_old, be_old, alpha_old, shape_grads_center, ugrad0, theta, T_old, dt):
            """
            J2 plasticity with nonlinear isotropic hardening
            F-bar method for volumetric locking prevention
            """
            ### Hu: Change it to temperature-dependent
            
            # Material parameters
            # E = 100.e3   # Young's modulus
            # sig0 = 100.0 # Initial yield stress
            # K = E / (3. * (1. - 2. * self.nu))  # Bulk modulus
            # G = E / (2. * (1. + self.nu))      # Shear modulus
            
            # Temperature-dependent Material parameters
            K = modulus_temp(T_old) / (3. * (1. - 2. * self.nu))
            G = modulus_temp(T_old) / (2. * (1. + self.nu))      # Shear modulus
            sig0 = yield_stress_temp(T_old)

            

            def first_PK_stress(u_grad):
                """Compute first Piola-Kirchhoff stress P = τ F^{-T}"""
                F, _, _, tau, _, _ = return_map(u_grad)
                
                ### P -- first PK stress; tau -- Kirchhoff stress
                P = tau @ np.linalg.inv(F).T
                return P

            def update_int_vars(u_grad):
                """Update internal variables after converged increment"""
                F, be_bar, alpha, _, ugrad0_updated, Delta_gamma_final = return_map(u_grad)
                return F, be_bar, alpha, shape_grads_center, ugrad0_updated, theta

            def compute_cauchy_stress(u_grad):
                """Compute Cauchy stress σ = (1/J) τ"""
                F, _, _, tau, _, _ = return_map(u_grad)
                J = np.linalg.det(F)
                sigma = (1. / J) * tau
                return sigma

            def compute_lagrangian_strain(u_grad):
                """Compute Green-Lagrange strain E = 0.5(F^T F - I)"""
                F = u_grad + np.eye(self.dim)
                strain = 0.5 * (F @ F.T - np.eye(self.dim))
                return strain

            # def compute_logarithmic_strain(u_grad):
            #     """Compute logarithmic (Hencky) strain ε = 0.5 ln(F F^T)"""
            #     F, be_updated, _, _, _, _ = return_map(u_grad)
            #     e_val, e_vec = np.linalg.eigh(F @ F.T)  # Spectral decomposition
            #     log_strain = 0.5 * (e_vec @ np.diag(np.log(e_val)) @ e_vec.T)
                
            #     # Separate diagonal and off-diagonal components
            #     ldg = np.eye(self.dim) * log_strain
            #     loff = 2. * (log_strain - ldg)
            #     log_st = ldg + loff
            #     return log_st


            def compute_detla_gamma(u_grad):
                _, _, _, _, _, Delta_gamma_final = return_map(u_grad)
                return Delta_gamma_final

            # def get_tau(F, be_bar):
            def get_tau(F, be_bar, T_old):
                """Compute Kirchhoff stress from elastic left Cauchy-Green"""
                J = np.linalg.det(F)
                ## Hu: Eq. (70) & Eq. (71)
                # tau = 0.5 * K * (J**2 - 1.) * np.eye(self.dim) + G * deviatoric(be_bar)

                p = 0.5 * K * (J**2 - 1.)/J
                s = G * deviatoric(be_bar)

                beta = modulus_temp(T_old)/(1.0 - 2.0*self.nu)*self.alpha_expansion

                tau = J*(p - beta*T_old)*np.eye(self.dim) + s


                return tau

            def deviatoric(A):
                """Deviatoric part of tensor A"""
                return A - 1. / self.dim * np.trace(A) * np.eye(self.dim)

            def K_fun(a):
                """Nonlinear isotropic hardening: K(α) = Q(1 - exp(-bα))"""
                nonlinear = self.Q * (1. - np.exp(-self.b * a))
                return nonlinear

            def return_map(u_grad):
                """
                Radial return mapping algorithm for J2 plasticity
                F-bar method for near-incompressibility
                """
                # Modified deformation gradient (F-bar method)
                ### Hu: Eq. (9) -- be: elastic part of left Cauchy-Green tensors
                be_bar_old = (np.linalg.det(F_old)**(-2. / 3.)) * be_old


                Fact = u_grad + np.eye(self.dim)
                F0 = ugrad0 + np.eye(self.dim)

                
                F = ((np.linalg.det(F0) / np.linalg.det(Fact))**(1. / 3.)) * Fact


                ### Hu: Eq. (9.3.5) -- f: relative deformation gradient
                ### Hu: Eq. (9.3.5) -- f_bar: volume-preserving deformation gradient
                F_old_inv = np.linalg.inv(F_old)
                f = F @ F_old_inv   # Incremental deformation gradient
                
                
                # Elastic predictor (9.3.14)
                f_bar = (np.linalg.det(f)**(-1. / 3.)) * f    # Eq. (68)
                be_bar_trial = f_bar @ be_bar_old @ f_bar.T   # Eq. (68)
                s_trial = G * deviatoric(be_bar_trial)        # Eq. (70)/(24)
                # Coefficient for Return-mapping algorithm
                Ie_bar = (1. / 3.) * np.trace(be_bar_trial)
                G_bar = Ie_bar * G
                

                # Check yield condition
                # Eq. (73)
                yield_f_trial = np.linalg.norm(s_trial) - np.sqrt(2. / 3.) * (sig0 + K_fun(alpha_old))
                
                # Plastic corrector (if yielding)
                Delta_gamma = np.where(yield_f_trial > 0., newton_conv_mod(s_trial, be_bar_trial), 0.)
                direction = np.where(Delta_gamma > 0., s_trial / np.linalg.norm(s_trial), 0.)
                
                # Updated stress and internal variables
                s = s_trial - 2. * G_bar * Delta_gamma * direction
                alpha = alpha_old + np.sqrt(2. / 3.) * Delta_gamma
                be_bar = (s / G) + Ie_bar * np.eye(self.dim)   # Eq. (9.3.33)
                
                # tau = get_tau(F, be_bar)
                tau = get_tau(F, be_bar, T_old)

                be_updated = be_bar * (np.linalg.det(F)**(2. / 3.))
                
                return F, be_updated, alpha, tau, ugrad0, Delta_gamma

            def newton_conv_mod(s_trial, be_bar_trial):
                """
                Newton-Raphson iteration for plastic multiplier Δγ
                Solves: ||s_trial|| - √(2/3)[σ_0 + K(α)] - 2G̅Δγ = 0
                """
                Ie_bar = (1. / 3.) * np.trace(be_bar_trial)
                G_bar = Ie_bar * G

                def implicit_residual(d_gamma):
                    """Consistency condition residual"""
                    alpha_eval = alpha_old + np.sqrt(2. / 3.) * d_gamma
                    stress_dgamma = np.where(alpha_eval > 0., K_fun(alpha_eval), 0.)
                    res = (np.linalg.norm(s_trial) - np.sqrt(2. / 3.) * sig0
                           - (np.sqrt(2. / 3.) * stress_dgamma + 2. * G_bar * d_gamma))
                    return res

                def body_fun(carry, _):
                    """Newton iteration body"""
                    d_gamma, converged = carry
                    res = implicit_residual(d_gamma)
                    res_grad = jax.grad(implicit_residual)(d_gamma)
                    
                    # Update only if not converged
                    d_gamma_u = jax.lax.cond(converged, lambda d: d, lambda d: d - (res / res_grad), d_gamma)

                    # Check convergence
                    res = implicit_residual(d_gamma_u)
                    converged_updated = np.linalg.norm(res) < tol
                    return (d_gamma_u, converged_updated), None

                tol = 1.e-6
                max_iters = 50
                init_d_gamma = 0.0
                carry_init = (init_d_gamma, False)

                ## Hu: lax.scan(f, init, xs, length=None)
                ## Hu: f(carry, x) → (carry_new, y)
                # Fixed-point iteration using scan
                (d_gamma_final, _), _ = jax.lax.scan(body_fun, carry_init, None, length=max_iters)

                return d_gamma_final

            return (first_PK_stress, update_int_vars, compute_cauchy_stress, compute_lagrangian_strain,
                    compute_detla_gamma)

        
        def tensor_map(u_grad, F_old, Be_old, alpha_old, shape_grads_center, ugrad0, thetas, T_old, dt):
            first_PK_stress, _, _, _, _ = get_partial_tensor_map(F_old, Be_old, alpha_old, shape_grads_center,
                                                                 ugrad0, thetas, T_old, dt)
            return first_PK_stress(u_grad)

        def update_int_vars_map(u_grad, F_old, Be_old, alpha_old, shape_grads_center, ugrad0, thetas, T_old, dt):
            _, update_int_vars, _, _, _ = get_partial_tensor_map(F_old, Be_old, alpha_old, shape_grads_center,
                                                                 ugrad0, thetas, T_old, dt)
            return update_int_vars(u_grad)

        def compute_cauchy_stress_map(u_grad, F_old, Be_old, alpha_old, shape_grads_center, ugrad0, thetas, T_old, dt):
            _, _, compute_cauchy_stress, _, _ = get_partial_tensor_map(F_old, Be_old, alpha_old, shape_grads_center,
                                                                       ugrad0, thetas, T_old, dt)
            return compute_cauchy_stress(u_grad)

        def compute_lagrangian_strain_map(u_grad, F_old, Be_old, alpha_old, shape_grads_center, ugrad0, thetas, T_old, dt):
            _, _, _, compute_lagrangian_strain, _ = get_partial_tensor_map(F_old, Be_old, alpha_old, shape_grads_center,
                                                                           ugrad0, thetas, T_old, dt)
            return compute_lagrangian_strain(u_grad)

        def compute_detla_gamma_map(u_grad, F_old, Be_old, alpha_old, shape_grads_center, ugrad0, thetas, T_old, dt):
            _, _, _, _, compute_detla_gamma = get_partial_tensor_map(F_old, Be_old, alpha_old, shape_grads_center,
                                                                            ugrad0, thetas, T_old, dt)
            return compute_detla_gamma(u_grad)
            
        return (tensor_map, update_int_vars_map, compute_cauchy_stress_map, compute_lagrangian_strain_map,
                compute_detla_gamma_map)



    def get_stress_return_map(self):
        """Get first Piola-Kirchhoff stress map"""
        stress_return_map, _, _, _, _ = self.get_maps()
        return stress_return_map

    def get_update_int_vars_map(self):
        '''Get updated values for flow stress'''
        _, int_vars_map, _, _, _ = self.get_maps()
        return int_vars_map


    def get_cauchy_stress_map(self):
        """Get Cauchy stress map for future tau"""
        _, _, cauchy_return_map, _, _ = self.get_maps()
        return cauchy_return_map

    def get_detla_gamma_map(self):
        '''Get detal_gammp map for D_mech'''
        _, _, _, _, detla_gamma_map = self.get_maps()
        return detla_gamma_map


    def get_universal_kernel(self):
        stress_return_map = self.get_stress_return_map()
        int_vars_map = self.get_update_int_vars_map()
        cauchy_return_map = self.get_cauchy_stress_map()
        detla_gamma_map = self.get_detla_gamma_map()

        def get_J(u_grad):
            F = u_grad + np.eye(self.dim)
            J = np.linalg.det(F)
            return J

        def get_tau(cauchy_stress, J):
            return cauchy_stress*J
        vmap_get_tau = jax.vmap(get_tau, in_axes=(0, 0))


        def K_fun(a):
            """Nonlinear isotropic hardening: K(α) = Q(1 - exp(-bα))"""
            nonlinear = self.Q * (1. - np.exp(-self.b * a))
            return nonlinear
        vmap_K_fun = jax.vmap(K_fun)

        def deviatoric(A):
            """Deviatoric part of tensor A"""
            return A - 1. / self.dim * np.trace(A) * np.eye(self.dim)
        vmap_deviatoric =  jax.vmap(deviatoric)


        def safe_frob_norm(A):
            eps=1e-8
            return np.sqrt(np.sum(A*A) + eps)
        vmap_safe_frob_norm = jax.vmap(safe_frob_norm)


        def compute_lagrangian_strain(u_grad):
            """Compute Green-Lagrange strain E = 0.5(F^T F - I)"""
            F = u_grad + np.eye(self.dim)
            strain = 0.5 * (F @ F.T - np.eye(self.dim))
            return strain
        vmap_compute_lagrangian_strain = jax.vmap(compute_lagrangian_strain)

        def F_to_lagrangian_strain(F):
            return 0.5 * (F @ F.T - np.eye(self.dim))
        vmap_F_to_lagrangian_strain = jax.vmap(F_to_lagrangian_strain)

        def yield_stress_temp(T):
            T = np.asarray(T).reshape(())
            return np.interp(T, yield_stress_temps, yield_stress_reducs)*self.sig0

        ## [u, T]
        ## [a1, a2, a3, a4, a5, thetas, T_old, dt]
        def universal_kernel(
            cell_sol_flat, x, cell_shape_grads, cell_JxW, cell_v_grads_JxW, *cell_internal_vars):
            # cell_sol_flat: (num_nodes*vec + ...,)
            # cell_sol_list: [(num_nodes, vec), ...]
            # x: (num_quads, dim)
            # cell_shape_grads: (num_quads, num_nodes + ..., dim)
            # cell_JxW: (num_vars, num_quads)
            # cell_v_grads_JxW: (num_quads, num_nodes + ..., 1, dim)

            # F_old, be_old, alpha_old, shape_grads_center, ugrad0, theta, T_old, dt = cell_internal_vars
            a1, a2, a3, a4, a5, a6, T_old, dt = cell_internal_vars
            shape_grads_center = a4

            # print("a1: {0}, a2: {1}, a3:{2}, a4:{3}, a5:{4}, a6:{5}, T_old:{6}, dt:{7}".format(a1.shape, a2.shape, a3.shape, a4.shape, a5.shape, a6.shape, T_old.shape, dt.shape))

            # Split
            cell_sol_list = self.unflatten_fn_dof(cell_sol_flat)
            cell_sol_u, cell_sol_T = cell_sol_list
            cell_shape_grads_list = [cell_shape_grads[:, self.num_nodes_cumsum[i]: self.num_nodes_cumsum[i + 1], :] for i in range(self.num_vars)]
            cell_shape_grads_u, cell_shape_grads_T = cell_shape_grads_list
            cell_v_grads_JxW_list = [cell_v_grads_JxW[:, self.num_nodes_cumsum[i]: self.num_nodes_cumsum[i + 1], :, :] for i in range(self.num_vars)]
            cell_v_grads_JxW_u, cell_v_grads_JxW_T = cell_v_grads_JxW_list
            _, cell_JxW_T = cell_JxW[0], cell_JxW[1]

            ################################################################################
            ##### Mechanical Part
            ################################################################################
            u_grads = np.sum(cell_sol_u[None, :, :, None] * cell_shape_grads_u[:, :, None, :], axis=1)

            ## Hu: (None, num_nodes, vec, None) * (num_quads, num_nodes, None, dim)
            u_grads_center = cell_sol_u[None, :, :, None] * shape_grads_center[:, :, None, :]
            u_grads_center = np.sum(u_grads_center, axis=1)  ## Hu: (num_quads, 1, vec, dim)
            u_grads_center_reshape = u_grads_center.reshape(-1, self.fe_u.vec, self.dim)  # Hu: (num_quads, vec, dim)

            cell_internal_vars_updated = (a1, a2, a3, a4, u_grads_center_reshape, a6, T_old, dt)


            # Handles the term 'inner(first_PK_stress,grad(v)) * dx'
            # u_physics = jax.vmap(stress_map)(u_grads, sigmas_old, epsilons_old, T, T-T_old)
            u_grads_reshape = u_grads.reshape(-1, self.fe_u.vec, self.dim)


            # tensor_map(u_grad, F_old, Be_old, alpha_old, shape_grads_center, ugrad0, thetas, T_old, dt)
            u_physics = jax.vmap(stress_return_map)(u_grads_reshape, *cell_internal_vars_updated).reshape(u_grads.shape)
            # (num_quads, 1, vec, dim) * (num_quads, num_nodes, 1, dim) ->  (num_nodes, vec)
            val4 = np.sum(u_physics[:, None, :, :] * cell_v_grads_JxW_u, axis=(0, -1))



            ################################################################################
            ##### Thermal Part
            ################################################################################

            # Handles the term 'C * (T_crt-T_old)/dt * Q * dx'
            # (1, num_nodes, vec) * (num_quads, num_nodes, 1) -> (num_quads, vec)
            T = np.sum(cell_sol_T[None, :, :] * self.fe_T.shape_vals[:, :, None], axis=1)

            # print("T:{0}, T_old:{1}".format(T.shape, T_old.shape))
            # (num_quads, 1, num_vec) * (num_quads, num_nodes, 1) * (num_quads, 1, 1) 
            # -> (num_nodes, vec)
            val1 = (self.C/self.dt* np.sum((T - T_old)[:, None, :]
                    * self.fe_T.shape_vals[:, :, None]
                    * cell_JxW_T[:, None, None],
                    axis=0,
                )
            )


            detla_gammas = jax.vmap(detla_gamma_map)(u_grads_reshape, *cell_internal_vars_updated)  # (num_quads, )

            ## Hu: Hybrid explicit/implicit
            K = vmap_K_fun(a3) # (num_quads)
            sig0 = jax.vmap(yield_stress_temp)(T_old) # (num_quads)
            flow_stresses_old = sig0 + K  # (num_quads)

            ## Hu: Totally implicit
            # F, be_bar, alpha, shape_grads_center, ugrad0_updated, theta
            _, _, alphas, _, _, _ = jax.vmap(int_vars_map)(u_grads_reshape, *cell_internal_vars_updated)  # (num_quads, )
            K_new = vmap_K_fun(alphas) # (num_quads)
            sig0_new = jax.vmap(yield_stress_temp)(T)
            flow_stresses_new = sig0_new + K_new  # (num_quads)

            # tmp2 = -detla_gammas*np.sqrt(2. / 3.)*flow_stresses_old/self.dt # (num_quads,)
            tmp2 = -detla_gammas*np.sqrt(2. / 3.)*flow_stresses_new/self.dt # (num_quads,)
            val2 = self.Chi * np.sum(tmp2[:, None, None] * self.fe_T.shape_vals[:, :, None] * cell_JxW_T[:, None, None], axis=0)
            
            
            # ### Note: Elastic expansion
            # epsilon = vmap_compute_lagrangian_strain(u_grads)
            # epsilon_old = vmap_F_to_lagrangian_strain(a1)

            # dtr_dt = np.trace((epsilon - epsilon_old) / self.dt, axis1=1, axis2=2)

            # val2_strain = (
            #     self.kappa
            #     * self.T0
            #     * np.sum(dtr_dt[:, None] * self.fe_T.shape_vals * cell_JxW_T[:, None], axis=0)[
            #         :, None
            #     ]
            # )



            # Handles the term 'kappa * T0 * tr((epsilon_crt-epsilon_old)/dt) * Q * dx'
            # Handles the term 'k * inner(grad(T_crt),grad(Q)) * dx'
            # (1, num_nodes, vec, 1) * (num_quads, num_nodes, 1, dim) 
            # -> (num_quads, num_nodes, vec, dim)
            # -> (num_quads, vec, dim)
            T_grads = np.sum(
                cell_sol_T[None, :, :, None] * cell_shape_grads_T[:, :, None, :], axis=1
            )
            # (num_quads, 1, vec, dim) * (num_quads, num_nodes, 1, dim) ->  (num_nodes, vec)
            val3 = np.sum(self.k * T_grads[:, None, :, :] * cell_v_grads_JxW_T, axis=(0, -1))

            # print("val4", val4.shape)
            # print("val2", val2.shape)
            # print("val1", val1.shape)

            # jax.debug.print("{val1}", val1 = val1)
            # jax.debug.print("{val2:.10f}", val2 = val2)
            # jax.debug.print("{val3}", val3 = val3)
            # jax.debug.print("{val4}", val4 = val4)

            # weak_form = [val4, val1 + val2_strain + val3]
            weak_form = [val4, val1 + val2 + val3]


            # jax.debug.print("min/max val4: {} {}", np.min(val4), np.max(val4))
            # jax.debug.print("min/max val1: {} {}", np.min(val1), np.max(val1))
            # jax.debug.print("min/max val2: {} {}", np.min(val2), np.max(val2))
            # jax.debug.print("min/max val3: {} {}", np.min(val3), np.max(val3))
            return jax.flatten_util.ravel_pytree(weak_form)[0]

        return universal_kernel


    def update_int_vars_gp(self, sol, int_vars):
        """Update internal variables at all Gauss points"""
        _, update_int_vars_map, _, _, _ = self.get_maps()
        vmap_update_int_vars_map = jax.jit(jax.vmap(jax.vmap(update_int_vars_map)))
        
        # Compute displacement gradient at quadrature points
        u_grads1 = (np.take(sol, self.fe_u.cells, axis=0)[:, None, :, :, None] *
                   self.fe_u.shape_grads[:, :, :, None, :])
        u_grads = np.sum(u_grads1, axis=2)
        
        # Compute displacement gradient at element centers
        shape_grads_center = self.fe_u.shape_grads_center
        u_grads1c = (np.take(sol, self.fe_u.cells, axis=0)[:, None, :, :, None] *
                    shape_grads_center[:, :, :, None, :])
        u_gradsc = np.sum(u_grads1c, axis=2)
        
        a1, a2, a3, a4, a5, a6, a7, a8 = int_vars
        int_vars_updated = (a1, a2, a3, a4, u_gradsc, a6, a7, a8)
        
        # print("a1: {0}, a2: {1}, a3:{2}, a4:{3}, a5:{4}, a6:{5}, T_old:{6}, dt:{7}".format(a1.shape, a2.shape, a3.shape, a4.shape, a5.shape, a6.shape, a7.shape, a8.shape))
        # print("u_grads", u_grads.shape)

        updated_int_vars = vmap_update_int_vars_map(u_grads, *int_vars_updated)
        return updated_int_vars


    # def compute_log_strain(self, sol, int_vars):
    #     """Compute logarithmic strain at all Gauss points"""
    #     _, _, _, _, compute_logarithmic_strain = self.get_maps()
    #     vmap_compute_logarithmic_strain = jax.jit(jax.vmap(jax.vmap(compute_logarithmic_strain)))
        
    #     u_grads = (np.take(sol, self.fe_u.cells, axis=0)[:, None, :, :, None] *
    #                self.fe_u.shape_grads[:, :, :, None, :])
    #     u_grads = np.sum(u_grads, axis=2)
        
    #     strain = vmap_compute_logarithmic_strain(u_grads, *int_vars)
    #     return strain

    def compute_stress(self, sol, int_vars):
        """Compute Cauchy stress at all Gauss points"""
        _, _, compute_cauchy_stress, _, _ = self.get_maps()
        vmap_compute_cauchy_stress = jax.jit(jax.vmap(jax.vmap(compute_cauchy_stress)))
        
        u_grads = (np.take(sol, self.fe_u.cells, axis=0)[:, None, :, :, None] *
                   self.fe_u.shape_grads[:, :, :, None, :])
        u_grads = np.sum(u_grads, axis=2)
        
        sigma = vmap_compute_cauchy_stress(u_grads, *int_vars)
        return sigma

    def compute_von_mises(self, s):
        """Compute von Mises equivalent stress"""
        def von_mises(sigma):
            return np.sqrt(0.5 * ((sigma[0][0] - sigma[1][1])**2 + (sigma[1][1] - sigma[2][2])**2 + 
                                  (sigma[2][2] - sigma[0][0])**2) + 
                          3 * ((sigma[0][1])**2 + (sigma[1][2])**2 + (sigma[2][0])**2))

        von_mises_fn = jax.vmap(von_mises)
        return von_mises_fn(s)


    # def compute_nodal_stresses(self):
    #     nodal_stresses = np.zeros((len(self.fe_u.mesh.points),3,3))

    #     nodal_stresses = nodal_stresses.at[self.fe_u.mesh.cells].add(self.sigmas_old.mean(axis=1)[:,None,...])
    #     nodal_stresses /= np.unique(self.fe_u.mesh.cells,return_counts=True)[1][:,None,None]
    #     return nodal_stresses


    def compute_nodal_stresses(self, sigmas_corr):
        nodal_stresses = np.zeros((len(self.fe_u.mesh.points),3,3))

        nodal_stresses = nodal_stresses.at[self.fe_u.mesh.cells].add(sigmas_corr.mean(axis=1)[:,None,...])
        nodal_stresses /= np.unique(self.fe_u.mesh.cells,return_counts=True)[1][:,None,None]
        return nodal_stresses
