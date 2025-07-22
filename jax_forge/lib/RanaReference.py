# Import some useful modules.
import jax
import jax.numpy as np
import os
import matplotlib.pyplot as plt
import math
import jax.random as random
import argparse
import numpy as np_real  # Regular numpy to use for file saving



# Import JAX-FEM specific modules.
from jax_fem.problem import Problem
from jax_fem.solver import solver
from jax_fem.utils import save_sol
from jax_fem.generate_mesh import cylinder_mesh, get_meshio_cell_type, Mesh
from matplotlib.collections import EventCollection




# Specify mesh-related information(first-order hexahedron element).
ele_type = 'HEX8'
cell_type = get_meshio_cell_type(ele_type)
data_dir = os.path.join(os.path.dirname(__file__), 'data')

H=10
R=3.33
meshio_mesh = cylinder_mesh(data_dir=data_dir, R=R, H=H, circle_mesh=5, hight_mesh=20, rect_ratio=0.4)
mesh = Mesh(meshio_mesh.points, meshio_mesh.cells_dict[cell_type])


# Constants
R = 8.314  # Universal gas constant in J/(mol*K)

# Initialize temperature (T) array for each cell
num_cells = 1600
key = random.PRNGKey(0)
# Example temperature array in Kelvin for each cell

temperatures = np.array([1373] * (num_cells // 3) + [1273] * (num_cells // 3) + [1173] * (num_cells // 3 + num_cells % 3))
strain_rates = np.array([0.01] * (num_cells // 3) + [0.1] * (num_cells // 3) + [1] * (num_cells // 3 + num_cells % 3))


shuffled_temperatures = random.permutation(key, temperatures)
shuffled_strain_rates = random.permutation(key, strain_rates)

# T_cells = temperatures
T_cells = shuffled_temperatures
strain_rate = shuffled_strain_rates
#Create a (1600, 3, 3) array where each 3x3 block has the same temperature
T_array = np.array([[[[T] * 3 for _ in range(3)] for _ in range(8)] for T in T_cells])

# Calculate the Zener-Hollomon parameter (Z) for each cell
Z_cells = strain_rate * np.exp(398000 / (R * T_cells))

# Calculate the critical strain for each cell
critical_strain_cells = 0.49 * (Z_cells/(1.24*(10)**17))**0.127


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


# Define boundary locations.
def top(point):
    return np.isclose(point[2], H, atol=1e-5)


def bottom(point):
    return np.isclose(point[2], 0., atol=1e-5)


# Define Dirichlet boundary values.
# We fix the z-component of the displacement field to be zero on the 'bottom'
# side, and control the z-component on the 'top' side.
def dirichlet_val_bottom(point):
    return 0.


def get_dirichlet_top(disp):
    def val_fn(point):
        return disp
    return val_fn


#disps = np.hstack((np.linspace(0., 0.1, 11), np.linspace(0.09, 0., 10)))
disps = np.linspace(0.0, -0.06, 20)

location_fns = [bottom, top]
value_fns = [dirichlet_val_bottom, get_dirichlet_top(disps[0])]
vecs = [2, 2]

dirichlet_bc_info = [location_fns, vecs, value_fns]


# Define problem, solve it and save solutions to local folder
problem = Plasticity(mesh, vec=3, dim=3, dirichlet_bc_info=dirichlet_bc_info)
avg_stresses = []
von_mises_strains = None
plastic_strains = None
von_mises_stresses = None
for i, disp in enumerate(disps):
    print(f"\nStep {i} in {len(disps)}, disp = {disp}")
    dirichlet_bc_info[-1][-1] = get_dirichlet_top(disp)
    problem.fe.update_Dirichlet_boundary_conditions(dirichlet_bc_info)
    sol_list = solver(problem, use_petsc=True)
    von_mises_strains, plastic_strains, von_mises_stresses = problem.update_stress_strain(sol_list[0])
    # print(sol_list)
    avg_stress = problem.compute_avg_stress()
    print(avg_stress)
    #print(sol`_list)
    avg_stresses.append(avg_stress)
    vtk_path = os.path.join(data_dir, f'vtk/u_{i:03d}.vtu')
    save_sol(problem.fe, sol_list[0], vtk_path)

avg_stresses = np.array(avg_stresses)


# Plot the volume-averaged stress versus the vertical displacement of the top surface.
fig = plt.figure(figsize=(10, 8))
plt.plot(-disps[::-1], -avg_stresses[::-1, 2, 2], color='red', marker='o', markersize=8, linestyle='-')
plt.xlabel(r'Displacement of top surface [mm]', fontsize=20)
plt.ylabel(r'Volume averaged stress (z-z) [MPa]', fontsize=20)
plt.tick_params(labelsize=18)
plt.show()

# Save displacement and average stresses data to a .csv file
# Define the path where the data will be saved
save_dir = data_dir  # Or replace this with the actual directory you want
save_path = os.path.join(save_dir, 'disps_avg_stresses1373.csv')  # Just use the filename here

# Ensure the directory exists, create it if not
os.makedirs(save_dir, exist_ok=True)

# Save displacement and average stresses data to a .csv file using regular numpy
disps_np = np.array(disps)
avg_stresses_np = np.array(avg_stresses[:, 2, 2])

# Combine the data into a single array for saving
combined_data = np_real.column_stack((-disps_np, -avg_stresses_np))

# Save to CSV using regular numpy
np_real.savetxt(save_path, combined_data, delimiter=',', header='Displacement,Volume_Averaged_Stress(zz)', comments='')

print(f'Data for displacement and average stresses saved to {save_path}')




# Calculate cell centroids
cell_centroids = np.mean(mesh.points[mesh.cells], axis=1)

# Extract the y and z coordinates from the cell centroids for the cross-section
y_centroids = cell_centroids[:, 1]
z_centroids = cell_centroids[:, 2]

# Create a plot for the longitudinal cross-section in the Y-Z plane
fig, ax = plt.subplots(figsize=(10, 8))
sc = ax.scatter(y_centroids, z_centroids, c=T_cells, cmap='coolwarm', s=50)
cb = plt.colorbar(sc, label='Temperature [K]')
plt.xlabel('Y-coordinate [mm]', fontsize=20)
plt.ylabel('Z-coordinate [mm]', fontsize=20)
plt.title('Longitudinal Cross-Section of a Cylinder', fontsize=22)
plt.tick_params(labelsize=18)

# Calculate grain size for each cell
# Calculate grain size for each cell based on the condition
grain_sizes = np.where(
    Z_cells <= 8.36 * (10)**14,
    5.04 * (Z_cells / (1.24 * (10)**17)) ** (-0.097),
    1.42 * (Z_cells / (1.24 * (10)**17)) ** (-0.17)
)

# Define the click event function
def on_click(event):
    if event.inaxes is not None:
        # Find the closest cell centroid
        distances = np.sqrt((y_centroids - event.xdata)**2 + (z_centroids - event.ydata)**2)
        closest_index = np.argmin(distances)
        closest_temp = T_cells[closest_index]
        closest_strain = plastic_strains[closest_index]  # Assuming von_mises_strains is available
        closest_stress = von_mises_stresses[closest_index]
        closest_grain_size = grain_sizes[closest_index]  # Get the grain size
        closest_strain_rate = shuffled_strain_rates[closest_index]  # Get the strain rate

        if np.isscalar(closest_strain):
            formatted_strain = closest_strain
        else:
            formatted_strain = np.mean(closest_strain)  # Or another appropriate way to reduce the strain array to a scalar value
        if np.isscalar(closest_stress):
            formatted_stress = closest_stress
        else:
            formatted_stress = np.mean(closest_stress)
        annotation_text = (
            f'T={int(closest_temp)}K\n'
            f'Plastic Strain={formatted_strain:.2e}\n'
            f'Stress={formatted_stress:.3e}\n'
            f'Grain Size={closest_grain_size:.3f} μm\n'
            f'Strain Rate={closest_strain_rate:.0e} 1/s'
        )
        ax.annotate(annotation_text, (y_centroids[closest_index], z_centroids[closest_index]),
                    textcoords="offset points", xytext=(10,10), ha='center', fontsize=13, color='black', backgroundcolor='white')
        plt.draw()

# Connect the click event to the function
fig.canvas.mpl_connect('button_press_event', on_click)

plt.show()