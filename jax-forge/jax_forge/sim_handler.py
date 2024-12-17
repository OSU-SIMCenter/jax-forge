import jax_forge.simulation_library.utilities as ju
import logging,warnings,time
import threading
import atexit

from jax_forge.plotting.vtk_plotting import create_gif

from jax_forge.simulation_library.press import Press
from jax_forge.simulation_library.plasticity_sim import PlasticitySim
from jax_forge.simulation_library.plasticity import Plasticity
from jax_forge.simulation_library.thermal_mechanical import ThermalMechanical
from jax_forge.simulation_library.thermal_mechanical_sim import ThermalMechanicalSim

from jax_forge.simulation_library.mesh_tools import MeshContainer
from jax_forge.simulation_library.press_info import PressInfo

class SimulationHandler:
    #All paramaters necessary but option at the time of construction
    #Mesh data and hammer is required to be set before simulation can be run
    def __init__(self,mesh_data=None,press_info=None,thermalMechanicalCoupling=False, setup_logging=True):
        self.mesh: MeshContainer = mesh_data
        self.press_info: PressInfo = press_info
        self.thermalMechanicalCoupling = thermalMechanicalCoupling
        self.stop_event = threading.Event()
        self.setup_logging = setup_logging
        if mesh_data: self.__setup_jax()
        atexit.register(self.__wait_for_setup)

    def __setup_logging(self):
        logging.disable(logging.CRITICAL)
        self.data_dir = ju.setup_data_dir(outputFolder='data/runs') if self.setup_logging else None
        warnings.filterwarnings("ignore",message="Optimal rotation is not uniquely or poorly defined for the given sets of vectors.")
        
    def __setup_jax(self):
        try:
            print("Setting up JAX")
            self.problem = None
            self.jax_mesh = ju.convert_meshio_to_jaxfem(self.mesh.vtk,ele_type='TET4')
            if self.thermalMechanicalCoupling:
                self.problem = ThermalMechanical([self.jax_mesh,self.jax_mesh],
                                                vec=[3,1],
                                                dim=3,
                                                ele_type=['TET4','TET4'],
                                                gauss_order=None,
                                                dirichlet_bc_info=None)
            else:
                self.problem = Plasticity(self.jax_mesh,vec=3,dim=3)
            print("JAX setup complete")
        except Exception as e:
            print(f"JAX setup failed: {e}")
            self.problem = None

    def __wait_for_setup(self):
        while self.problem is None:
            time.sleep(0.1)

    def set_mesh(self, mesh_data: 'MeshContainer'):
        self.mesh = mesh_data
        self.__setup_jax()

    def get_unity_result(self) -> dict:
        if self.unity_result is None:
            json =  self.mesh.serialize_obj()
            return {
                "Vertices": json["Vertices"],
                "Triangles": json["Triangles"],
                "Steps": 1
            }
        return self.unity_result
    
    def swap_hammer(self, hammer: PressInfo):
        self.press_info = hammer

    def plot_results(self):
        if self.setup_logging:
            create_gif(self.data_dir,self.data_dir, name="plot.gif", press_info=True)
        else:
            print("Cannot plot results without logging enabled.")
    
    def execute_simulation(self,
                           force: float,
                           quaternion: 'list[float]',
                           translation_vector: 'list[float]',
                           step_size: float=0.01,
                          ) -> 'MeshContainer':
        
        self.__setup_logging()
        self.__wait_for_setup()

        flattened_vertices_obj = []
        presses = [
            Press(self.mesh,translation_vector,quaternion,force,self.press_info),
            Press(self.mesh,translation_vector,quaternion,-force,self.press_info)
        ]
        simulation = PlasticitySim(self.problem,presses,self.data_dir)
        num_steps = int(force/step_size) if not step_size == 0 else 25
        for i in range(num_steps):
            print(f"STEP {i+1}")
            simulation.update()
            res_val = simulation.res_vals[-1]
            if res_val > 1:
                break 
            #update mesh
            self.mesh.vtk.points = self.jax_mesh.points + simulation.sol_list[0]   
            self.mesh.__get_surface()  
            flattened_vertices_obj.extend(self.mesh.serialize_obj()["Vertices"])
        result_surface_mesh = self.mesh.serialize_obj()
        self.unity_result = {
            "Vertices": flattened_vertices_obj,
            "Triangles": result_surface_mesh['Triangles'],
            "Steps": i + 1
        }
        #start setting up next problem
        threading.Thread(target=self.__setup_jax, daemon=True).start()
        return self.mesh
    def execute_simulation_adaptive_step(self,
                                         force: float,
                                         quaternion: 'list[float]',
                                         translation_vector: 'list[float]',
                                         initial_step_size: float=0.03,
                                        ) -> MeshContainer:
        #--------------------------SETUP--------------------------
        self.__setup_logging()
        self.__wait_for_setup()

        min_step_size: float = 1e-5
        max_step_size: float = 0.1
        growth_factor: float = 1.5
        max_step_size: float = 0.05
        shrink_factor: float = 0.5
        timeout: int = 300

        step_size = initial_step_size
        flattened_vertices = []
        presses = [
            Press(self.mesh,translation_vector,quaternion,force,self.press_info),
            Press(self.mesh,translation_vector,quaternion,-force,self.press_info)
        ]
        if type(self.problem) == ThermalMechanical:
            simulation = ThermalMechanicalSim(self.problem,presses,self.mesh,self.data_dir)
        elif type(self.problem) == Plasticity:
            simulation = PlasticitySim(self.problem,presses,self.data_dir)
        #--------------------------SIMULATION--------------------------
        start_time = time.time()
        i=0
        covered_displacement=0
        while time.time() - start_time < timeout:
            print(f"STEP {i+1}")
            #base cases
            if covered_displacement + step_size > force:
                step_size = force - covered_displacement
                simulation.presses[0].update_displacement_magnitude(step_size)
                simulation.presses[1].update_displacement_magnitude(step_size)
            if covered_displacement >= (force - 0.00001):
                break
            #simulation step
            try:
                simulation.update()
            except:
                print("PETSC BLEW UP")
                step_size *= shrink_factor
                simulation.presses[0].update_displacement_magnitude(step_size)
                simulation.presses[1].update_displacement_magnitude(step_size)
                continue
            #handle simulation results
            res_val = simulation.res_vals[-1]
            if res_val > 1:
                print("SIMULATION BLEW UP")
                #reduce step size
                print(f"RES_VAL: {res_val}")
                step_size *= shrink_factor
                if step_size < min_step_size:
                    if second_chance:
                        print("Step size too small, stopping simulation.")
                        return {
                            "Vertices": [-1.],
                            "Triangles": [-1],
                            "Steps": -1
                        }
                    second_chance = True
                print(f"Reducing step size to {step_size}")
                simulation.presses[0].update_displacement_magnitude(step_size)
                simulation.presses[1].update_displacement_magnitude(step_size)
                continue 
            covered_displacement += step_size
            second_chance = False
            if res_val < 1 and step_size < max_step_size - 0.0001:
                step_size *= growth_factor
                print(f"Increasing step size to {step_size}")
                #increase step size
                simulation.presses[0].update_displacement_magnitude(step_size)
                simulation.presses[1].update_displacement_magnitude(step_size)
            i += 1

            #update mesh
            self.mesh.vtk.points = self.jax_mesh.points + simulation.sol_list[0]   
            self.mesh.get_surface()       
            flattened_vertices.extend(self.mesh.serialize_obj()["Vertices"])

        result_surface_mesh = self.mesh.serialize_obj()
        self.unity_result = {
            "Vertices": flattened_vertices,
            "Triangles": result_surface_mesh['Triangles'],
            "Steps": i
        }

        #start setting up next problem
        threading.Thread(target=self.__setup_jax, daemon=True).start()

        return self.mesh
    