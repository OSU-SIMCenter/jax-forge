from simulation_library.press import Press

import numpy as onp

class Table(Press):
    def get_checks_and_displacements(self,problem,sol_list,prev_sol_list):
        sol_points = problem.mesh[0].points+sol_list[0]
        combined_checks = sol_points[:,2]<=self.points[0][2]+1e-5
        combined_displacements = onp.zeros(sol_list[0].shape)
        combined_displacements[combined_checks,2] = self.points[0][2]-sol_points[combined_checks,2]

        # print("TABLE")
        # print(self.points)
        # print("COMBINED_CHECKS")
        # print(combined_checks.shape)
        # print(onp.sum(combined_checks))
        # print("COMBINED_DISPLACEMENTS")
        # print(combined_displacements.shape)
        # print(combined_displacements[combined_checks])

        return combined_checks,combined_displacements
    
    def update(self):
        pass