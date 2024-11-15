from simulation_library.press import Press
from simulation_library.utilities import check_inside_box

import numpy as onp

class FlatRectZPress(Press):
    def __init__(self,points,faces,displacement,vecs=[0,1,2],size=[1.,1.]):
        super().__init__(points,faces,displacement,vecs)
        self.size = size

    def get_checks_and_displacements(self,problem,sol_list,prev_sol_list):
        sol_points = problem.mesh[0].points+sol_list[0]
        box_center = onp.mean(self.points,axis=0)+(self.displacement/2.)
        box_size = onp.array([self.size[0],self.size[1],abs(self.displacement[2])])+1e-5
        combined_checks = check_inside_box(sol_points,box_center,box_size)
        combined_displacements = onp.zeros(sol_list[0].shape)
        combined_displacements[combined_checks,2] = (self.points[0][2]+self.displacement[2])-sol_points[combined_checks,2]

        # print("FLATRECTZPRESS")
        # print(self.points)
        # print(box_center)
        # print(box_size)
        # print("COMBINED_CHECKS")
        # print(combined_checks.shape)
        # print(onp.sum(combined_checks))
        # print("COMBINED_DISPLACEMENTS")
        # print(combined_displacements.shape)
        # print(combined_displacements[combined_checks])

        return combined_checks,combined_displacements