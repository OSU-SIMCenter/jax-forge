import numpy as onp

from skspatial.objects import Plane
from scipy.spatial.transform import Rotation

import shapely
from shapely.geometry import Point
from shapely.geometry.polygon import Polygon
from jax_forge.utils.utils import transform_points, untransform_points

from jax_forge.lib.press_info import PressInfo
from jax_forge.lib.mesh_container import MeshContainer


class Press:
    # TODO: fix edge case for concave presses
    def __init__(
        self,
        mesh: "MeshContainer",
        translation: "list",
        rotation: "list",
        displacement: "float",
        press_info: "PressInfo",
    ):
        self.vecs = [0, 1, 2]
        center = False
        offset = onp.array([0.0, 0.0, 0.0])
        tolerance = 0.0

        press_direction = (
            onp.array(press_info.direction) / onp.linalg.norm(press_info.direction).tolist()
        )
        displacement_vec = [displacement * i for i in press_direction]
        mesh_points_tf = transform_points(mesh.vtk.points, rotation, translation)
        press_points = (
            onp.array(
                [
                    [press_info.width, press_info.height, 0.0],
                    [-press_info.width, press_info.height, 0.0],
                    [-press_info.width, -press_info.height, 0.0],
                    [press_info.width, -press_info.height, 0.0],
                ]
            )
            / 2.0
        )
        print("[DEBUG] POST TRANSLATION INSIDE CLASS PRESS")
        print(f"Billet X-range: {mesh_points_tf[:,0].min()} to {mesh_points_tf[:,0].max()}")
        print(f"Billet Y-range: {mesh_points_tf[:,1].min()} to {mesh_points_tf[:,1].max()}")
        print(f"Billet Z-range: {mesh_points_tf[:,2].min()} to {mesh_points_tf[:,2].max()}")


        # [DEBUG] Block. Visualize points
        import pyvista as pv
        pts = mesh_points_tf
        pv_pts = pv.PolyData(pts)
        plotter = pv.Plotter()
        plotter.add_mesh(pv_pts, render_points_as_spheres=True, point_size=5)
        plotter.show_grid(grid="back", location="outer", color="lightgrey", font_size=10)
        plotter.add_axes()
        plotter.add_title('Transformed points inside of class press', font='courier', color='k', font_size=10)
        plotter.show()

        rot, _ = Rotation.align_vectors([[0.0, 0.0, 1.0]], [displacement_vec])

        rot_mesh_points = rot.apply(mesh_points_tf)
        points_xy = shapely.points([(rm_point[0], rm_point[1]) for rm_point in rot_mesh_points])

        if center:
            offset += onp.mean(rot_mesh_points, axis=0)
        press_points += offset
        polygon_xy = Polygon(
            [(press_point[0], press_point[1]) for press_point in press_points]
            + [(press_points[0][0], press_points[0][1])]
        )

        press_points[:, 2] = min(rot_mesh_points[polygon_xy.covers(points_xy), 2]) - tolerance

        press_points = rot.inv().apply(press_points)
        press_points = untransform_points(press_points, rotation, translation)
        displacement_vec = untransform_points(displacement_vec, rotation, [0.0, 0.0, 0.0])
        faces = [range(press_points.shape[0])]

        self.points = press_points
        self.faces = faces
        self.displacement = displacement_vec
        self.press_info = press_info

    def get_checks_and_displacements(self, problem, sol_list, prev_sol_list):
        prob_points = problem.mesh[0].points
        prev_sol_points = prob_points + prev_sol_list[0]
        sol_points = prob_points + sol_list[0]

        prev_unchecked = onp.full(sol_points.shape[0], True)
        prev_sol_displacements = onp.zeros(sol_points.shape)
        for face in self.faces:
            prev_sol_points_tmp = prev_sol_points[prev_unchecked]
            sol_points_tmp = sol_points[prev_unchecked]
            checks = self.check_intersects(face, prev_sol_points_tmp, sol_points_tmp)
            # print("CHECKS1")
            # print(onp.sum(checks))
            for i in onp.argwhere(checks):
                checks[i] = self.check_cover(
                    face,
                    prev_sol_points_tmp[i][0],
                    sol_points_tmp[i][0] - prev_sol_points_tmp[i][0],
                )
            # print("CHECKS1.1")
            # print(onp.sum(checks))
            if checks.any():
                prev_sol_displacements_cpy = prev_sol_displacements[prev_unchecked]
                prev_sol_displacements_cpy[checks] = self.get_displacements(
                    face, sol_points_tmp[checks]
                )
                prev_sol_displacements[prev_unchecked] = prev_sol_displacements_cpy

                # print("DISPS1")
                # print(onp.sum(prev_sol_displacements,axis=0))
                # print(onp.sum(prev_sol_displacements[prev_unchecked][checks],axis=0))
                # print(prev_sol_displacements[prev_unchecked][checks])
                # print("PREV_UNCHECKED BEFORE")
                # print(onp.sum(prev_unchecked))

                prev_unchecked_cpy = prev_unchecked[prev_unchecked]
                prev_unchecked_cpy[checks] = False
                prev_unchecked[prev_unchecked] = prev_unchecked_cpy

                # print("PREV_UNCHECKED")
                # print(onp.sum(prev_unchecked))

        mod_sol_points = sol_points + prev_sol_displacements

        unchecked = onp.full(sol_points.shape[0], True)
        sol_displacements = onp.zeros(sol_points.shape)
        for face in self.faces:
            mod_sol_points_tmp = mod_sol_points[unchecked]
            checks = self.check_intersects(
                face, mod_sol_points_tmp, mod_sol_points_tmp - self.displacement
            )
            # print("CHECKS2")
            # print(onp.sum(checks))
            if checks.any():
                checks[checks] = self.check_covers(
                    face, mod_sol_points_tmp[checks], self.displacement
                )
                # print("CHECKS2.1")
                # print(onp.sum(checks))
                if checks.any():
                    sol_displacements_cpy = sol_displacements[unchecked]
                    sol_displacements_cpy[checks] = self.get_displacements(
                        face, mod_sol_points_tmp[checks] - self.displacement
                    )
                    sol_displacements[unchecked] = sol_displacements_cpy

                    # print("DISPS2")
                    # print(onp.sum(sol_displacements,axis=0))
                    # print(onp.sum(sol_displacements[unchecked][checks],axis=0))
                    # print(sol_displacements[unchecked][checks])
                    # print("UNCHECKED BEFORE")
                    # print(onp.sum(unchecked))

                    unchecked_cpy = unchecked[unchecked]
                    unchecked_cpy[checks] = False
                    unchecked[unchecked] = unchecked_cpy

                    # print("UNCHECKED")
                    # print(onp.sum(unchecked))

        combined_checks = onp.invert(onp.array([prev_unchecked, unchecked]).all(axis=0))
        # print("COMBINED_CHECKS")
        # print(combined_checks.shape)
        # print(onp.sum(combined_checks))

        combined_displacements = prev_sol_displacements + sol_displacements
        # print("COMBINED_DISPLACEMENTS")
        # print(combined_displacements.shape)
        # print(combined_displacements[combined_checks])

        # print("POINTS AND DISPLACEMENT")
        # print(self.points)
        # print(self.displacement)
        # print("ALL CHECKS")
        # print(combined_checks.shape)
        # print(combined_checks)
        # print("ALL DISPLACEMENTS")
        # print(combined_displacements.shape)
        # print(combined_displacements)

        return combined_checks, combined_displacements

    def get_displacements(self, face, disp_points):
        plane = self.get_plane(face)
        return plane.project_points(disp_points) - disp_points

    def check_intersects(self, face, points, disp_points):
        plane = self.get_plane(face)
        dists = plane.distance_points_signed(points)
        disp_dists = plane.distance_points_signed(disp_points)
        sign_diffs = onp.sign(dists) != onp.sign(disp_dists)
        return onp.array([sign_diffs, abs(dists) < 1e-5, abs(disp_dists) < 1e-5]).any(axis=0)

    def check_cover(self, face, point, displacement):
        if onp.linalg.norm(displacement) == 0:
            displacement = onp.cross(
                self.points[face[1]] - self.points[face[0]],
                self.points[face[2]] - self.points[face[0]],
            )
        rot, _ = Rotation.align_vectors([[0.0, 0.0, 1.0]], [displacement])
        rot_face_points = rot.apply(self.points[face])
        rot_point = rot.apply(point)

        point_xy = Point(rot_point[0], rot_point[1])
        polygon_xy = Polygon(onp.concatenate((rot_face_points[:, 0:2], rot_face_points[[0], 0:2])))
        return polygon_xy.covers(point_xy)

    def check_covers(self, face, points, displacement):
        if onp.linalg.norm(displacement) == 0:
            displacement = onp.cross(
                self.points[face[1]] - self.points[face[0]],
                self.points[face[2]] - self.points[face[0]],
            )
        rot, _ = Rotation.align_vectors([[0.0, 0.0, 1.0]], [displacement])
        rot_face_points = rot.apply(self.points[face])
        rot_points = rot.apply(points)

        points_xy = shapely.points(rot_points[:, 0:2])
        polygon_xy = Polygon(onp.concatenate((rot_face_points[:, 0:2], rot_face_points[[0], 0:2])))
        return polygon_xy.covers(points_xy)

    def get_plane(self, face):
        return Plane.from_points(self.points[face[0]], self.points[face[1]], self.points[face[2]])

    def update_points(self, displacement=False):
        if displacement:
            self.points += displacement
        else:
            self.points += self.displacement

    def update_displacement(self, displacement):
        self.displacement = onp.array(displacement)

    def update_displacement_magnitude(self, magnitude):
        current_magnitude = onp.linalg.norm(self.displacement)
        self.displacement *= magnitude / current_magnitude if current_magnitude != 0.0 else 0.0

    def update(self):
        self.update_points()
