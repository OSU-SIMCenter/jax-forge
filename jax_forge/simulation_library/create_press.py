import numpy as onp

from scipy.spatial.transform import Rotation

import shapely
from shapely.geometry.polygon import Polygon

from jax_forge.simulation_library.press import Press

import jax_forge.simulation_library.utilities as u

def create_flat_rect_press(size,
                           displacement,
                           mesh_points_tf,
                           quaternion,
                           translation_vector,
                           vecs=[0,1,2],
                           center=False,
                           offset=[0.,0.],
                           tolerance=0.
                           ):
    press_points = onp.array([[size[0],size[1],0.],[-size[0],size[1],0.],[-size[0],-size[1],0.],[size[0],-size[1],0.]])/2.
    offset = onp.array([offset[0],offset[1],0.])

    rot,_ = Rotation.align_vectors([[0.,0.,1.]],[displacement])
    
    rot_mesh_points = rot.apply(mesh_points_tf)
    points_xy = shapely.points([(rm_point[0],rm_point[1]) for rm_point in rot_mesh_points])

    if center: offset += onp.mean(rot_mesh_points,axis=0)
    press_points += offset
    polygon_xy = Polygon([(press_point[0],press_point[1]) for press_point in press_points]+[(press_points[0][0],press_points[0][1])])

    press_points[:,2] = min(rot_mesh_points[polygon_xy.covers(points_xy),2])-tolerance
    
    press_points = rot.inv().apply(press_points)
    press_points = u.untransform_points(press_points,quaternion,translation_vector)
    displacement = u.untransform_points(displacement,quaternion,[0.,0.,0.])
    faces = [range(press_points.shape[0])]

    return Press(press_points,faces,displacement,vecs)

def create_flat_rect_zpress(size,
                            displacement,
                            mesh_points_tf,
                            quaternion,
                            translation_vector,
                            vecs=[0,1,2],
                            center=False,
                            offset=[0.,0.],
                            tolerance=0.
                            ):
    press_points = onp.array([[size[0],size[1],0.],[-size[0],size[1],0.],[-size[0],-size[1],0.],[size[0],-size[1],0.]])/2.
    offset = onp.array([offset[0],offset[1],0.])

    if center: offset += onp.mean(mesh_points_tf,axis=0)
    press_points += offset

    checks = u.check_inside_rect(mesh_points_tf,offset,size)
    if displacement >= 0:
        press_points[:,2] = min(mesh_points_tf[checks,2])-tolerance
    else:
        press_points[:,2] = max(mesh_points_tf[checks,2])+tolerance

    press_points = u.untransform_points(press_points,quaternion,translation_vector)
    displacement = u.untransform_points([0.,0.,displacement],quaternion,[0.,0.,0.])
    faces = [range(press_points.shape[0])]

    return Press(press_points,faces,displacement,vecs)

def create_flat_press(press_points,
                      displacement,
                      mesh_points,
                      vecs=[0,1,2],
                      center=True,
                      offset=[0.,0.,0.],
                      tolerance=0.,
                      ):
    rot,_ = Rotation.align_vectors([[0.,0.,1.]],[displacement])
    
    rot_mesh_points = rot.apply(mesh_points)
    points_xy = shapely.points([(rm_point[0],rm_point[1]) for rm_point in rot_mesh_points])

    if center: offset += onp.mean(rot_mesh_points,axis=0)
    press_points += offset
    polygon_xy = Polygon([(press_point[0],press_point[1]) for press_point in press_points]+[(press_points[0][0],press_points[0][1])])

    press_points[:,2] = min(rot_mesh_points[polygon_xy.covers(points_xy),2])-tolerance
    
    press_points = rot.inv().apply(press_points)
    faces = [range(press_points.shape[0])]

    return Press(press_points,faces,displacement,vecs)
