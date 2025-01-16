import meshio
import gmsh
import os
import math
import numpy as np
from collections import Counter
from scipy.spatial import cKDTree

'''
This class hold the references to a surface and volumetric mesh. These two meshes represent the same 
geometry and will always be in sync. When creating an instance, you can supply a json of either the 
surface or volumetric mesh. Conversely, you can also supply meshio representation of either.

If you supply a meshio representation, make sure to get "is_json" to False.
If you supply a surface mesh, make sure to get "is_surface" to True.

Surface mesh json format:
{
    "Vertices": [float],
    "Triangles": [int]
}

Volumetric mesh json format:
{
    "points": [float],
    "cells": [int]
}
'''
class MeshContainer:

    def __init__(self, mesh, is_json = True, is_surface = False, standalone = False):
        #gmsh.initialize()
        if(is_surface):
            if(is_json):
                self.__deserialize_obj(mesh)
            else:
                self.obj = mesh
            if not standalone:
                self.get_volumetric()
        else:
            if(is_json):
                self.__deserialize_vtk(mesh)
            else:
                self.vtk = mesh
            if not standalone:
                self.get_surface(True)
        
    def __del__(self):
        try:
            #gmsh.finalize()
            pass
        except:
            pass

    def __compute_face_normals(self, faces):
        vertices = self.vtk.points
        v0 = vertices[faces[:, 0]]
        v1 = vertices[faces[:, 1]]
        v2 = vertices[faces[:, 2]]
        return -np.cross(v1 - v0, v2 - v0)

    def __orient_normals(self, faces, do_not_flip):
        vertices = self.vtk.points
        normals = self.__compute_face_normals(faces)
        
        centroid = np.mean(vertices, axis=0)
        face_centroids = np.mean(vertices[faces], axis=1)
        
        centroid_to_face = face_centroids - centroid
        
        dot_products = np.sum(normals * centroid_to_face, axis=1)
        faces_to_flip = None
        if do_not_flip:
            faces_to_flip = dot_products > 0
        else:
            faces_to_flip = dot_products < 0

        faces[faces_to_flip] = faces[faces_to_flip][:, [0, 2, 1]]
        
        return faces

    def __handle_concave_regions(self, faces):
        vertices = self.vtk.points
        normals = self.__compute_face_normals(faces)
        face_centroids = np.mean(vertices[faces], axis=1)
        
        tree = cKDTree(face_centroids)
        
        k = 10
        
        for i, (face, normal, centroid) in enumerate(zip(faces, normals, face_centroids)):
            distances, indices = tree.query(centroid, k=k)
            avg_normal = np.mean(normals[indices], axis=0)
            if np.dot(normal, avg_normal) < 0:
                faces[i] = face[[0, 2, 1]]
        
        return faces
    def __deserialize_obj(self, json_data):
        with open ("tmp.obj", "w") as file:
            counter = 0
            for vertex in json_data["Vertices"]:
                if counter == 0:
                    file.write(f"\nv {vertex} ")
                else:
                    file.write(f"{vertex} ")
                counter = (counter + 1) % 3
            counter = 0
            for face in json_data["Triangles"]:
                if counter == 0:
                    file.write(f"\nf {face+1} ")
                else:
                    file.write(f"{face+1} ")
                counter = (counter + 1) % 3
        self.obj = meshio.read("tmp.obj")
        os.remove("tmp.obj")

    def __deserialize_vtk(self, json):
        points = json["points"]
        cells = json["cells"]
        self.vtk = meshio.Mesh(points, {"tetra": cells})

    def get_surface(self, do_not_flip=False):
        surface_faces = self.extract_faces()
        oriented_faces = self.__orient_normals(surface_faces, do_not_flip)
        final_faces = self.__handle_concave_regions(oriented_faces)
        self.obj = meshio.Mesh(
            points=self.vtk.points,
            cells=[("triangle", final_faces)]
        )

    def get_volumetric(self, mesh_density=3, refinement_factor=1.25):
        stl_path = "tmp.stl"
        vtk_path = "tmp.vtk"
        self.obj.write(stl_path)
        gmsh.open(stl_path)
        
        angle = 2
        forceParametrizablePatches = 0
        includeBoundary = 1
        curveAngle = 180
        gmsh.model.mesh.classifySurfaces(angle * math.pi / 180, includeBoundary,
                                        forceParametrizablePatches, curveAngle * math.pi / 180)
        gmsh.model.mesh.createGeometry()
        
        s = gmsh.model.getEntities(2)
        gmsh.model.geo.synchronize()
        surfLoop = gmsh.model.geo.addSurfaceLoop([i[1] for i in s])
        gmsh.model.geo.addVolume([surfLoop])
        gmsh.model.geo.synchronize()
        
        field = gmsh.model.mesh.field.add("MathEval")
        gmsh.model.mesh.field.setString(field, "F", str(mesh_density))
        gmsh.model.mesh.field.setAsBackgroundMesh(field)

        gmsh.option.setNumber("Mesh.CharacteristicLengthFactor", 1 / refinement_factor)
        gmsh.option.setNumber("Mesh.Algorithm3D", 1)
        gmsh.option.setNumber("Mesh.Optimize", 1)
        gmsh.option.setNumber("Mesh.OptimizeNetgen", 1)
        
        gmsh.model.mesh.generate(3)
        
        gmsh.write(vtk_path)
        self.vtk = meshio.read(vtk_path)
        os.remove(vtk_path)
        os.remove(stl_path)

    def extract_faces(self):
        tets = self.vtk.get_cells_type("tetra")
        faces = np.vstack([
            tets[:, [0, 1, 2]],
            tets[:, [0, 1, 3]],
            tets[:, [0, 2, 3]],
            tets[:, [1, 2, 3]]
        ])
        faces = np.sort(faces, axis=1)
        face_counter = Counter(map(tuple, faces))

        outer_faces = np.array([face for face, count in face_counter.items() if count == 1])
        return outer_faces
    
    def write_vtk(self, fname: 'str' = "test.vtk"):
        meshio.write(fname, self.vtk)

    def write_obj(self, fname: 'str' = "test.obj"):
        self.obj.write(fname)

    def serialize_vtk(self):
        points = self.vtk.points
        cells = self.vtk.cells_dict["tetra"]
        mesh_data = {
            "points": points.tolist(),
            "cells": cells.tolist()
        }
        return mesh_data

    def serialize_obj(self, fname: 'str' = "tmp.obj"):
        self.obj.write(fname)
        vertices = []
        triangles = []
        with open(fname, "r") as file:
            for line in file:
                if line[0] == "v":
                    vertices.extend([float(i) for i in line.split()[1:]])
                elif line[0] == "f":
                    triangles.extend([int(i)-1 for i in line.split()[1:]])
        os.remove(fname)

        mesh_data = {
            "Vertices": vertices,
            "Triangles": triangles,
        }
        return mesh_data