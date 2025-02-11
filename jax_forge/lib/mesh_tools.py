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
    
    def __prune_unused_points(self, input_points, input_faces):
        """
        Removes unused points from the mesh and updates face indices accordingly.
        
        Args:
            input_points: numpy array of points (n_points, 3)
            input_faces: numpy array of face indices (n_faces, 3)
        
        Returns:
            tuple: (pruned_points, pruned_faces)
        """
        original_shape = input_faces.shape
        used_point_indices = input_faces.flatten()
        unique_indices, inverse_mapping = np.unique(used_point_indices, return_inverse=True)
        pruned_points = input_points[unique_indices]
        pruned_faces = inverse_mapping.reshape(original_shape)
        
        return pruned_points, pruned_faces

    def get_surface(self, do_not_flip=False):
        surface_faces = self.extract_faces()
        oriented_faces = self.__orient_normals(surface_faces, do_not_flip)
        final_faces = self.__handle_concave_regions(oriented_faces)
        pruned_points, pruned_faces = self.__prune_unused_points(self.vtk.points, final_faces)
        self.obj = meshio.Mesh(
            points=pruned_points,
            cells=[("triangle", pruned_faces)]
        )

    def get_volumetric_(self, mesh_density=1.5, refinement_factor=1.25, min_element_size=0.02):
        stl_path = "tmp.stl"
        vtk_path = "tmp.vtk"
        self.obj.write(stl_path)
        gmsh.open(stl_path)
        
        # Calculate model bounds to determine appropriate minimum element size
        bounds = gmsh.model.getBoundingBox(-1, -1)
        model_size = max(bounds[3]-bounds[0], bounds[4]-bounds[1], bounds[5]-bounds[2])
        
        # Set minimum element size to be no smaller than 1/500 of model size if not specified
        if min_element_size is None:
            min_element_size = model_size / 500.0
        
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
        
        # Set up size field with minimum size control
        field = gmsh.model.mesh.field.add("MathEval")
        gmsh.model.mesh.field.setString(field, "F", str(max(mesh_density, min_element_size)))
        gmsh.model.mesh.field.setAsBackgroundMesh(field)

        # Limit refinement factor to prevent over-refinement
        actual_refinement = min(refinement_factor, 4.0)
        gmsh.option.setNumber("Mesh.CharacteristicLengthFactor", 1 / actual_refinement)
        
        # Basic mesh generation settings
        gmsh.option.setNumber("Mesh.Algorithm3D", 1)  # Delaunay 3D
        gmsh.option.setNumber("Mesh.Optimize", 1)
        gmsh.option.setNumber("Mesh.OptimizeNetgen", 1)
        
        # Quality controls that work across GMSH versions
        #gmsh.option.setNumber("Mesh.AngleToleranceFactor", 0.6)  # More tolerant angle criterion
        gmsh.option.setNumber("Mesh.ElementOrder", 1)  # Linear elements
        gmsh.option.setNumber("Mesh.SecondOrderLinear", 0)  # Better for plasticity
        gmsh.option.setNumber("Mesh.MinimumCirclePoints", 8)
        
        # Generate the mesh
        gmsh.model.mesh.generate(3)
        
        gmsh.write(vtk_path)
        self.vtk = meshio.read(vtk_path)
        os.remove(vtk_path)
        os.remove(stl_path)

    def get_volumetric(self, mesh_density=1.5, refinement_factor=2, force_delaunay=False):
        stl_path = "tmp.stl"
        vtk_path = "tmp.vtk"
        self.obj.write(stl_path)
        gmsh.open(stl_path)
        
        # Get model bounds
        bounds = gmsh.model.getBoundingBox(-1, -1)
        model_size = max(bounds[3]-bounds[0], bounds[4]-bounds[1], bounds[5]-bounds[2])
        print(f"Model size: {model_size}")
        
        # Surface handling
        angle = 5
        forceParametrizablePatches = 0
        includeBoundary = 1
        curveAngle = 180
        gmsh.model.mesh.classifySurfaces(angle * math.pi / 180, includeBoundary,
                                        forceParametrizablePatches, curveAngle * math.pi / 180)
        gmsh.model.mesh.createGeometry()
        
        s = gmsh.model.getEntities(2)
        gmsh.model.geo.synchronize()
        surfLoop = gmsh.model.geo.addSurfaceLoop([i[1] for i in s])
        volume_tag = gmsh.model.geo.addVolume([surfLoop])
        gmsh.model.geo.synchronize()
        
        # Size field setup
        base_field = gmsh.model.mesh.field.add("MathEval")
        base_size = mesh_density * (1 / refinement_factor)
        gmsh.model.mesh.field.setString(base_field, "F", str(base_size))
        gmsh.model.mesh.field.setAsBackgroundMesh(base_field)
        
        # Common mesh settings
        gmsh.option.setNumber("Mesh.CharacteristicLengthFromCurvature", 1)
        gmsh.option.setNumber("Mesh.CharacteristicLengthFromPoints", 1)
        gmsh.option.setNumber("Mesh.CharacteristicLengthFactor", 1 / refinement_factor)
        gmsh.option.setNumber("Mesh.ElementOrder", 1)
        gmsh.option.setNumber("Mesh.Optimize", 1)
        gmsh.option.setNumber("Mesh.OptimizeNetgen", 1)
        gmsh.option.setNumber("Mesh.Smoothing", 100)
        
        # Try HXT first unless Delaunay is forced
        if not force_delaunay:
            try:
                print("Attempting mesh generation with HXT...")
                gmsh.option.setNumber("Mesh.Algorithm3D", 10)  # HXT
                gmsh.model.mesh.generate(3)
                print("HXT meshing successful")
            except Exception as e:
                print(f"HXT meshing failed: {str(e)}")
                print("Falling back to Delaunay...")
                gmsh.option.setNumber("Mesh.Algorithm3D", 1)  # Delaunay
                gmsh.model.mesh.generate(3)
        else:
            print("Using Delaunay mesher as requested...")
            gmsh.option.setNumber("Mesh.Algorithm3D", 1)
            gmsh.model.mesh.generate(3)
        
        # Multi-stage optimization
        for _ in range(3):
            gmsh.model.mesh.optimize("Netgen")
            gmsh.model.mesh.optimize("Gmsh")
        
        gmsh.write(vtk_path)
        self.vtk = meshio.read(vtk_path)
        
        # Calculate quality metrics
        elements = self.vtk.cells_dict["tetra"]
        points = self.vtk.points
        volumes = []
        aspect_ratios = []
        
        for tet in elements:
            verts = points[tet]
            edges = verts[1:] - verts[0]
            volume = abs(np.dot(edges[0], np.cross(edges[1], edges[2]))) / 6
            volumes.append(volume)
            
            edge_lengths = np.sqrt(np.sum(edges**2, axis=1))
            max_edge = np.max(edge_lengths)
            min_edge = np.min(edge_lengths)
            if min_edge > 0:
                aspect_ratio = max_edge / min_edge
                aspect_ratios.append(aspect_ratio)
        
        stats = {
            'num_elements': len(elements),
            'avg_aspect_ratio': float(np.mean(aspect_ratios)),
            'max_aspect_ratio': float(np.max(aspect_ratios)),
            'volume_ratio': float(np.max(volumes)/np.min(volumes))
        }
        
        print(f"\nMesh Quality Metrics:")
        print(f"Number of elements: {stats['num_elements']}")
        print(f"Average aspect ratio: {stats['avg_aspect_ratio']:.3f}")
        print(f"Maximum aspect ratio: {stats['max_aspect_ratio']:.3f}")
        print(f"Volume ratio (max/min): {stats['volume_ratio']:.3f}")
        
        os.remove(vtk_path)
        os.remove(stl_path)
        
        return stats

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