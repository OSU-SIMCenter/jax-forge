import meshio
import gmsh
import json
import math
import numpy as np
from collections import Counter
from scipy.spatial import cKDTree
from pathlib import Path
from jax_forge.utils.common import get_jaxforge_root


class MeshContainer:
    """
    This class holds the references to a surface and volumetric mesh. These two meshes represent the
    same geometry and will always be in sync. When creating an instance, you can supply a json of
    either the surface or volumetric mesh. Conversely, you can also supply meshio representation of
    either. Default for meshio representation is for a volumetric mesh.

    If you supply a meshio representation, make sure to set "is_json" to False.
    If you supply a surface mesh, make sure to set "is_surface" to True.

    Important: The default be

    Surface mesh json format:
    {faceface
        "Vertices": [float],
        "Triangles": [int]
    }

    Volumetric mesh json format:
    {
        "points": [float],
        "cells": [int]
    }
    """

    def __init__(self, mesh, mesh_density=1.5, refinement_factor=2.0, is_json=True, is_surface=False, standalone=False,tmp_filepath=None):
        self.tmp_filepath = Path(tmp_filepath) if tmp_filepath else get_jaxforge_root() / Path("jax_forge/tmp")
        self.tmp_obj = self.tmp_filepath / "tmp.obj"
        self.tmp_stl = self.tmp_filepath / "tmp.stl"
        self.tmp_vtk = self.tmp_filepath / "tmp.vtk"
        self.test_obj = self.tmp_filepath / "test.obj"
        self.test_stl = self.tmp_filepath / "test.stl"
        self.test_vtk = self.tmp_filepath / "test.vtk"
        self.mesh_density = mesh_density 
        self.refinement_factor = refinement_factor

        if is_surface:
            if is_json:
                self.__deserialize_obj(mesh)
            else:
                self.obj = mesh
            if not standalone:
                self.get_volumetric()
        else:
            if is_json:
                self.__deserialize_vtk(mesh)
            else:
                self.vtk = mesh
            if not standalone:
                self.get_surface(True)
                
    @classmethod
    def from_obj(cls, mesh_path, standalone=False):
        """A helper method for converting surface obj representations to MeshContainers"""
        with open(mesh_path, 'r') as file:
            gmsh.initialize()
            gmsh.option.setNumber("General.Verbosity", 0)
            mesh = cls(meshio.read(file, file_format='obj'), 
                    is_surface=True, 
                    is_json=False,
                    standalone=standalone)
            gmsh.finalize()
        return mesh
    
    @classmethod 
    def from_json(cls, mesh_path, standalone=False):
        """A helper method for converting surface json representations to MeshContainers"""
        with open(mesh_path, 'r') as file:
            gmsh.initialize()
            gmsh.option.setNumber("General.Verbosity", 0)
            mesh = cls(json.load(file), 
                    is_surface=True, 
                    is_json=True,
                    standalone=standalone)
            gmsh.finalize()
        return mesh
    
    @classmethod 
    def from_db(cls, vertices: list, triangles: list, tmp_filepath = None):
        """A helper method for converting creating MeshContainers directly from the DB JSON buffer data"""
        # If tmp_filepath is not provided, use a default path
        if tmp_filepath is None:
            tmp_filepath = get_jaxforge_root() / "jax_forge" / "tmp"  # Default path, can be adjusted
        
        mesh = MeshContainer(
            {"Vertices": vertices, "Triangles": triangles},
            is_surface=True,
            standalone=True,
            tmp_filepath=tmp_filepath
        )        
        return mesh
    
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
            _, indices = tree.query(centroid, k=k)
            avg_normal = np.mean(normals[indices], axis=0)
            if np.dot(normal, avg_normal) < 0:
                faces[i] = face[[0, 2, 1]]

        return faces

    def __deserialize_obj(self, json_data):
        with open(self.tmp_obj, "w") as file:
            file.write(
                "\n".join(
                    [
                        f"v {vertex[0]} {vertex[1]} {vertex[2]}"
                        for vertex in [
                            json_data["Vertices"][i: i + 3]
                            for i in range(0, len(json_data["Vertices"]), 3)
                        ]
                    ]
                )
            )
            file.write("\n")
            file.write(
                "\n".join(
                    [
                        f"f {face[0]+1} {face[1]+1} {face[2]+1}"
                        for face in [
                            json_data["Triangles"][i: i + 3]
                            for i in range(0, len(json_data["Triangles"]), 3)
                        ]
                    ]
                )
            )

        self.obj = meshio.read(self.tmp_obj)

    def __deserialize_vtk(self, json):
        self.vtk = meshio.Mesh(json["points"], {"tetra": json["cells"]})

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
        """
        Removes internal points from a volumetric mesh and returns the surface mesh.

        Args:
            do_not_flip: If True, the normals of the faces will not be flipped.
            (Important for converting between Left handed and Right handed coordinate systems)
        """
        surface_faces = self.extract_faces()
        pruned_points, pruned_faces = self.__prune_unused_points(self.vtk.points, surface_faces)
        self.obj = meshio.Mesh(points=pruned_points, cells=[("triangle", pruned_faces)])

    # Original defaults:        mesh_density=1.5, refinement_factor=2.0,
    def get_volumetric(self, mesh_density=0.8, refinement_factor=2.0, force_delaunay=False, angle=5) -> "dict":

        """
        Generates a volumetric mesh from the surface mesh.

        Args:
            mesh_density: The target mesh density
            refinement_factor: The refinement factor (size of elements)
            force_delaunay: If True, the Delaunay mesher will be used instead of HXT
            angle: dihedral-angle threshold (degrees) `classifySurfaces` uses to
                split the input STL into surface patches. The default (5) was
                previously hardcoded -- appropriate for clean CAD-like input
                where genuine sharp features should become separate patches,
                but too fine for an organically-deformed FEM surface (lots of
                small local curvature "noise" from plastic deformation, not
                real sharp features): fragments the surface into hundreds of
                tiny patches, which can produce a curve network with an
                invalid (branching) topology -- gmsh then raises "Wrong
                topology of boundary mesh for parametrization". A larger
                angle (e.g. 20-60) groups the surface into far fewer patches
                and avoids this; pass one explicitly when re-tetrahedralizing
                a deformed mesh (e.g. for remeshing between simulation
                steps).

        Returns:
            dict: A dictionary containing mesh quality metrics
        """
        stl_path = str(self.tmp_stl)
        vtk_path = str(self.tmp_vtk)
        self.obj.write(stl_path)
        gmsh.open(stl_path)

        # Get model bounds
        bounds = gmsh.model.getBoundingBox(-1, -1)
        model_size = max(bounds[3] - bounds[0], bounds[4] - bounds[1], bounds[5] - bounds[2])
        print(f"Model size: {model_size}")

        # Surface handling
        forceParametrizablePatches = 0
        includeBoundary = 1
        curveAngle = 180
        gmsh.model.mesh.classifySurfaces(
            angle * math.pi / 180,
            includeBoundary,
            forceParametrizablePatches,
            curveAngle * math.pi / 180,
        )
        gmsh.model.mesh.createGeometry()

        s = gmsh.model.getEntities(2)
        gmsh.model.geo.synchronize()
        surfLoop = gmsh.model.geo.addSurfaceLoop([i[1] for i in s])
        _ = gmsh.model.geo.addVolume([surfLoop])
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
            "num_elements": len(elements),
            "avg_aspect_ratio": float(np.mean(aspect_ratios)),
            "max_aspect_ratio": float(np.max(aspect_ratios)),
            "volume_ratio": float(np.max(volumes) / np.min(volumes)),
        }

        print("\nMesh Quality Metrics:")
        print(f"Number of elements: {stats['num_elements']}")
        print(f"Average aspect ratio: {stats['avg_aspect_ratio']:.3f}")
        print(f"Maximum aspect ratio: {stats['max_aspect_ratio']:.3f}")
        print(f"Volume ratio (max/min): {stats['volume_ratio']:.3f}")




        return stats

    def extract_faces(self) -> "np.ndarray":
        """
        Extracts triangles with consistent winding order that make up the 
        surface of the volumetric mesh. Assumes standard tetrahedron winding 
        resulting in outward-pointing normals.

        Returns:
            np.ndarray: A numpy array (N, 3) containing surface triangle 
                        definitions with consistent winding.
        """
        tets = self.vtk.get_cells_type("tetra")
        if not tets.size:
            return np.empty((0, 3), dtype=tets.dtype)

        # Define faces for each tet with outward-pointing normal convention
        original_faces = np.vstack([
            tets[:, [1, 2, 3]],  # Opposing v0
            tets[:, [0, 3, 2]],  # Opposing v1
            tets[:, [0, 1, 3]],  # Opposing v2
            tets[:, [0, 2, 1]]   # Opposing v3
        ])

        # Create canonical representation (sorted) for identification
        sorted_faces = np.sort(original_faces, axis=1)
        sorted_faces = [tuple(face) for face in sorted_faces]

        # Count occurrences of canonical faces
        face_counts = Counter(sorted_faces)

        # Identify unique canonical faces (surface faces)
        unique_sorted_faces = {face for face, count in face_counts.items() if count == 1}

        # Retrieve the original oriented faces corresponding to the unique ones
        triangle_mask = np.array([face_tuple in unique_sorted_faces for face_tuple in sorted_faces])
        outer_faces = original_faces[triangle_mask]

        return outer_faces


    def write_vtk(self):
        """
        Writes the volumetric mesh to a vtk file.
        """
        meshio.write(self.test_vtk, self.vtk)

    def write_obj(self):
        """
        Writes the surface mesh to an obj file.
        """
        self.obj.write(self.test_obj)

    def serialize_vtk(self) -> "dict":
        """
        Creates a dictionary representation of the volumetric mesh.

        Returns:
            mesh_data: A dictionary representation of the volumetric mesh
        """
        points = self.vtk.points
        cells = self.vtk.cells_dict["tetra"]
        mesh_data = {"points": points.tolist(), "cells": cells.tolist()}
        return mesh_data


    def serialize_obj(self):
        """
        Creates a dictionary representation of the surface mesh.

        Returns:
            mesh_data: A dictionary representation of the surface mesh
        """

        self.obj.write(self.tmp_obj)
        vertices = []
        triangles = []
        with open(self.tmp_obj, "r") as file:

            for line in file:
                if line[0] == "v":
                    vertices.extend([float(i) for i in line.split()[1:]])
                elif line[0] == "f":
                    triangles.extend([int(i) - 1 for i in line.split()[1:]])





        mesh_data = {
            "Vertices": vertices,
            "Triangles": triangles,
        }


        return mesh_data


