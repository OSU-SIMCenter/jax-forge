from jax_forge.utils.chamfer import chamfer_distance
import numpy as np

#---------------POINT BASED REWARDS ------------------------



def chamfer_reward(curr_array, goal_array):
    return(-chamfer_distance(curr_array, goal_array))

#---------------VOXEL BASED REWARDS ------------------------
VOX_IN_PENALTY = 10
VOX_OUT_PENALTY = 1

# Current convention of implicit distance is based on 
# (-) distance if voxel is inside the part
# (+) distance if voxel is outside the part
# if curr_array - goal_array > 0 ---> (+) - (+) / (+) - (-) ---> means the voxel outside current but inside (less outside goal)
# currently a "bug" in the winding - if reading mesh from the database need to flip sign of distance field
# if reading mesh from the sim_handler (or from pyvista.extract_surface()) keep the sign of the distance field

#skewed signed maurer distanced
def ssmd_reward(curr_array,goal_array):
    '''Takes in a voxel grid and a pre-computed implicit distance field from pyvista 
    and calculates a skewed mean squared reward using the implicit (signed maurer) distance.'''
    diff_dist_array = curr_array - goal_array
    skewed_dist = np.where(diff_dist_array>0, -VOX_IN_PENALTY*diff_dist_array, VOX_OUT_PENALTY*diff_dist_array)

    return np.mean(skewed_dist)

#skewed signed maurer distanced
def log_ssmd_reward(curr_array,goal_array):
    '''Takes in a voxel grid and a pre-computed implicit distance field from pyvista 
    and calculates a skewed mean squared reward using the implicit (signed maurer) distance.'''

    diff_dist_array = curr_array - goal_array
    skewed_dist = np.where(diff_dist_array>0, -VOX_IN_PENALTY*(diff_dist_array**2), -VOX_OUT_PENALTY*(diff_dist_array**2))

    return np.mean(skewed_dist)

def mse_ssmd_reward(curr_array,goal_array):
    
    sq_diff_array = -(curr_array - goal_array)**2 #invert sign to make it a reward
    
    return np.mean(sq_diff_array)

#skewed signed maurer distanced
def exp_ssmd_reward(curr_array, goal_array):
    '''Takes in a voxel grid and a pre-computed implicit distance field from pyvista 
    and calculates a skewed mean squared reward using the implicit (signed maurer) distance.'''

    diff_dist_array = curr_array - goal_array
    skewed_dist = np.where(diff_dist_array>0, -VOX_IN_PENALTY*(diff_dist_array**0.25), -VOX_OUT_PENALTY*((-diff_dist_array)**0.25))

    return np.mean(skewed_dist)

def logit_ssmd_reward(curr_array,goal_array):
    '''Takes in a voxel grid and a pre-computed implicit distance field from pyvista 
    and calculates a skewed mean squared reward using the implicit (signed maurer) distance.'''

    diff_dist_array = curr_array - goal_array
    skewed_dist = np.where(diff_dist_array>0, -VOX_IN_PENALTY*(diff_dist_array), VOX_OUT_PENALTY*(diff_dist_array))
    skewed_dist = np.clip((skewed_dist-np.min(skewed_dist)) / (np.max(skewed_dist)-np.min(skewed_dist)),1e-3,1e3)

    # print(np.min(skewed_dist), np.max(skewed_dist)) 
    skewed_dist = -np.log( skewed_dist  / ( ( 1 - skewed_dist + 0.001 )  ) + 1 )
    

    return np.mean(skewed_dist)

def jaccard_index_3d(voxels, mesh1, mesh2):
    """
    Calculate Jaccard Index (IoU) between two PyVista meshes.
    
    Parameters:
    -----------
    mesh1, mesh2 : pyvista.PolyData
        The two meshes to compare
    voxels : pyvista.PolyData
        The voxel grid
    Returns:
    --------
    float
        Jaccard Index (ranges from 0 to 1, higher means more similar)
    """

    bounds = np.zeros(6)
    bounds[0::2] = np.minimum(mesh1.bounds[0::2], mesh2.bounds[0::2])
    bounds[1::2] = np.maximum(mesh1.bounds[1::2], mesh2.bounds[1::2])
    
    
    # Create binary voxel representations
    voxels1 = voxels.copy()
    voxels1["inside"] = voxels1.select_enclosed_points(mesh1, tolerance=0.0, check_surface=False)["SelectedPoints"]
    mask1 = voxels1["inside"].astype(bool)
    
    voxels2 = voxels.copy()
    voxels2["inside"] = voxels2.select_enclosed_points(mesh2, tolerance=0.0, check_surface=False)["SelectedPoints"]
    mask2 = voxels2["inside"].astype(bool)
    
    # Calculate intersection and union volumes
    intersection = np.logical_and(mask1, mask2).sum()
    union = np.logical_or(mask1, mask2).sum()
    
    # Compute Jaccard index (IoU)
    if union == 0:
        return 0.0
    else:
        return np.round((intersection / union), 3)