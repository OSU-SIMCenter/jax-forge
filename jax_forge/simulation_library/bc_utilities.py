import jax.numpy as np

def get_location_function(points,checks):
    points = np.array(points)
    checks = np.array(checks)
    def location_function(point):
        # print("LOCATION FUNCTION")
        # print(checks.shape)
        # print(checks[np.asarray(points==point).all(axis=1).nonzero(size=1)][0])
        return checks[np.asarray(points==point).all(axis=1).nonzero(size=1)][0]
    return location_function

def get_value_function(points,displacements,dim):
    points = np.array(points)
    displacements = np.array(displacements)
    def value_function(point):
        # print("VALUE FUNCTION")
        # print(f"DIMENSION: {dim}")
        # print(displacements.shape)
        # print(displacements[np.asarray(points==point).all(axis=1).nonzero(size=1)][0][dim])
        return displacements[np.asarray(points==point).all(axis=1).nonzero(size=1)][0][dim]
    return value_function

def get_dirichlet_bc_info(points,checks,displacements,vecs=[0,1,2]):
    location_functions = [get_location_function(points,checks_vec) for checks_vec in checks]
    value_functions = [get_value_function(points,displacements[vec],vec) for vec in vecs]
    return [location_functions,vecs,value_functions]

    