from jax_forge.data_storage.database_handler import DBMS
from jax_forge.lib.mesh_container import MeshContainer
from jax_forge.lib.press_info import PressInfo
from scipy.spatial.transform import Rotation
import pyvista as pv
import numpy as np
import os
import json
from pathlib import Path
import concurrent.futures

# Enable GPU acceleration if available
os.environ["PYVISTA_USE_PANEL"] = "true"  # This can help with rendering performance

def configure_fast_render_settings(plotter):
    """Apply fast render settings to a plotter instance"""
    # Reduce render quality for speed
    plotter.renderer.SetUseFXAA(False)  # Disable FXAA anti-aliasing
    plotter.renderer.SetUseDepthPeeling(False)  # Disable depth peeling
    plotter.renderer.SetMaximumNumberOfPeels(1)  # Minimal peels if used
    
    # Reduce point/line sizes to improve rendering speed
    plotter.renderer.GetRenderWindow().SetPolygonSmoothing(False)
    plotter.renderer.GetRenderWindow().SetLineSmoothing(False)
    
    return plotter

def transform_points(points,quaternion,translation_vector):
    return Rotation.from_quat(quaternion).apply(points)+translation_vector

def untransform_points(points, quaternion, translation_vector):
    return Rotation.from_quat(quaternion).inv().apply(np.array(points) - translation_vector)


def get_tool_mesh(mesh, translation, rotation, press_info: PressInfo, num_presses):
    planes = []
    directions = np.array([0, 1, 2])
    press_dir = np.array(press_info.direction)
    # apply transformation to mesh
    transformed_points = transform_points(mesh.obj.points, rotation, translation)
    # find the directions we want to check against 
    # (if direction is [0,1,0] we want to check indices 0,2 ignoring y)
    directions_to_check = directions[~np.array(press_dir, dtype=bool)]
    points_in_range = transformed_points[
        (transformed_points[:, directions_to_check[0]] >= -1 * press_info.width / 2)
        & (transformed_points[:, directions_to_check[0]] <= press_info.width / 2)
        & (transformed_points[:, directions_to_check[1]] >= -1 * press_info.height / 2)
        & (transformed_points[:, directions_to_check[1]] <= press_info.height / 2)
    ]
    direction_idx = press_info.direction.index(1)
    vals = points_in_range[:, direction_idx]
    max_points = max(vals)
    # get plane mesh
    offset = press_dir * 0.01
    planes.append(
        pv.Plane(
            center=press_dir * max_points + offset,
            direction=press_info.direction,
            i_size=press_info.height,
            j_size=press_info.width,
        )
    )
    if num_presses == 2:
        min_points = min(vals)
        planes.append(
            pv.Plane(
                center=press_dir * min_points - offset,
                direction=press_info.direction,
                i_size=press_info.height,
                j_size=press_info.width,
            )
        )
    # rotate plane
    for plane in planes:
        plane.points = untransform_points(plane.points, rotation, translation)
    return planes


def extract_meshes(
    combined_meshes: dict, press_info: PressInfo, translation=[0, 0, 0], rotation=[0, 0, 0, 1], num_presses=1
):
    # print("extracting strike")
    part_meshes = []
    tool_meshes = []
    steps = len(combined_meshes["Steps"])
    point_arrays = np.array(combined_meshes["Vertices"]).reshape(steps, -1).tolist()
    for points_arr in point_arrays:
        mesh = MeshContainer(
            {"Vertices": points_arr, "Triangles": combined_meshes["Triangles"]},
            is_surface=True,
            standalone=True, tmp_filepath="/Users/josh/coding_projects/rl_proj/jax-forgeRL/tmptmp"
        )
        planes = get_tool_mesh(mesh, translation, rotation, press_info, num_presses)

        part_meshes.append(mesh)
        tool_meshes.append(planes)
    return tool_meshes, part_meshes

def process_single_frame(frame_data):
    idx, mesh, goal_mesh, planes, global_center, camera_distance, total_frames = frame_data

    # Create a new plotter for each frame (important for thread safety)
    frame_plotter = pv.Plotter(shape=(2, 2), row_weights=[1.5, 1], col_weights=[1.5, 1], 
                       groups=[(0, 0), (0, 1), (1, 0), (1, 1)], 
                       window_size=(1200, 1000), off_screen=True, border=True)
    
    # Isometric view
    frame_plotter.subplot(0,0)
    frame_plotter.show_grid()
    frame_plotter.view_isometric()
    frame_plotter.camera.position = (global_center[0] + camera_distance/1.3,
                        global_center[1] + camera_distance/1.3,
                        global_center[2] + camera_distance/1.3)
    frame_plotter.camera.focal_point = global_center
    frame_plotter.add_text('Isometric', position='upper_left', font_size=10)
    frame_plotter.add_text(f"Frame: {idx+1}/{total_frames}", position='upper_right', font_size=10)
    frame_plotter.add_mesh(mesh, show_edges=True, show_scalar_bar=False,opacity=0.75)
    frame_plotter.add_mesh(goal_mesh,color='green', show_edges=True, show_scalar_bar=False,opacity=0.33)

    # Side view (looking down X)
    frame_plotter.subplot(0, 1)
    frame_plotter.view_yz()
    frame_plotter.camera.position = (global_center[0] + camera_distance*1.3, global_center[1], global_center[2])
    frame_plotter.camera.focal_point = global_center
    frame_plotter.add_text('Side (X)', position='upper_left', font_size=10)
    frame_plotter.add_mesh(mesh, show_edges=True, show_scalar_bar=False)
    frame_plotter.add_mesh(goal_mesh, color ='green', show_edges=True, show_scalar_bar=False,opacity=0.25,style="wireframe")

    # Front view (looking down Y)
    frame_plotter.subplot(1,0)
    frame_plotter.view_xz()
    frame_plotter.camera.position = (global_center[0], global_center[1] + camera_distance, global_center[2])
    frame_plotter.camera.focal_point = global_center
    frame_plotter.add_text('Front (Y)', position='upper_left', font_size=10)
    frame_plotter.add_mesh(mesh, show_edges=True, show_scalar_bar=False)
    frame_plotter.add_mesh(goal_mesh, color ='green', show_edges=True, show_scalar_bar=False,opacity=0.25,style="wireframe")

    # Top view (looking down Z)
    frame_plotter.subplot(1,1)
    frame_plotter.view_xy()
    frame_plotter.camera.position = (global_center[0], global_center[1], global_center[2] + camera_distance)
    frame_plotter.camera.focal_point = global_center
    frame_plotter.add_text('Top (Z)', position='upper_left', font_size=10)
    frame_plotter.add_mesh(mesh, show_edges=True, show_scalar_bar=False)
    frame_plotter.add_mesh(goal_mesh, color ='green', show_edges=True, show_scalar_bar=False,opacity=0.25,style="wireframe")

    # Set consistent zoom for all views
    for i in range(2):
        for j in range(2):
            frame_plotter.subplot(i, j)
            frame_plotter.set_focus(global_center)
            frame_plotter.reset_camera_clipping_range()

    # Add press points if requested
    if planes:
        for i in range(2):
            for j in range(2):
                frame_plotter.subplot(i, j)
                frame_plotter.add_mesh(planes[0], color='green', opacity=0.7, point_size=10)
                frame_plotter.add_mesh(planes[1], color='green', opacity=0.7, point_size=10)
    
    # Render and return image
    frame_plotter.render()
    
    # Create a temporary file name based on the frame index
    temp_frame_path = f"temp_frame_{idx:04d}.png"
    frame_plotter.screenshot(temp_frame_path)
    frame_plotter.close()
    
    return idx, temp_frame_path

# Modify the create_combined function to use parallel processing
def create_combined_parallel(meshes, planes, goal_mesh=None, name='animation.gif', 
                             plot_presses=True, out_path=None, max_workers=None):
    if not out_path:
        out_path = "data/gifs"
    out_path = os.path.join(out_path, name)

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    
    # Calculate global bounds from all meshesas meshcontainers
    print("Calculating global bounds...")
    all_bounds = []
    part_meshes = []
    for part in meshes:
        fname = 'tmp.obj'
        part.obj.write(fname)
        mesh = pv.read(fname)
        os.remove(fname)  
        part_meshes.append(mesh)
        all_bounds.append(mesh.bounds)
  
    # Get the min/max bounds across all frames
    global_bounds = np.array(all_bounds)
    min_bounds = np.min(global_bounds[:, ::2], axis=0)  # Get min x,y,z
    max_bounds = np.max(global_bounds[:, 1::2], axis=0)  # Get max x,y,z
    global_center = (min_bounds + max_bounds) / 2
    
    # Calculate camera distance based on global bounds
    diagonal = np.linalg.norm(max_bounds - min_bounds)
    camera_distance = diagonal * 1.5  # Adjust this multiplier as needed
    
    total_frames = len(part_meshes)
    
    # Prepare arguments for parallel processing
    frame_data = []
    for idx, mesh in enumerate(part_meshes):
        frame_data.append((idx, mesh, goal_mesh if goal_mesh else part_meshes[-1], 
                            planes[idx] if plot_presses else None, 
                            global_center, camera_distance, total_frames))
    
    # Process frames in parallel
    temp_frame_paths = []
    
    print(f"Processing {total_frames} frames in parallel...")
    with concurrent.futures.ProcessPoolExecutor(max_workers=max_workers) as executor:
        future_to_idx = {executor.submit(process_single_frame, data): data[0] for data in frame_data}
        
        for future in concurrent.futures.as_completed(future_to_idx):
            idx = future_to_idx[future]
            try:
                frame_idx, temp_path = future.result()
                temp_frame_paths.append((frame_idx, temp_path))
                if frame_idx % 10 == 0:
                    print(f"Completed frame {frame_idx+1}/{total_frames}")
            except Exception as exc:
                print(f"Frame {idx} generated an exception: {exc}")
    
    # Sort the frames by index
    temp_frame_paths.sort()
    
    # Combine frames into a GIF using imageio
    try:
        import imageio
        print("Creating GIF from frames...")
        with imageio.get_writer(out_path, mode='I', duration=0.2) as writer:
            for _, frame_path in temp_frame_paths:
                writer.append_data(imageio.imread(frame_path))
                # Remove temporary frame after adding to GIF
                os.remove(frame_path)
        print(f"GIF saved to {out_path}")
    except ImportError:
        # If imageio is not available, list the frames so they can be combined another way
        print("imageio not found, using PIL instead.")
        from PIL import Image
        frames = [Image.open(frame_path) for _, frame_path in temp_frame_paths]
        frames[0].save(out_path, save_all=True, append_images=frames[1:], 
                      optimize=False, duration=200, loop=0)
        for _, frame_path in temp_frame_paths:
            os.remove(frame_path)
        print(f"GIF saved to {out_path}")

# Update the visualize_series function to use the parallel version
def visualize_series_parallel(series_id, db, goal_mesh=None, max_workers=None, out_path=None):
    print("getting series ", series_id)
    strikes = db.get_series(series_id)
    tool_meshes = []
    part_meshes = []
    if len(strikes) < 1:
        print("not enough strikes")
        print("--------------------------------")
        return
    for strike in strikes:
        tm, pm = extract_meshes(json.loads(strike['result']),
                              strike['press_object'],
                              strike['translation'],
                              strike['rotation'],
                              num_presses=2)
        tool_meshes.extend(tm)
        part_meshes.extend(pm)


    print("creating gif")
    create_combined_parallel(part_meshes, tool_meshes, goal_mesh=goal_mesh, name=series_id+'.gif',
                              max_workers=max_workers,out_path=out_path)
    print("--------------------------------")






if __name__ == "__main__":
    db_path = "/Users/josh/coding_projects/rl_proj/jax-forgeRL/jax-forge/jax_forge/data_storage/safe_stock_cogging.db"
    db = DBMS(db_path=db_path)
    series_ids = db.get_series_ids()
    for x in series_ids:
        print(x,len(db.get_series(x)))

    # series_ids = np.random.choice(np.array(series_ids),15)
    # print(series_ids)
    # series_id = "4b675652-ef0c-4b59-b621-771a187f973e"
    # series_id = "bf0ef774-c3ce-4ee8-bdbd-719e0a4bcc74"
    # series_id = "b1b55bd0-37cc-4c81-9791-a8637cd89f06"
    # series_id = "40aaff1c-0dd0-4e3e-896a-192cd714a507"
    # series_ids = ["be9f845a-a1ac-46fb-82ca-803982aabccb"]
    series_ids = ["8c4d7836-b7e5-45ac-a606-b25411397766"]


    # pv.start_xvfb()
    # series_ids = series_ids[-15:]
    for series_id in series_ids:
        visualize_series_parallel(db=db, series_id=series_id, 
                                  max_workers=24,
                                  goal_mesh=None,
                                  out_path="/Users/josh/coding_projects/rl_proj/jax-forgeRL/data/datasets/cogging_sequences/gifs")
        
        break
    