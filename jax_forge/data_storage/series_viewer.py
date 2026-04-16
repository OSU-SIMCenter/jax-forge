from jax_forge.data_storage.database_handler import DBMS
from jax_forge.utils.utils import get_jaxforge_root, extract_meshes
import pyvista as pv
import numpy as np
import os
import json
import concurrent.futures
from typing import List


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

def process_single_frame(frame_data):
    idx, mesh, goal_mesh, planes, global_center, camera_distance, total_frames = frame_data

    # Create a new plotter for each frame (important for thread safety)
    frame_plotter = pv.Plotter(shape=(2, 2), row_weights=[1.2, 1], col_weights=[1.2, 1], 
                       groups=[(0, 0), (0, 1), (1, 0), (1, 1)], 
                       window_size=(1600, 1000), off_screen=True, border=False)
    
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

    # Side view (looking down X)
    frame_plotter.subplot(0, 1)
    frame_plotter.view_yz()
    frame_plotter.camera.position = (global_center[0] + camera_distance*1.3, global_center[1], global_center[2])
    frame_plotter.camera.focal_point = global_center
    frame_plotter.add_text('Side (X)', position='upper_left', font_size=10)

    # Front view (looking down Y)
    frame_plotter.subplot(1,0)
    frame_plotter.view_xz()
    frame_plotter.camera.position = (global_center[0], global_center[1] + camera_distance, global_center[2])
    frame_plotter.camera.focal_point = global_center
    frame_plotter.add_text('Front (Y)', position='upper_left', font_size=10)

    # Top view (looking down Z)
    frame_plotter.subplot(1,1)
    frame_plotter.view_xy()
    frame_plotter.camera.position = (global_center[0], global_center[1], global_center[2] + camera_distance)
    frame_plotter.camera.focal_point = global_center
    frame_plotter.add_text('Top (Z)', position='upper_left', font_size=10)


    # Set consistent zoom for all views
    for i in range(2):
        for j in range(2):
            frame_plotter.subplot(i, j)
            frame_plotter.set_focus(global_center)
            frame_plotter.reset_camera_clipping_range()

        for i in range(2):
            for j in range(2):
                
                frame_plotter.add_mesh(mesh, show_edges=True, show_scalar_bar=False)
                
                if planes is not None:
                    frame_plotter.subplot(i, j)
                    frame_plotter.add_mesh(planes[0], color='blue', opacity=0.3, point_size=10)
                    frame_plotter.add_mesh(planes[1], color='blue', opacity=0.3, point_size=10)
                
                if goal_mesh is not None:
                    frame_plotter.subplot(i,j)
                    frame_plotter.add_mesh(goal_mesh, color ='green', show_edges=True, show_scalar_bar=False,opacity=0.35,style="wireframe")

    
    # Render and return image
    frame_plotter.render()
    
    # Create a temporary file name based on the frame index
    temp_frame_path = f"temp_frame_{idx:04d}.png"
    frame_plotter.screenshot(temp_frame_path)
    frame_plotter.close()
    
    return idx, temp_frame_path

# Modify the create_combined function to use parallel processing
def create_combined_parallel(meshes: List["MeshContainer"], 
                                planes: List[pv.PolyData], 
                                plot_presses=True, 
                                goal_mesh=None, 
                                last_frame_goal=False, 
                                name='animation.gif', 
                                out_path=None, 
                                max_workers=None):
    '''
    Docstring for create_combined_parallel
    
    :param meshes: list of part meshes as MeshContainer objects #TODO - do everything as pv.PolyData (breaks something - can't remember what D: )
    :param planes: list of plane meshes as pv.PolyData
    :param goal_mesh: mesh as a pv.PolyData
    :param last_frame_goal: If True - uses the last frame of the series as a dummy goal - overwrites any explicitly passed goal mesh
    :param name: name of gif to be created
    :param plot_presses: Plots press mesh if true
    :param out_path: path to save gift
    :param max_workers: Description
    '''

    if not out_path:
        out_path = "data/gifs"
    out_path = os.path.join(out_path, name)

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    #TODO - fix this so we don't need to write to a tmp.obj file - extract_meshes
    # already returns pv.meshes for planes so it can return pv.meshes for part_meshes
    # Calculate global bounds from all meshesas meshcontainers

    print("Calculating global bounds...")
    all_bounds = []
    part_meshes = []
    for part in meshes:
        fname = get_jaxforge_root() / 'jax_forge' / 'tmpviz' / 'tmp.obj'
        part.obj.write(fname)
        mesh = pv.read(fname)
        os.remove(fname)  
        part_meshes.append(mesh)
        all_bounds.append(mesh.bounds)
    
    if last_frame_goal:
        goal_mesh = part_meshes[-1]
    
    if goal_mesh: all_bounds.append(goal_mesh.bounds)
    # Get the min/max bounds across all frames
    global_bounds = np.array(all_bounds)
    min_bounds = np.min(global_bounds[:, ::2], axis=0)  # Get min x,y,z
    max_bounds = np.max(global_bounds[:, 1::2], axis=0)  # Get max x,y,z
    global_center = (min_bounds + max_bounds) / 2

    # Calculate camera distance based on global bounds
    diagonal = np.linalg.norm(max_bounds - min_bounds)
    camera_distance = diagonal * 1.5  # Adjust this multiplier as needed - works well for cylinder cogging
    
    total_frames = len(part_meshes)
    
    # Prepare arguments for parallel processing
    frame_data = []
    for idx, mesh in enumerate(part_meshes):
        frame_data.append((idx, mesh, goal_mesh, 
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
def visualize_series_parallel(series_id, db, ref='tool', goal_mesh=None, last_frame_goal=False, max_workers=None, out_path=None):
    print("getting series ", series_id)
    assert ref in ('tool', 'workpiece')
    strikes = db.get_strikes_by_series(series_id)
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
                              ref=ref,
                              num_presses=2)
        tool_meshes.extend(tm)
        part_meshes.extend(pm)


    print("creating gif")
    create_combined_parallel(part_meshes, tool_meshes, 
                                goal_mesh=goal_mesh, last_frame_goal=last_frame_goal,
                                name=series_id + ref +'.gif',
                                max_workers=max_workers,out_path=out_path)
    print("--------------------------------")


if __name__ == "__main__":

    from jax_forge.utils.utils import get_jaxforge_root,get_project_mesh_dict
    
    root = get_jaxforge_root().parent
    # db_path = root / "logs" / "crossq_05-23-2025" / "crossq_05-23-2025-database.db"
    # db_path = '/local/scratch/groves/jax-forgeRL/models/forge-net/forge_net/data/databases/noisy_cogging.db'
    # db_path = "/local/scratch/groves/jax-forgeRL/jax-forge/data/clean_database_test.db"
    db_path = "/local/scratch/groves/jax-forgeRL/data/hi-fi-cogging.db"
    db = DBMS(db_path=db_path)
    # db.remove_empty_series() # clean up the database - this deletes empty entries
    # db.remove_empty_strikes()
    series_ids = db.get_series_ids()
    #series_ids = db.get_lastn_series(n=100, min_strikes=20) # e.g get the last n series 
    # print(f"Found qualifying series_ids {series_ids}")
    pv.start_xvfb() # This is for running the series_viewer headless e.g over SSH
    out_path = "/local/scratch/groves/jax-forgeRL/data/rand_cogging/data/rand_cogging/"
    goal_mesh_path = get_project_mesh_dict()["target_rect"].get('obj_path')
    goal_mesh = pv.read_meshio(filename=goal_mesh_path,file_format='obj')
    # series_ids = series_ids[-15:] # OR get a specific series
    # series_ids = ["72f102a6-9d91-490e-8a81-0c64ef0b9945"]
    # series_ids = ["032abac8-1ec5-4668-bf6c-6c85f041da81"]
    # series_ids = ["ad756cb5-d4df-4fa3-abfe-c562d813858e"]
    # series_ids = ["3abff69b-8adf-4ce8-8492-b07325c47861"]
    visualize_series_parallel(db=db, 
                            series_id=series_ids[4], 
                            max_workers=36,
                            ref='tool',
                            last_frame_goal=True,
                            goal_mesh=None,
                            out_path=out_path) 

    #  # OR specify series_ids
    # for series_id in series_ids:
    #     if series_id not in [os.path.splitext(gif)[0] for gif in os.listdir(out_path)]:
    #         visualize_series_parallel(db=db, 
    #                                   series_id=series_id, 
    #                                   max_workers=36,
    #                                   ref='workpiece',
    #                                   goal_mesh=goal_mesh,
    #                                   out_path=out_path)
    #     else:
    #         print(f"skipped series{series_id} because it was already in out_path")
            