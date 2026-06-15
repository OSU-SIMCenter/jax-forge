
from pathlib import Path
from typing import Dict, List, Tuple

# ------- Global project root path for jax-forge ------ # 
def get_jaxforge_root() -> Path:
    return Path(__file__).parent.parent.parent

# ------- Mesh Path Definitions -------- #
def get_project_mesh_dict() -> Dict:
    mesh_path = get_jaxforge_root() / "jax_forge" / "meshes"
    obj_mesh_path = mesh_path / "obj"
    json_mesh_path = mesh_path / "json"

    
    mesh_names = ["proc_cyl_stock", 
                       "ref_cyl_stock", 
                       "target_rect", 
                       "target_totempole1"]
    
    descs = ["Basic cylindrical stock with excess length",
             "Reference volume cylindrical stock for volume calculations",
             "Totempole made by Brian, manufactured on the AgilityForge on 02/06/2025 \
                                                            Cyl -> Oct -> Rect Faces",
              "Placeholder for Tie_Rod Geo"]
    mesh_dict = {}
    for i, (name, desc) in enumerate(zip(mesh_names,descs)):
        mesh_dict.update({
             name: {
            "mesh_id" : i,
            "desc" : desc,
            "obj_path" : obj_mesh_path / f"{name}.obj",
            "json_path" : json_mesh_path / f"{name}.json"
            }
        })
    
    return mesh_dict


# -----------------Logging and Data Handling-----------------#


def create_next_run_folder(directory):
    pattern = re.compile(r"^run_(\d+)$")
    folders = [item for item in os.listdir(directory) if os.path.isdir(directory, item)]
    run_folders = [folder for folder in folders if pattern.match(folder)]
    if run_folders:
        last_run_number = int(pattern.match(run_folders[-1]).group(1))
        next_run_number = last_run_number + 1
    else:
        next_run_number = 1

    next_run_folder = f"run_{next_run_number:03d}"
    next_run_folder_path = os.path.join(directory, next_run_folder)
    os.makedirs(next_run_folder_path)
    run_folders.append(next_run_folder)

    return run_folders, next_run_folder_path


def setup_data_dir(outputFolder="data/runs"):
    if not os.path.exists(outputFolder):
        os.makedirs(outputFolder)
    _, run_path = create_next_run_folder(outputFolder)
    return run_path
