
import os
import glob
from PIL import Image

# Path to unseen objects
base_dir = '/home/dpy/Desktop/YOLO_World-SAM-GraspNet/manipulator_grasp/assets/unseen_objects_40'

# List of folders to process (000 to 010)
target_folders = []
for i in range(11):  # 0 to 10
    prefix = f"{i:03d}_"
    # Find folders starting with this prefix
    folders = [f for f in os.listdir(base_dir) if f.startswith(prefix)]
    for f in folders:
        target_folders.append(os.path.join(base_dir, f))

print(f"Targeting folders: {target_folders}")

for folder in target_folders:
    # Find jpg files in this folder
    jpg_files = glob.glob(os.path.join(folder, '*.jpg'))
    
    for jpg_path in jpg_files:
        try:
            png_path = jpg_path.replace('.jpg', '.png')
            
            # Always overwrite or create
            with Image.open(jpg_path) as img:
                img.save(png_path, 'PNG')
                print(f"Converted: {jpg_path} -> {png_path}")
        except Exception as e:
            print(f"Error converting {jpg_path}: {e}")

print("Conversion complete for 000-010.")
