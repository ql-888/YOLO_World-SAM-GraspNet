
import os
import glob
from PIL import Image

# Path to unseen objects
base_dir = '/home/dpy/Desktop/YOLO_World-SAM-GraspNet/manipulator_grasp/assets/unseen_objects_40'

# Find all jpg files recursively
jpg_files = glob.glob(os.path.join(base_dir, '**', '*.jpg'), recursive=True)

print(f"Found {len(jpg_files)} JPG files. Converting to PNG...")

for jpg_path in jpg_files:
    try:
        png_path = jpg_path.replace('.jpg', '.png')
        if os.path.exists(png_path):
            print(f"Skipping {png_path}, already exists.")
            continue
            
        with Image.open(jpg_path) as img:
            img.save(png_path, 'PNG')
            print(f"Converted: {jpg_path} -> {png_path}")
    except Exception as e:
        print(f"Error converting {jpg_path}: {e}")

print("Conversion complete.")
