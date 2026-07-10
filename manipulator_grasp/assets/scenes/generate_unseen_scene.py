
import os
import glob
import xml.etree.ElementTree as ET
import numpy as np

# Paths
base_dir = '/home/dpy/Desktop/YOLO_World-SAM-GraspNet/manipulator_grasp'
assets_dir = os.path.join(base_dir, 'assets')
scenes_dir = os.path.join(assets_dir, 'scenes')
unseen_dir = os.path.join(assets_dir, 'unseen_objects_40')
input_scene = os.path.join(scenes_dir, 'scene_conveyor.xml')
output_scene = os.path.join(scenes_dir, 'scene_unseen.xml')

# Template strings
asset_template = """
        <texture name="{name}_tex" type="2d" file="{tex_path}" />
        <material name="{name}_mat" texture="{name}_tex" specular="0.5" shininess="0.5" />
        <mesh name="{name}_visual" file="{visual_path}" />
        <mesh name="{name}_col" file="{col_path}" />
"""

body_template = """
        <body name="{name}" pos="{x} {y} {z}" quat="{qw} {qx} {qy} {qz}">
            <freejoint/>
            <geom name="{name}_visual" type="mesh" mesh="{name}_visual" material="{name}_mat" contype="0" conaffinity="0" mass="0.1"/>
            <geom name="{name}_col" type="mesh" mesh="{name}_col" condim="6" friction="1.5 0.1 0.002" mass="0.1" rgba="1 1 1 0"/>
        </body>
"""

# Helper to find files
def find_files(folder):
    files = os.listdir(folder)
    
    # Visual Mesh
    visual = None
    if 'textured.obj' in files: visual = 'textured.obj'
    elif 'Scan.obj' in files: visual = 'Scan.obj'
    
    # Collision Mesh
    col = None
    if 'textured_vhacd.obj' in files: col = 'textured_vhacd.obj'
    elif 'decomp.obj' in files: col = 'decomp.obj'
    elif 'collision.obj' in files: col = 'collision.obj'
    else: col = visual # Fallback
    
    # Texture
    tex = None
    if 'texture_map.png' in files: tex = 'texture_map.png'
    elif 'Scan.png' in files: tex = 'Scan.png'
    elif 'texture_map.jpg' in files: tex = 'texture_map.jpg'
    elif 'Scan.jpg' in files: tex = 'Scan.jpg'
    
    return visual, col, tex

# Read original scene
with open(input_scene, 'r') as f:
    content = f.read()

# Split content
# We will insert assets before </asset> and bodies before </worldbody>
asset_insert_idx = content.rfind('</asset>')
worldbody_insert_idx = content.rfind('</worldbody>')

if asset_insert_idx == -1 or worldbody_insert_idx == -1:
    print("Error: Could not find insertion points in scene XML")
    exit(1)

# Generate strings
new_assets = []
new_bodies = []
obj_names = []

folders = sorted(os.listdir(unseen_dir))
import random
random.seed(42)

for folder_name in folders:
    # Check if folder starts with number <= 10
    try:
        obj_id = int(folder_name.split('_')[0])
        if obj_id > 10:
            continue
    except ValueError:
        continue

    folder_path = os.path.join(unseen_dir, folder_name)
    if not os.path.isdir(folder_path):
        continue
        
    visual, col, tex = find_files(folder_path)
    
    if not visual or not tex:
        print(f"Skipping {folder_name}: Missing visual or texture")
        continue
        
    obj_name = folder_name
    obj_names.append(obj_name)
    
    # Relative paths from scenes directory
    # scenes/scene.xml -> ../unseen_objects_40/folder/file
    rel_path_base = f"../unseen_objects_40/{folder_name}"
    visual_path = f"{rel_path_base}/{visual}"
    col_path = f"{rel_path_base}/{col}"
    tex_path = f"{rel_path_base}/{tex}"
    
    new_assets.append(asset_template.format(
        name=obj_name,
        visual_path=visual_path,
        col_path=col_path,
        tex_path=tex_path
    ))
    
    # Initial Pose
    # Convoyer range: X starts around -0.5 to 0.5 (relative to robot? No, check scene)
    # in scene_conveyor.xml: red_box_1 pos="0.8 -0.1 0.215"
    # robot at 0,0,0 (but base is offset? no, worldbody has floor at 0)
    # Conveyor body at "0.8 -0.1 0.1", size "2.5 0.5 0.1" (half-sizes)
    # So conveyor centers at x=0.8. Length 5.0. X range: 0.8-2.5 = -1.7 to 3.3
    # Wait, size is half-extent. so +/- 2.5. Range [0.8-2.5, 0.8+2.5] = [-1.7, 3.3]
    # Robot is at ~0.8? No, robot logic is complex.
    # In ur5_grasp_env: "Start X: Robot(0.8) - 1.5 = -0.7"
    # Let's spawn them scattered along the conveyor before the workspace.
    # Workspace/Pickup zone: 1.4 0.6 0.73 (Wait, that's old scene)
    # In scene_conveyor: red_box_1 at 0.8.
    
    # Stack them to form a pile at the start of the conveyor
    # Conveyor starts at -1.7. Let's spawn at -1.0 to give them space.
    # Center Y is -0.1.
    
    x = -1.0 + np.random.uniform(-0.1, 0.1) 
    y = -0.1 + np.random.uniform(-0.1, 0.1) 
    # Start Z high enough and increment to avoid immediate collision
    # Z floor is 0.2 (conveyor height).
    z = 0.3 + (folders.index(folder_name) * 0.08) # Increment Z for each object
    
    new_bodies.append(body_template.format(
        name=obj_name,
        x=f"{x:.3f}", y=f"{y:.3f}", z=f"{z:.3f}",
        qw="1", qx="0", qy="0", qz="0"
    ))

# Construct new content
# Note: Since string insertion shifts indices, we must be careful or do it in one go (or reverse order)
# Actually, constructing parts is safer.


# Generate Slide Joint Conveyor Tiles (Physical Rail)
tile_template = """
        <body name="belt_tile_{i}" pos="{x} -0.1 0.2">
            <joint name="belt_joint_{i}" type="slide" axis="1 0 0" damping="100"/>
            <geom type="box" size="0.048 0.5 0.01" material="conveyor_mat" condim="6" friction="2.0 0.1 0.01"/>
        </body>
"""

tiles = []
# Conveyor range: Center 0.8, Length 5.0. Start -1.7, End 3.3.
# Tile length 0.1.
# Tile length 0.1. Use 0.095 for geom to create small gap
num_tiles = 50
start_x = -1.7
for i in range(num_tiles):
    x = start_x + i * 0.1 + 0.05 # Center of tile
    # Size is half-width. Length 0.1 -> half 0.05. 
    # To have gap, use 0.048 (length 0.096, gap 0.004)
    # Also increase friction
    tiles.append(tile_template.format(i=i, x=f"{x:.3f}").replace('size="0.05 0.5 0.01"', 'size="0.048 0.5 0.01"'))

# Replace static conveyor with tiles
# Find the static conveyor block
conveyor_block_start = '<body name="conveyor_belt" pos="0.8 -0.1 0.1">'
conveyor_block_end = '</body>'
start_idx = content.find(conveyor_block_start)
if start_idx != -1:
    end_idx = content.find(conveyor_block_end, start_idx) + len(conveyor_block_end)
    # Replace content with tiles
    content = content[:start_idx] + "".join(tiles) + content[end_idx:]
    
    # Re-calculate insertion indices since content length changed
    asset_insert_idx = content.rfind('</asset>')
    worldbody_insert_idx = content.rfind('</worldbody>')

part1 = content[:asset_insert_idx]
part2 = content[asset_insert_idx:worldbody_insert_idx]
part3 = content[worldbody_insert_idx:]

final_content = part1 + "".join(new_assets) + part2 + "".join(new_bodies) + part3

with open(output_scene, 'w') as f:
    f.write(final_content)

print(f"Generated {output_scene}")
print("Object Names for Python:")
print(obj_names)
