import os
import shutil

# Configuration
source_folder = "dataset\images"  # Current directory - change this to your images folder path
base_folder_name = "dataset"  # Where to create the batch folders - change if needed
total_images = 4900
batch_size = 100
num_batches = 49

# Create batch folders
for i in range(num_batches):
    folder_name = f"{i:03d}"  # Creates 000, 001, 002, etc.
    folder_path = os.path.join(base_folder_name, folder_name)
    os.makedirs(folder_path, exist_ok=True)
    print(f"Created folder: {folder_name}")

# Move images to their respective folders
for img_num in range(total_images):
    # Format image number as 4-digit string (0000, 0001, etc.)
    img_name = f"{img_num:04d}.png"
    
    # Calculate which batch this image belongs to
    batch_number = img_num // batch_size
    
    # Format folder name as 3-digit string (000, 001, etc.)
    target_folder = f"{batch_number:03d}"
    
    # Source and destination paths
    source_path = os.path.join(source_folder, img_name)
    dest_path = os.path.join(base_folder_name, target_folder, img_name)
    
    # Move the file if it exists
    if os.path.exists(source_path):
        shutil.move(source_path, dest_path)
        print(f"Moved {img_name} to {target_folder}/")
    else:
        print(f"Warning: {img_name} not found!")

print("\nOrganization complete!")
print(f"Images organized into {num_batches} folders (000-048)")