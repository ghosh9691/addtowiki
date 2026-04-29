import os
import fileinput

# Define the root directory of the repository
root_dir = "."

csharp_files = []

# Search for all .cs files in the repository
for root, dirs, files in os.walk(root_dir):
    for file in files:
        if file.endswith(".cs"): 
            csharp_files.append(os.path.join(root, file))

# Count the total lines of C# code
total_lines = 0
for file_path in csharp_files:
    with open(file_path, 'r') as file:
        total_lines += sum(1 for line in file)

print(f"Total lines of C# code in the repository: {total_lines}")