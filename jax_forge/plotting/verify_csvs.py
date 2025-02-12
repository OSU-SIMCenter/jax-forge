import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
import json

# Read the CSV file
df = pd.read_csv('data/csv/series_cd954322-e3db-456d-a798-750aa1113914/frame_0.csv')

# Convert the Neighbors column from string representation of list to actual list
df['Neighbors'] = df['Neighbors'].apply(json.loads)

# Create a 3D figure
fig = plt.figure(figsize=(15, 10))
ax = fig.add_subplot(111, projection='3d')

# Color map for different mesh IDs
colors = ['blue', 'red']

# Process each mesh ID separately
for mesh_id in df['ID'].unique():
    mesh_data = df[df['ID'] == mesh_id]
    
    if mesh_id == 1:
        # Split mesh ID 1 into two segments (assuming 121 nodes per segment)
        segment_size = 121
        segments = [
            mesh_data.iloc[:segment_size],
            mesh_data.iloc[segment_size:]
        ]
        
        for i, segment in enumerate(segments):
            # Plot nodes
            ax.scatter(segment['X'], segment['Y'], segment['Z'], 
                      c=colors[0], alpha=0.6, label=f'Mesh {mesh_id} Segment {i+1}')
            
            # Plot edges
            for idx, row in segment.iterrows():
                node = row['Node']
                x, y, z = row['X'], row['Y'], row['Z']
                
                # Draw edges to neighbors
                for neighbor in row['Neighbors']:
                    # Only draw if neighbor is in the same segment
                    if neighbor in segment['Node'].values:
                        neighbor_data = segment[segment['Node'] == neighbor].iloc[0]
                        ax.plot([x, neighbor_data['X']], 
                               [y, neighbor_data['Y']], 
                               [z, neighbor_data['Z']], 
                               c=colors[0], alpha=0.3)
    else:
        # Plot nodes for mesh ID 2
        ax.scatter(mesh_data['X'], mesh_data['Y'], mesh_data['Z'], 
                  c=colors[1], alpha=0.6, label=f'Mesh {mesh_id}')
        
        # Plot edges for mesh ID 2
        for idx, row in mesh_data.iterrows():
            node = row['Node']
            x, y, z = row['X'], row['Y'], row['Z']
            
            # Draw edges to neighbors
            for neighbor in row['Neighbors']:
                neighbor_data = mesh_data[mesh_data['Node'] == neighbor].iloc[0]
                ax.plot([x, neighbor_data['X']], 
                       [y, neighbor_data['Y']], 
                       [z, neighbor_data['Z']], 
                       c=colors[1], alpha=0.3)

# Customize the plot
ax.set_xlabel('X')
ax.set_ylabel('Y')
ax.set_zlabel('Z')
ax.set_title('3D Mesh Visualization')
ax.legend()

# Add a bit of padding to the axes
ax.margins(0.1)

# Adjust the viewing angle for better visualization
ax.view_init(elev=20, azim=45)

plt.tight_layout()
plt.show()