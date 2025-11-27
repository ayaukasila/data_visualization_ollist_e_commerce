import open3d as o3d
import numpy as np
import matplotlib.pyplot as plt
import os

print("\n1: Loading and Visualization")

script_dir = os.path.dirname(os.path.abspath(__file__))
file_path = os.path.join(script_dir, "dog.stl")  
mesh = o3d.io.read_triangle_mesh(file_path)

mesh.compute_vertex_normals()
o3d.visualization.draw_geometries([mesh], window_name="Original Model")

print("Vertices:", np.asarray(mesh.vertices).shape[0])
print("Triangles:", np.asarray(mesh.triangles).shape[0])
print("Has color:", mesh.has_vertex_colors())
print("Has normals:", mesh.has_vertex_normals())

# 2
print("\n2: Conversion to Point Cloud")

pcd = mesh.sample_points_uniformly(number_of_points=30000)
pcd.estimate_normals()  
o3d.visualization.draw_geometries([pcd], window_name="Point Cloud")

print("Points:", np.asarray(pcd.points).shape[0])
print("Has color:", pcd.has_colors())

# 3
print("\n3: Surface Reconstruction (Poisson)")
print("Running Poisson surface reconstruction...")


with o3d.utility.VerbosityContextManager(o3d.utility.VerbosityLevel.Error):
    mesh_rec, densities = o3d.geometry.TriangleMesh.create_from_point_cloud_poisson(
        pcd, depth=8, scale=1.1, linear_fit=True
    )


bbox = pcd.get_axis_aligned_bounding_box()
bbox = bbox.scale(1.05, bbox.get_center())
mesh_color = mesh_rec.crop(bbox)


verts = np.asarray(mesh_color.vertices)
z = verts[:, 2]
z_norm = (z - z.min()) / (z.ptp() + 1e-9)
color_map = plt.get_cmap("jet")(z_norm)[:, :3]  
mesh_color.vertex_colors = o3d.utility.Vector3dVector(color_map)

# Метрики перед очисткой
print("Reconstructed (colored) — Vertices:",
      np.asarray(mesh_color.vertices).shape[0])
print("Reconstructed (colored) — Triangles:",
      np.asarray(mesh_color.triangles).shape[0])
print("Reconstructed (colored) — Has color:", mesh_color.has_vertex_colors())


o3d.visualization.draw_geometries(
    [mesh_color], window_name="Reconstructed Mesh (Poisson) — Colored",
    mesh_show_back_face=True
)

# Очистка по низкой плотности и показ второго окна
densities = np.asarray(densities)
low_mask = densities < np.quantile(densities, 0.01)  
mesh_clean = mesh_rec
mesh_clean.remove_vertices_by_mask(low_mask)
mesh_clean = mesh_clean.crop(bbox)
mesh_clean.paint_uniform_color([0.7, 0.7, 0.7])
mesh_clean.compute_vertex_normals()

print("Cleaned — Vertices:", np.asarray(mesh_clean.vertices).shape[0])
print("Cleaned — Triangles:", np.asarray(mesh_clean.triangles).shape[0])
print("Cleaned — Has color:", mesh_clean.has_vertex_colors())

o3d.visualization.draw_geometries(
    [mesh_clean], window_name="Reconstructed Mesh — Cleaned (Gray)",
    mesh_show_back_face=True
)

mesh_crop = mesh_clean


# 4
print("\n4: Voxelization")

voxel_grid = o3d.geometry.VoxelGrid.create_from_point_cloud(pcd, voxel_size=0.1)

#  каждый воксель в настоящий куб
voxel_mesh = o3d.geometry.TriangleMesh()
for voxel in voxel_grid.get_voxels():
    cube = o3d.geometry.TriangleMesh.create_box(width=0.1, height=0.1, depth=0.1)
    cube.translate(voxel.grid_index * 0.1)
    cube.paint_uniform_color([0.8, 0.8, 0.8])
    voxel_mesh += cube

o3d.visualization.draw_geometries([voxel_mesh], window_name="Voxelized Dog — Minecraft Style")

# 5
print("\n5: Adding a Plane ")

#широкая плоскость
plane = o3d.geometry.TriangleMesh.create_box(width=10, height=0.1, depth=10)
plane.paint_uniform_color([0.4, 0.8, 0.4])  # зеленая, как в примере

# находим центр и размеры модели
verts = np.asarray(mesh_crop.vertices)
center = verts.mean(axis=0)
mins = verts.min(axis=0)
maxs = verts.max(axis=0)
size = maxs - mins


plane.translate(center - plane.get_center())  


R = plane.get_rotation_matrix_from_xyz((0, np.radians(90), 0))  
plane.rotate(R, center=center)


o3d.visualization.draw_geometries(
    [mesh_crop, plane],
    window_name="Step 5 — Center Plane + Model",
    mesh_show_back_face=True
)

print("Plane centered at:", center)



# 6
print("\n6: Surface Clipping (cut along Y-axis)")

points = np.asarray(pcd.points)


mask = points[:, 1] < center[1]

pcd_clipped = o3d.geometry.PointCloud()
pcd_clipped.points = o3d.utility.Vector3dVector(points[mask])


gray_color = np.tile([0.7, 0.7, 0.7], (points[mask].shape[0], 1))
pcd_clipped.colors = o3d.utility.Vector3dVector(gray_color)


o3d.visualization.draw_geometries(
    [pcd_clipped],
    window_name="Step 6 — Clipped Model (Y-axis)"
)

print("Remaining points:", len(pcd_clipped.points))
print("Has color:", pcd_clipped.has_colors())


# 7
print("\n7: Working with Color and Extremes")


points = np.asarray(pcd_clipped.points)


z_values = points[:, 2]
z_min, z_max = z_values.min(), z_values.max()


z_norm = (z_values - z_min) / (z_max - z_min + 1e-9)
colors = plt.cm.coolwarm(z_norm)[:, :3]  
pcd_clipped.colors = o3d.utility.Vector3dVector(colors)


min_point = points[np.argmin(z_values)]
max_point = points[np.argmax(z_values)]

colors_ext = np.copy(colors)
colors_ext[np.argmin(z_values)] = [0, 0, 1]   
colors_ext[np.argmax(z_values)] = [1, 0, 0]   
pcd_clipped.colors = o3d.utility.Vector3dVector(colors_ext)


sphere_min = o3d.geometry.TriangleMesh.create_sphere(radius=0.15)
sphere_min.translate(min_point)
sphere_min.paint_uniform_color([0, 0, 1])  

sphere_max = o3d.geometry.TriangleMesh.create_sphere(radius=0.15)
sphere_max.translate(max_point)
sphere_max.paint_uniform_color([1, 0, 0])  


o3d.visualization.draw_geometries(
    [pcd_clipped, sphere_min, sphere_max],
    window_name="Color Gradient + Extremes Highlighted",
    mesh_show_back_face=True
)


print(f"Min point (blue): {min_point}")
print(f"Max point (red): {max_point}")
