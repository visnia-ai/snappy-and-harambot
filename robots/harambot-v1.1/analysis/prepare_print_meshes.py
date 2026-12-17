"""Prepare closed print meshes without changing the exact CAD.

Run in the repository environment (trimesh/scipy). Remove collapsed STL
facets, then stitch only boundary vertices/edges within the 0.05 mm export
deflection. Larger defects fail rather than filling arbitrary holes.
"""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.spatial.distance import cdist
import trimesh


def clean(mesh):
    mesh.update_faces(mesh.nondegenerate_faces() & mesh.unique_faces())
    mesh.remove_unreferenced_vertices()
    return mesh


def boundary(mesh):
    counts = np.bincount(mesh.edges_unique_inverse)
    if np.any(counts > 2):
        raise ValueError('Non-manifold mesh')
    return mesh.edges_unique[counts == 1]


def prepare(path):
    mesh = trimesh.load_mesh(path, process=True)
    count = len(mesh.faces)
    mesh = clean(mesh)
    removed = count - len(mesh.faces)
    merged, split, moves = 0, 0, []
    # Merge only open-boundary pairs within half the tessellation deflection.
    for _ in range(16):
        if mesh.is_watertight:
            break
        ids = np.unique(boundary(mesh))
        xyz = mesh.vertices[ids]
        distances = cdist(xyz, xyz)
        distances[np.tril_indices(len(ids))] = np.inf
        i, j = np.unravel_index(distances.argmin(), distances.shape)
        if distances[i, j] > 0.025:
            break
        a, b = ids[i], ids[j]
        vertices, faces = mesh.vertices.copy(), mesh.faces.copy()
        vertices[a] = (vertices[a] + vertices[b])/2
        moves.append(float(distances[i, j]/2))
        faces[faces == b] = a
        mesh = clean(trimesh.Trimesh(vertices, faces, process=True))
        merged += 1
    # Snap boundary T-junctions to opposing edges and split their triangles.
    # No cap faces are added, and all movement is bounded by export deflection.
    for _ in range(16):
        if mesh.is_watertight:
            break
        edges = boundary(mesh)
        ids = np.unique(edges)
        a, b = mesh.vertices[edges[:, 0]], mesh.vertices[edges[:, 1]]
        vector = b-a
        delta = mesh.vertices[ids, None] - a
        t = np.einsum('vej,ej->ve', delta, vector) / np.einsum('ej,ej->e', vector, vector)
        projection = a + t[:, :, None]*vector
        distance = np.linalg.norm(mesh.vertices[ids, None] - projection, axis=2)
        distance[(t < 1e-4) | (t > 1-1e-4)] = np.inf
        i, j = np.unravel_index(distance.argmin(), distance.shape)
        if distance[i, j] > 0.05:
            raise ValueError(f'{path}: open seam exceeds 0.05 mm ({distance[i, j]:.6f})')
        q = ids[i]
        edge = edges[j]
        candidates = np.flatnonzero(np.isin(mesh.faces, edge).sum(axis=1) == 2)
        if len(candidates) != 1:
            raise ValueError(f'{path}: ambiguous boundary triangle')
        face_id = candidates[0]
        face = mesh.faces[face_id]
        third = np.flatnonzero(~np.isin(face, edge))[0]
        face = np.roll(face, 2-third)
        vertices, faces = mesh.vertices.copy(), mesh.faces.copy()
        vertices[q] = projection[i, j]
        moves.append(float(distance[i, j]))
        faces[face_id] = [face[0], q, face[2]]
        faces = np.vstack((faces, [q, face[1], face[2]]))
        mesh = clean(trimesh.Trimesh(vertices, faces, process=True))
        split += 1
    if not mesh.is_watertight or not mesh.is_volume:
        raise ValueError(f'{path}: STL is not a closed, consistently wound volume')
    if removed or merged or split:
        path.write_bytes(mesh.export(file_type='stl'))
    print(f'{path.name}: closed volume; {removed} collapsed facets removed, {merged} vertex pairs merged, {split} edges split')
    return dict(file=path.name, removed_facets=removed, merged_pairs=merged, split_edges=split,
                max_vertex_move_mm=max(moves, default=0.0), watertight=True, triangles=len(mesh.faces))


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('paths', nargs='+', type=Path)
    ap.add_argument('--report', type=Path, required=True)
    args = ap.parse_args()
    args.report.write_text(json.dumps([prepare(p) for p in args.paths], indent=2))
