#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
把一个 MIDI 文件转换成 30 音八音盒纸带的 3D OBJ 模型。

几何规格（单位 mm）：
- 纸带厚度：0.25 mm
- 纸带宽度：70  mm
- 中间 30 条轨道，轨道间距：2 mm（中心到中心）
- 每个音孔：圆孔直径 2.4 mm
- 纸带沿 +X 方向前进，+Y 为宽度方向，+Z 为厚度方向
"""

import math
from dataclasses import dataclass
from typing import List, Tuple

import mido
import trimesh
from trimesh.creation import box, cylinder
from trimesh.boolean import difference as boolean_difference
import open3d as o3d
import numpy as np

# ===== 纸带 & 打孔参数（根据需要可以调） =====
TAPE_WIDTH_MM = 70.0
TAPE_THICKNESS_MM = 0.4

NUM_TRACKS = 30
TRACK_SPACING_MM = 2.0           # 轨道中心间距
HOLE_DIAMETER_MM = 2.4
HOLE_RADIUS_MM = HOLE_DIAMETER_MM / 2.0

LEAD_IN_MM = 10                # 纸带前端留白
LEAD_OUT_MM = 10               # 纸带末尾留白

MM_PER_BEAT = 5                # 每个拍子映射成多少 mm，可根据实际节奏与摇柄速度调节

# ===== 30 音机芯的音高排列（从左到右 30 条轨道） =====
# 文档中的标记为：C, D, G, A, B, C1, D1, E1, F1, F#1, G1, G#1, A1, A#1, B1,
#                  C2, C#2, D2, D#2, E2, F2, F#2, G2, G#2, A2, A#2, B2, C3, D3, E3
# 这里假定：
#   无数字 -> 实际为第 3 八度（C3..）
#   “1” -> 第 4 八度（C4..）
#   “2” -> 第 5 八度（C5..）
#   “3” -> 第 6 八度（C6..）
LAYOUT_NOTE_NAMES = [
    'C', 'D', 'G', 'A', 'B',
    'C1', 'D1', 'E1', 'F1', 'F#1', 'G1', 'G#1', 'A1', 'A#1', 'B1',
    'C2', 'C#2', 'D2', 'D#2', 'E2', 'F2', 'F#2', 'G2', 'G#2', 'A2', 'A#2', 'B2',
    'C3', 'D3', 'E3',
]

PITCH_CLASS = {
    'C': 0, 'C#': 1, 'D': 2, 'D#': 3, 'E': 4,
    'F': 5, 'F#': 6, 'G': 7, 'G#': 8,
    'A': 9, 'A#': 10, 'B': 11,
}


def layout_name_to_midi(name: str, low_octave: int = 3) -> int:
    """
    把类似 'C', 'F#1', 'B2' 这样的标记转成标准 MIDI 音高。
    low_octave=3 表示：没有数字时为 C3, 有 '1' 为 C4, 有 '2' 为 C5, ...
    MIDI 约定：C4 = 60
    """
    # 拆分出音名和“第几组”数字
    if name[-1].isdigit():
        base = name[:-1]     # 例如 'F#1' -> 'F#'
        idx = int(name[-1])  # 1/2/3
    else:
        base = name
        idx = 0

    if idx == 0:
        octave = low_octave
    else:
        octave = low_octave + idx

    pc = PITCH_CLASS[base]
    midi = (octave + 1) * 12 + pc
    return midi


LAYOUT_MIDI = [layout_name_to_midi(n) for n in LAYOUT_NOTE_NAMES]
MIDI_TO_TRACK_EXACT = {m: i for i, m in enumerate(LAYOUT_MIDI)}


def map_midi_note_to_track(note: int) -> int:
    """
    把任意 MIDI 音高映射到 30 条轨道之一：
    1. 如果音高刚好在机芯支持的 30 个音里，直接映射
    2. 否则先按“同音级”（pitch class）在机芯上找最近的音
       如果找不到同音级，再在全部 30 音里找最近的音
    """
    if note in MIDI_TO_TRACK_EXACT:
        return MIDI_TO_TRACK_EXACT[note]

    pc = note % 12
    candidates: List[Tuple[float, int]] = []
    for idx, m in enumerate(LAYOUT_MIDI):
        if m % 12 == pc:
            candidates.append((abs(m - note), idx))

    if candidates:
        candidates.sort(key=lambda x: x[0])
        return candidates[0][1]

    # 实在匹配不到同音级，就全局最近
    return min(range(len(LAYOUT_MIDI)), key=lambda i: abs(LAYOUT_MIDI[i] - note))


@dataclass
class HoleEvent:
    time_beats: float   # 绝对时间（单位：拍）
    track_index: int    # 0..29


def parse_midi_to_holes(midi_path: str) -> List[HoleEvent]:
    """
    从 MIDI 中取出所有 note_on 事件，并映射到 30 条轨道上。
    这里只看 note_on（velocity>0），忽略 note_off 和时值，
    对八音盒纸带来说，打孔位置只跟“开始时刻”有关。
    """
    mid = mido.MidiFile(midi_path)
    tpb = mid.ticks_per_beat

    events: List[HoleEvent] = []

    for track in mid.tracks:
        current_ticks = 0
        for msg in track:
            current_ticks += msg.time
            if msg.type == 'note_on' and msg.velocity > 0:
                time_beats = current_ticks / tpb
                track_idx = map_midi_note_to_track(msg.note)
                events.append(HoleEvent(time_beats=time_beats, track_index=track_idx))

    # 按时间排序
    events.sort(key=lambda e: e.time_beats)
    return events


def compute_tape_length_mm(events: List[HoleEvent]) -> float:
    """
    根据最后一个音的时间，计算纸带总长度。
    """
    if not events:
        return LEAD_IN_MM + LEAD_OUT_MM + 20.0  # 没有音时给个最小长度
    last_beat = max(e.time_beats for e in events)
    return LEAD_IN_MM + last_beat * MM_PER_BEAT + LEAD_OUT_MM

def build_strip_mesh(events: List[HoleEvent]) -> trimesh.Trimesh:
    """
    生成带有圆孔的纸带网格（Trimesh）。
    使用布尔差集：长方体纸带 - 所有圆柱体。
    """
    tape_length = compute_tape_length_mm(events)
    vertices = np.array([
        [0, 0, 0],
        [10, 0, 0],
        [10, 10, 0],
    ])
    faces = np.array([
        [0, 1, 2],
    ])
    # trig = trimesh.Trimesh(vertices=vertices, faces=faces)
    # ret = True
    # while ret:
    #     print("iter...")
    #     ret, trig = subdivide_long_edges(trig, 5)

    # 纸带主体（一个长方体），中心放在 (L/2, W/2, 厚度/2)
    strip = box(extents=(tape_length, TAPE_WIDTH_MM, TAPE_THICKNESS_MM))
    strip.apply_translation([tape_length / 2.0, TAPE_WIDTH_MM / 2.0, TAPE_THICKNESS_MM / 2.0])
    ret = True
    while ret:
        print("iter...")
        ret, strip = subdivide_long_edges(strip, 5)
        if ret == False:
            break

    # 计算 Y 方向的轨道位置
    track_area_width = TRACK_SPACING_MM * (NUM_TRACKS - 1)
    margin_y = (TAPE_WIDTH_MM - track_area_width) / 2.0

    hole_meshes: List[trimesh.Trimesh] = []
    hole_height = TAPE_THICKNESS_MM * 1.5  # 略长于纸带厚度，保证完全穿透

    for e in events:
        x = LEAD_IN_MM + e.time_beats * MM_PER_BEAT
        y = margin_y + e.track_index * TRACK_SPACING_MM
        z_center = TAPE_THICKNESS_MM / 2.0

        cyl = cylinder(radius=HOLE_RADIUS_MM,
                       height=hole_height,
                       sections=32)
        # cylinder 默认中心在原点，轴向 Z，沿 Z 方向伸展
        cyl.apply_translation([x, y, z_center])
        hole_meshes.append(cyl)

    if not hole_meshes:
        # 没有音符就直接返回纸带
        return strip

    # 把所有圆柱合并成一个网格，加快布尔运算
    holes_union = trimesh.util.concatenate(hole_meshes)

    # 布尔差集：纸带 - 孔
    # 需要 manifold3d 或 Blender 作为后端，推荐 manifold:contentReference[oaicite:2]{index=2}
    try:
        result = boolean_difference([strip, holes_union], engine='manifold')
    except Exception as exc:
        print("Boolean difference failed, 返回纸带和圆柱的组合场景：", exc)
        scene = trimesh.Scene([strip, holes_union])
        # 这里返回的是 Scene，不是单个 Trimesh；导出时要用 scene.export
        return scene

    return result


def subdivide_long_edges(mesh, max_edge_length=0.0001):
    """
    仅细分边长超过 max_edge_length 的边（单位：米，0.1mm = 0.0001m）
    """
    vertices = mesh.vertices
    faces = mesh.faces

    # 获取所有边及其长度
    edges = mesh.edges_unique
    edge_lengths = mesh.edges_unique_length

    if ((max(edge_lengths)/2.0) > max_edge_length):
        max_edge_length = max(edge_lengths)/2.0
    # 找出需要细分的边（长度 > 0.1mm）
    long_edges = edges[edge_lengths > max_edge_length]

    print("max_edge_length: ", max(edge_lengths))

    if len(long_edges) == 0:
        print("没有需要细分的边")
        return False,mesh

    # 在长边的中点插入新顶点
    new_vertices = []
    for edge in long_edges:
        v1, v2 = vertices[edge[0]], vertices[edge[1]]
        midpoint = (v1 + v2) / 2.0
        new_vertices.append(midpoint)

    # 更新顶点列表
    new_vertices = np.vstack([vertices, np.array(new_vertices)])

    # 重新构建面（替换旧的长边）
    new_faces = []
    for face in faces:
        # 检查该面的边是否需要细分
        subdivided = False
        for i in range(3):
            edge = sorted([face[i], face[(i + 1) % 3]])
            if edge in long_edges.tolist():
                # 找到该边的中点索引
                edge_idx = np.where((long_edges == edge).all(axis=1))[0][0]
                midpoint_idx = len(vertices) + edge_idx

                # 拆分三角形为 2 个新三角形
                new_face1 = [face[i], midpoint_idx, face[(i + 2) % 3]]
                new_face2 = [midpoint_idx, face[(i + 1) % 3], face[(i + 2) % 3]]

                new_faces.extend([new_face1, new_face2])
                subdivided = True
                break

        if not subdivided:
            new_faces.append(face)

    # 返回新网格
    return True,trimesh.Trimesh(vertices=new_vertices, faces=new_faces)


def export_to_obj(mesh_or_scene, output_path: str):
    """
    把网格或场景导出成 OBJ 文件。
    trimesh.exchange.obj 支持 OBJ 导出:contentReference[oaicite:3]{index=3}
    """
    mesh_or_scene.export(output_path, file_type='obj')
    print(f"OBJ 已导出到: {output_path}")


def triangle_edge_lengths(verts, tri):
    v0, v1, v2 = verts[tri]
    e0 = np.linalg.norm(v1 - v0)
    e1 = np.linalg.norm(v2 - v1)
    e2 = np.linalg.norm(v0 - v2)
    return (e0, e1, e2)

def subdivide_longest_edge(mesh, target=0.1):
    vertices = np.asarray(mesh.vertices)
    triangles = np.asarray(mesh.triangles)

    new_vertices = vertices.tolist()
    new_triangles = []

    has_split = False

    total_maxlen = 0
    for tri in triangles:
        e0, e1, e2 = triangle_edge_lengths(vertices, tri)

        max_len = max(e0, e1, e2)
        total_maxlen = max(total_maxlen, max_len)

        # If triangle is fine, keep it
        if max_len <= target:
            new_triangles.append(tri.tolist())
            continue

        has_split = True

        # Identify longest edge
        if max_len == e0:
            va, vb, vc = tri[0], tri[1], tri[2]
        elif max_len == e1:
            va, vb, vc = tri[1], tri[2], tri[0]
        else:
            va, vb, vc = tri[2], tri[0], tri[1]

        # Compute midpoint
        midpoint = (vertices[va] + vertices[vb]) * 0.5
        mid_idx = len(new_vertices)
        new_vertices.append(midpoint)

        # Replace original triangle with 2 new ones
        new_triangles.append([va, mid_idx, vc])
        new_triangles.append([mid_idx, vb, vc])

    new_mesh = o3d.geometry.TriangleMesh()
    new_mesh.vertices = o3d.utility.Vector3dVector(np.asarray(new_vertices))
    new_mesh.triangles = o3d.utility.Vector3iVector(np.asarray(new_triangles))
    print("Total max edge length: ", total_maxlen)
    return new_mesh, has_split


def adaptive_subdivide(mesh, max_edge=0.1, max_iter=100):
    mesh = o3d.geometry.TriangleMesh(
        o3d.utility.Vector3dVector(np.asarray(mesh.vertices)),
        o3d.utility.Vector3iVector(np.asarray(mesh.triangles)),
    )
    for i in range(max_iter):
        print(f"Iteration {i}...")
        mesh, changed = subdivide_longest_edge(mesh, max_edge)
        if not changed:
            print("No more triangles to subdivide. Done.")
            break
    return mesh


def midi_to_obj(midi_path: str, output_obj: str):
    events = parse_midi_to_holes(midi_path)
    print(f"从 {midi_path} 解析得到 {len(events)} 个打孔事件")
    mesh_or_scene = build_strip_mesh(events)
    # 2. 提取顶点和面数据
    vertices = np.asarray(mesh_or_scene.vertices)
    triangles = np.asarray(mesh_or_scene.faces)

    # 3. 创建 open3d 网格
    o3d_mesh = o3d.geometry.TriangleMesh()
    o3d_mesh.vertices = o3d.utility.Vector3dVector(vertices)
    o3d_mesh.triangles = o3d.utility.Vector3iVector(triangles)

    # 可选：计算法线（如果 trimesh 有法线，可以直接传递）
    # if hasattr(mesh_or_scene, "vertex_normals"):
    #     o3d_mesh.vertex_normals = o3d.utility.Vector3dVector(mesh_or_scene.vertex_normals)
    # else:
    o3d_mesh.compute_vertex_normals()  # 自动计算法线

    o3d_mesh = adaptive_subdivide(o3d_mesh, TAPE_THICKNESS_MM)

    o3d.io.write_triangle_mesh(output_obj, o3d_mesh)
    # export_to_obj(mesh_or_scene, output_obj)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="MIDI -> 30-note music box paper strip OBJ")
    parser.add_argument("midi", help="输入 MIDI 文件路径")
    parser.add_argument("obj", help="输出 OBJ 文件路径")
    parser.add_argument("--mm-per-beat", type=float, default=MM_PER_BEAT,
                        help="每拍对应的纸带长度（mm），决定纸带总长和节奏密度，默认 8 mm/beat")
    parser.add_argument("--lead-in", type=float, default=LEAD_IN_MM,
                        help="纸带前端留白（mm）")
    parser.add_argument("--lead-out", type=float, default=LEAD_OUT_MM,
                        help="纸带尾部留白（mm）")

    args = parser.parse_args()
    # 允许命令行临时覆盖全局参数
    MM_PER_BEAT = args.mm_per_beat
    LEAD_IN_MM = args.lead_in
    LEAD_OUT_MM = args.lead_out

    midi_to_obj(args.midi, args.obj)
