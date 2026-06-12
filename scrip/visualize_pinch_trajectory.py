#!/usr/bin/env python3
"""
离线可视化记录的捏合轨迹 + 夹爪位姿。

从 outputs/pinch_grip_*.npz 加载数据，生成 6 面板图：
  左上: 3D 透视轨迹 (base 系)
  中上: X/Y 俯视轨迹
  右上: X/Z 正视轨迹
  左下: Y/Z 侧视轨迹
  中下: 捏合宽度时序 (含段边界)
  右下: 捏合宽度分布直方图
  叠加: 夹爪坐标系采样、相机位置、段起止标记

用法:
  python scrip/visualize_pinch_trajectory.py outputs/pinch_grip_20250611_120000.npz
  python scrip/visualize_pinch_trajectory.py outputs/pinch_grip_20250611_120000.npz --segments 0,2
  python scrip/visualize_pinch_trajectory.py outputs/pinch_grip_20250611_120000.npz --save fig.png
"""

import argparse
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
from mpl_toolkits.mplot3d import Axes3D, proj3d
from matplotlib.patches import FancyArrowPatch


# ---------------------------------------------------------------------------
# Quaternion → rotation matrix
# ---------------------------------------------------------------------------

def quat_to_rot(q):
    w, x, y, z = q
    return np.array([
        [1 - 2*y*y - 2*z*z,     2*x*y - 2*w*z,     2*x*z + 2*w*y],
        [    2*x*y + 2*w*z, 1 - 2*x*x - 2*z*z,     2*y*z - 2*w*x],
        [    2*x*z - 2*w*y,     2*y*z + 2*w*x, 1 - 2*x*x - 2*y*y],
    ], dtype=np.float64)


# ---------------------------------------------------------------------------
# Arrow in 3D matplotlib axis
# ---------------------------------------------------------------------------

class Arrow3D(FancyArrowPatch):
    def __init__(self, xs, ys, zs, *args, **kwargs):
        super().__init__((0, 0), (0, 0), *args, **kwargs)
        self._verts3d = xs, ys, zs

    def do_3d_projection(self, renderer=None):
        xs3d, ys3d, zs3d = self._verts3d
        xs, ys, zs = proj3d.proj_transform(xs3d, ys3d, zs3d, self.axes.M)
        self.set_positions((xs[0], ys[0]), (xs[1], ys[1]))
        return np.min(zs)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def visualize(npz_path, selected_segs=None, save_path=None):
    data = np.load(npz_path, allow_pickle=True)

    traj        = data["positions_base"]                     # (N, 3)
    pw_tip      = data["pinch_widths_tip_m"]                 # (N,)
    pw_kn       = data.get("pinch_widths_knuckle_m", None)   # (N,) or None
    pc          = data["pinch_centers_base_m"]                # (N, 3)
    pq          = data["pinch_quaternions_xyzw"]              # (N, 4)
    boundaries  = data["segment_boundaries"]                  # (K, 2)
    T_cam1_base = data.get("T_cam1_base", None)               # (4, 4)
    T_cam2_base = data.get("T_cam2_base", None)               # (4, 4)

    N = len(traj)
    if N == 0:
        print("轨迹为空。")
        return

    # --- frame selection ---
    if selected_segs is not None:
        mask = np.zeros(N, dtype=bool)
        for si in selected_segs:
            if si < len(boundaries):
                s, e = boundaries[si]
                mask[s:e] = True
        idx = np.where(mask)[0]
        if len(idx) == 0:
            print(f"所选段 {selected_segs} 无数据。")
            return
        title_suffix = f" – segments {selected_segs}"
    else:
        idx = np.arange(N)
        title_suffix = ""

    t_plot   = traj[idx]
    pw_plot  = pw_tip[idx] if len(pw_tip) == N else None
    pc_plot  = pc[idx] if len(pc) == N else None
    pq_plot  = pq[idx] if len(pq) == N else None

    # --- color by pinch width ---
    if pw_plot is not None and len(pw_plot) > 0:
        pw_mm = pw_plot * 1000.0
        norm = plt.Normalize(pw_mm.min(), pw_mm.max())
        cmap = plt.cm.viridis_r
        colors = cmap(norm(pw_mm))
        sm = plt.cm.ScalarMappable(norm=norm, cmap=cmap)
    else:
        colors = None
        sm = None

    # --- camera positions ---
    cam_pos = {}
    if T_cam1_base is not None:
        cam_pos["cam1(base)"] = T_cam1_base[:3, 3]
    if T_cam2_base is not None:
        cam_pos["cam2"] = T_cam2_base[:3, 3]

    # --- pose sample indices (in global frame numbering) ---
    n_samples = min(24, len(idx))
    stride = max(1, len(idx) // n_samples)
    pose_global_idx = idx[::stride]  # global frame numbers for drawing poses

    # ==================================================================
    # Figure
    # ==================================================================
    fig = plt.figure(figsize=(19, 11))
    fig.suptitle(f"Pinch Grip Trajectory{title_suffix}  —  {Path(npz_path).name}",
                 fontsize=12, fontweight='bold')

    # -- (0,0) 3D perspective --
    ax3d: Axes3D = fig.add_subplot(2, 3, 1, projection='3d')
    _draw_3d_perspective(ax3d, t_plot, colors, sm, pc_plot, pq_plot, pose_global_idx,
                         idx, boundaries, cam_pos)

    # -- (0,1) Top  X/Y --
    ax_xy = fig.add_subplot(2, 3, 2)
    _draw_2d_projection(ax_xy, t_plot[:, 0], t_plot[:, 1], colors, sm,
                        "Top View (X/Y)", "X (m)", "Y (m)",
                        idx, boundaries, cam_pos, proj_axes=(0, 1),
                        pc=pc_plot, pq=pq_plot, pose_global_idx=pose_global_idx)

    # -- (0,2) Front  X/Z --
    ax_xz = fig.add_subplot(2, 3, 3)
    _draw_2d_projection(ax_xz, t_plot[:, 0], t_plot[:, 2], colors, sm,
                        "Front View (X/Z)", "X (m)", "Z (m)",
                        idx, boundaries, cam_pos, proj_axes=(0, 2),
                        pc=pc_plot, pq=pq_plot, pose_global_idx=pose_global_idx)

    # -- (1,0) Side  Y/Z --
    ax_yz = fig.add_subplot(2, 3, 4)
    _draw_2d_projection(ax_yz, t_plot[:, 1], t_plot[:, 2], colors, sm,
                        "Side View (Y/Z)", "Y (m)", "Z (m)",
                        idx, boundaries, cam_pos, proj_axes=(1, 2),
                        pc=pc_plot, pq=pq_plot, pose_global_idx=pose_global_idx)

    # -- (1,1) Pinch width time series --
    ax_t = fig.add_subplot(2, 3, 5)
    _draw_width_timeline(ax_t, pw_plot, pw_kn, idx, boundaries, N)

    # -- (1,2) Pinch width histogram --
    ax_h = fig.add_subplot(2, 3, 6)
    _draw_width_histogram(ax_h, pw_plot, pw_kn)

    plt.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches='tight', facecolor='white')
        print(f"已保存: {save_path}")
    else:
        plt.show()


# ---------------------------------------------------------------------------
# 3D perspective panel
# ---------------------------------------------------------------------------

def _draw_3d_perspective(ax, traj, colors, sm, pc, pq, pose_global_idx,
                          plot_idx, boundaries, cam_pos):
    x, y, z = traj[:, 0], traj[:, 1], traj[:, 2]

    # Trajectory line segments
    if colors is not None:
        for i in range(len(x) - 1):
            ax.plot(x[i:i+2], y[i:i+2], z[i:i+2], color=colors[i], lw=1.0, alpha=0.8)
    else:
        ax.plot(x, y, z, 'c-', lw=1.0, alpha=0.8)

    # Start / end
    ax.scatter(x[0], y[0], z[0], c='lime', s=50, marker='o', edgecolors='k',
               linewidth=0.4, zorder=10, label='start')
    ax.scatter(x[-1], y[-1], z[-1], c='red', s=50, marker='X', edgecolors='k',
               linewidth=0.4, zorder=10, label='end')

    # Segment boundaries
    _mark_segments_3d(ax, traj, plot_idx, boundaries, x, y, z)

    # Pose frames
    _draw_poses_3d(ax, pc, pq, pose_global_idx)

    # Cameras
    for name, pos in cam_pos.items():
        ax.scatter(*pos, c='magenta', s=60, marker='s', zorder=10)
        ax.text(pos[0], pos[1], pos[2], f" {name}", fontsize=7, color='magenta')

    # Colorbar
    if sm is not None:
        cbar = plt.colorbar(sm, ax=ax, shrink=0.55, pad=0.08)
        cbar.set_label("pinch width (mm)", fontsize=8)

    ax.set_title("3D Perspective (base frame)", fontsize=10, fontweight='bold')
    ax.set_xlabel("X (m)")
    ax.set_ylabel("Y (m)")
    ax.set_zlabel("Z (m)")
    ax.view_init(elev=22, azim=-55)
    ax.grid(True, alpha=0.25)
    ax.legend(fontsize=7, loc='upper right')


def _mark_segments_3d(ax, traj, plot_idx, boundaries, x, y, z):
    if boundaries is None or len(boundaries) == 0:
        return
    for si, (s, e) in enumerate(boundaries):
        if s not in plot_idx:
            continue
        i = int(np.where(plot_idx == s)[0][0])
        ax.scatter(x[i], y[i], z[i], c='orange', s=30, marker='D',
                   edgecolors='k', linewidth=0.3, zorder=9)
        ax.text(x[i], y[i], z[i], f" S{si}", fontsize=6, color='orange')


def _draw_poses_3d(ax, pc, pq, pose_global_idx):
    if pc is None or pq is None:
        return
    scale = 0.015
    for gi in pose_global_idx:
        if gi >= len(pc):
            continue
        o = pc[gi]
        R = quat_to_rot(pq[gi])
        for ci, col in enumerate(['red', 'green', 'blue']):
            end = o + R[:, ci] * scale
            ax.plot([o[0], end[0]], [o[1], end[1]], [o[2], end[2]],
                    color=col, lw=1.0, alpha=0.55)


# ---------------------------------------------------------------------------
# 2D projection panel (top / front / side)
# ---------------------------------------------------------------------------

def _draw_2d_projection(ax, h, v, colors, sm, title, xlabel, ylabel,
                         plot_idx, boundaries, cam_pos, proj_axes,
                         pc=None, pq=None, pose_global_idx=None):
    """Draw a 2D orthogonal projection.

    Args:
        h, v: horizontal and vertical coordinates of the trajectory
        proj_axes: (axis_h, axis_v) which world axes map to h and v
    """
    ax_h, ax_v = proj_axes

    # Trajectory
    if colors is not None:
        for i in range(len(h) - 1):
            ax.plot(h[i:i+2], v[i:i+2], color=colors[i], lw=0.9, alpha=0.8)
    else:
        ax.plot(h, v, 'c-', lw=0.9, alpha=0.8)

    # Start / end
    ax.scatter(h[0], v[0], c='lime', s=45, marker='o', edgecolors='k',
               linewidth=0.4, zorder=10)
    ax.scatter(h[-1], v[-1], c='red', s=45, marker='X', edgecolors='k',
               linewidth=0.4, zorder=10)

    # Segment boundaries
    if boundaries is not None:
        for si, (s, e) in enumerate(boundaries):
            if s not in plot_idx:
                continue
            i = int(np.where(plot_idx == s)[0][0])
            ax.scatter(h[i], v[i], c='orange', s=25, marker='D',
                       edgecolors='k', linewidth=0.3, zorder=9)
            ax.text(h[i], v[i], f" S{si}", fontsize=6, color='orange', ha='left')

    # Pose frames in 2D
    if pc is not None and pq is not None and pose_global_idx is not None:
        scale = 0.015
        for gi in pose_global_idx:
            if gi >= len(pc):
                continue
            o = pc[gi]
            R = quat_to_rot(pq[gi])
            oh = o[ax_h]
            ov = o[ax_v]
            for ci, col in enumerate(['red', 'green', 'blue']):
                eh = oh + R[ax_h, ci] * scale
                ev = ov + R[ax_v, ci] * scale
                ax.plot([oh, eh], [ov, ev], color=col, lw=1.0, alpha=0.55)

    # Camera positions
    for name, pos in cam_pos.items():
        ch, cv = pos[ax_h], pos[ax_v]
        ax.scatter(ch, cv, c='magenta', s=45, marker='s', zorder=10)
        ax.text(ch, cv, f" {name}", fontsize=7, color='magenta')

    # Colorbar
    if sm is not None:
        cbar = plt.colorbar(sm, ax=ax, shrink=0.8, pad=0.03)
        cbar.set_label("pinch (mm)", fontsize=7)

    ax.set_title(title, fontsize=10, fontweight='bold')
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_aspect('equal', adjustable='datalim')
    ax.grid(True, alpha=0.25)


# ---------------------------------------------------------------------------
# Pinch width timeline
# ---------------------------------------------------------------------------

def _draw_width_timeline(ax, pw_plot, pw_kn, plot_idx, boundaries, N_total):
    t = np.arange(len(plot_idx))

    if pw_plot is not None and len(pw_plot) > 0:
        pw_mm = pw_plot * 1000.0
        ax.plot(t, pw_mm, 'c-', lw=1.0, label='tip pinch')
        ax.fill_between(t, 0, pw_mm, color='cyan', alpha=0.10)

    if pw_kn is not None and len(pw_kn) == N_total:
        pw_kn_mm = pw_kn[plot_idx] * 1000.0
        ax.plot(t, pw_kn_mm, color='orange', lw=0.7, alpha=0.6, label='knuckle pinch')

    # Segment boundaries
    if boundaries is not None:
        ymax = ax.get_ylim()[1] if ax.get_ylim()[1] > 0 else 1
        for si, (s, e) in enumerate(boundaries):
            if s in plot_idx:
                xi = int(np.where(plot_idx == s)[0][0])
                ax.axvline(x=xi, color='orange', ls='--', lw=0.7, alpha=0.5)
                ax.text(xi, ymax * 0.96, f"S{si}", fontsize=6, color='orange', ha='center')

    ax.set_xlabel("frame index")
    ax.set_ylabel("pinch width (mm)")
    ax.set_title("Pinch Width Timeline", fontsize=10, fontweight='bold')
    ax.legend(fontsize=7)
    ax.grid(True, alpha=0.25)


# ---------------------------------------------------------------------------
# Pinch width histogram
# ---------------------------------------------------------------------------

def _draw_width_histogram(ax, pw_plot, pw_kn):
    if pw_plot is not None and len(pw_plot) > 0:
        pw_mm = pw_plot * 1000.0
        ax.hist(pw_mm, bins=40, color='cyan', alpha=0.45, edgecolor='teal',
                linewidth=0.2, label=f'tip  μ={pw_mm.mean():.1f} mm')
    if pw_kn is not None and len(pw_kn) > 0:
        pw_kn_mm = pw_kn * 1000.0
        ax.hist(pw_kn_mm, bins=40, color='orange', alpha=0.30, edgecolor='darkorange',
                linewidth=0.2, label=f'knuckle  μ={pw_kn_mm.mean():.1f} mm')
    ax.set_xlabel("pinch width (mm)")
    ax.set_ylabel("count")
    ax.set_title("Pinch Width Distribution", fontsize=10, fontweight='bold')
    ax.legend(fontsize=7)
    ax.grid(True, alpha=0.25)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="可视化捏合轨迹 + 夹爪位姿")
    parser.add_argument("npz_path", help="pinch_grip_*.npz 文件路径")
    parser.add_argument("--segments", default=None,
                        help="只画指定段，如 '0,2' (逗号分隔)")
    parser.add_argument("--save", default=None, help="保存图片而非显示")
    args = parser.parse_args()

    if args.save:
        matplotlib.use("Agg")

    selected = None
    if args.segments is not None:
        selected = [int(s.strip()) for s in args.segments.split(",")]

    visualize(args.npz_path, selected, args.save)


if __name__ == "__main__":
    main()
