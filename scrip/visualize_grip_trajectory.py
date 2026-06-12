#!/usr/bin/env python3
"""
离线可视化 grip_pose 轨迹 + 夹爪位姿 + 机器人 base 系 + 相机系。

支持两种格式:
  - grip_pose_*.npz (新): wrist_positions_base, grip_centers_base, grip_quaternions_xyzw, ...
  - pinch_grip_*.npz (旧): positions_base, pinch_centers_base_m, pinch_quaternions_xyzw, ...

6 面板图:
  左上: 3D 透视 (base 系原点 + 相机系 + 轨迹 + 夹爪姿态采样)
  中上: X/Y 俯视
  右上: X/Z 正视
  左下: Y/Z 侧视
  中下: 夹爪宽度时序
  右下: 夹爪宽度分布

用法:
  python scrip/visualize_grip_trajectory.py outputs/grip_pose_20260611_120000.npz
  python scrip/visualize_grip_trajectory.py outputs/grip_pose_20260611_120000.npz --segments 0,2 --save fig.png
"""

import argparse
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np


# ===========================================================================
# Quaternion helpers
# ===========================================================================

def quat_to_rot(q):
    w, x, y, z = q
    return np.array([
        [1 - 2*y*y - 2*z*z,     2*x*y - 2*w*z,     2*x*z + 2*w*y],
        [    2*x*y + 2*w*z, 1 - 2*x*x - 2*z*z,     2*y*z - 2*w*x],
        [    2*x*z - 2*w*y,     2*y*z + 2*w*x, 1 - 2*x*x - 2*y*y],
    ], dtype=np.float64)


# ===========================================================================
# Data loading (auto-detect format)
# ===========================================================================

def load_data(npz_path):
    data = np.load(npz_path, allow_pickle=True)
    keys = set(data.keys())

    if "grip_positions_base" in keys:
        traj = data["grip_positions_base"]
        gw = data.get("grip_widths_m", None)
        gq = data.get("grip_quaternions_xyzw", None)
    elif "wrist_positions_base" in keys:
        traj = data["wrist_positions_base"]
        gw = data.get("grip_widths_m", None)
        gq = data.get("grip_quaternions_xyzw", None)
    elif "positions_base" in keys:
        traj = data["positions_base"]
        gw = data.get("pinch_widths_tip_m", None)
        gq = data.get("pinch_quaternions_xyzw", None)
    else:
        raise KeyError(f"未知格式，keys: {sorted(keys)}")

    boundaries = data.get("segment_boundaries", None)
    T_cam1 = data.get("T_cam1_base", None)
    T_cam2 = data.get("T_cam2_base", None)

    return traj, gw, gq, boundaries, T_cam1, T_cam2


# ===========================================================================
# Drawing helpers
# ===========================================================================

def _draw_frame_3d(ax, origin, R, scale, alpha=0.8, label_prefix=""):
    """Draw a 3-axis coordinate frame (X=red, Y=green, Z=blue) at origin."""
    colors = ['red', 'green', 'blue']
    for ci, col in enumerate(colors):
        end = origin + R[:, ci] * scale
        ax.plot([origin[0], end[0]],
                [origin[1], end[1]],
                [origin[2], end[2]], color=col, lw=1.5, alpha=alpha)


def _draw_frame_2d(ax, origin, R, scale, proj_axes, alpha=0.8):
    """Draw a 3-axis frame projected to 2D."""
    ah, av = proj_axes
    oh, ov = origin[ah], origin[av]
    colors = ['red', 'green', 'blue']
    for ci, col in enumerate(colors):
        eh = oh + R[ah, ci] * scale
        ev = ov + R[av, ci] * scale
        ax.plot([oh, eh], [ov, ev], color=col, lw=1.2, alpha=alpha)


def _draw_poses_3d(ax, positions, quats, sample_indices, scale=0.015):
    """Draw grip rotation frames at given positions (typically wrist trajectory)."""
    if positions is None or quats is None:
        return
    for gi in sample_indices:
        if gi >= len(positions) or gi >= len(quats):
            continue
        o = positions[gi]
        R = quat_to_rot(quats[gi])
        _draw_frame_3d(ax, o, R, scale, alpha=0.45)


def _draw_poses_2d(ax, positions, quats, sample_indices, proj_axes, scale=0.015):
    """Draw grip rotation frames at given positions (typically wrist trajectory)."""
    if positions is None or quats is None:
        return
    for gi in sample_indices:
        if gi >= len(positions) or gi >= len(quats):
            continue
        o = positions[gi]
        R = quat_to_rot(quats[gi])
        _draw_frame_2d(ax, o, R, scale, proj_axes, alpha=0.40)


def _mark_segments(ax, pts, plot_idx, boundaries, is_3d=True):
    if boundaries is None or len(boundaries) == 0:
        return
    for si, (s, e) in enumerate(boundaries):
        if s not in plot_idx:
            continue
        i = int(np.where(plot_idx == s)[0][0])
        if is_3d:
            ax.scatter(pts[i, 0], pts[i, 1], pts[i, 2],
                       c='orange', s=25, marker='D', edgecolors='k', linewidth=0.3, zorder=9)
            ax.text(pts[i, 0], pts[i, 1], pts[i, 2], f"S{si}", fontsize=6, color='orange')
        else:
            ax.scatter(pts[i, 0], pts[i, 1],
                       c='orange', s=20, marker='D', edgecolors='k', linewidth=0.3, zorder=9)


# ===========================================================================
# Main visualize
# ===========================================================================

def visualize(npz_path, selected_segs=None, save_path=None):
    traj, gw, gq, boundaries, T_c1, T_c2 = load_data(npz_path)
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
        title_suf = f" – segs {selected_segs}"
    else:
        idx = np.arange(N)
        title_suf = ""

    t_plot = traj[idx]
    gw_plot = gw[idx] if gw is not None and len(gw) == N else None
    gq_plot = gq[idx] if gq is not None and len(gq) == N else None

    # --- color by grip width ---
    if gw_plot is not None and len(gw_plot) > 0:
        gw_mm = gw_plot * 1000.0
        norm = plt.Normalize(gw_mm.min(), gw_mm.max())
        cmap = plt.cm.viridis_r
        colors = cmap(norm(gw_mm))
        sm = plt.cm.ScalarMappable(norm=norm, cmap=cmap)
    else:
        colors = None
        sm = None

    # --- camera frames ---
    cam_frames = {}
    if T_c1 is not None:
        cam_frames["cam1(base)"] = {"pos": T_c1[:3, 3], "R": T_c1[:3, :3]}
    if T_c2 is not None:
        cam_frames["cam2"] = {"pos": T_c2[:3, 3], "R": T_c2[:3, :3]}

    # --- sample poses ---
    n_samples = min(20, len(idx))
    stride = max(1, len(idx) // n_samples)
    pose_gi = idx[::stride]

    # ==================================================================
    # Figure
    # ==================================================================
    fig = plt.figure(figsize=(19, 11))
    fig.suptitle(f"Grip Pose Trajectory{title_suf}  —  {Path(npz_path).name}",
                 fontsize=12, fontweight='bold')

    # -- (0,0) 3D perspective --
    ax3d = fig.add_subplot(2, 3, 1, projection='3d')
    _panel_3d(ax3d, t_plot, colors, sm, gq_plot, pose_gi,
              idx, boundaries, cam_frames)

    # -- (0,1) Top X/Y --
    ax_xy = fig.add_subplot(2, 3, 2)
    _panel_2d(ax_xy, t_plot, colors, sm, (0, 1),
              "Top View (X/Y)", "X (m)", "Y (m)",
              idx, boundaries, cam_frames, gq_plot, pose_gi)

    # -- (0,2) Front X/Z --
    ax_xz = fig.add_subplot(2, 3, 3)
    _panel_2d(ax_xz, t_plot, colors, sm, (0, 2),
              "Front View (X/Z)", "X (m)", "Z (m)",
              idx, boundaries, cam_frames, gq_plot, pose_gi)

    # -- (1,0) Side Y/Z --
    ax_yz = fig.add_subplot(2, 3, 4)
    _panel_2d(ax_yz, t_plot, colors, sm, (1, 2),
              "Side View (Y/Z)", "Y (m)", "Z (m)",
              idx, boundaries, cam_frames, gq_plot, pose_gi)

    # -- (1,1) Grip width timeline --
    ax_t = fig.add_subplot(2, 3, 5)
    _panel_timeline(ax_t, gw_plot, idx, boundaries)

    # -- (1,2) Grip width histogram --
    ax_h = fig.add_subplot(2, 3, 6)
    _panel_histogram(ax_h, gw_plot)

    plt.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches='tight', facecolor='white')
        print(f"已保存: {save_path}")
    else:
        plt.show()


# ===========================================================================
# Panels
# ===========================================================================

def _panel_3d(ax, traj, colors, sm, gq, pose_gi, plot_idx, boundaries, cam_frames):
    x, y, z = traj[:, 0], traj[:, 1], traj[:, 2]

    # ---- Robot base frame at origin (large) ----
    _draw_frame_3d(ax, np.zeros(3), np.eye(3), 0.06, 1.0)
    ax.text(0.07, 0, 0, "BASE", fontsize=8, color='black', fontweight='bold')

    # ---- Camera frames ----
    for name, cf in cam_frames.items():
        pos = cf["pos"]
        R = cf["R"]
        _draw_frame_3d(ax, pos, R, 0.04, 0.8)
        ax.text(pos[0], pos[1], pos[2], f" {name}", fontsize=7, color='magenta')
        ax.plot([0, pos[0]], [0, pos[1]], [0, pos[2]], 'magenta', ls='--', lw=0.6, alpha=0.4)

    # ---- Trajectory + grip pose frames ---
    if colors is not None:
        for i in range(len(x) - 1):
            ax.plot(x[i:i+2], y[i:i+2], z[i:i+2], color=colors[i], lw=0.9, alpha=0.75)
    else:
        ax.plot(x, y, z, 'c-', lw=0.9, alpha=0.75)

    # Start / end
    ax.scatter(x[0], y[0], z[0], c='lime', s=45, marker='o', edgecolors='k',
               linewidth=0.3, zorder=10, label='start')
    ax.scatter(x[-1], y[-1], z[-1], c='red', s=45, marker='X', edgecolors='k',
               linewidth=0.3, zorder=10, label='end')

    _mark_segments(ax, traj, plot_idx, boundaries, is_3d=True)
    _draw_poses_3d(ax, traj, gq, pose_gi)

    if sm is not None:
        cbar = plt.colorbar(sm, ax=ax, shrink=0.55, pad=0.08)
        cbar.set_label("grip width (mm)", fontsize=8)

    ax.set_title("3D Perspective (base frame)", fontsize=10, fontweight='bold')
    ax.set_xlabel("X (m)"); ax.set_ylabel("Y (m)"); ax.set_zlabel("Z (m)")
    ax.view_init(elev=22, azim=-55)
    ax.grid(True, alpha=0.2)
    ax.legend(fontsize=7, loc='upper right')


def _panel_2d(ax, traj, colors, sm, proj_axes, title, xlabel, ylabel,
              plot_idx, boundaries, cam_frames, pose_positions, gq, pose_gi):
    ah, av = proj_axes
    h, v = traj[:, ah], traj[:, av]

    # ---- Robot base frame ----
    _draw_frame_2d(ax, np.zeros(3), np.eye(3), 0.06, proj_axes, alpha=1.0)
    ax.text(0.07, 0, "BASE", fontsize=8, color='black', fontweight='bold')

    # ---- Camera frames ----
    for name, cf in cam_frames.items():
        pos = cf["pos"]
        R = cf["R"]
        _draw_frame_2d(ax, pos, R, 0.04, proj_axes, 0.8)
        ax.plot([0, pos[ah]], [0, pos[av]], 'magenta', ls='--', lw=0.5, alpha=0.3)
        ax.text(pos[ah], pos[av], f" {name}", fontsize=6, color='magenta')

    # ---- Trajectory ----
    if colors is not None:
        for i in range(len(h) - 1):
            ax.plot(h[i:i+2], v[i:i+2], color=colors[i], lw=0.8, alpha=0.75)
    else:
        ax.plot(h, v, 'c-', lw=0.8, alpha=0.75)

    ax.scatter(h[0], v[0], c='lime', s=40, marker='o', edgecolors='k', linewidth=0.3, zorder=10)
    ax.scatter(h[-1], v[-1], c='red', s=40, marker='X', edgecolors='k', linewidth=0.3, zorder=10)

    if boundaries is not None:
        for si, (s, e) in enumerate(boundaries):
            if s in plot_idx:
                i = int(np.where(plot_idx == s)[0][0])
                ax.scatter(h[i], v[i], c='orange', s=18, marker='D',
                           edgecolors='k', linewidth=0.3, zorder=9)

    _draw_poses_2d(ax, pose_positions, gq, pose_gi, proj_axes)

    if sm is not None:
        cbar = plt.colorbar(sm, ax=ax, shrink=0.8, pad=0.03)
        cbar.set_label("grip (mm)", fontsize=7)

    ax.set_title(title, fontsize=10, fontweight='bold')
    ax.set_xlabel(xlabel); ax.set_ylabel(ylabel)
    ax.set_aspect('equal', adjustable='datalim')
    ax.grid(True, alpha=0.2)


def _panel_timeline(ax, gw_plot, plot_idx, boundaries):
    t = np.arange(len(plot_idx))
    if gw_plot is not None and len(gw_plot) > 0:
        gw_mm = gw_plot * 1000.0
        ax.plot(t, gw_mm, 'c-', lw=1.0, label='grip width')
        ax.fill_between(t, 0, gw_mm, color='cyan', alpha=0.10)
        mean_mm = gw_mm.mean()
        ax.axhline(y=mean_mm, color='gray', ls=':', lw=0.8, alpha=0.5)
        ax.text(t[-1], mean_mm, f" mean={mean_mm:.1f}", fontsize=6, color='gray', va='bottom')

    if boundaries is not None:
        ymax = ax.get_ylim()[1] if ax.get_ylim()[1] > 0 else 1
        for si, (s, e) in enumerate(boundaries):
            if s in plot_idx:
                xi = int(np.where(plot_idx == s)[0][0])
                ax.axvline(x=xi, color='orange', ls='--', lw=0.6, alpha=0.5)

    ax.set_xlabel("frame"); ax.set_ylabel("grip width (mm)")
    ax.set_title("Grip Width Timeline", fontsize=10, fontweight='bold')
    ax.legend(fontsize=7); ax.grid(True, alpha=0.2)


def _panel_histogram(ax, gw_plot):
    if gw_plot is not None and len(gw_plot) > 0:
        gw_mm = gw_plot * 1000.0
        ax.hist(gw_mm, bins=40, color='cyan', alpha=0.45, edgecolor='teal',
                linewidth=0.2, label=f'μ={gw_mm.mean():.1f} mm')
        ax.legend(fontsize=7)
    ax.set_xlabel("grip width (mm)"); ax.set_ylabel("count")
    ax.set_title("Grip Width Distribution", fontsize=10, fontweight='bold')
    ax.grid(True, alpha=0.2)


# ===========================================================================
# CLI
# ===========================================================================

def main():
    parser = argparse.ArgumentParser(description="可视化 grip pose 轨迹 + base系 + 相机系")
    parser.add_argument("npz_path")
    parser.add_argument("--segments", default=None)
    parser.add_argument("--save", default=None)
    args = parser.parse_args()

    if args.save:
        matplotlib.use("Agg")

    selected = None
    if args.segments is not None:
        selected = [int(s.strip()) for s in args.segments.split(",")]

    visualize(args.npz_path, selected, args.save)


if __name__ == "__main__":
    main()
