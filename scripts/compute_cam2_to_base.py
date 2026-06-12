#!/usr/bin/env python3
"""
根据 cam1_to_base.npz + stereo_cam1_cam2_calibration.yaml 计算 cam2_to_base.npz。

公式：T_cam2_base = T_cam1_base @ T_cam2_to_cam1
OpenCV stereo R, T 是 cam1 → cam2:  P_cam2 = R @ P_cam1 + T
反向得 cam2 → cam1:  P_cam1 = R^T @ P_cam2 - R^T @ T
即 T_cam2_to_cam1 = [[R^T, -R^T @ T], [0,0,0,1]]

用法：
  conda run -n track_hand python -s scripts/compute_cam2_to_base.py
"""

import numpy as np
import yaml
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CAM1_TO_BASE = Path("/home/jiang/my_ws/piper_sdk/control/multi_cam_calib/cam1_to_base.npz")
STEREO_YAML = PROJECT_ROOT / "configs" / "stereo_cam1_cam2_calibration.yaml"
CAM2_TO_BASE = Path("/home/jiang/my_ws/piper_sdk/control/multi_cam_calib/cam2_to_base.npz")


def main():
    # Load T_cam1_base
    d1 = np.load(CAM1_TO_BASE)
    T_cam1_base = d1["T"]

    # Load stereo R, T
    with open(STEREO_YAML) as f:
        calib = yaml.safe_load(f)
    R = np.array(calib["stereo"]["R"])
    t = np.array(calib["stereo"]["T"]).ravel()

    # Build T_cam2_to_cam1: cam2 → cam1
    # OpenCV stereo: P_cam2 = R @ P_cam1 + T  →  P_cam1 = R^T @ P_cam2 - R^T @ T
    R_inv = R.T
    t_inv = -R_inv @ t
    T_cam2_to_cam1 = np.eye(4)
    T_cam2_to_cam1[:3, :3] = R_inv
    T_cam2_to_cam1[:3, 3] = t_inv

    # T_cam2_base = T_cam1_base @ T_cam2_to_cam1
    T_cam2_base = T_cam1_base @ T_cam2_to_cam1
    R_out = T_cam2_base[:3, :3]
    t_out = T_cam2_base[:3, 3]

    # Save .npz
    CAM2_TO_BASE.parent.mkdir(parents=True, exist_ok=True)
    np.savez(CAM2_TO_BASE, T=T_cam2_base, R=R_out, t=t_out,
             samples=np.empty((0, 4, 4)))
    print(f"已保存: {CAM2_TO_BASE}")

    # Save .txt
    txt_path = CAM2_TO_BASE.with_suffix(".txt")
    with open(txt_path, "w") as f:
        f.write("# T_cam2_base: 4x4 transformation from cam2 to base frame\n")
        f.write("# P_base = T_cam2_base @ P_cam2\n")
        f.write("# T_cam2_base = T_cam1_base @ T_cam2_to_cam1\n")
        f.write("# where T_cam2_to_cam1 = inv([R_stereo | T_stereo])\n\n")
        for row in T_cam2_base:
            f.write(" ".join(f"{x:.8f}" for x in row) + "\n")
        f.write("\nR:\n")
        for row in R_out:
            f.write(" ".join(f"{x:.8f}" for x in row) + "\n")
        f.write(f"\nt: {' '.join(f'{x:.8f}' for x in t_out)}\n")
    print(f"已保存: {txt_path}")


if __name__ == "__main__":
    main()
