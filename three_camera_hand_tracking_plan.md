# 三单目摄像头手部 3D 跟踪流程

## 目标

用三个固定在不同位置的单目摄像头同步拍摄手部，在每路画面上检测 2D 手部关键点，将三路 2D 点对齐到同一个 3D 世界坐标系，实时或离线重建 3D 手部骨架，并把结果显示在画面中。

推荐先做离线 MVP，再做实时系统。离线能把标定、同步、关键点质量、三角化误差这些核心问题拆开验证，避免一开始就被实时工程细节拖住。

## 总体方案

```
三路相机采集
  -> 时间同步 / 帧对齐
  -> 相机内参标定
  -> 三相机外参标定到同一世界坐标
  -> 每路图像检测 2D 手部关键点
  -> 关键点跨视角匹配和置信度过滤
  -> 多视角三角化得到 3D 关键点
  -> 时序滤波 / 异常点剔除 / 骨架约束
  -> 2D 回投影检查 + 3D 可视化
```

你的想法“三个相机分别跑手部关键点检测，然后对齐”是正确方向，但关键点不在于把三个 2D 结果直接平均，而是必须先完成相机标定，得到每个相机的投影矩阵，再用多视角几何做三角化。MediaPipe 输出的 `z` 不是全局真实深度，不能直接把三路 `z` 拼成 3D；应优先使用每路的 2D 像素坐标和相机参数重建 3D。

## 阶段 1：硬件与拍摄布置

1. 固定三个相机，避免运行中移动。
2. 三个相机尽量从不同角度看到手，夹角建议在 30-90 度之间，避免三台几乎共线。
3. 保证手部活动区域在三路画面中都有覆盖。
4. 使用相同或接近的分辨率、帧率、曝光和白平衡。
5. 尽量使用硬件同步；如果没有硬件同步，至少用同一台机器同时采集，并用时间戳做软件同步。

验收标准：

- 三路视频中手部大部分时间可见。
- 快速挥手时三路帧之间没有明显时间错位。
- 相机固定后，标定板、桌面、手部不会因为相机抖动导致坐标漂移。

## 阶段 2：相机标定

### 2.1 内参标定

每个相机单独标定内参，包括：

- `K`：焦距和主点。
- `dist`：镜头畸变参数。
- 图像尺寸。

建议使用 ChArUco 标定板。OpenCV 官方文档指出 ChArUco 比纯 ArUco 角点更精确，也允许部分遮挡，适合多相机采集场景。

输出示例：

```yaml
camera_0:
  K: [[fx, 0, cx], [0, fy, cy], [0, 0, 1]]
  dist: [k1, k2, p1, p2, k3]
camera_1:
  K: ...
camera_2:
  K: ...
```

### 2.2 外参标定

目标是把三个相机都放到同一个世界坐标系下。推荐让三台相机同时看到同一块 ChArUco 标定板，移动标定板到多个位置和姿态，采集几十到上百组同步帧。

每个相机需要得到：

- `R_i`：世界坐标到相机坐标的旋转。
- `t_i`：世界坐标到相机坐标的平移。
- `P_i = K_i [R_i | t_i]`：投影矩阵。

如果三台相机无法同时看到同一块标定板，需要让相机之间通过重叠视野建立连接，例如 `cam0-cam1` 和 `cam1-cam2` 各自有共同标定板观测，再通过公共相机或 bundle adjustment 统一到一个坐标系。

验收标准：

- 单相机内参重投影误差尽量小于 0.5-1.0 px。
- 多相机外参标定后，把标定板角点三角化再回投影到三路画面，平均误差尽量小于 2 px。
- 3D 坐标单位明确，通常用米或毫米，取决于标定板格子尺寸输入单位。

## 阶段 3：三路视频同步

三角化要求同一时刻的同一个关节点在多路相机中对应。如果不同步，手快速运动时 3D 点会明显漂移。

可选方案：

- 最好：工业相机硬触发或同步线。
- 可用：同一进程同时读取三路相机，以采集时间戳对齐。
- 离线：三路视频先录制，通过时间戳、闪光 LED、拍手动作或快速移动标记对齐起始帧。

MVP 可以先离线处理同步视频。每一帧使用 `(cam0_frame_t, cam1_frame_t, cam2_frame_t)` 作为一个同步样本。

## 阶段 4：2D 手部关键点检测

推荐从 MediaPipe Hands 开始，因为部署简单、速度快、直接输出 21 个手部 landmark。MediaPipe Hands 的每只手包含 21 个 landmark，`x/y` 是归一化图像坐标，转三角化前要换算成像素坐标：

```python
u = landmark.x * image_width
v = landmark.y * image_height
confidence = handedness_score 或 detection/tracking score
```

可选检测器：

- MediaPipe Hands：适合快速 MVP，实时性好，21 点手部模型。
- OpenPose hand：支持手部 2x21 keypoints，但部署较重。
- MMPose / RTMPose hand：更工程化，适合后续替换或训练自定义模型。
- ATHENA：如果任务就是多相机手部 2D/3D landmark，可直接评估它的流程。

关键注意事项：

- 三路相机必须使用同一套关键点编号定义。
- 如果画面中有两只手，需要先决定只跟踪左手、右手，还是双手；双手时要做跨视角身份匹配。
- MediaPipe 的 `multi_hand_world_landmarks` 是模型估计的手局部 3D，不等于你的多相机世界坐标；MVP 中建议只用 2D 像素点做多视角三角化。
- 每个点要保留置信度，低置信度点不要参与三角化。

## 阶段 5：跨视角匹配

如果只有一只手，且三路画面中都只有这只手，匹配很简单：相同 landmark index 就是同一个 3D 点。

如果有双手或多人，需要增加匹配逻辑：

1. 用 handedness 先区分左右手。
2. 用上一帧 3D 位置预测当前帧位置。
3. 用极线约束或回投影误差判断不同视角的 2D hand 是否匹配。
4. 对匹配失败的视角，允许只用剩余两个相机三角化。

MVP 建议先限制场景：单人、单只手、背景干净、手尽量同时出现在三路画面。

## 阶段 6：3D 三角化

对每个 landmark index `j`，收集可用视角：

```python
observations = [
  (P0, [u0_j, v0_j], conf0_j),
  (P1, [u1_j, v1_j], conf1_j),
  (P2, [u2_j, v2_j], conf2_j),
]
```

至少需要两个有效视角才能三角化。三路都有效时，优先用三路联合三角化；如果某一路置信度低或遮挡，用两路。

可实现方法：

- OpenCV `cv2.triangulatePoints`：先做两相机版本，简单可靠。
- 多视角 DLT：把三路观测堆成线性方程，用 SVD 解 3D 点。
- Aniposelib / Anipose：已有多相机标定、三角化、滤波和重投影误差工具。
- Caliscope：GUI 化多相机标定和 3D landmark 三角化，适合快速验证硬件布置和标定质量。

三角化后要做质量检查：

1. 把 3D 点重新投影回每个相机画面。
2. 计算回投影误差 `||project(P_i, X_j) - x_ij||`。
3. 如果误差超过阈值，例如 5-10 px，标记该点为异常。
4. 对异常点尝试换相机组合，例如 `cam0+cam1`、`cam0+cam2`、`cam1+cam2`，选择回投影误差最小的一组。

## 阶段 7：滤波与约束

手部关键点会抖动，尤其指尖和遮挡点。建议逐步增加以下处理：

- One Euro Filter：适合实时平滑，延迟低。
- Kalman Filter：适合有速度模型的连续跟踪。
- Savitzky-Golay 或低通滤波：适合离线视频。
- 骨长约束：同一只手的骨段长度短时间内不应剧烈变化。
- 运动范围约束：离群点不能突然跳到不合理距离。

MVP 不要一开始就加复杂优化。先用回投影误差和简单时序滤波，把主要问题定位清楚。

## 阶段 8：可视化

建议同时做两类显示：

1. 2D 画面叠加：每路相机原图上画出检测到的 2D hand landmarks，并把三角化得到的 3D 点回投影到该视角，用不同颜色对比检测点和回投影点。
2. 3D 视图：用 Open3D、PyVista、Matplotlib 3D 或 WebGL 显示 21 点手部骨架、三个相机坐标系和相机视锥。

手部骨架连接关系可使用 MediaPipe 21 点拓扑：

```text
thumb: 0-1-2-3-4
index: 0-5-6-7-8
middle: 0-9-10-11-12
ring: 0-13-14-15-16
pinky: 0-17-18-19-20
palm: 5-9-13-17
```

验收标准：

- 2D 检测点和 3D 回投影点基本重合。
- 3D 手骨架方向稳定，不会左右镜像或尺度漂移。
- 手静止时 3D 点抖动在可接受范围内。

## 推荐开源方案

### 方案 A：快速 MVP

适合你现在起步：

- 2D 检测：MediaPipe Hands。
- 标定：OpenCV ChArUco。
- 三角化：OpenCV `triangulatePoints` 或自己实现多视角 DLT。
- 可视化：OpenCV 2D overlay + Open3D 3D skeleton。

优点是可控、依赖少、容易调试。缺点是多相机 bundle adjustment、异常点处理和 GUI 需要自己补。

### 方案 B：用现成多相机工具做主干

适合尽快看到三维结果：

- Caliscope：多相机标定、2D landmark 到 3D 三角化、GUI 可视化。它的说明明确支持同步视频、多相机内外参、基于 MediaPipe/Holistic 的 2D landmark，再三角化 3D landmark。
- Anipose / aniposelib：多相机标定、三角化、重投影误差、3D 滤波。虽然常用于动物姿态，但核心多视角几何流程适用于手部关键点。
- ATHENA：专门面向多相机视频中的 body/hand landmarks，使用 MediaPipe 提取 2D/3D landmark，并进行三角化和 refinement，值得优先试跑。

建议先试 Caliscope 或 ATHENA，看它们能否直接吃你的三路视频。如果现成流程跑通，再决定是继续基于它改，还是把标定和三角化部分拆出来集成到自己的代码。

## 里程碑

### M0：准备数据

产物：

- 三路同步测试视频。
- 每路相机 20-50 张内参标定图。
- 三路共同看到 ChArUco 板的外参标定视频或图片序列。

通过条件：

- 能稳定读取三路视频。
- 每帧能知道对应的三个相机图像。

### M1：单相机手部 2D 检测

产物：

- `cam0/cam1/cam2` 每路的 21 点 2D 像素坐标和置信度。
- 2D overlay 视频。

通过条件：

- 单只手大多数帧能检测到 21 点。
- 遮挡、丢点、左右手混淆情况有记录。

### M2：三相机标定

产物：

- `calibration.yaml`，包含每个相机的 `K`、`dist`、`R`、`t`、`P`。
- 标定板角点回投影误差报告。

通过条件：

- 外参坐标系稳定。
- 回投影误差达到可用水平。

### M3：离线 3D 手部重建

产物：

- 每帧 21 个 3D 点。
- 每个点的可用相机数和回投影误差。
- 3D skeleton 可视化视频。

通过条件：

- 手静止时 3D 点不明显漂移。
- 手移动时骨架不断裂、不大幅跳变。

### M4：实时化

产物：

- 三路采集线程。
- 2D 检测线程或进程。
- 三角化与滤波模块。
- 实时 2D/3D 显示。

通过条件：

- 延迟、帧率满足任务要求。
- 丢帧时系统不会阻塞或输出明显错误姿态。

## 当前最建议你马上做的事

1. 打印一块 ChArUco 标定板，准确记录格子尺寸和 marker 尺寸。
2. 固定三台相机，录一组三路同步的标定板视频。
3. 录一组三路同步的单手测试视频，动作先慢后快。
4. 先用 MediaPipe Hands 跑每路 2D landmark，保存为 `csv/json/npz`。
5. 用 OpenCV 或 Caliscope/Anipose 做三相机标定。
6. 对每一帧每个 landmark 做三角化，输出 3D 点和回投影误差。
7. 先看回投影误差和 2D overlay，再看 3D skeleton；如果回投影不准，优先查标定和同步，不要先调滤波。

## 建议目录结构

```text
/home/jiang/my_ws/track_hand/
  data/
    raw/
      calib/
      hand_test/
    processed/
      keypoints_2d/
      keypoints_3d/
  configs/
    cameras.yaml
    detector.yaml
  scripts/
    capture_three_cams.py
    calibrate_intrinsics.py
    calibrate_extrinsics.py
    detect_2d_hands.py
    triangulate_3d.py
    visualize_2d_overlay.py
    visualize_3d.py
  docs/
    calibration_notes.md
  three_camera_hand_tracking_plan.md
```

## 主要风险

- 同步误差：手运动很快，几十毫秒错位就会让 3D 点错误。
- 标定误差：外参不准会导致三角化整体错位，滤波无法修复。
- 遮挡：手指互相遮挡时，单路 2D 检测会丢点或错点，三相机能缓解但不能完全消除。
- 左右手身份：双手出现时，必须做跨视角和跨时间身份跟踪。
- MediaPipe `z` 误用：它不是三相机世界坐标深度，不能替代标定三角化。
- 坐标系混乱：必须明确世界坐标原点、单位、相机坐标方向和显示坐标方向。

## 参考开源与文档

- MediaPipe Hands：<https://github.com/google/mediapipe/blob/master/docs/solutions/hands.md>
- OpenPose：<https://github.com/CMU-Perceptual-Computing-Lab/openpose>
- Anipose：<https://github.com/lambdaloop/anipose>
- Aniposelib tutorial：<https://anipose.readthedocs.io/en/stable/aniposelib-tutorial.html>
- Caliscope：<https://github.com/mprib/caliscope>
- ATHENA Toolbox：<https://neural-control-and-computation-lab.github.io/athena/>
- OpenCV ChArUco calibration：<https://docs.opencv.org/3.4/da/d13/tutorial_aruco_calibration.html>

