# 双目棋盘格标定运行说明

## 当前方案

采用 A 流程：

```text
cam0 单独采集棋盘格图片 -> 标定 cam0 内参
cam1 单独采集棋盘格图片 -> 标定 cam1 内参
两台相机同时采集棋盘格图片对 -> 标定双目外参 R/T
```

最终输出：

```text
configs/stereo_calibration.yaml
```

这个文件后续用于双目手部 3D 三角化。

## 环境

当前已经创建了 conda 环境：

```bash
conda activate track_hand
```

如果不用 `conda activate`，可以直接使用：

```bash
conda run -n track_hand python -s <script>
```

主要依赖：

```text
mediapipe
opencv-python / opencv-contrib-python
numpy
pyyaml
```

检查环境：

```bash
cd /home/jiang/my_ws/track_hand
conda run -n track_hand python -s -c "import cv2, mediapipe, numpy; print(cv2.__version__, mediapipe.__version__, numpy.__version__)"
```

## 目录含义

```text
/home/jiang/my_ws/track_hand/
  data/calib/cam0/
    cam0 单独拍摄的棋盘格图片，用于 cam0 内参

  data/calib/cam1/
    cam1 单独拍摄的棋盘格图片，用于 cam1 内参

  data/calib/stereo/cam0/
    双目同步采集时，cam0 保存的图片

  data/calib/stereo/cam1/
    双目同步采集时，cam1 保存的图片

  configs/stereo_calibration.yaml
    标定输出结果
```

注意：

```text
data/calib/cam0 和 data/calib/cam1 不要求文件名对应。
data/calib/stereo/cam0 和 data/calib/stereo/cam1 必须文件名对应。
```

例如：

```text
data/calib/stereo/cam0/0000.png
data/calib/stereo/cam1/0000.png

data/calib/stereo/cam0/0001.png
data/calib/stereo/cam1/0001.png
```

## 棋盘格参数

当前脚本默认：

```text
内角点数量: 10,7
方格边长: 0.025 m
```

这里的 `10,7` 是内角点数量，不是方格数量。

如果你的棋盘格是 `11 x 8` 个黑白方格，那么内角点就是：

```text
10 x 7
```

如果方格边长不是 `25 mm`，运行标定时要改 `--square_size`。

例子：

```bash
conda run -n track_hand python -s scripts/calibrate_stereo_chessboard.py --square_size 0.030
```

表示方格边长是 `30 mm`。

## 第 1 步：确认摄像头编号

查看系统识别到的摄像头：

```bash
v4l2-ctl --list-devices
```

你之前机器上看到过类似：

```text
DECXIN CAMERA:
  /dev/video2
  /dev/video3

Integrated Camera:
  /dev/video0
  /dev/video1
```

通常：

```text
/dev/video2  外接相机
/dev/video0  内置相机
```

实际以你的当前输出为准。

## 第 2 步：采集 cam0 单目标定图片

假设 `cam0` 用 `/dev/video2`：

```bash
cd /home/jiang/my_ws/track_hand
conda run -n track_hand python -s scripts/capture_single_calib.py --camera 2 --out data/calib/cam0
```

窗口打开后：

```text
s  保存当前帧
q  退出
```

建议保存：

```text
30-60 张
```

拍摄要求：

- 棋盘格要完整出现在画面里。
- 棋盘格不要太小，建议占画面面积的 1/4 到 1/2。
- 拍中心、四角、边缘。
- 拍近一点，也拍远一点。
- 多拍倾斜角度，不要全是正对镜头。
- 图像不能模糊。
- 棋盘格纸要贴平，不能弯。

## 第 3 步：采集 cam1 单目标定图片

假设 `cam1` 用 `/dev/video0`：

```bash
cd /home/jiang/my_ws/track_hand
conda run -n track_hand python -s scripts/capture_single_calib.py --camera 0 --out data/calib/cam1
```

同样按 `s` 保存，按 `q` 退出。

建议保存：

```text
30-60 张
```

cam1 的采集要求和 cam0 一样。

## 第 4 步：固定两个相机

在采集双目同步图片之前，需要固定两个相机。

要求：

- 两个相机都看向同一个手部工作区域。
- 两个相机之间的视线夹角建议 `30-60 度`。
- 标定后不要再移动相机。
- 双目外参采集、手部视频采集都必须保持相机位置不变。

如果移动了任何一个相机，需要重新做双目标定。

如果只是重新采集单目标定图片，但相机焦距、分辨率没有变，内参通常不用频繁重做。普通 USB 摄像头如果自动对焦变化明显，也建议固定焦距或重新标定。

## 第 5 步：采集双目同步外参图片

运行：

```bash
cd /home/jiang/my_ws/track_hand
conda run -n track_hand python -s scripts/capture_stereo_calib.py
```

窗口中会并排显示两路画面。

操作：

```text
s  同时保存一对图片
q  退出
```

保存路径：

```text
data/calib/stereo/cam0/
data/calib/stereo/cam1/
```

建议保存：

```text
30-60 对
```

双目图片要求：

- 每一对图片里，两台相机都要看到完整棋盘格。
- 两台相机看到的是同一时刻、同一块棋盘格。
- 文件名必须一一对应，例如 `0000.png` 对 `0000.png`。
- 棋盘格要有不同位置、距离和倾斜角度。

## 第 6 步：运行标定

默认运行：

```bash
cd /home/jiang/my_ws/track_hand
conda run -n track_hand python -s scripts/calibrate_stereo_chessboard.py
```

如果你的方格边长不是 `25 mm`，例如是 `30 mm`：

```bash
conda run -n track_hand python -s scripts/calibrate_stereo_chessboard.py --square_size 0.030
```

如果你的内角点不是 `10,7`，例如是 `9,6`：

```bash
conda run -n track_hand python -s scripts/calibrate_stereo_chessboard.py --pattern_size 9,6
```

成功后会生成：

```text
configs/stereo_calibration.yaml
```

里面包含：

```text
cam0.K
cam0.dist
cam1.K
cam1.dist
stereo.R
stereo.T
stereo.E
stereo.F
stereo.Q
```

## 第 7 步：看标定结果

运行结束后重点看三个 RMS：

```text
cam0 单目 RMS
cam1 单目 RMS
Stereo RMS
```

含义：

```text
RMS 是重投影误差，单位是像素 px。
它表示检测到的棋盘格角点和标定参数重新投影出来的角点之间的平均误差。
```

参考标准：

```text
< 0.5 px       很好
0.5 - 1.0 px   比较理想
1.0 - 2.0 px   勉强可用
> 2.0 px       偏高，建议重新采集
```

对于后续手部 3D，建议尽量做到：

```text
cam0 RMS < 1.0 px
cam1 RMS < 1.0 px
Stereo RMS < 1.0 px
```

## 第 8 步：检查 T 是否合理

标定输出里会打印：

```text
|T| = ? m
```

`|T|` 表示两个相机光心之间的距离，单位是米。

如果你实际两个相机相距大约 `35 cm`，那么 `|T|` 应该接近：

```text
0.35 m
```

如果差很多，例如实际 `35 cm`，结果却是 `0.05 m` 或 `2.0 m`，通常说明：

- 方格边长 `--square_size` 填错。
- 棋盘格内角点数量填错。
- 双目图片质量差。
- 左右图片没有真正同步或文件名配错。

## 常见问题

### 找不到有效图片

优先检查：

```text
--pattern_size 是否正确
```

你的当前棋盘格默认是：

```text
10,7 内角点
```

如果写成 `9,6`，会出现大量找不到角点。

### 单目 RMS 偏高

通常原因：

- 棋盘格在画面里太小。
- 图像模糊。
- 棋盘格纸不平。
- 采集姿态太单一。
- 没覆盖画面四角和边缘。
- 方格尺寸填错。

解决：

- 重新采集 30-60 张。
- 让棋盘格更近一些，占画面 1/4 到 1/2。
- 增加倾斜角度和边缘位置。

### Stereo RMS 偏高

通常原因：

- 两台相机没有同时看到完整棋盘格。
- 左右图片文件名不对应。
- 相机在采集双目图后移动过。
- 单目内参本身不准。
- 双目图片数量太少或角度变化不够。

解决：

- 固定相机后重新采集双目同步图片。
- 每一对都确认两边棋盘格完整。
- 采集更多不同姿态。

### 是否必须两个相机都看全棋盘格

对当前 OpenCV 棋盘格流程来说，建议是：

```text
是。
```

每一对双目外参图片里，cam0 和 cam1 都应该完整看到棋盘格，并且都能检测到全部内角点。

### 可以只标定一个相机吗

不可以。

双目 3D 需要：

```text
cam0 内参 K0/dist0
cam1 内参 K1/dist1
cam0 到 cam1 的外参 R/T
```

两个相机都必须有自己的内参。

## 推荐执行顺序

完整命令顺序：

```bash
cd /home/jiang/my_ws/track_hand

conda run -n track_hand python -s scripts/capture_single_calib.py --camera 2 --out data/calib/cam0

conda run -n track_hand python -s scripts/capture_single_calib.py --camera 0 --out data/calib/cam1

conda run -n track_hand python -s scripts/capture_stereo_calib.py

conda run -n track_hand python -s scripts/calibrate_stereo_chessboard.py
```

如果结果满足：

```text
cam0 RMS < 1 px
cam1 RMS < 1 px
Stereo RMS < 1 px
|T| 接近真实相机间距
```

就可以进入下一步：两路手部关键点检测和 3D 三角化。


  conda run -n track_hand 
  python -s scripts/
  python calibrate_single_chessboard.py \
    --images data/calib/cam1 \
    --camera_name cam1 \
    --output configs/cam1_calibration.yaml

  python calibrate_single_chessboard.py \
    --images data/calib/cam2 \
    --camera_name cam2 \
    --output configs/cam2_calibration.yaml

conda run -n track_hand python -s scripts/
python calibrate_stereo_chessboard.py \
    --cam0_dir data/calib/cam1 \
    --cam1_dir data/calib/cam2 \
    --stereo_cam0_dir data/calib/stereo/cam1 \
    --stereo_cam1_dir data/calib/stereo/cam2 \
    --output configs/stereo_cam1_cam2_calibration.yaml

视频采集是


      cd /home/jiang/my_ws/track_hand

  conda run -n track_hand python -s scripts/visualize_stereo_compare.py \
    --output outputs/videos/stereo_compare_full.mp4

  如果想边生成边看窗口：

  conda run -n track_hand python -s scripts/visualize_stereo_compare.py \
    --show \
    --output outputs/videos/stereo_compare_full.mp4



  它会同时显示：左上 cam1 视频和 2D 手关键点，左下 cam2 视频和 2D 手关键点，右侧
  实时显示以 cam1 为 base 坐标系的 3D 手部骨架，并显示回投影误差。

  运行命令大概率是：

  cd /home/jiang/my_ws/track_hand

  conda run -n track_hand python -s scripts/realtime_stereo_hand_3d.py \
    --cam1 2 \
    --cam2 4 \
    --calib configs/stereo_cam1_cam2_calibration.yaml

  如果画面左右和你标定时相反，就交换编号：

  conda run -n track_hand python -s scripts/realtime_stereo_hand_3d.py \
    --cam1 4 \
    --cam2 2 \
    --calib configs/stereo_cam1_cam2_calibration.yaml


时时可视化
python scripts/realtime_stereo_hand_3d.py     --cam1 4     --cam2 2     --calib configs/stereo_cam1_cam2_calibration.yaml