# CS441 · Gesture Navigation V2

把 robot_nav_v2 整个文件夹放到 CS441-Final-Project 根目录，与 robot_nav、models_landmark 同级。原来的 demo 和 CNN 都保留。用原项目环境运行，已激活 .venv 时可跳过第一行。

```bash
source .venv/bin/activate
python robot_nav_v2/run_demo.py
```

首次启动请允许终端或编辑器访问摄像头。可追加 --camera 1 更换设备，--no-mirror 关闭预览镜像。模型始终读取未镜像的关键点。新环境可用 Python 3.11 和 python -m pip install -r robot_nav_v2/requirements.txt。新版 MediaPipe Tasks 可能在首次运行时下载手部检测模型。

## 演示顺序

1. 食指朝上前进，吃到直道首枚金币后握拳后退，张开手掌停车。重新前进到 TURN 01 圆心。
2. 伸出食指和中指，拇指抬起，指向自己的左侧，保持到显示 Turn complete。竖大拇指加一档，再用食指朝上前进。长直道第二枚金币过后，大拇指向下减一档，再次前进。
3. 六个弯的顺序是左、右、右、左、右、左。对准转弯圆心再转，金币会在靠近时提前消失。每次持续转向最多 90°，约一秒。提前松手可微调。撞墙可以握拳倒车，也可以原地转向。
4. 最后向右直行冲刺。金币每枚 100 分，进入终点自动停下并加 500 分，漏捡也可以通关。无计时或碰撞扣分。按 R 全部重置，Esc 退出。

四档速度为 60、100、150、200 px/s，默认第二档。调速时停车，只改一档，换手势后可再调。右侧 Prediction 是模型预测，底部 Executed command 是实际动作。默认阈值为 0.83，可用 --mlp-threshold 0.83 指定。除通过阈值的 STOP 外，动作需要连续三帧确认。未检测到手、低置信度、其他手势、窗口失焦或超过 0.45 秒没有新结果时停车。

## 无摄像头练习和测试

```bash
python robot_nav_v2/run_demo.py --samples
python robot_nav_v2/test_demo.py
```

样例模式按住 W/S、A/D、Q/E、空格分别选择前后、左右、减速加速、停车的手势照片，X 选择其他手势样例。模型仍会实际分类。松开使用空画面。键盘不接管实时摄像头模式。

V2 只启用 MLP。优先用项目模型，独立运行可使用 _bundled 中的原版权重、提取器和手势照片，来自小组项目快照 af76eda4。没有重新训练。字体许可见 fonts/OFL.txt。课程提交请自行录制现场演示。
