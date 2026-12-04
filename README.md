# FAIRINO 智能按摩机器人

本项目以 FAIRINO 机械臂为唯一运行平台，实现背部膀胱经和大腿内外侧
轨迹检测、点筋/分筋/顺筋恒力按摩，以及小智语音智能体的工具调用。

```text
小智语音 / GUI
  -> MCP FAIRINO 按摩工具
  -> ft_agent_process.py / ft_agent_api.py
  -> ft.py
  -> YOLO 背部轨迹或 RTMPose 大腿轨迹
  -> FAIRINO ROS2 服务与六维力传感器
```

## 快速入口

所有日常操作都从仓库根目录的 `./massage` 启动：

```bash
cd /path/to/massage
./massage gui
./massage start
./massage stop
./massage calibrate
./massage force-monitor
./massage bladder-check
./massage shoulder-check-seated
./massage adjust-lines
./massage record-home
./massage home
./massage help
```

`./massage bladder-check` 用 RealSense 自动识别医生贴的四条长条标签，并与四条检测经线
逐一配对。右侧同时显示每条经线的三维平均误差、最大误差和累计均值（cm）。
累计均值统计本次测量开始以来各条经线的全部有效帧，每 5 秒更新一次。浅黄线是标签中心线，
画面最上方的检测线带有 10 个黄色采样点。暂无有效读数时显示 `—`。
同一组累计均值每 5 秒自动追加一行到 `bladder_check_output/bladder_error_*.txt`。
每次启动生成一个文件，列依次为测量时间（秒）、左内侧、右内侧、左外侧、右外侧（厘米）。
期间一直未取得有效读数的经线记为 `N/A`。按 `q` 或 `Esc` 退出。

## 膀胱经分割实验

新流程把四条贴线作为分割真值。RealSense 保存对齐的彩色图、16 位深度图和相机内参。
只录贴条视频。抽帧时自动识别四条同色贴条，按画面位置生成四类掩膜。构建数据集时按掩膜
修补同一帧的 RGB 图像和对应的深度像素，保留原图和四类标注与修复图配对。
YOLO26n-Seg 先跑 RGB 基线，再用相同受试者划分试验 RGB 加深度的四通道输入。
从分割掩膜提取中心线，再用同一帧的 16 位深度反投影到相机坐标系。
目前可离线导出预览图和三维坐标，实拍验收后再评估接入机械臂执行。

### 连续录制与批量抽帧

人面向左边侧躺，预览中四条同色贴条横向延伸。画面从上到下对应左外、左内、右内、右外。
录制同时保存彩色视频和逐帧对齐的 16 位深度。下面的例子录 20 秒，每秒抽 2 帧，约 40 对彩色和深度图。
四条贴条保持完整入镜。穿衣时用 `--scene clothed`。

```bash
cd /home/franka/massage
seg record S001_C01 --subject S001 --scene bare --seconds 20
seg extract S001_C01 --fps 2 --taped-only
```

- 每次打开录制窗口后按 `s` 开始，达到时长自动结束，按 `q` 可提前结束并保存已录内容。
- 每张成功标注的抽帧图随附 `mask.png` 和 YOLO 多边形 `label.txt`。
  `bladder_seg_work/annotations/S001_C01.json` 记录标注成功或跳过的原因。
  `extract` 会优先加载与原录像匹配的位置参考，也会尝试从新片段中自动选出一致的四条线用于追踪。
  同一段录像以相同帧率重复运行 `extract` 时，会复用已抽出的图，补齐或更新自动标注。
  如果抽帧已经完成，可用 `seg auto-label S001_C01` 补标；已确认的标注保留。
  背景中有干扰时，可以给 `extract` 或 `auto-label` 加 `--roi X Y W H` 限制背部搜索区域。
- 已有贴条录像可直接抽帧。已抽帧且有有效标注时可直接构建；重新指定抽帧率时，用独立的 `--work` 目录。
- 原片在 `bladder_seg_work/clips/`，抽出的帧在 `bladder_seg_work/raw/`。
  同一人换一段录像时换片段编号，例如 `S001_C02`，受试者编号仍用 `S001`。
  连续相邻的画面相似，优先积累不同受试者和多段采集，构建数据集时按受试者分组。

### 单张补采与复核

人面向左边侧躺，预览中四条贴条横向延伸。用相同颜色的长条，画面从上到下对应
左外、左内、右内、右外。具体位置沿用现场确认的标注标准。
先拍无贴条，再保持相机、人体和衣服位置拍有贴条。固定光照，让四条贴条完整入镜。
采集默认使用侧躺布局。如果需要旋转画面来获得上述顺序，配对的两条命令使用相同的 `--rotation`。
采集使用匿名受试者编号，画面只收必要的背部区域。裸背用 `bare`，穿衣用 `clothed`。

```bash
cd /home/franka/massage
seg check
seg capture S001_A01 --subject S001 --scene bare --kind clean
seg capture S001_A01 --subject S001 --scene bare --kind taped
seg calibrate S001_A01
seg review S001_A01
```

- 本机可以直接运行 `seg`。也可以从仓库根目录用 `./seg` 执行同一条命令。
- 两次采集都用同一个样本编号。在采集窗口按 `s` 保存当前帧，按 `q` 退出。
- 颜色标定窗口点击任意一条贴条的中间，按 `s` 保存。贴条或光照改变后可用新的有贴条帧重标。
- 复核窗口左侧检查掩膜是否覆盖正确的贴条，右侧对照肩背、腰部或衣服纹理检查配对姿势是否移动。
  `m` 切换右图叠加，确认后按 `s` 录入。错位或条带提取失败的样本应重拍或重新复核。
  若背景同色干扰，给 `review` 加 `--roi X Y W H` 限制背部搜索范围，单位是预览画面的像素。
  如果贴条在阴影处断开，可在重新标定时调大 `--radius`（默认 26），然后复核四条掩膜。

### 样本齐备后构建、训练和评估

用相同受试者编号关联同一个人的所有帧和两类场景。下面的例子至少需要三位受试者，
由 `S002` 做验证、`S003` 做测试，其他人进入训练。同一个人的数据始终落在一组。
加 `--taped-only` 时，训练、验证和测试都使用同帧修复图。每组在 `taped_images/` 和 `images/`
中按同名保存原图和修复图，`labels/` 对应四条经线的分割标注。验证和测试反映模型在同类修复图上的表现。
用已有实拍无贴条图做验证和测试时，构建命令省略 `--taped-only`。
单人试拍可以先完成颜色标定和掩膜复核。

```bash
seg build --taped-only --output bladder_seg_work/dataset_v1 --val-subjects S002 --test-subjects S003 --rgbd
seg train --dataset bladder_seg_work/dataset_v1
seg train --dataset bladder_seg_work/dataset_v1 --rgbd
seg predict S003_C01_F0001 --taped-only --weights bladder_seg_work/runs/yolo26n-seg-rgb/weights/best.pt \
  --output bladder_seg_work/pred_S003_C01_F0001
seg evaluate --dataset bladder_seg_work/dataset_v1 \
  --weights bladder_seg_work/runs/yolo26n-seg-rgb/weights/best.pt \
  --output bladder_seg_work/eval_rgb.json
```

使用 RGB-D 权重评估时，将权重路径改为 `runs/yolo26n-seg-rgbd/weights/best.pt`，并指定新的输出文件。
重复训练时，训练完成后使用终端打印的实际 `best.pt` 路径。
旧四点法对比可以在 `evaluate` 加 `--pose-weights shared/vision/yolo11l-pose.pt`，
并先加载 `/opt/ros/humble/setup.bash` 和
`robots/fairino/fairino_ros2/frcobot_ros2-master/install/setup.bash`。
对比复用旧预览的单帧视觉分析，侧躺实验帧使用横向锁定。
报告按输入来源、场景和经线给出检出帧数、覆盖率和对应图像列上的像素及三维毫米误差。
覆盖率低于 80% 时该项误差留空，仍计入检出和覆盖统计。
`paths.json` 中的三维点是彩色相机坐标系下的米值，深度缺失处为 `null`。

官方初始化权重位于 `bladder_seg_work/models/yolo26n-seg.pt`，原始采集、生成数据和训练结果也在
`bladder_seg_work/` 下，均由 Git 忽略。本机已用 Ultralytics 8.4.32 验证 RGB 和四通道加载及推理。
四通道实验将 0.2–2.0 m 的深度映射到 8 位输入，缺失深度编码为 0。修复样本的三维坐标使用含贴条区域插值的 16 位深度。

## 其他现场命令

`./massage shoulder-check-seated` 用相机检测坐姿高低肩。将相机放平并从正面拍摄，
坐直时让双肩和双髋都进入画面。结果稳定后自动锁定，显示偏高的一侧和高度差占肩宽的百分比。
按 `r` 重测，按 `q` 或 `Esc` 退出。侧卧检测使用 `./massage shoulder-check`。
坐姿检测每次锁定时，都会把测量时间、识别结果、肩高差和锁定帧的检测耗时（毫秒）
追加一行到 `recognition_timing/shoulder_seated.txt`。运行 `./massage shoulder-check-seated time`
还可在窗口中查看每帧检测耗时。

`./massage stop` 是软件停止命令，不是物理急停。机械臂实验期间必须保证操作员
能够立即按下实体急停按钮。

## 目录边界

| 路径 | 内容 | 修改原则 |
| --- | --- | --- |
| `massage` | 统一启动器和进程管理 | 新增用户命令时修改 |
| `robots/fairino/` | 视觉、轨迹、力控和按摩执行 | 当前业务核心 |
| `robots/fairino/vendor/` | 随项目固定的 FAIRINO SDK | 仅升级厂商 SDK 时修改 |
| `py-xiaozhi/` | 小智客户端、GUI和 MCP 集成 | 保留上游结构，业务接口集中在 `fairino_massage` |
| `shared/calibration/` | 手眼标定程序与设备标定结果 | 标定后有意识地提交 JSON |
| `shared/vision/` | YOLO 实现和模型资源 | 视觉公共资源 |
| `health/` | 手环、串口体重秤和健康告警 | 设备集成及独立验证 |
| `docs/` | 项目结构、开发说明、论文和专利资料 | 面向开发者的文档入口 |
| `bone/` | 历史 FAIRINO 和小智运行快照 | 由目录内的启动器独立运行 |
| `history/trajectories/` | 已归档的历史轨迹和检测截图 | 按原文件名查阅记录 |

详细的依赖链和文件职责见 [项目结构](docs/PROJECT_STRUCTURE.md)，开发、验证和
安全约束见 [开发指南](docs/DEVELOPMENT.md)。FAIRINO 模块内部说明见
[robots/fairino/README.md](robots/fairino/README.md)。

## 运行约束

- 目标环境为 Ubuntu 22.04 + ROS2 Humble；支持原生 Ubuntu，WSL2 仅作为兼容环境。
- `robots/fairino/ft.py` 是按摩执行主程序。
- 小智由 `./massage gui` 启动时默认启用按摩专用模式，只暴露系统和 FAIRINO
  按摩工具，并禁用日程提醒插件。
- ROS2 `build/`、`install/`、`log/`、Python 虚拟环境、日志和运行状态都是
  本机产物，不应提交到 Git。
- 穴位检测离线工具从仓库根目录的 `DMD-BAK/` 读取本地数据集。该数据集、
  `analysis/` 评估结果、`穴位检测结果/`、识别计时和检测截图均保存在本机。
- `massage_home_pose.json`、`back_line_offset.json` 和
  `shared/calibration/*.json` 是设备相关有效配置，修改后需要单独复核。
- RTMPose 实现文件为 `rtmpose_detector.py`，`rtmpose.py` 只是命令行入口。

## 文档

- [项目结构](docs/PROJECT_STRUCTURE.md)
- [开发指南](docs/DEVELOPMENT.md)
- [运行与参数说明](robots/fairino/docs/FT_USAGE.md)
- [技术结构](robots/fairino/docs/FT_TECHNICAL.md)
- [智能体接口](robots/fairino/docs/FT_AGENT_API.md)
- [RTMPose 部署](robots/fairino/docs/RTMPOSE-DEPLOY.md)

## 历史版本

2026 年 7 月 27 日比赛前的完整版本同时保存在标签和归档分支中：

```bash
git show 7.27比赛版本
git switch archive/7.27-competition
```

归档包含当时已提交的源码、参数、初始位姿和标定结果。虚拟环境与 ROS2 编译
产物没有进入 Git，需要在目标机器重新安装或构建。
