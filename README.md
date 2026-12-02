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
