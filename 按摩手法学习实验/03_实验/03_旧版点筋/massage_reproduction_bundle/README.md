# 按摩手法学习：跨电脑复现与新数据实验交接

整理日期：2026-11-25。基于本机实际归档与源码核查，不是仅凭历史对话整理。

本文面向接手的 Codex：先复现现有实验，再在不改变方法主线的前提下支持新数据。配套文件为 `massage_reproduction_bundle.zip`，解压后的根目录下含本文件（README.md）、代码、数据及冻结结果。只传本文可以恢复思路；要验证原结果，必须同时传压缩包。

## 1. 当前任务、版本及完成状态

当前可核验的最新正式学习实验是 `FSR-RETUNE-20260911-V1`，源归档为：

`D:/massage/exports/point15_unified_retune_v1_2026-09-11/`

本次检查的实验归档目录中未发现更新的正式学习实验。迁移后不依赖原电脑的 D 盘、用户名或 Codex 缓存路径。

交接目标分为两条路线：

1. **旧实验复现**：保持旧数据、模板、划分、模型和评价规则，重放冻结模型，再完整重新选参和训练。
2. **新数据实验**：由接手 Codex 实现参数化数据入口，支持新记录的审计、预处理、划分、训练、选参和测试。

状态必须区分：配套包已有旧实验原代码及数据、迁移补齐文件和只读复核工具；**尚未实现通用新数据命令行入口，也未在另一台电脑完成全网格训练**。第 8～10 节是接手方需要实施的接口与验收要求，不要把示例中的未来命令当成现成工具。

当前只开展离线计算，不导入机器人 SDK、不连接机械臂、不发送动作。视觉、语音智能体和机械臂执行不是本次代码复现范围。

### 数据数量口径

此前汇报材料按用户要求采用过“20 条、12/4/4”的表述。但现有可复现结果文件实际对应：20 条原始采集中筛出的 15 条完整点筋记录，9/3/3 划分。本包的旧实验严格按实际 15 条复现。若开展 20 条新实验，必须实际提供 20 条合格记录并重新训练、评价，不能把旧指标改标签当成 20 条结果。

## 2. 实验究竟在学习什么

医生使用手持设备示教，设备记录六维力与 IMU。当前正式学习变量是**轴向按压力 Fz 的变化曲线**，不是三维位移轨迹，也不是完整六维力和姿态联合学习。

每次完整点筋动作经过处理后得到一条 `F_i(s)`：

- `i`：一次独立记录的编号。
- `s ∈ [0,1]`：动作归一化进度，统一 201 点。
- `F_i(s)`：按压为正的力度，单位 N。
- `F_i'(s)`：相对于进度 s 的变化率，不是物理时间下的 N/s。

目标是从多次示教学到一条共同的参考力度曲线及其局部起伏。模型输入为进度 s；当前并没有输入患者信息后预测每个人不同曲线的条件策略。

系统中的点筋包含局部小幅往复拨动；分筋拨动幅度更大；顺筋沿经络路径移动。这些空间运动由独立运动基元或视觉路径提供。局部任务坐标为 X 沿经络、Y 横向拨动、Z 按压法向。学习出的力参考将来由力控制器跟踪，不能把 N 直接作为 mm 下发。

## 3. 固定实验主线

```text
原始医生示教记录
    ↓ 完整性检查、符号统一、2 Hz 滤波
201 点归一化力度曲线；按整条记录划分 train / validation / test
    ↓ 仅训练集确定固定模板；各记录独立映射到同一模板
    ├─ 标量 GMM/GMR → BPNN-DMP                  → 基线 1
    ├─ 标量 GMM/GMR → KMP                       → 基线 2
    ├─ 力度/变化率联合 GMM/GMR → DMP → 输出拟合   → FSR-DMP
    └─ 力度/变化率联合 GMM/GMR → 导数核 KMP
                                      → 输出拟合 → FSR-KMP
    ↓ 训练集拟合候选，验证集统一三指标选参
冻结超参数 → 训练+验证重新拟合 → 冻结参考曲线 → 测试评价
```

当前只比较四种方法，不新增 LWR，不恢复已删除的第三个波形/时间损失模块。历史辅助模块中仍可能出现这些名称，仅作为被复用的函数依赖，不代表它们重新进入当前主实验。

### 3.1 模块一：力度与变化率联合建模

标量基线学习 `[s, F(s)]`；改进方法学习 `[s, F(s), q F'(s)]`。

代码采用：

```python
slopes = np.gradient(curves, s, axis=1, edge_order=2)
q = max(median(std(curve_i)), 1.0) / max(sqrt(mean(slopes**2)), 1.0)
```

q 根据当前拟合集计算，用于平衡力和导数尺度。联合点再按训练数据进行标准化，拟合 GMM。GMR 给定 s 输出联合条件均值 `μ(s)` 与条件协方差 `Σ(s)`；均值描述参考力度/变化率，协方差描述示教统计变化及二者关联。

导数核 KMP 用同一函数的函数值与导数进行建模，核块结构为：

```text
K(s,u) = [ k(s,u)           q ∂u k(s,u)   ]
         [ q ∂s k(s,u)      q² ∂s∂u k(s,u)]
```

输出初始参考 `F0(s)` 与 `F0'(s)`。实现请直接复用 `wave_math.fit_derivative_kmp` 和 `query_derivative_kmp`，不要根据示意公式重新猜测正则化或导数权重的插入位置。

### 3.2 模块二：最终输出拟合

模块一生成统计参考与初始曲线；模块二直接优化最终输出与训练示教的差异，因此不是再独立训练一条无关曲线。

```text
F̂(s)  = F0(s)  + B(s)w
F̂'(s) = F0'(s) + B'(s)w
```

同一组 w 决定力值及其导数的修正。B 为核矩阵特征分解形成的基，保留特征值大于 1e-8 的分量，最多 80 个。

FSR-KMP 输出优化目标与代码一致：

```text
L = mean[(F̂ - F_i)²] / S_F²
  + 0.25 × mean[(F̂' - F_i')²] / S_D²
  + ridge × ||w||² / S_F²

S_F = max(median(std(F_i)), 1)
S_D = max(sqrt(mean((F_i')²)), 1)
```

均值包含当前拟合记录和时间点。训练候选时只使用训练集，最终 refit 时使用训练+验证集。初始曲线固定，仅优化 w；使用 L-BFGS-B、零初始化、最大 600 次迭代。FSR-DMP 则直接优化 DMP 最终输出的参数，最大 2000 次迭代，不能把其优化变量描述成 KMP 的 w。

## 4. 旧数据、预处理与对齐

### 4.1 固定划分

| 集合 | 记录编号 |
|---|---|
| train，9 条 | D02 D03 D05 D07 D08 D14 D16 D17 D18 |
| validation，3 条 | D10 D12 D13 |
| test，3 条 | D04 D11 D20 |

`dataset15/raw/` 保存对应原始文件；`manifest.csv` 保存分组、哈希和截取边界；`curves.npz` 保存归一化但尚未局部对齐的曲线。

### 4.2 原始预处理的真实实现

参考 `preprocess_reference/prepare.py::audit_record`，不要误用旧 `run_fz_benchmark.force_filter` 的默认 10 Hz。

1. 原始文本实际是带表头的逗号分隔表；当前必须字段为 `force_timestamp_us` 和 `Fz`。
2. 时间转为秒并减去首个时间戳。检查有限值和严格递增。
3. 以原始采样间隔中位数建立均匀时间网格并线性插值；旧规则要求最大间隔不超过 0.05 s、间隔中位数小于 0.02 s。
4. 四阶 Butterworth、2 Hz、SOS 双向零相位滤波。旧数据按 `compression = -filtered_Fz` 处理，未扣除零偏。
5. 以滤波后按压力大于 2 N 判定接触；旧实现要求接触点至少 20 个。
6. 以首次和末次接触为界，前后各取至少约 0.15 s 的余量；完整性检查使用这两个邻接窗口的中位数是否低于 2 N，以及窗口是否确实存在。不要将此误写成要求窗口内每一点都低于阈值。
7. 截取段首尾映射到 `[0,1]`，线性插值为 201 点，保持力单位 N，不对每条曲线单独做幅值归一化。

复现旧结果优先直接读取归档曲线和时间映射；若重建预处理，逐条核对 manifest 边界与曲线数值。新设备的力单位、符号、时间单位与零偏必须明确配置，不能照搬旧负号。

### 4.3 固定模板对齐

调用 `fixed_registration.fit_training_template(train_curves, s, train_ids)`，仅训练数据参与模板选择。旧模板为 D17；参数带宽 0.10、gamma 0.05。

验证/测试记录分别调用 `align_to_template(curves, s, ids, template)`。映射经平滑、单调及端点约束后，将源曲线插值到模板进度。对齐改变横轴对应，不把每条记录的力值替换成模板值。

原训练模板在 train+validation refit 时保持不变。新训练实验可以从新 train 重新选模板，不强制仍叫 D17；用旧模型评估新记录时必须沿用旧模板。

本任务主报告展示对齐后的形状评价；无需新增未对齐实验或相关深入研究。归档中已有的其他评价域保持原样保存，不与主表混用。测试曲线在离线对齐时会参与其自身映射，因此结果应称为离线形状学习评价。

## 5. 选参、评价与预期结果

验证集按每条记录等权计算：

```text
J = [mean_RMSE / S + (1 - mean_central_r)/2 + (1 - mean_F1)] / 3
S = max(训练集未局部对齐曲线的标准差中位数, 1 N)
```

旧 S 约为 7.389592 N。新数据必须重新仅由 train 计算，不能硬编码这个数。J 越小越好；同分按 RMSE 升序、相关性降序、F1 降序、候选编号升序排序。未收敛或主指标未定义的候选保留日志，但不参与选取。

固定候选网格：

- GMM 分量：2、3、4、6；EM 最大 2000 次。
- 核长度尺度：0.005、0.01、0.015、0.02、0.04、0.08、0.12、0.20。
- KMP lambda：0.0001、0.001、0.01、0.1、1。
- 导数观测权重：0.25、1、4。
- 输出 ridge：0.001、0.01。
- BPNN 隐藏单元 4，三次确定性初始化；随机种子 20260909。
- DMP：alpha=25、beta=6.25、canonical_alpha=4、初速度 0。
- 四种方法完整候选数分别为 4、160、8、960。FSR 搜索完整两模块流程，不能先挑中间模型再只搜索输出层。

主指标必须复用现有函数，不另写近似定义：

| 指标 | 定义 |
|---|---|
| RMSE / N | 201 点整条曲线均方根误差 |
| 中段相关性 | s∈[0.25,0.85] 的 Pearson r，仅去均值，不搜索时间滞后 |
| 局部峰谷 F1 | 显著度≥1 N，同类极值间隔≥8% 全程；峰配峰、谷配谷，±5 个百分点内一对一匹配；逐条 F1 再平均 |

无极值等特殊情形按 `extrema_metrics.py` 处理；两边都无极值时 F1 为 NaN，不能改填 1 或 0。相关性未定义也不能静默补零。

旧主表（3 条测试记录均值）：

| 方法 | RMSE / N ↓ | 中段相关性 ↑ | 峰谷 F1 ↑ |
|---|---:|---:|---:|
| GMR+BPNN-DMP | 2.018 | 0.666 | 0.269 |
| GMR+KMP | 2.007 | 0.669 | 0.269 |
| FSR-DMP | 1.845 | 0.610 | 0.488 |
| FSR-KMP | 1.562 | 0.763 | 0.627 |

FSR-KMP 最优参数：GMM=6，length_scale=0.08，lambda=0.1，derivative_weight=0.25，ridge=0.001。其他方法完整参数见 `reference/selected_parameters.json`。

消融采用同一公共参数，不重新为删减方法选参：

| 逐步增加模块 | RMSE | 中段相关性 | F1 |
|---|---:|---:|---:|
| 标量 GMR+KMP，共同参数 | 2.056 | 0.689 | 0.269 |
| 加入力度/变化率联合建模 | 1.972 | 0.735 | 0.269 |
| 再加最终输出拟合 | 1.562 | 0.763 | 0.627 |

消融首行不是主比较中独立选参的基线，不能混为一行。依据在 `ablation_reference/controlled_ablation_*`。

## 6. 随包文件与源码入口

```text
massage_reproduction_bundle/
  README.md                     本文
  requirements.txt              归档环境版本
  bundle_sha256.json            随包文件相对路径与 SHA-256
  verify_portable.py            本次新增：迁移后的只读数值复核
  code/                         归档 Python 快照及补齐的协议文件
  check_fz_gmm_convergence.py    原 fit() 所需父目录兼容副本
  run_fz_benchmark.py           同上
  run_fz_wave_peak_benchmark.py  同上
  reference/                    完整旧实验归档，禁止覆盖
  dataset15/                    15 条原始记录及预处理曲线
  preprocess_reference/         原预处理/划分参考代码；非通用入口
  ablation_reference/           固定参数消融证据
```

关键函数映射：

| 文件 | 用途 |
|---|---|
| code/run_unified_retune_v1.py | 当前四方法入口；search、refit、KernelOutputFitter |
| code/run_experiment.py | joint_reference；导入公共模型依赖，不运行其历史 main |
| code/train_formal_imitation.py | GMM/GMR 核心实现，动态加载 |
| code/check_fz_gmm_convergence.py | 记录 GMM 收敛轨迹 |
| code/wave_math.py | 导数核 KMP、核基、Soft-DTW 相关函数 |
| code/fixed_registration.py | train-only 模板与独立映射 |
| code/models.py、four_method_models.py、two_module_fsr.py | BPNN-DMP 与两模块 DMP |
| code/recompute_unified_metrics.py、extrema_metrics.py | 三指标与峰谷匹配 |

迁移补齐仅包括协议 JSON/Markdown 与父目录依赖副本，未更改原模型算法。旧 `verify_unified_retune_v1.py` 会检查本机历史绝对路径并写回归档，不适合直接跨电脑使用；本包使用新增的 `verify_portable.py`，通过相对路径清单检查完整性并重放数值。

## 7. 接手电脑：旧实验复现命令

以下为 PowerShell；在解压根目录执行。需要本地 Python 3.12，不依赖原电脑 Codex Python 路径。归档依赖版本为 numpy 2.3.5、scipy 1.16.1、pandas 3.0.1、matplotlib 3.10.6、numba 0.67.0、llvmlite 0.49.0。

```powershell
py -3.12 -m venv .venv
$py = "$PWD\.venv\Scripts\python.exe"
& $py -m pip install -r .\requirements.txt
$env:NUMBA_CACHE_DIR = "$PWD\runtime_cache"
$env:PYTHONDONTWRITEBYTECODE = '1'
$env:PYTHONPATH = "$PWD\code"

# A. 先检查随包哈希、验证选参、重放四种冻结模型、重算历史逐条指标
& $py .\verify_portable.py

# B. 运行旧入口实际采用的 26 项单元测试
& $py -m unittest run_unified_retune_v1.RetuneTests two_module_fsr.TwoModuleTests recompute_unified_metrics.MetricTest test_four_method.FourMethodTest test_extrema_metrics.ExtremaMetricTest -v

# C. 完整重训：输出路径必须不存在
$source = "$PWD\reference"
$out = "$PWD\runs\legacy_reproduction_01"
& $py .\code\run_unified_retune_v1.py fit --source $source --output $out
if ($LASTEXITCODE -ne 0) { throw 'fit 失败，停止，不进行测试评价' }
& $py .\code\run_unified_retune_v1.py evaluate --source $source --output $out
if ($LASTEXITCODE -ne 0) { throw 'evaluate 失败，请检查日志' }
```

`--source reference` 可直接使用，因为其中已有旧入口所需的 alignment_fit/test、固定模板和核心源码。不需要恢复原机器全部 exports 目录。

如果依赖安装失败，应报告 Python/平台/包版本冲突，建立明确的新环境记录，不静默改算法或伪称已复现。全候选训练耗时取决于电脑，不把测试通过等同于全训练完成。

验收分三个层级：

1. 文件级：随包 SHA-256 全部一致。
2. 冻结重放：预测最大绝对误差小于 1e-8 N；验证分数及逐条历史指标误差小于 1e-10。若跨平台线性代数导致差异，先记录实际差异及环境，不直接放宽阈值。
3. 完整重训：候选数、划分、模板及选参一致，主表三位小数与旧结果核对；新训练含时间戳，文件哈希不要求等于旧归档。若优化收敛或选参不同，定位原因，不按测试结果换参数。

## 8. 新数据输入契约

下面是待接手 Codex 实现的标准接口，不是假定现有脚本已经支持。

每条 CSV 保存一条完整动作，推荐：

```csv
time_s,Fz_N
0.000,0.12
0.010,0.15
```

仅示意列格式，不是实验数据。也应支持原采集格式 `force_timestamp_us,Fz`，通过配置声明时间单位和字段映射。额外力矩、IMU 列可保留，不默认进入当前模型。

统一清单 `manifest.csv`：

```csv
record_id,relative_path,technique,subject_id,operator_id,session_id,source_group_id,split,force_sign,force_unit,time_unit
N001,raw/N001.csv,dianjin,S01,O01,B01,G001,train,-1,N,s
```

- `record_id` 全局唯一；新数据不要重复使用 D17 等旧记录 ID，旧对齐代码对模板同名记录有精确一致性检查。
- 一条源记录切成多个片段时，`source_group_id` 相同，所有片段进入同一集合。
- `split` 是 train、validation、test；以实际完整记录数量为准。20 条合格记录可设 12/4/4；其他数量由清单固定，不能在代码中假定 15 条。
- 多手法数据分开实验，先保持点筋主线，不把分筋直接混入点筋共同参考。
- 根据实验目的按采集批次或受试者分组；不能把同一记录采样点随机打散划分。
- 原始数据保持只读；保存原始文件 SHA-256、实际截取区间、符号、单位、采样率、是否完整及排除原因。
- 未知单位、非递增时间、非有限值、明显丢样、接触窗口不完整需要清楚报错或形成排除清单，不能静默修成理想曲线。

处理后的统一数据结构：

```python
t:             float64[201]       # linspace(0, 1, 201)
curves:        float64[N, 201]    # 未局部对齐，按压力 N
sample_ids:    unicode[N]
split:         unicode[N]
```

不要保存 object 数组，加载使用 `allow_pickle=False`。以 manifest 为准，验证 ID 与数组顺序一致、分组互斥、源数据无跨组重复、每组非空。

## 9. 新数据实现要求：保留算法，改造数据入口

新建 `newdata/` 或同等独立目录，不修改 `reference/`，不要破坏 `code/` 的旧复现分支。

### 9.1 必须去除的旧数据硬编码

- `run_unified_retune_v1.fit` 写死 train/validation 编号；`evaluate` 写死 D04/D11/D20。
- `run_experiment.load_dataset` 写死 `(15,201)`、9/3/3 和 15 个哈希。
- `run_fixed_template.assert_split` 写死记录编号，其他旧报告可能写死 3 条测试。
- `preprocess_reference/prepare.py::prepare` 写死 20 条输入；`prepare_complete15_split.py` 写死 20→15、固定时间块分配。
- 旧快照逻辑依赖 HERE.parent，历史哈希含绝对路径；新入口改用项目相对路径、明确文件清单。

优先复用已验证的算法函数，在外面构建通用数据/配置层，不复制一套稍有不同的 KMP 或指标。

### 9.2 新数据重新学习流程

```python
# 示意流程，具体 CLI 待实现
raw = audit_and_preprocess(manifest, preprocessing_config)
train, val, test_manifest = split_by_manifest(raw)
template, train_aligned, train_maps = fit_training_template(train.curves, t, train.ids)
val_aligned, val_maps = align_to_template(val.curves, t, val.ids, template)
S = max(median(std(train.curves, axis=1)), 1.0)
chosen = search(core, fit_data, output, S)   # 四种方法及原候选网格
save_selected_parameters(chosen)
refit(core, train_plus_val_data, chosen, output)
freeze_predictions_and_manifest()
# 单独 evaluate 阶段，之后才允许加载测试力曲线
test = load_test_records(test_manifest)
test_aligned, test_maps = align_to_template(test.curves, t, test.ids, template)
score_each_record(frozen_predictions, test_aligned)
```

保持 `fit_data` 与现有 search/refit 字段兼容：

```text
t
train_ids / train_original / train_aligned
validation_ids / validation_original / validation_aligned
pool_ids / pool_original / pool_aligned
```

pool 为 train+validation，ID 排序和行顺序必须一致；直接合并已经映射的曲线，不重建模板。预处理可以独立审计全数据，但拟合、模板选择和超参数选择不能使用测试值。

### 9.3 旧模型评估新记录

如果用户只想检验已学参考对新记录的适用性，则载入 `reference/models/frozen_predictions.npz` 和旧固定模板，对新记录做同一预处理、独立对齐及三指标评价。

这条路线不训练 GMM、不调整 w、不用新数据修改模板或重新选参数。与“新数据重新学习”分开命名、分开存结果。

### 9.4 建议由接手方实现的命令界面

下列命令目前尚不存在，接手方应实现并在 README 中给出真实运行示例：

```text
python newdata/run.py prepare --manifest ... --config ... --output ...
python newdata/run.py fit --dataset ... --config ... --output ...
python newdata/run.py evaluate --dataset ... --run ...
python newdata/run.py evaluate-frozen --dataset ... --reference ... --output ...
python newdata/run.py ablate --run ... --output ...
```

配置至少包括：实验 ID、数据路径、时间/力字段及单位、符号和零偏处理、滤波/接触参数、201 点网格、分组清单、随机种子、候选网格、输出目录。默认保持本文件中的算法和指标规则；确需更改时保存新版本配置。

## 10. 新数据产物与验收

每次实验单独建目录，拒绝覆盖已完成结果，至少交付：

```text
config.json、environment.txt、source_hashes.json
data/manifest.csv、preprocessing_audit.csv、excluded_records.csv
data/alignment_fit.npz、alignment_test.npz
models/fixed_training_template.json、各模型状态、frozen_predictions.npz
selected_parameters.json、validation_search.csv、validation_per_record.csv
fit_manifest.json、evaluation_manifest.json
test_metrics_per_record.csv、summary_metrics.csv
figures/示教曲线图、测试逐条对照图、三指标比较图
qa/单元测试、泄漏检查、模型重放检查
README.md（实跑命令、数据数量、结果、完成状态）
```

除旧 26 项测试外，新增测试应覆盖：任意合法记录数和 ID、分组互斥、同源片段约束、NaN/时间重复拒绝、符号与单位换算、固定模板不被验证/测试修改、fit 阶段不加载测试曲线、保存后重放一致、拒绝覆盖旧结果。

可用合成曲线做软件冒烟测试，但必须明确标为合成，不得放进真实实验结果表。正式数据到位后再训练，不预填性能指标。

固定参数消融按第 5 节执行，公共参数取该轮 FSR-KMP 在验证集选出的参数；基线消融、加联合建模、加输出拟合均使用同一拟合记录池。只展示实际计算结果，不要求新数据必然复现旧数据的优劣排序。

## 11. 可直接交给另一台电脑 Codex 的开场指令

> 请先完整阅读本目录 README.md，并检查 bundle_sha256.json。当前主线为两模块 FSR-KMP 的点筋 Fz 离线学习，四方法和三指标以文档为准。先建立 Python 3.12 环境，运行 verify_portable.py 和 26 项单元测试，报告实际结果；随后在新目录完整复现旧实验。保留 reference/、dataset15/ 和 code/ 原件，不连接机械臂。然后按第 8～10 节实现通用新数据入口，去除记录数量、编号及本机路径硬编码，复用现有算法。新数据尚未提供时，先完成接口和软件测试，不编造正式实验数据与结果。新数据到位后明确采用“重新学习”还是“旧模型评估”，运行并交付模型、配置、日志、逐条指标、汇总和图。主报告仅围绕当前 PPT 的两模块与三指标，不增加新的研究模块或未要求的实验方向。

## 12. 核验依据

本文件依据原项目交接文档，以及当前归档的 PROTOCOL.md、REPRODUCE.md、fit_manifest.json、模型/指标文件、归档源码和预处理源码整理。代码包不包含整个机器人项目，也不需要它才能执行本文件给出的离线复现。

本次交付的测试情况另见压缩包旁 `本次核验记录.md`；不要把冻结模型重放通过表述为本次重新完成了全部候选训练。
