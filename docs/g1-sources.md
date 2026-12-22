# G1 数据来源、证据与限制

核对训练规模时，先看下载包的 `audit.json` 下的 `splits.train.hours`。全包时长还包含验证、测试和旧任务回归集。每个保留片段只计首末帧的时间差 `(frames - 1) / fps`，再除以 3,600。相机、重叠窗口、事件采样、指令改写和反事实标签都不会增加轨迹时长。带图时长与真机时长分别统计。

## 上游候选

[逐仓证据](../results/v2/sources.json)记录了 Unitree 的 291 个 G1 WBT 仓库，含提交、数据卡许可、版本归属、帧率、原始列形状、分片规模及排除原因。下表按各仓 `meta/info.json` 的总帧数除以帧率估算，**尚未进行轨迹质检**。表中各行互斥。

| 来源 | 仓库数 | 时钟 | 候选小时 | 本项目使用的观测 |
| --- | ---: | ---: | ---: | --- |
| [Unitree UnifoLM-WBT V3.0](https://huggingface.co/collections/unitreerobotics/unifolm-wbt-dataset-v30) | 213 | 30 Hz | 307.05 | `observation.state.robot_q_current` 36 维 |
| [WBT V2.0](https://huggingface.co/collections/unitreerobotics/unifolm-wbt-dataset-v20) 独有的合格版本 | 2 | 30 Hz | 1.43 | 同上 |
| [Unitree 旧版 WBT 样例](https://huggingface.co/datasets/unitreerobotics/G1_WBT_Brainco_Supermarket_Shelf_Organizing/tree/d694aed0b35319d1a97251b8986dbedd40568c8f) | 48 | 30 Hz | 116.28 | 根部姿态 7 维、下体 15 维、左右臂各 7 维 |
| [Kimodo G1 Long-Horizon v2](https://huggingface.co/datasets/cagataydev/kimodo-g1-longhorizon-v2/tree/cc62e5cbd4f01a6662b0a0a3fb7eee8370767195) | 1 | 50 Hz | 54.11 | 仿真 `observation.state[:36]` |
| [Kimodo G1 Long-Horizon v3](https://huggingface.co/datasets/cagataydev/kimodo-g1-longhorizon-v3/tree/75b0453ee260a0d5e46808da63a12705c586a508) | 1 | 50 Hz | 118.28 | 同上 |

263 个真机候选共 36,389 条原始 episode、45,873,521 帧、424.75 小时。V2 与 V3 共享 16 个仓库，已计在 V3。V2 独有的两个入选仓库是 [Pick Vegetables](https://huggingface.co/datasets/unitreerobotics/G1_WBT_SMPL_Inspire_Pick_Vegetables/tree/e681e780bae2f35711a9d8f907d283604ecccfd6) 和 [Tidy Bed Pick Up Clothes](https://huggingface.co/datasets/unitreerobotics/G1_WBT_SMPL_Inspire_Tidy_Bed_Pick_Up_Clothes/tree/26a43c58caaa57c855bc866f8bddab3352770a4c)。`sources.lock.json` 中的 `wbt` 和 `legacy` 指真机字段布局，`v2` 和 `v3` 专指两个 Kimodo 来源。

两套公开仿真数据由发布者用 [Kimodo](https://huggingface.co/nvidia/Kimodo-G1-RP-v1) 生成参考运动，再用 [ProtoMotions GTP](https://huggingface.co/cagataydev/protomotions-gtp-unitree-g1) 跟踪。取仿真实际姿态构造训练标签，排除 PD 目标、跟踪器权重及未来状态输入。质检和片段去重后，v2 与 v3 分别保留 48.65 和 110.41 小时，都只进入训练。另有本项目生成的 [89 对 Kimodo 与 MorphMimic 轨迹](kimodo-v2.md) 存在 `mm_pairs.npz`，只用于测试同一历史下指令改变时的第一个动作，不参与训练时长统计。

## 排除与对齐

- 数据卡筛选要求快照公开可读且标有 Apache-2.0。排除 1 个未标许可的仓库。另排除 20 个 `_v0`、4 个早期 `ee_state` 布局和 3 个与新版本共用左目或动作文件哈希的仓库。早期 4 个仓库中有 3 个缺少所需的左目，另 1 个与更新版本共用 26 个文件。这里采用保守的整仓排除，可能舍弃部分独有轨迹。最终来源及修改说明见包内 `sources.lock.json`、`NOTICE` 和 `LICENSE`。
- [转换器](../scripts/g1v2/convert.py)核验文件字节、时钟、连续帧编号和任务，遇到非有限值、四元数或高度异常、突跳时切段，仅保留帧数达到 `2 × fps` 的连续片段。根部和 29 个关节按 0.0001 的数值间隔量化。公开仿真 v2 的 `file-054.parquet` 和 v3 的 `file-121.parquet` 虽符合上游哈希，但缺少 PAR1 文件尾，已排除。真机 `G1_WBT_Dex1_Put_Clothes_into_Washing_Machine/154` 的 581 帧缺少对应 episode 元数据，未加入索引。
- [打包器](../scripts/g1v2/pack.py)用量化后完整 29 关节序列的 SHA-256 去掉完全相同的片段，忽略根部平移、朝向和四元数符号。重采样、部分重合或含微小噪声的近重复仍有可能保留。仿真和真机分别去重，合并后再次检查是否有冲突。
- 真机两种布局统一到 `xyz + wxyz + 29 关节`。新版的根部顺序依据实测分布与 G1 姿态约定推断，元数据只写 `q_0…q_35`。两份抽样中 6 个腕关节各自与同槽位控制参考的相关性最高，相关系数范围为 0.885–0.984。旧版 `state_base_pose` 标明 `xyzw`，按此顺序还原的重力与记录值在三份样本上的 RMSE 都低于 2×10⁻⁸。旧版手腕名称与实际数组存在冲突。用正向运动学测量夹爪点在腕部坐标系中的稳定性，保持数组原序的平均坐标标准差为 0.25–0.63 mm，按名称重排为 15.86–45.74 mm，因此保留原序。[五份样本及全部排列的统计](../results/v2/sources_alignment.json)仅支持这些样本上的选择，尚未逐仓标定。
- [划分程序](../scripts/g1v2/release.py)合并同任务的手型、版本和相同规范化指令，按任务族隔离真机验证与测试。先前实验用过的两个仓库所在任务族不得进入新验证和测试，其中两个旧仓库各自编号末位 8、9 的 episode 归入 `retention`。相似语义、场景与操作者仍可能跨集合。当前 29 关节标签不含独立指节、抓握力或接触状态。上游任务文字描述整条轨迹，不能视为逐帧动作说明或逐动作成功标签。

## 复核与扩展

在仓库根目录可只用 Python 标准库复核上游快照。此命令重新读取指定提交的文件树及元数据，沿用保存时的许可和集合归属。去掉 `--snapshot` 并更换缓存目录可重新查询最新目录，避免覆盖已发布版本。加入 `--probe-xml /path/to/g1_amber.xml` 可复测关节对齐，需要额外安装 MuJoCo、PyArrow 和 G1 模型资源。

```bash
python3 -m scripts.g1sources --snapshot results/v2/sources.json \
  --cache runs/recheck/sources --out runs/recheck/sources.json
```

- 只增加图像覆盖时，按[视觉补齐流程](expand-rgb.md)在本地创建独立增强包。统计时保持动作时长和切分不变。
- 引入新的真机源时，先核实 G1 本体、许可、根部四元数、腕部排列、相机和本体时钟，再对照原库做文件及片段去重。TouchWAM-HumanoidEveryday、BONES-SEED 和其他 Humanoid Everyday 来源不计入本版，需单独验证这些条件。引入新任务族时冻结原测试映射，遇到跨旧集合的同族冲突时单列审查。
- 新的 Kimodo 动作先区分运动学参考和跟踪后的仿真反馈。若用同一开头生成多种动作，按初态、原始动作和生成种子整组划分。应排除倒地、接缝突跳及轨迹跟踪失败，按实际执行的仿真状态构建标签。不要给无相机记录补空白图或伪造物体交互。
- 新版本完整处理顺序为锁定源文件、校验下载、转换、打包、划分、[全量回读审计](../scripts/g1v2/audit.py)。比较新旧版时固定评估片段、任务族和采样条件，再报告视觉干预、指令对以及闭环跟踪。离线误差与真机任务成功率要分开披露。

## 从源文件重建

以下是数据维护命令，正式训练直接用发布包即可。先下载 v2 发布包以取得锁文件和原来的 PCA，另用安装了 NumPy、PyArrow、PyAV 和 Pillow 的 Python 环境。参考环境为 PyArrow 26 和 PyAV 19。源文件与中间结果需另留磁盘空间。原始左目只取 `vision.lock.json` 中已参与打包的 261 个文件。不要在已有其他视频的目录内重建。

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
D=data/g1
mkdir -p runs/rebuild
cd runs/rebuild
export PYTHONPATH="$(cd ../.. && pwd)"
cp "../../$D/sources.lock.json" picked.json
python -m scripts.g1v2.acquire --lock picked.json --groups wbt legacy v2 v3
python -m scripts.g1v2.acquire --lock "../../$D/vision.lock.json" --part vision --groups wbt legacy
python -m scripts.g1v2.convert
python -m scripts.g1v2.vision
python -m scripts.g1v2.pack real
python -m scripts.g1v2.pack sim
python -m scripts.g1v2.pack rgb
cp "../../$D"/{codec.npz,stats.npz,sources.lock.json,mm_pairs.npz} release/
python -m scripts.g1v2.release release release
python -m scripts.g1v2.reuse release release/reuse.json
python -m scripts.g1v2.overlap release >release/overlap.json
python -m scripts.g1v2.audit release --out release/qa.json
```

为重算已打包的指令对目标，回到仓库根目录后在训练环境运行 `python -m scripts.g1v2.benchmark runs/rebuild/release runs/rebuild/release`。不同视频编码器构建和数值库可能导致码流或末位数值变化。复核时先比切分、原始轨迹哈希、采样时钟和指标。需要发布版的确切字节时，以固定提交及 SHA-256 清单为准。
