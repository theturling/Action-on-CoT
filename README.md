# Action-on-CoT

**Unitree G1 的语言与全身动作联合建模原型。** 以指令、第一视角图像和 200 ms 本体历史为输入，用同一因果序列生成普通文字和 400 ms 动作。当前动作事件为 64 维连续码，解码为 10 个参考节点，插值为 20 拍可执行参考和 9 拍预览。冻结 MorphMimic 在 MuJoCo 中做身体跟踪。

## G1 v3 · 头摄、双手与阶段语言

[Hugging Face 公开数据](https://huggingface.co/datasets/turling/Action-on-CoT-G1-v3) · [下载与验证](docs/v3.md) · [模型](docs/v3-model.md) · [灵巧手映射](docs/v3-hands.md) · [阶段与事件](docs/v3-phases.md)

**555.012 小时训练轨迹**中，395.947 小时是真机全身、头戴双目原视频、双手反馈与控制指令同步的片段，159.065 小时是无相机、无手部传感器的 Kimodo 仿真。数据集约 1.58 TB。两眼记录同一运动，时长只计一次。训练默认读取左目，按需切换右目。

在只有系统 Python 3.10 和 NVIDIA 驱动的 Linux x86_64 主机上，从仓库根目录运行 `bash scripts/g1-auto.sh`。该入口会匿名下载[公开训练环境](https://huggingface.co/datasets/turling/Action-on-CoT-G1-runtime)，检查 GPU 通信，跑四步预览后进入训练。无需登录 Hugging Face 或设置 `HF_TOKEN`。详见[受限网络下启动 G1 v3](docs/g1-runtime.md)。

在已有 CUDA PyTorch、NumPy、Pillow、curl 的 Linux x86_64 机器上，先进入仓库根目录。将下列挂载点换成可写目录，旧版 Qwen4 权重可复用，给 v3 数据与训练记录各用新目录。

```bash
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5
export DATA=/data/aoc/g1-v3 WEIGHTS=/data/aoc/qwen4 RUN=/data/aoc/runs/g1-v3-6
bash scripts/g1-v3.sh smoke
bash scripts/g1-v3.sh
```

第一条脚本用约 51 MB 的真实预览包执行四步微型模型自检。第二条从固定版本下载核心包和单眼约 789 GB 原片，边校验边转为 5 Hz 训练缓存，随后启动 5–8 卡专家分片。保留本地原片须在首次准备时设置 `KEEP_VIDEO=1`。建议给数据留 200 GB，给全新基座及共享权重缓存另留 230 GiB。先检查工作流可运行 `bash scripts/g1-v3.sh prepare`，此命令会下载正式数据和模型。

训练使用因果动作标志与独立的连续动作头。阶段短句由任务和截至当前时刻的运动生成，属于弱监督。手部指令没有接到真机，当前验证覆盖数据一致性和训练链路。下文 v2 与早期图示保留供复现。

## 单机 5–8 张 4090 · G1 v2

[Hugging Face 公开数据集](https://huggingface.co/datasets/turling/Action-on-CoT-G1) · [实验设计与基准](docs/g1-v2.md) · [环境、续训与评估](docs/8gpu.md) · [可选补图](docs/expand-rgb.md)

训练有 555.01 小时轨迹，按 29 个关节去掉完全相同的非重叠整秒后剩 502.67 小时。其中带图训练轨迹 19.56 小时。验证、测试、旧任务回归和独立的 89 组起步与站立仿真另计。默认复用第 5,000 步适配器，以配对指令约束第一个动作。新训练的效果需实测。

Linux x86_64，Python 3.11/3.12，已有 CUDA PyTorch ≥2.8 和 NCCL、NumPy ≥1.26、Pillow ≥10.0.1、curl。建议 192–256 GiB 主存及 250 GiB 可用 SSD。后续依赖、数据和基础模型从固定版本的 Hugging Face 下载。

```bash
git clone --depth 1 https://github.com/theturling/Action-on-CoT.git
cd Action-on-CoT
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5
export DATA=/data/aoc/g1 WEIGHTS=/data/aoc/qwen4 RUN=/data/aoc/runs/g1-6
bash scripts/g1-8x4090.sh
```

示例使用 6 卡。按需修改可写路径和选卡列表。脚本根据 CUDA 可见卡数自动启动 5、6、7 或 8 个进程，默认使用 GPU 专家分片。数据、模型与缓存、训练输出可分盘保存。已有完整文件会校验并复用。同卡数、同配置和同一 `RUN` 下重复执行自动续训。改卡数训练请换新的 `RUN`。

训练完成后用 `bash scripts/g1-8x4090.sh eval` 和 `bash scripts/g1-8x4090.sh probe` 分别评测常规窗口与首个动作干预。

[数据与开源模型选型](docs/data-plan.md) · [训练和奖惩设计](docs/training.md) · [实验、对照与限制](docs/experiments.md) · [汇总指标](results/summary.json) · [G1 动作 latent 对照](docs/latent-comparison.md) · [动作锚点与长时漂移](docs/anchor-comparison.md)

![模型结构](docs/figures/model.png)

| 可编辑 Excalidraw | 矢量预览 | PNG |
|---|---|---|
| [模型架构](docs/figures/model.excalidraw) | [SVG](docs/figures/model.svg) | [PNG](docs/figures/model.png) |
| [训练流程](docs/figures/training.excalidraw) | [SVG](docs/figures/training.svg) | [PNG](docs/figures/training.png) |
| [项目全景](docs/figures/project.excalidraw) | [SVG](docs/figures/project.svg) | [PNG](docs/figures/project.png) |

## 早期实验记录

- [G1 动作收缩诊断和双卡续训](docs/g1-p0.md)记录 16 段过拟合、位移分层、当前姿态残差和两卡梯度同步的检查结果。
- [G1 连续数据与 Qwen4 训练](docs/g1-streams.md)已载入完整预训练 Qwen4-35B-A3B，在两张 A100 上做 LoRA 和本体、动作适配器的配对训练。两个 Unitree WBT 任务共 560 条图像与本体配对轨迹，10 Hz 建索引，225,982 个有效时刻。首轮每次抽取 4 个 200 ms 间隔的动作事件。[训练快照](results/streams/checkpoints.json)
- 第 40 步的 4 个固定验证片段上，纯示范与仿真历史回放组分别为 0.203 和 0.229 rad，均高于初始化的 0.186 rad。该结果用于早期排错，尚未在完整模型上证明闭环收益。
- [闭环恢复](docs/recovery.md)比较了同等预算的示范续训、仿真本体历史回放和衰减偏差标签。PCA、时序 AE 在验证集均选中回放组。恢复后关节误差改善，手臂峰速上升，水平和航向漂移仍需处理。
- 图中的早期接口与下方首轮小实验留作历史记录。当前训练使用 10 个参考节点、64 维连续码、20 拍执行参考和 9 拍预览，优先阅读上面的连续训练文档。

## 早期基线

- [第三轮动作锚点实验](docs/anchor-comparison.md)使用现有 G1 数据，保留仿真本体反馈。切换到绝对关节目标和局部根运动后，10 帧 PCA 和时序 AE 均跑满 9/9，配对关节误差分别下降 41.7% 和 44.0%。终点水平偏差仍达 2.07 和 2.77 m。当前优先采用 PCA 做下一轮仿真基线，部署默认值未变。
- [第二轮动作表示实验](docs/latent-comparison.md)比较了 9 种输出。10 帧身体 PCA 在仿真本体长段中跑满 6/9，时序参考 AE 的单步关节目标误差更低。直接回放 20 个 MM 原生向量对姿态偏差敏感。所有方法都有显著长程误差。
- 两个 Unitree WBT 任务，173 条状态轨迹、36,144 个动作窗口。其中 40 条有配对头部视频，形成 7,736 个监督窗口。数据包与训练权重不随 Git 分发。
- 轻量 Transformer 完成 6 组条件 × 3 个随机种子的训练。连续动作测试集关节 MAE 为 0.02567 rad，保持当前姿态为 0.03190 rad。移除 RGB 后验证指标没有下降。当前数据还不足以证明模型依据画面和语言改变动作。
- 使用官方 Qwen4 MoE 模型类与兼容分词器，训练了随机初始化的 32.25M 缩小主干。1,200 步后测试集关节 MAE 为 0.03118 rad。该组早期实验仅验证缩小配置。
- 通过录制观测到动作、异步队列和 MuJoCo 跟踪回放。3 段测试中缩小 Qwen4 的平均水平漂移约 0.465 m。上层仍用录制输入，手指、物体接触、自主任务成功率、实机和完整模型的在线延迟均未验证。
- Kimodo 与 TouchWAM 作为后续离线数据教师。已核验配置与 G1 数据索引。尚未用教师权重造样本，也没有运行在线强化学习。

## 在新环境复现

Python 3.12、uv、curl。缩小 Qwen 路径需要 Python 3.11 以上。基础训练脚本兼容 Python 3.10。Mac 本次环境见 [pip 版本记录](configs/macos-py312.txt)。Linux CUDA 机器须先按驱动安装匹配的 PyTorch。

```bash
uv venv --python 3.12
source .venv/bin/activate
uv pip install -e '.[build-data,dev,qwen]'
python -m pytest -q
```

### 构建训练包

```bash
python scripts/fetch_g1.py --source wbt --video-shards 2
python scripts/fetch_g1.py --source box --video-shards 2
python -m aoc.windows --root data/wbt data/box --out data/mix
python -m aoc.codec --data data/mix
python -m aoc.video --root data/wbt data/box --data data/mix --shards 2
python scripts/audit_touchwam.py
```

最后一步只审计 G1 教师数据索引，不混入训练集。大文件下载中断后可重跑，脚本校验源文件摘要。重新拟合编码器或数据切分时应使用新的输出目录，模型与其训练码本必须匹配。

| 路径 | 内容 |
|---|---|
| `data/mix/windows.npz` | 全部动作窗口、分割、锚点与本体历史 |
| `data/mix/codec.npz` · `codes.npz` | 训练集拟合参数及所有样本的两套动作码 |
| `data/mix/rgb.npz` | 原始视频分片的 PTS、配对行号与缩小图像 |
| `data/mix/sft.npz` | 两个动作头共享的可训练数据 |
| `runs/` | 训练权重与本地导出，按试验分目录 |

### 训练与测试

```bash
# 已构建数据后的单次 CPU 基线。也可选择 --device mps 或 --device cuda
python -m aoc.train --kind continuous --steps 600
python -m aoc.train --kind pq --steps 600
python -m aoc.evaluate --seeds 42

# 在独立目录复现全部输入消融、三种子与保留测试
DEVICE=mps bash scripts/reproduce.sh

# 官方 Qwen4 MoE 缩小配置，自动获取固定版本的 tokenizer-compat
python -m aoc.qwen --steps 1200 --device mps --out runs/qwen_1200 --validate
python -m aoc.export_qwen --device mps
python -m aoc.qwen --steps 12 --kind pq
```

若分词器已在本地，以上 Qwen 命令可追加 `--tokenizer data/qwen/tokenizer-compat`。只加载官方兼容词表和模板，无需执行 Hub 自定义 Python 代码。已有的 `--weights pretrained` 路径是单设备冻结主干适配，未做显存分片，默认不会下载大权重。模型卡的 A3B 描述每次激活量，不代表常驻权重只有 3B。

`scripts/idle_gpu.py --log runs/check.json --attempts 2 -- --steps 600` 由 Python 启动。在无调度器且获得使用许可的主机上，连续三次检查设备可访问、没有计算进程、显存占用低于 512 MiB 且 GPU 利用率不超过 3%。找不到则返回 75，显式加 `--cpu-fallback` 可回退 CPU。共享主机优先读 gpu-stat 缓存。检查无法原子预订设备。

### MorphMimic 仿真

使用 [上游固定提交](https://github.com/lzyang2000/morphmimic/tree/770394b4a0cad9effbf807a6c03435d1699733d0)。需要仓库中的 Python 模块、按上游说明准备的 g1_amber XML、网格、测试片段、配置和 ONNX，模型摘要见 [mm_replay.py](scripts/mm_replay.py)。从本项目目录设置 PROJECT，在已经准备好上游资产的环境中执行。MM 指向上游检出目录。

```bash
export PROJECT="$PWD"
cd "$MM"
export PYTHONPATH="$PROJECT:$PWD"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python "$PROJECT/scripts/mm_replay.py" --codec "$PROJECT/data/mix/codec.npz"
python "$PROJECT/scripts/mm_policy.py" --data "$PROJECT/data/mix" --checkpoint "$PROJECT/runs/continuous_full_42.pt"
python "$PROJECT/scripts/mm_policy.py" --data "$PROJECT/data/mix" --predictions "$PROJECT/runs/micro_test.npz"
```

三个脚本入口只运行离线或仿真流程。完整物理回放不属于默认单元测试。当前仓库不含实机通信、平衡接管和手部硬件驱动。

## 开发

```bash
python -m pytest -q
ruff check
python scripts/summarize.py
cd scripts/figures
npm install
npx playwright install chromium
npm run draw
```

图由 Excalidraw 官方库生成并重新载入，文本、箭头与色块可单独编辑。在绘图目录设置 CHROME_BIN 可复用已有 Chromium。重新绘制会覆盖三套导出文件。
