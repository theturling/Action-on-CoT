# G1 v2 单机 5–8 卡训练

## 最短路径

选择 5–8 张空闲的 24 GiB 4090。以下用 6 卡演示，先把示例中的 /data/aoc 换成可写路径。默认使用已有的第 5,000 步适配器和原版 BF16 Qwen4，训练 50,000 次更新。网络只需 GitHub 和 Hugging Face，包括 HF 下载的官方签名 CDN 域名（例如 `cas-bridge.xethub.hf.co`）。不需要登录、SSH 私钥、PyPI、ModelScope 或本项目的旧机器。

```bash
git clone --depth 1 https://github.com/theturling/Action-on-CoT.git
cd Action-on-CoT
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5
export DATA=/data/aoc/g1 WEIGHTS=/data/aoc/qwen4 RUN=/data/aoc/runs/g1-6
bash scripts/g1-8x4090.sh
```

已有仓库时，在仓库根目录先运行 `git pull --ff-only`，再从上面的 `export` 开始。换终端需重新设置这些变量。训练、`eval` 和 `probe` 都从 PyTorch 获取实际可见的 GPU 数，每张卡对应一个进程。允许不连续编号，例如 `CUDA_VISIBLE_DEVICES=0,2,3,5,7`。不设置时使用全部可见卡。可见卡数超出 5–8 或缺少 NCCL 会在下载前退出。保留脚本原名，命令中不用指定进程数或专家分片参数。

### 代码、数据与权重分开存放

| 环境变量 | 不设置时的位置 | 内容 |
|---|---|---|
| `DATA` | `data/g1` | G1 发布包根目录，直接包含 `index.jsonl`、`codec.npz` 等。约 4.1 GB |
| `WEIGHTS` | `models/qwen4` | BF16 模型和首次运行生成的共享缓存。建议本地 SSD 预留 230 GiB |
| `RUN` | `runs/v2` | 断点、最佳参数和训练日志。每个新实验用不同的空目录 |
| `RUNTIME` | `.aoc-env` | 依赖环境，可留在代码目录 |

相对路径均从仓库根目录计算。目录可分别位于不同挂载点，首次运行会自动创建。已有数据请把 `DATA` 设为原目录，脚本在同一处下载、校验并读取，不会再向仓库默认位置下载。若只想提前下载数据，在仓库根目录运行 `python3 -m scripts.g1v2.fetch --data-only --data "$DATA"`。使用[补图版](expand-rgb.md)时，`DATA` 指向扩展集，默认从 `expansion.json` 查找原版。移动过原版时设置 `BASE_DATA` 指向原版目录。

### 启动与续训

- 系统需有 Git、Bash、curl、Linux x86_64 glibc ≥2.28、CPython 3.11/3.12（含 venv）、CUDA PyTorch ≥2.8 含 NCCL、NumPy ≥1.26 和 Pillow ≥10.0.1。推荐 PyTorch 2.8.0+cu128、主存 192–256 GiB、本地 NVMe 可用 250 GiB。若用容器，为 NCCL 留足共享内存。可用 `PYTHON=/path/to/python` 选择已装好 CUDA PyTorch 的解释器。
- [启动脚本](../scripts/g1-8x4090.sh)先按[数据清单](../configs/g1-v2.json)下载到 `$DATA`，验证 SHA-256，在运行环境中离线安装额外依赖。然后按[模型清单](../configs/qwen4-bf16.json)下载约 105.86 GiB 到 `$WEIGHTS`。首次预处理还需约 105 GiB 的共享缓存。训练过程断网可运行。中断后重复同一条命令，未完成的下载支持续传，完整文件会重新校验。校验失败的既有文件不会被覆盖。
- 可先用 `bash scripts/g1-8x4090.sh smoke` 做微型随机模型的四步 CPU 自检，只下载数据与依赖。只准备文件用 `bash scripts/g1-8x4090.sh prepare`。首次正式运行想先停在第 4 步检查显存和日志，用 `STEPS=4 bash scripts/g1-8x4090.sh`，再执行默认命令从同一目录续至第 50,000 步。第二次执行会重新计算大文件哈希。
- `WORKERS=4` 控制下载并发。`$RUN` 下存在 `latest.pt` 时自动续训，要求卡数和训练配置一致。换卡数训练须换新目录，可以继续复用数据和基座。评测已有 checkpoint 可另选 5–8 卡。若在首次评测前失败，检查报错并指定新的 RUN，无需删旧目录。训练初始验证也会保存第 0 步。首次冷启动用 `INIT=0 RUN=runs/cold bash scripts/g1-8x4090.sh`，这仍使用预训练基座。
- 训练中查看 `tail -f "$RUN/metrics.jsonl"`。先检查各卡内存、loss、grad、门概率、真实静止误走率、成对通过率与位移差是否正常。50,000 步是首轮预算，不是性能承诺。梯度和 loss 必须有限，若门一直关闭或配对差值长期接近零，保留日志和快照，先在验证集查原因。

## 训练后的独立评测

```bash
bash scripts/g1-8x4090.sh eval
bash scripts/g1-8x4090.sh probe
```

默认读取 `$RUN/best.pt`。前者按固定种子抽取混合窗口，每卡最多 32 个配对 episode，写到 `${RUN}-eval/evaluation.json`。后者覆盖所有符合筛选条件的测试片段，写到 `${RUN}-probe/probe.json`。比较不同 checkpoint 时请固定评测卡数和抽样参数。两者都导出分卡逐条记录。可设置 CKPT、RUN 和 OUT 覆盖路径，评测目录不能复用。若还在选方案，先执行 `OUT=runs/v2-val bash scripts/g1-8x4090.sh probe --split val`。旧任务回归用 `OUT=runs/v2-retention bash scripts/g1-8x4090.sh eval --split retention`。前者可加 `--limit 64` 快速抽查。

需要手动调用 Python 时，先运行 prepare，并使用以下环境。

```bash
export DATA=${DATA:-data/g1} WEIGHTS=${WEIGHTS:-models/qwen4} RUN=${RUN:-runs/v2}
export HF_HUB_OFFLINE=1 OMP_NUM_THREADS=2
source "${RUNTIME:-.aoc-env}/bin/activate"
```

每次新实验使用空目录。续训恢复优化器与步数，核对适配器哈希、训练选项、索引、重复片段标记、归一化和 PCA 文件。训练日志在 `metrics.jsonl`。默认每 50 步更新 `latest.pt`，每 100 步及结束时验证，按验证评分更新 `best.pt`。评测输出 `evaluation.json` 和每卡一份 `predictions-*.jsonl`，包含指令、源片段、时间位置、门概率、预测 latent、原始目标与误差。

## 资源估算与回退

Qwen4 每层 256 个路由专家，top-8，共 40 层。每层按专家编号连续分片，余下的专家逐层轮换分配，各卡累计专家数之差最多为 1。约 6.1 GiB 稠密权重每卡一份。表中峰值来自[显存测试](../results/v2/elastic-ep.json)，使用 RTX PRO 6000 Blackwell、完整架构、合成 BF16 基座权重和真实 WBT 样本，每卡 2 条序列，做一次普通更新和一次配对更新。训练时的真实路由可能改变峰值。

| 可见 GPU | 每层每卡专家数 | 默认全局序列数/步 | 每卡常驻基座估算 GiB | 测试分配峰值 GiB |
|---|---|---|---|---|
| 5 | 51 或 52 | 10 | 18.09 | 19.05 |
| 6 | 42 或 43 | 12 | 16.10 | 17.02 |
| 7 | 36 或 37 | 14 | 14.67 | 15.58 |
| 8 | 32 | 16 | 13.59 | 14.52 |

- 默认每进程 PyTorch 显存上限 21 GiB，启动时检查至少 22 GiB 可用。训练日志 `peak_gib_max` 是各卡中最高的 PyTorch 累计分配峰值，`peak_gib_rank0` 只记录逻辑卡 0。两者均不覆盖 CUDA 上下文和 NCCL 在分配器之外的占用。4090 真权重峰值、吞吐与收敛仍待实测。
- 约 38.1 GiB 的 PLE 词表使用 CPU 文件映射。rank 0 首次用 Transformers 在 CPU 载入完整模型，将转换后的权重和非持久旋转位置编码缓冲区写为约 105 GiB 的本机缓存。其余进程直接映射同一文件。建议 192–256 GiB 主存，模型和缓存预留至少 230 GiB 本地 SSD，另加数据和日志。若发生首次载入主存不足，检查容器内存限制和其他进程。
- 各卡独立取样，根据 top-k 将激活发给专家所属卡并收回结果，反向交换对应梯度。文本层使用激活重算。每层前向有两次大块交换，每次平均每卡约为本地 token 数 × 8 × 2,048 × 2 字节，另计路由和长度。按每卡 250 token、40 层、重算和反向共六次交换估计，每卡每步约发出 0.92 GiB 路由数据，其中含本卡路由。实际耗时取决于 PCIe 拓扑、路由倾斜和 NCCL。仅 1,677,761 个 FP32 可训练参数参与梯度平均。
- 如果显存不足可在新目录试 `--batch 1`，成对更新仍为每卡两条。若 NCCL 无法支持当前专家分派，可在新目录用 `--expert-mode cpu`，专家从同一 CPU 映射逐层传入各卡，仅保留适配器同步。该回退会显著增加主存与 PCIe 流量。首次启用需先确认设备间通信正常。

## 如何解释结果

每卡默认 2 条序列，每条包含 4 个 5 Hz 决策。每 4 次更新中 1 次专门抽取同观测下的前进和保持指令。默认 50,000 步，5、6、7、8 卡分别采样 200、240、280、320 万个决策位置，四分之一来自配对更新。它们允许重采样和窗口重叠，不能据此推断完整覆盖了多少小时原始轨迹。

训练损失使用 latent Smooth L1、0.5 倍解码归一化姿态、0.05 倍动作门与 0.05 倍短句语言交叉熵。短句只描述已观测的手臂状态。额外以 0.15 倍监督 400 ms 处相对原始示范的 XY（尺度 0.1 m）。配对更新以 0.2 倍监督**首个共同观测**下两条动作的 XY 与关节角之差，尺度分别为 0.1 m 和 0.1 rad。等待分支是冻结初态的反事实标签，未经动力学验证。用 `--pair-every 0 --xy-weight 0` 可建立去掉新增两项监督的基线。

按固定种子评估自然与事件混合窗口，再用 `--eval-pairs` 指定每卡独立指令对数量。每个评测 episode 至多一对，不足时截断。前进沿示范方向投影至少 5 cm、保持位移低于 5 cm、二者动作门均大于 0.5 才算 `both_pass`。前进与保持在该方向的有符号差为 `pair_gap`，相对目标差值的平均绝对误差为 `pair_gap_mae`。主指标均按米或弧度记录。以下验证选择规则越低越好，权重为实验设定，缺少对应样本的项省略。

```text
score = joint / 0.1 + xy / 0.1 + 0.25 × idle_false_move
        + 0.5 × (1 − both_pass) + 0.25 × pair_gap_mae / 0.1
```

该评测衡量离线动作提议。闭环起步时刻、真实足部摆动、横向误差和实际停止行为仍需在 MorphMimic 与 MuJoCo 中另测。

## 独立评测首个动作

[配对评测脚本](../scripts/g1v2/probe.py) 从 `best.pt` 恢复参数，校验训练时的索引、重复片段标记、归一化和 PCA 文件。每次只输入当前指令、当前单帧画面（若有）和最近 200 ms 的本体历史。对照时首个动作锚点保持不变。先用验证集选择设置，最终在 test 上一次性报告。默认遍历所选切分所有符合条件的片段，试跑可加 `--limit 64` 将各组限制在 64 条。

```bash
python -m torch.distributed.run --nproc_per_node=gpu --master_addr=127.0.0.1 --master_port=29500 -m scripts.g1v2.probe \
  --data "$DATA" --weights "$WEIGHTS" --checkpoint "$RUN/best.pt" --out "${RUN}-probe" --split test
```

CPU 联调使用随机微型 checkpoint。

```bash
python -m scripts.train_v2 --smoke --data "$DATA" --out runs/check-v2 --steps 4 --pair-every 2
python -m scripts.g1v2.probe --smoke --data "$DATA" --checkpoint runs/check-v2/best.pt \
  --out runs/check-probe --limit 2
```

查看 `probe.json` 的 `eligible` 了解各组筛选前数量及缺少静止图像的片段数。每卡的 `rows-*.jsonl` 保存源、原始 episode、帧位置、指令和成对误差。按同一源 episode 先合并同组内的不同片段，再对完整 episode 有放回抽取 10,000 次。每个 `mean_ci95` 字段依次给出均值、2.5% 和 97.5% 分位数。不同组可能复用同一轨迹，样本量不能相加。单条轨迹的区间没有外推意义。

- `rgb_swap` 在同一片段内仅替换为时间相距最远的静止画面。优先选择首次起步窗口，其次为起臂、停步，缺少这些事件时使用首个可用时刻。对照 `idle_rgb_xy_change_m` 与 `idle_rgb_delta_xy_error_m`，前者为预测变化幅度，后者为替换后相对示范的误差增量。替换图像可能来自之后的时刻，只用于干预。输出敏感度不能证明目标定位或闭环视觉能力。
- `*_start` 和 `*_reach` 分开报告带图真机、无图真机和仿真。对比原始输入 `base`、只清零 29 个关节速度 `zero_dq`、重复当前姿态与重力并清零速度 `fixed`。无效槽与时间掩码保持原样。关节 RMSE 覆盖全部 10 个参考节点，平面位移取 400 ms。起臂还报告预测相对当前姿态的双臂 14 关节变化沿示范方向的分量，单位 rad，等于方向余弦乘预测变化量 RMS。
- `hold` 直接重复当前关节姿态，根部增量置零。`codec` 对真实未来参考做 PCA 编解码。两项均与压缩前的轨迹标签比较，分别给出静止基线和编码重建误差。编码重建误差并非所有子指标的数学下界。
- `rgb_pair` 和 `body_pair` 对每条符合条件的真实 episode 各抽取一次前进与保持指令对，分别报告两条指令的动作幅度、门概率、误差和通过率。另计二者共同通过率，以及两条动作在示范方向上的投影差 `gap_m`。通过条件与训练验证一致，等待标签仍为构造的静止参考。该项衡量离线指令响应，行走中接到停止指令是另一项任务。

- `mm_pair` 只出现在 test。使用与训练无交集的 89 对 [Kimodo + MorphMimic 闭环轨迹](kimodo-v2.md)。起步、站立都有 50 Hz 仿真反馈，决策时刻的输入完全相同。只在局部 X 轴上判定前进 >3 cm、站立绝对位移 <1 cm，动作门均 >0.5。目标差显式扣除站立漂移。这里比较模型首拍提议，仿真反馈来自生成数据时的教师。

## 工程自检

[5–8 卡分片验证](../results/v2/elastic-ep.json)覆盖 Gloo 与 NCCL。小矩阵测试将分片前向、输入梯度和路由权重梯度与直接逐路由计算的结果比较，包含不等长输入、空发送、空接收与单一热点专家。在已准备依赖并选卡后，可单独复现 GPU 数值测试，无需加载模型权重。

```bash
PYTHONPATH=. "${RUNTIME:-.aoc-env}/bin/python" -m torch.distributed.run --standalone \
  --nproc_per_node=gpu tests/test_elastic_ep.py --nccl
```

[微型模型记录](../results/v2/micro.json)覆盖两进程 Gloo 专家分片、四步反传、从第 2 步恢复、独立评测及八组干预。Linux 环境还实际运行了 `bash scripts/g1-8x4090.sh smoke`，核对 137 个文件与离线包内 42 个 wheel，使用 PyTorch 2.8.0+cu128 完成 CPU 更新。随机初始化的模型只用于检验流程。

[完整 Qwen4 五进程检查](../results/v2/elastic-ep.json)使用真实 BF16 权重和第 5,000 步适配器，按相同输入对比八进程结果中的前 5 对样本。每对 8 项前向指标完全一致。5 个进程同步后、裁剪前的梯度范数均为 1.72501。两次检查使用的全局样本数不同，整体梯度范数应分别看待。

[完整 Qwen4 八进程结果](../results/v2/full-check.json)记录了 8 对实际训练输入的前向损失与反传检查。全部进程加载了相同的第 5,000 步适配器，平均后、裁剪前的梯度范数均为 1.68966。样本来自同一版轨迹，运行时发布索引尚在定稿，已按最终索引复核全部 8 个 episode 和取样位置。此检查未运行 GPU，也未更新模型权重。

若要在大内存 CPU 机器诊断真实 BF16 模型的多进程计算，可在准备权重后执行下列命令。可选 5–8 个进程，每个处理一对起步与等待样本，奇数编号进程有图像，偶数编号没有，检查第 5,000 步参数哈希、损失与同步梯度，不执行优化器更新。正常使用 4090 时无须运行本项。

```bash
CUDA_VISIBLE_DEVICES="" HF_HUB_OFFLINE=1 "${RUNTIME:-.aoc-env}/bin/python" -m torch.distributed.run \
  --master_addr=127.0.0.1 --master_port=29551 --nproc_per_node=5 -m scripts.g1v2.full_check \
  --data "${DATA:-data/g1}" --weights "${WEIGHTS:-models/qwen4}"
```
