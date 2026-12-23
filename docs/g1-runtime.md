# 受限网络下启动 G1 v3

在已有 Git 仓库的根目录运行 `bash scripts/g1-auto.sh`。沿用常规入口的 `DATA`、`WEIGHTS`、`RUN`、`EYE`、`STEPS` 和 `CUDA_VISIBLE_DEVICES` 等导出变量。安装器在子进程内设置训练用的 `PYTHON` 和 `RUNTIME`，不会修改系统 Python 或现有环境脚本。

## 首次运行

- 主机需提供 Linux x86_64、glibc ≥2.28、Python ≥3.10、Bash、curl、tar、可用的 NVIDIA 驱动和 nvidia-smi。训练需要 5 至 8 张可见的 BF16 显卡。无需管理员权限、Conda、系统 pip 或系统 CUDA Toolkit。
- [G1 训练环境](https://huggingface.co/datasets/turling/Action-on-CoT-G1-runtime)、v3 数据和 Qwen 权重都可匿名下载。无需登录、配置 `HF_TOKEN` 或在终端输入凭据。已安装旧版的用户先执行 `git pull --ff-only origin main`。新版环境按新版本单独安装，继续复用原来的数据、权重和训练目录。
- 网络需放行 Hugging Face、GitHub 及它们的文件下载域名（如 `*.hf.co` 和 `release-assets.githubusercontent.com`）。脚本按固定提交下载约 3.86 GB 的训练环境，支持断点续传和 SHA-256 校验。包内包括 CPython 3.12、PyTorch 2.8.0、CUDA 12.8 运行库、NCCL、Triton、NumPy、Pillow 和 Transformers 训练依赖。数据和权重另计。
- 处理原视频时会检查 FFprobe 和 FFmpeg 的 AV1 软件解码能力。缺少可用工具时，自动从 [GitHub Releases](https://github.com/eugeneware/ffmpeg-static/releases/tag/b6.1.1) 下载约 160 MB，校验后缓存在 `$DATA/tools`。只运行 `env` 和 `smoke` 可以跳过视频工具下载。
- 训练环境专供本项目使用。组件保留各自的许可条款和声明，详见[来源和使用条件](https://huggingface.co/datasets/turling/Action-on-CoT-G1-runtime/blob/main/THIRD_PARTY_NOTICES.md)。
- 环境目录默认为 `DATA` 父目录下的 `.aoc-runtime`，首次安装需预留 18 GiB，并允许执行文件。可用 `AOC_ENV_DIR` 指定其他目录。完整训练建议预留约 500 GB 可用 SSD 和 192–256 GiB 主存。默认单眼原视频首次传输约 789 GB，逐批转为训练缓存。设置 `KEEP_VIDEO=1` 将额外保留原视频。
- 脚本先检查驱动，再下载环境。固定 CUDA 12.8 包要求 Linux 驱动至少 525.60.13。旧驱动使用 [CUDA 12.x 次版本兼容](https://docs.nvidia.com/deploy/cuda-compatibility/minor-version-compatibility.html)时可能无法运行新 PTX，建议使用 570.124.06 或更高版本。实际启动会在所有可见卡上做 BF16 矩阵乘法和 NCCL all-to-all、all-reduce，失败即停止，不会尝试更新驱动。
- 多卡自检总时限默认 900 秒，包含 PyTorch 导入、进程启动、通信和退出。共享存储首次加载较慢时可以设置 `AOC_GPU_CHECK_TIMEOUT=1800`。通信组自身仍使用 90 秒超时。每张卡会在关闭 NCCL 后输出结果，启动器等所有进程正常退出才打印 `GPU preflight passed`。若总时限耗尽，启动器会终止本次自检的进程组，停止后续步骤。
- 自检通过后运行四步 CPU 微型模型预览，再准备全量数据和 Qwen 权重，进入正式专家分片训练。重复运行会复用已安装环境和校验通过的文件。同配置、同 GPU 数量及同一 `RUN` 下有 `latest.pt` 时会续训。建议在已有 tmux 或持久终端会话中运行。

## 各卡剩余显存不同时

自检会在下载数据前显示每张逻辑卡的 UUID、空闲显存和启动要求。默认每卡需要 21 GiB 分配上限加 1 GiB 余量。训练启动时还会重新检查。共享服务器上的其他任务可能在自检后改变占用。

默认按层轮换均分冻结专家。可按 `CUDA_VISIBLE_DEVICES` 的顺序指定每层各卡的专家数和分配上限。下面只演示六卡配置，实际值取决于共用权重、激活、通信和其他任务的显存需求。

```bash
export AOC_EXPERT_COUNTS=46,41,33,40,48,48
export AOC_GPU_LIMITS_GIB=19.5,18.5,16.5,18.25,20,20
bash scripts/g1-auto.sh gpu-check
```

每张卡至少一个专家，总数必须为 256。按卡设置的上限只会收紧 `--limit-gib`，不改变 `--spare-gib`。每个专家跨 40 层的 BF16 权重约 240 MiB。分配方案只改变路由的目标进程，保留全部专家、训练样本与梯度同步。更换卡数需要另选 `RUN`，并更新或取消这两个变量。四步 CPU 自检忽略这些变量。

## 单独检查

| 命令 | 范围 |
| --- | --- |
| `bash scripts/g1-auto.sh env` | 安装并验证 Python、PyTorch、Transformers 和 Qwen4 导入 |
| `bash scripts/g1-auto.sh gpu-check` | 只安装基础环境并检查所选显卡与 NCCL，不下载数据或权重 |
| `bash scripts/g1-auto.sh smoke` | 额外运行真实预览数据的四步 CPU 自检 |
| `bash scripts/g1-auto.sh prepare` | 下载并处理完整数据和权重，不启动训练 |
| `bash scripts/g1-auto.sh` | 驱动检查、环境安装、多卡自检、预览、完整训练 |

环境、预览和预处理模式无需 GPU。自检使用微型模型，只验证执行流程。正式训练和评测沿用 [G1 v3 的验证方法](v3.md)。
