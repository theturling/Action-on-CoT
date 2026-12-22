# 受限网络下启动 G1 v3

在已有 Git 仓库的根目录运行 `bash scripts/g1-auto.sh`。沿用常规入口的 `DATA`、`WEIGHTS`、`RUN`、`EYE`、`STEPS` 和 `CUDA_VISIBLE_DEVICES` 等导出变量。安装器在子进程内设置训练用的 `PYTHON` 和 `RUNTIME`，不会修改系统 Python 或现有环境脚本。

## 首次运行

- 主机需提供 Linux x86_64、glibc ≥2.28、Python ≥3.10、Bash、curl、tar、可用的 NVIDIA 驱动和 nvidia-smi。训练需要 5 至 8 张可见的 BF16 显卡。无需管理员权限、Conda、系统 pip 或系统 CUDA Toolkit。
- [私有运行环境](https://huggingface.co/datasets/turling/Action-on-CoT-G1-runtime)保留了上游二进制文件和来源清单，仅供有权限的用户使用。首次下载依次读取 `HF_TOKEN`、HF 登录缓存和交互式隐藏输入。使用只读令牌即可，建议限制为该仓库。请勿把令牌写入命令、代码或日志。无访问权限的用户可以自行安装 CUDA PyTorch 后使用[原有入口](v3.md)。
- 只需能访问 GitHub、Hugging Face 和它们的文件下载域名（如 `*.hf.co`）。安装使用固定提交和 SHA-256，支持断点续传。下载约 4.17 GB，包含 CPython 3.12、PyTorch 2.8.0、CUDA 12.8 运行库、NCCL、Triton、NumPy、Pillow、Transformers 训练依赖、FFmpeg 和 FFprobe。权重和数据单独下载。
- 环境目录默认为 `DATA` 父目录下的 `.aoc-runtime`，首次安装需预留 18 GiB，并允许执行文件。可用 `AOC_ENV_DIR` 指定其他目录。完整训练建议预留约 500 GB 可用 SSD 和 192–256 GiB 主存。默认单眼原视频首次传输约 789 GB，逐批转为训练缓存。设置 `KEEP_VIDEO=1` 将额外保留原视频。
- 脚本先检查驱动，再下载环境。固定 CUDA 12.8 包要求 Linux 驱动至少 525.60.13。旧驱动使用 [CUDA 12.x 次版本兼容](https://docs.nvidia.com/deploy/cuda-compatibility/minor-version-compatibility.html)时可能无法运行新 PTX，建议使用 570.124.06 或更高版本。实际启动会在所有可见卡上做 BF16 矩阵乘法和 NCCL all-to-all、all-reduce，失败即停止，不会尝试更新驱动。
- 自检通过后运行四步 CPU 微型模型预览，再准备全量数据和 Qwen 权重，进入正式专家分片训练。重复运行会复用已安装环境和校验通过的文件。同配置、同 GPU 数量及同一 `RUN` 下有 `latest.pt` 时会续训。建议在已有 tmux 或持久终端会话中运行。

## 单独检查

| 命令 | 范围 |
| --- | --- |
| `bash scripts/g1-auto.sh env` | 安装并验证 Python、PyTorch、Transformers 和 Qwen4 导入 |
| `bash scripts/g1-auto.sh smoke` | 额外运行真实预览数据的四步 CPU 自检 |
| `bash scripts/g1-auto.sh prepare` | 下载并处理完整数据和权重，不启动训练 |
| `bash scripts/g1-auto.sh` | 驱动检查、环境安装、多卡自检、预览、完整训练 |

环境、预览和预处理模式无需 GPU。自检使用微型模型，只验证执行流程。正式训练和评测沿用 [G1 v3 的验证方法](v3.md)。
