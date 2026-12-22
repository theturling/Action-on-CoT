# 给已有真机轨迹补齐第一视角图像

发布包可直接训练。只有需要更多相机监督时才运行 [expand_rgb](../scripts/g1v2/expand_rgb.py)。它给已有动作片段增加左目图像，保留同一条指令、本体、动作、切分及行顺序，**总轨迹时长不变**。仿真和没有相机索引的记录保持无图。

## 先估算流量，再试两个分片

在仓库根目录执行。已有 `data/g1` 和 `.aoc-env` 时跳过第一行。下载只用系统 curl 访问 Hugging Face 和它的文件分发域名，解码使用本机 ffmpeg、ffprobe，需要支持 AV1 及 `-fps_mode passthrough`。若服务器没有相应程序，可直接用基础版训练。补图不需要重新下载教师模型、安装 PyAV、PyArrow 或从 PyPI 安装任何包。

```bash
bash scripts/g1-8x4090.sh smoke
py=.aoc-env/bin/python
"$py" -m scripts.g1v2.expand_rgb --data data/g1 --out data/g1-full --plan
"$py" -m scripts.g1v2.expand_rgb --data data/g1 --out data/g1-pilot --limit 2 --workers 2
```

- `--plan` 只读本地索引。`source_bytes` 为所选 MP4 总字节数，未扣除中断前完成的部分。`additional_hours` 为预计增加视觉覆盖的轨迹时长，`additional_frames` 为待编码的 5 Hz 图像数。两者都要等校验完成才算实际覆盖。
- `--limit 2` 按仓库和文件名排序，补前两个缺图的源 MP4。输出含完整原始语料，便于检查训练兼容性。试跑不代表任务分布，全量构建使用另一个新目录。
- 全量左目候选源共 817.72 GB，实际流量按计划输出估算。无需同时存下全部 MP4。另需原版数据的一份独立副本、新 JPEG、每个工作线程的临时 MP4 和少量日志。可用试跑的 `du -sh data/g1-pilot/rgb-extra` 与试跑的新增帧数估算 JPEG 空间，给不同场景压缩率留余量。

## 全量构建与独立训练

```bash
.aoc-env/bin/python -m scripts.g1v2.expand_rgb --data data/g1 --out data/g1-full --workers 3
OPENBLAS_NUM_THREADS=1 .aoc-env/bin/python -m scripts.g1v2.audit data/g1-full --out qa-full.json --workers 4
DATA=data/g1-full RUN=runs/v2-full bash scripts/g1-8x4090.sh train
```

若已保存上游 MP4，给第一条命令附加 `--local /path/to/raw`。它只读 `/path/to/raw/<source>/videos/observation.images.head_stereo_left/chunk-000/file-000.mp4` 这类路径，文件缺失或哈希不符时退出，不回退到网络。

下载或解码失败可用**原命令重跑**。中间结果在输出目录同级的 `.g1-full.partial`。同一批次绑定原路径、索引、源清单、PCA、统计量、编码版本及分片限制。重跑时检查已完成 JPEG 分片的长度、行映射和 SHA-256，未完成 MP4 支持续传。所有分片完成才会出现 `data/g1-full`，已存在的目标目录受到保护。不要把中间目录交给训练程序。

增强包保留原包文件，更新 `index.jsonl`，不复制原版 `RELEASE.json` 和本机 Git、下载缓存目录。原版 `vision.lock.json`、`audit.json` 仍描述原始发布内容。新增 `expansion.json` 记录实际覆盖、基础文件哈希和新索引哈希。用上面的 `qa-full.json` 查看增强后的实际可用帧与标签数量。保留 `data/g1` 供启动脚本核验原包与加载适配器。

**更换数据版本时使用新的 RUN。** 索引纳入新增 JPEG 分片的内容哈希，训练续跑会校验索引。比较两版时要注意 [采样器](../aoc/v2.py) 对不存在的桶会重新归一化。若真机片段都已有图，普通更新中 RGB 与仿真的抽样概率约为 69.2% 和 30.8%，原本的无图真机桶消失。RGB 起点按 5 Hz 取样，原无图起点可用 10 Hz。要测视觉的净贡献，应固定同一批片段、决策帧、指令与本体，只干预图像，参见[首个动作验证](8gpu.md)。

## 对齐与验证

每个源文件只用 `sources.lock.json` 指定的 Unitree 仓库、提交、路径、大小和 SHA-256。索引的 `camera=[path,start]` 中，`start` 已包含质量筛选裁掉的开头。源时钟固定为 30 Hz，第一个可见帧为 `start + 6`，之后每 6 帧取一次，严格小于 `start + frames`。脚本核对 640×480、帧率、总帧数、包时间戳和解码后所选画面的 PTS。缺帧、重复、越界、时间偏移都会中止。每帧缩至 128×96，用 Pillow 写入 JPEG，质量 85。片段内的小端 uint32 偏移表与 [aoc.v2.images](../aoc/v2.py) 兼容。预置图像沿用其原始压缩，编码器或平台不同允许出现数值差异。

本机用 [Dishwasher 的首个左目 MP4](https://huggingface.co/datasets/unitreerobotics/G1_WBT_SMPL_Inspire_Walk_To_Table_Put_Cups_And_Rack_Plates_In_Dishwasher/blob/e93531d21480a5fc9f58e380e4a5bb22610ddd64/videos/observation.images.head_stereo_left/chunk-000/file-000.mp4) 和对应真实 Parquet 验证了 11 段、13,950 帧本体、4,567 条动作标签、2,319 张图像，训练读取每条样本的 4 帧 RGB。另取 3 段含非整齐起点的 628 张图像，逐帧和独立 PyAV 同 PTS 解码结果比较，RGB 平均绝对差为 3.48/255。该测试只覆盖一个真实 MP4，未实际拉取全部视频。离线测试见 [test_expand_rgb.py](../tests/test_expand_rgb.py)。
