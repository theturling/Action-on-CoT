# Action-on-CoT

面向 Unitree G1 的语言与动作联合建模实验。当前为离线研究原型，不向机器人发送命令。

## 构建数据

```bash
uv venv --python 3.12
uv pip install -e '.[build-data,dev]'
source .venv/bin/activate
python scripts/fetch_g1.py --video-shards 2
python -m aoc.windows
python -m aoc.codec
python -m aoc.video --shards 2
```

数据来自 [Unitree WBT Inspire](https://huggingface.co/datasets/unitreerobotics/G1_WBT_SMPL_Inspire_Walk_To_Table_Put_Cups_And_Rack_Plates_In_Dishwasher)。原始视频、构建出的样本和模型权重都保留在本地。
