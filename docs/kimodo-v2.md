# G1 同一姿态下的起步和站立

[第 5,000 步的测试](g1-startup.md)发现，将指令改成站定后，模型仍会向前走。这里为同一段站立历史构造两个合理的未来，让模型在**尚未发生运动分叉时**根据文字选择动作。这个小集合用于验证配对监督，不提供相机、物体交互、真机或训练后 Qwen 的性能证据。

## 实测结果

在 96 组随机初态中，89 组的前进与站立两条轨迹都通过了动力学仿真与运动筛选。另 7 组虽然走出了距离，但未检测到满足阈值的左脚摆动，整组剔除。每条轨迹从初态起跑满 200 个 20 ms 控制周期，共 178 条、712 秒。每组相同的前 0.82 秒只计一次时合计 639.02 秒。窗口重叠、改写指令和参考姿态均不增加时长。

| 通过筛选的 89 组 | 前进 | 站立 |
| --- | ---: | ---: |
| 决策后 400 ms 的平均世界坐标 X 位移 | 4.91 cm | 0.19 cm |
| 决策后 3.2 秒的平均世界坐标 X 位移 | 1.682 m | −0.004 m |
| 相对 Kimodo 参考的逐帧 29 关节 RMSE 均值 | 0.0679 rad | 0.0635 rad |

全部 89 组在第 40 帧决定动作时，本体历史及掩码完全相同。打包、还原、计算 10 个节点后，400 ms 时局部前向位移的组内差值平均为 4.70 cm。经原有 PCA 64 维编码再解码后，平均为 4.48 cm，最小 3.12 cm，89 组方向都保留。这个检查只说明目标经过压缩后仍可区分。筛选已使用前移距离，不能据此声称模型能按指令起步。

仅 42 条合格前进轨迹在首个 400 ms 的世界 X 位移超过 5 cm。对此集合优先报告首个共同观测下的配对有符号局部位移差、相对目标差的误差和站立分支误走率。自然示范中的绝对位移阈值应单列。后续各帧本体已随动作改变，不能将其差异归因于语言。按 `pair_id` 整组划分，不能把同一起始姿态拆到不同集合。

[分支统计](../results/kimodo_v2/summary.json) · [全部尝试与种子](../results/kimodo_v2/audit.json) · [编码核查](../results/kimodo_v2/codec_check.json)

## 生成与筛选

1. [生成器](../scripts/kimodo_v2/generate.py)对 G1 Amber 默认站姿随机改变屈膝、腰部和上肢角度，按足底碰撞体对齐地面，初速度置零。同一组共享初态。
2. 使用 [Kimodo-G1-RP-v1](https://huggingface.co/nvidia/Kimodo-G1-RP-v1/tree/3020ad8c419c244e0429d360163730c63c4ed011) 和[上游代码](https://github.com/nv-tlabs/kimodo/tree/e1c219c99b4b94ba48be1fb6a1cbc64ecee4c954)，每批 4 对，14 步扩散，空提示词。前进分支约束初始全身姿态和 0.45–0.68 m/s 的二维路径，站立分支持续约束全身关键帧。英文指令根据通过筛选的分支赋值，未运行文本编码器，不能将结果用作 Kimodo 语言理解的测量。
3. 每条生成 121 帧 30 Hz 姿态。首秒固定为共用姿态，随后 300 ms 平滑混合到模型轨迹。根旋转用 SLERP，平移和关节角用线性插值到 50 Hz，按关节限位裁剪。Kimodo XML、仿真 XML 和执行器配置中的 29 个关节名逐项核验。
4. [MorphMimic](https://github.com/lzyang2000/morphmimic/tree/770394b4a0cad9effbf807a6c03435d1699733d0) 在 MuJoCo 中读取实时仿真本体与接下来的 10 帧参考，逐拍闭环跟踪。尾部只在预览时重复末帧。参考前 51 帧相同，预览使实际仿真状态从第 42 帧开始分叉。帧号从 0 开始，在第 40 帧即 0.8 秒对照两种指令。
5. 两条均须完整跑完，骨盆高度 >0.55 m，向上分量 >0.75，差分关节速度绝对峰值 <18 rad/s，逐帧关节 RMSE 均值 <0.18 rad，参考关节限位修正峰值 <0.2 rad。前进要求 400 ms 位移 X >3 cm、最终 X >0.5 m、最终横移绝对值 <0.35 m，两脚各有至少一次向前摆动。站立要求 400 ms 位移 X 绝对值 <1 cm、决策后平面位移峰值 <8 cm、无此类摆动。
6. [摆动判定](../scripts/startup/feet.py)要求在离地不超过 2 mm 的两次近接触之间，脚至少前移 5 cm 且足底连续 3 帧离地至少 1 cm。它依赖碰撞体几何，不能排除滑步，也没有测量接触力。

## 数据与复现

使用已经打包的训练数据时，无需运行下述教师模型。独立生成目录中的 `index.jsonl` 每行有 `pair_id`、`branch`、`task`、`decision_frame`、`fps`、`path`、`sha256` 与筛选指标。`path` 相对该目录，使用 `np.load(path, allow_pickle=False)["q"]` 读取实际仿真轨迹。数组为 float32，形状为 201 × 36，含根部 xyz 米、四元数 wxyz 和 29 个关节角弧度。`reference_q` 仅供核查，未放入模型历史。`q[:41]` 在同组内逐字节一致，后续帧用于构造动作监督。对照时按所属划分选用对应指令模板，原始标签不能直接混入其他划分。

本次教师生成环境使用 Linux Python 3.12.3、PyTorch 2.12.1、NumPy 2.4.6、SciPy 1.18.1、MuJoCo 3.4.0、ONNX 1.24.0、ONNX Runtime 1.32.0、Transformers 5.1.0 和 PEFT 0.18.1。与 Qwen 训练环境分开。先按两个固定上游版本安装依赖，准备 [MorphMimic v0.1](https://github.com/lzyang2000/morphmimic/releases/tag/v0.1) 的 `outputs/morphmimic_policy` 和 `outputs/smoke/assets/g1_amber.xml` 含网格。将 Kimodo 快照放在 `$CHECKPOINT_DIR/Kimodo-G1-RP-v1`，包括权重、统计量和配置。以下命令从本项目根目录开始，输入绝对路径。不同硬件与库组合的数值结果可能有差异。

```bash
export AOC="$PWD" MM=/path/to/morphmimic KIMODO=/path/to/kimodo
export CHECKPOINT_DIR=/path/to/kimodo-checkpoints
export PYTHONPATH="$AOC:$KIMODO:$MM" HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES=''
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=1
root="$AOC/runs/kimodo_v2/repro"
cd "$MM"
for i in 27100 27132 27164; do
  python -m scripts.kimodo_v2.generate "$root/k$i" --first "$i" --pairs 32 --batch-pairs 4 --steps 14
done
cd "$AOC"
python -m scripts.kimodo_v2.pack --output "$root/release" "$root"/k*
python -m scripts.kimodo_v2.check_codec "$root/release" /path/to/codec.npz
```

[打包器](../scripts/kimodo_v2/pack.py)检查校验和、形状、初态和轨迹唯一性、时序、分支运动及共同历史。[编码检查](../scripts/kimodo_v2/check_codec.py)重新经过训练用的压缩、历史与 PCA 代码。发布数据只涉及生成的姿态与相关元数据，不随包分发模型、网格或原始训练数据。[NVIDIA Open Model License](https://www.nvidia.com/en-us/agreements/enterprise-software/nvidia-open-model-license/) 第 1.1 与 2.4 节区分模型衍生物和生成输出，并规定使用者对输出及其后续用途负责。

## 独立公开数据抽查

[cagataydev/kimodo-g1-longhorizon-v3](https://huggingface.co/datasets/cagataydev/kimodo-g1-longhorizon-v3) 使用另一套 ProtoMotions 跟踪器。这里只抽查 `data/chunk-000/file-000.parquet`，与上面 89 对独立。其 65 维状态前 36 维符合 xyz、wxyz、29 关节角布局，末 29 维与同名位置差分的相关系数为 0.877–0.999，逐维最高相关都落在同列，没有额外的根速度字段。数据卡所列[跟踪器配置](https://huggingface.co/cagataydev/protomotions-gtp-unitree-g1/blob/eb5e2b3da112f2f078ba98c1dd6e3da335d416e5/unified_pipeline.yaml)中的位置、速度和 PD 目标关节顺序均与 G1 Amber 一致。文件元数据未逐项命名，因此该映射仍属交叉验证的推断。不要把低层 PD 目标直接作为未来动作参考。

[抽查报告](../results/kimodo_v2/longhorizon-file-000.json)覆盖 81 条、174,319 帧、50 Hz，只有 22 个不同初态。按不重叠整秒取关节块，3,425 块中有 3,337 个不同内容。以高度 >0.45 m、向上分量 >0.5、关节速度绝对值 <18 rad/s 作探索性检查时，通过帧占 97.40%，18 条轨迹包含异常帧。此比例只适用于首文件，并非全库清洗统计。[复核脚本](../scripts/kimodo_v2/audit_longhorizon.py)通过 `python -m scripts.kimodo_v2.audit_longhorizon file-000.parquet --tracker unified_pipeline.yaml` 运行，需 PyArrow 与 PyYAML。
