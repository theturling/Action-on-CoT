# G1 v3 手部通道与验证

## 数据边界

v3 为 **36,183 个真机片段**恢复同步的手部反馈和控制目标。它们来自 v2 已接纳的 257 个 Unitree 源、699 份原始 Parquet，共 44,150,515 帧，按每段 `(frames - 1) / 30` 累计 408.466 小时，含训练与留出数据。这是原有真机时长的一部分。Kimodo 仿真没有可对应的手部传感器和控制目标，训练时两种手部掩码都为假。

| 布局 | 反馈 | 控制目标 | 原生维度 | 有效片段 |
|---|---|---|---|---:|
| Brainco legacy | `observation.state.hand_state` | `action.hand_cmd` | 6 × 2 | 6,234 |
| Brainco SMPL/WBT | 同上 | `action.hand` | 6 × 2 | 15,262 |
| Inspire legacy | 同上 | `action.hand_cmd` | 6 × 2 | 4,160 |
| Inspire SMPL/WBT | 同上 | `action.hand` | 6 × 2 | 8,974 |
| Dex1 legacy | 同上 | `action.hand_cmd` | 1 × 2 | 154 |
| Dex1 SMPL/WBT | 同上 | `action.hand` | 1 × 2 | 1,399 |

与身体使用相同的 30 Hz 原始时钟。构建先核对源文件 SHA-256，再核对 episode 编号、原始长度、片段起止、逐帧编号，最后对切出的 29 个身体关节复算 v2 的量化哈希。错开一帧也要通过所有检查才能被接纳。原生手部反馈与命令独立保存，禁止把未来反馈、当前命令或完整片段的统计量送入历史本体特征。

## 两级表示

**中间文件** `hands/index.jsonl` 以 `(episode, offset_frame, frames, hash)` 对齐，`hand` 记录文件、字节偏移与长度。`native_hand(blob, hand_type)` 返回两份原生 float32 序列及独立掩码，形状 `[2, frames, native_channels]`，先反馈后命令。`decode_hand` 提供 `state`、`cmd`、`state_valid` 和 `cmd_valid`，每个为 `[frames, 12]`，左 6 右 6。方向按开度统一，弯曲通道的 0 表示闭、1 表示开。拇指第二轴保留独立通道，不参与张合判定。

**训练文件** `hand_z` 由 [aoc/v3.py](../aoc/v3.py) 保存为 `[2, frames, 2, 7]` 和相同形状的有效位。每手依次为拇指弯曲、拇指第二轴、食指、中指、无名指、小指、夹爪。保留手型 ID，Dex1 只启用夹爪，其余手型只启用前六个槽。该表示是确定性、可逆的通道变换，没有训练独立的手部自编码器。取值是执行器标度，跨厂商的角度、指尖位姿、侧摆正方向和接触力仍需专门标定。

| 手型 | 原生单手取数顺序，0 起算 | 转换 | 证据和限制 |
|---|---|---|---|
| Brainco | 0, 1, 2, 3, 4, 5 | 每个通道 `1 - x` | [Unitree Brainco 控制器](https://github.com/unitreerobotics/xr_teleoperate/blob/main/teleop/robot_control/robot_hand_brainco.py#L247-L307) 将大值定义为闭，结合 legacy 的 `thumb_oc` 和 `thumb_lat` 选择拇指槽。两个拇指轴的物理标定仍未实测。 |
| Inspire | 4, 5, 3, 2, 1, 0 | 保留原值 | [Unitree Inspire 控制器](https://github.com/unitreerobotics/xr_teleoperate/blob/main/teleop/robot_control/robot_hand_inspire.py#L294-L315) 的原生四指从小指到食指，[开度定义](https://github.com/unitreerobotics/xr_teleoperate/blob/main/teleop/robot_control/robot_hand_inspire.py#L102-L114) 与 Brainco 相反。[TouchWAM §2.2 图 3c](https://arxiv.org/html/2612.09653v1#S2.SS2) 也用小指作为 Inspire 厂商索引 0 的例子。 |
| Dex1 | 0 | `x / 5.5` | [Unitree Dex1 控制器](https://github.com/unitreerobotics/xr_teleoperate/blob/main/teleop/robot_control/robot_hand_unitree.py#L290-L334) 的夹爪开度随电机位置增大。本批数据用命令上限 5.5 归一化，SDK 示例使用 5.4。中间文件只占第 0、6 槽。 |

原始 Parquet 的 Dex1 反馈观察到约 –0.142 至 5.963，保留越过命令端点的实测值。有效位按当前帧独立判定，Dex1 使用宽松范围 `[-0.5, 6]`，其他两类使用 `[0, 1]`，非有限值或未装配槽均无效。这些界限只用于数据检查。全量复读没有发现已装配槽越界或非有限值。原生文件逐位还原，模型槽用 `to_native(x, hand_type)` 逆变换，逐帧最大绝对误差为 4.77 × 10⁻⁷。逆变换不包含部署时的控制限幅或驱动适配。

## 如何排查映射

legacy 中 `left_fig6d` 和 `right_fig6d` 的名称把四指写为食指至小指，但通常直接复制 Inspire 原生 0–3。用原始反馈与命令逐帧比对这些派生列，另发现两例**同一文件内切换排列**的记录。

- [Brainco Pick Up Cushion](https://huggingface.co/datasets/unitreerobotics/G1_WBT_Brainco_Pick_Up_Cushion) 的 episode 0–57 在 `1 - x` 后又按 `[4, 5, 0, 1, 2, 3]` 排列。反馈 34,573 帧、命令 23,157 帧与该手型通常的派生列不符。部分命令四指同值，错位数低于反馈数。
- [Inspire Pick Up Clothes](https://huggingface.co/datasets/unitreerobotics/G1_WBT_Inspire_Pick_Up_Clothes) 的 episode 0–75 直接复制原始顺序，之后才按上述排列。反馈和命令各 64,713 帧与该手型通常的派生列不符。

因此统一从原生列取值，避免把派生列的变化带入训练。下表在所有通过身体筛选的片段上评估两种四指分组。先求同帧每只手四个非拇指命令的最大值减最小值，再按片段等权平均。对照组按另一种手型的布局选取四个通道。所有 **244 个六通道数据源**的 SDK 分组极差都更小，两个反例数据源分别为 0.000 对 0.505、0.024 对 0.754。逐段排查 34,630 个六通道片段，没有任何片段的 SDK 分组极差大于另一种分组。两种分组相等时，这项检验无法判别。

| 布局 | SDK 分组极差 | 另一布局极差 | 同手四指同值比例 | 单侧开合与活动臂一致 |
|---|---:|---:|---:|---:|
| Brainco legacy | 0.000 | 0.565 | 100% | 94.52%（1,094） |
| Brainco SMPL/WBT | 0.004 | 0.713 | 99.30% | 98.83%（3,665） |
| Inspire legacy | 0.010 | 0.735 | 92.08% | 99.88%（838） |
| Inspire SMPL/WBT | 0.000 | 0.725 | 100% | 99.21%（2,268） |
| Dex1 legacy | — | — | — | 无符合条件的片段 |
| Dex1 SMPL/WBT | — | — | — | 99.93%（1,366） |

同值指单手单帧极差小于 10⁻⁵。单侧开合要求一侧命令开度极差至少 0.2、另一侧小于 0.05，活动臂按 7 个关节总绝对位移较大的一侧定义。SDK 分组能区分拇指与四指，并支持 SMPL/WBT 和 legacy 采用相同的双手分块。四指联动极多，单凭这些命令无法区分四指内部倒序，双手同时翻转开度也不会改变反馈与命令的相关性。因此方向和单指次序仍依赖控制器资料，未完成逐指硬件验收。

## 反馈、延迟与退化

用四指平均或夹爪开度，在每个片段、每只手内比较 `cmd[t]` 和 `state[t + lag]`。仅纳入两条序列各自极差达到 0.1 的片段侧，再对 Pearson 相关系数等权平均。每个 lag 独立筛选，候选为 –6、–3、0、3、6、9 帧。这是时间相关性诊断，不能拿相关峰直接校准控制器延时。

| 布局 | 同帧相关 | 扫描内最高相关（帧） | 同帧同侧 MAE | 交换反馈左右 MAE |
|---|---:|---:|---:|---:|
| Brainco legacy | 0.948 | 0.981（+6） | 0.073 | 0.280 |
| Brainco SMPL/WBT | 0.921 | 0.971（+9） | 0.062 | 0.337 |
| Inspire legacy | 0.912 | 0.974（+9） | 0.042 | 0.239 |
| Inspire SMPL/WBT | 0.901 | 0.974（+9） | 0.096 | 0.306 |
| Dex1 legacy | 0.961 | 0.990（+3） | 0.049 | 0.479 |
| Dex1 SMPL/WBT | 0.927 | 0.976（+6） | 0.165 | 0.386 |

双侧完全恒定的片段有 17 个反馈片段、876 个命令片段。按单侧计，反馈恒定 1,201 例，命令恒定 10,974 例。另有 10 个片段侧的开度反馈极差小于 10⁻⁶ 而命令极差达到 0.1，可能包含阻塞或反馈异常。保留原值和独立目标，`state_static` 与 `cmd_static` 只用于中间索引审计，不进入历史输入。稳定持物、未使用另一只手与传感器失效需要进一步证据区分。

## 复现

安装项目的 `build-data` 依赖。准备 v2 的已固定原始 Parquet 目录、包含这些文件 SHA-256 的选择清单和对应的 v2 发布索引。下面的 `build/hands` 应为新目录。

```bash
python -m scripts.g1v3.hands --raw raw --lock picked.json --index release/index.jsonl --out build/hands --workers 4
python -m scripts.g1v3.hands_audit --raw raw --lock picked.json --index release/index.jsonl --root build --out comparison.json --workers 4
python -m pytest -q tests/test_v3_hands.py
```

本次 v2 索引 SHA-256 为 `b71566b555faf6a9796af689cd9f607e8771d890c5dd5dfddc0cc0b19c43eed5`。`build/hands/audit.json` 记录分组计数，`comparison.json` 记录逐源排列、相关性、派生列异常和逆变换误差。中间文件总计 152,112,446 字节，不包含索引或打包后的训练文件。
