# G1 数据路线与模型选型

第一阶段只覆盖 G1，先固定 Inspire 双手。要验证的能力是根据指令、当前图像和近 200 ms 自身运动，连续生成可替换的 400 ms 动作。相同画面改指令时，策略应改变目标。相同指令改物体位置时，策略应改变手腕路径。现在的两项任务不足以检验这两点。

## 已落盘的训练数据

| 原始数据 | 拿来做什么 | 首个状态分片 | 前两个头部左目分片 |
|---|---|---:|---:|
| [Unitree 杯子与洗碗机](https://huggingface.co/datasets/unitreerobotics/G1_WBT_SMPL_Inspire_Walk_To_Table_Put_Cups_And_Rack_Plates_In_Dishwasher/tree/e93531d21480a5fc9f58e380e4a5bb22610ddd64) | 接近、取杯、转身、放入、关门 | 106 条 | 22 条 · 4,530 窗口 |
| [Unitree 抽屉取盒](https://huggingface.co/datasets/unitreerobotics/G1_WBT_SMPL_Inspire_Box_From_Drawer_To_Coffee_Table/tree/a4ac904ab006a185fa57a3bd318a8ec3ea46ebf1) | 开抽屉、取出盒子、关抽屉、搬到茶几 | 67 条 | 18 条 · 3,206 窗口 |

两个源均为 LeRobot v3 格式、G1 Inspire、30 Hz，卡片标注 Apache-2.0。数据集名称可能比实际任务描述更宽。代码以 episode 的 tasks 为准。第二组要求开抽屉，**没有开盒盖的独立成功标签**。没有为每帧生成理由、进度或宣称成功的语言。

- [源文件清单](../configs/sources.json) 固定两个提交和 14 个文件的 SHA-256。下载时对 LFS 与普通 Git 文件分别比对 SHA-256 和 Git blob ID。原始文件、视频、衍生训练样本和权重均由本地保存。
- [窗口构建](../aoc/windows.py) 验证 episode、全局行号、帧号、时间戳、视频时间段、四元数与数值有效性。先在每个源内按完整 episode 序号尾数 0–7、8、9 切分，再给第二个源的 episode 加一百万的命名空间。分片内没有跨 episode 的重叠窗口。没有操作员、录制日或场景级独立性的保证。
- [视频配对](../aoc/video.py) 以起点 PTS 加 episode 内帧号找帧。原始 640 × 480 左眼图像缩到 128 × 96。实际匹配 7,736 个决策时刻，容器 PTS 相对元数据的最大差为 0。数据中没有全链路的曝光、传输和推理就绪时钟，离线对齐不能证明传感器间无时延。外视角接口可选，数据中未接入。
- [本体编码](../aoc/proprio.py) 用 10 个右闭 20 ms 槽，覆盖 (t−200 ms, t]。单个窗口只有 6 个有效的 30 Hz 读数。每个读数含 29 关节、29 后向差分速度、3 个置为缺失的陀螺槽、由根姿态估计的 3 个重力方向分量及 12 个手部实测值。速度与重力标记为估计量。训练分割统计量、有效位、估计位和读数年龄都进入编码器。三个注意力汇聚向量加最近读数共四个向量。在线采样还检查 ready 时间。
- [动作标注](../aoc/windows.py) 每 6 个原始帧开一个窗口。从 t+20 ms 到 t+400 ms 每 20 ms 取一拍。根平移在 t 的航向系中，根姿态用展开的 roll、pitch、yaw 差，29 个关节用相对 t 的角差，身体线性插值。手部为最近已下发的 12 个 Inspire 绝对命令，零阶保持。单位用 m、rad、手部原尺度。欧拉角只用于当前短步幅基线，翻滚或接近奇异位置时应换局部 SO(3) 表征。
- **标签强度分开处理。** 身体来自实际运动的事后轨迹，带有跟踪延迟和环境作用，属于参考轨迹的代理监督。手部来自原生命令。SMPL 24×3 和腕部 6 维参考尚未混作训练目标。腕部六路参考与 29 个关节中相关性最高的 0 基索引在两个源均为 19、20、21、26、27、28。全身序、零位和实体标定还需要源端关节表验证。
- 本地训练包为 `data/mix/sft.npz`，本次 SHA-256 为 `c22900be3cbf6e6aa76fb0f2024c26574c0e71b93a78d8a395ae3bf9b3eb5599`。保存 34/3/3 条视频轨迹，分别有 6,423/652/661 个窗口。图像缺失的 133 条轨迹仅参与其所属分割的动作与本体统计。没有把未观测的未来轨迹编码后当作先前发出的动作喂给模型。

| 样本字段 | 单条形状 | 用途 |
|---|---|---|
| task, rgb | 文本，96 × 128 × 3 | 当前指令、第一视角 |
| prior, lag | 10 × 76，10 × 1 | 历史读数，秒为单位的年龄。掩码依据固定采样规律恢复 |
| target | 20 × 47 | 身体 35 维与手部 12 维，离线标签 |
| continuous, ids | 64，16 | 训练集 PCA 坐标与产品量化编号 |
| anchor | 35 | 解码时把相对运动还原到观测时刻坐标系，仅供执行与评测 |
| source, ep, frame, rows, split | 标量 | 来源、整条分割、对齐和回查 |
| mean, std | 各 76，整包共享 | 训练集统计量 |

## 模型、仓库和可迁移部分

| 组件 | 采用方式 | 本次状态 |
|---|---|---|
| [Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B/tree/c93e56b88723044caa5fb44d752795e41f7a0cc8) · [Transformers](https://github.com/huggingface/transformers) | 使用官方 tokenizer-compat、对话模板、原生 ViT、含 PLE 的语言模型和同一序列的事件头。给本体与回写槽保留真实 token ID，只替换对应嵌入，避开 PLE 对任意浮点向量反查词表 | 实测缩小配置。完整权重加载入口为单设备冻结主干，尚未验证。多卡分片、LoRA 和长缓存都未接入 |
| [Kimodo 代码](https://github.com/nv-tlabs/kimodo) · [G1-RP 权重](https://huggingface.co/nvidia/Kimodo-G1-RP-v1/tree/3020ad8c419c244e0429d360163730c63c4ed011) | 文本、路径或末端约束生成身体候选。30 fps、G1Skeleton34。按骨架和关节名做 FK、重采样、限位、足滑筛选及跟踪回放。只有回放后的实际状态可作本体输入 | 已查配置与模型卡。未生成训练数据。权重按 NVIDIA Open Model License 管理，RP 训练原料含专有数据 |
| [TouchWAM 代码](https://github.com/PhanesAI/TouchWAM) · [预训练权重](https://huggingface.co/PHANES-AI/TouchWAM-Pretrain/tree/d6babf91cfae456463684ef39a6e1cf74423ce7d) | 教师离线挑选接触片段、产生腕手候选与纠错示范。先恢复腕姿到真实基座坐标，统一左右手、转轴和手型。物体接触要有独立证据 | 已查模型元信息及两份 G1 数据索引。未运行教师，未把未来视频、未来视觉特征或物体状态加入主体损失 |
| [MorphMimic](https://github.com/lzyang2000/morphmimic/tree/770394b4a0cad9effbf807a6c03435d1699733d0) | 冻结 g1_amber，逐拍用真实或仿真锚姿态、10 帧参考和 10 帧本体历史构造跟踪输入。动作码先还原为参考轨迹。追踪器内的 tanh 变量不等于本项目动作码 | 已在 MuJoCo 用官方 ONNX 做已知轨迹与小模型输出回放。仅覆盖身体。未控制灵巧手 |
| [LeRobot](https://github.com/huggingface/lerobot) · [MuJoCo](https://github.com/google-deepmind/mujoco) | LeRobot 规范用于视频和状态索引。首版直接用 PyArrow 和 PyAV 读取固定切片。MuJoCo 用于低层动力学与几何检测 | 两条路径实际运行。没有把所有相机视角重复计为新轨迹 |

### 优先扩哪批数据

1. **补足视觉与语言必须改变动作的样本。** 在同手型 WBT 中先审计 [放苹果入盒](https://huggingface.co/datasets/unitreerobotics/G1_WBT_SMPL_Inspire_Put_Apple_In_Box) 和 [把青苹果放进盒子](https://huggingface.co/datasets/unitreerobotics/G1_WBT_SMPL_Inspire_Place_The_Green_Apples_Into_The_Box)。按任务名称、相邻片段、图像和关节轨迹去近重复。预留同初始姿态、不同目标和改口分支。对开盒盖应补采或搭建具有真实铰链与接触的仿真。验收分别看拿稳、打开、保持和松手，不用关节误差替代。
2. **补腕手与接触监督。** [TouchWAM-HumanoidEveryday](https://huggingface.co/datasets/PHANES-AI/TouchWAM-HumanoidEveryday/blob/18459b4cdfbac7fb5f459df2403a214ac91695ce/annotations/SNAPSHOT.json) 只取 G1 子集。已验证 4,036 条、16.3442 小时。[TouchWAM-Dex3](https://huggingface.co/datasets/PHANES-AI/TouchWAM-Dex3) 的策展索引有 300 条、2.5364 小时，完整转换集有 301 条。两者默认都是 video_action，末端增量为 eef_base_delta，基准为块起点，旋转左乘。另查原始触觉有效性、时钟、单位与标定。不可把缺失触觉当零力，也不可把 Dex3 手指槽直接写入 Inspire。见[本次索引审计](../results/touchwam_index.json)。
3. **补真实失误与恢复。** [G1 Dex3 Trash](https://huggingface.co/datasets/mncai/G1_Dex3_Trash_LocoManipulation) 有 118 条、50 Hz，其中 81–117 含故意抓空再恢复。标出失败边界，失败动作只供负例和上下文，重新接近与恢复动作才作正例。上游运控不同，重新构造参考并用 MM 复核。默认不跨手型混用手指损失。
4. **补身体动作覆盖。** [BONES-SEED](https://huggingface.co/datasets/bones-studio/seed) 提供带描述的 G1 和 SOMA 动作，可与 Kimodo 候选分组做纯动作预训练。先核对数据条款、G1 版本和同源重复。无真实相机、本体或接触的片段只做动作表示训练，或通过重放产生有明确仿真标记的配对样本。
5. **保留独立评测。** [G1-Factory-Benchmark](https://huggingface.co/datasets/nvidia/G1-Factory-Benchmark) 可用于检查工厂任务、相机及上肢规格。先分离评测资产与可训练演示，按物体、场景和任务族留出。不把公开评测轨迹同时用于示范和评测。

每条新数据写入来源提交、原始 episode、传感器时间、身体与手型定义、坐标变换、动作来源和有效位。先在同等真实样本和计算预算下比较真实数据单独训练、加 Kimodo、加 TouchWAM、两者都加四组。只有留出场景的任务结果和安全指标通过才提高合成比例。训练与部署均可让 Qwen 只接触语言、图像和本体。
