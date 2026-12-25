# LyricSync — 轻量级高精度流式逐字歌词自动对齐方案

> **目标场景**：输入**原始带伴奏音频流** + **无时间戳纯文本歌词**，**无需预先分离人声**，在**低性能平台（纯 CPU / 低内存 / 无独立 GPU）**上以**流式实时（Streaming / Real-time）**方式高精度输出逐字时间戳，同时严格控制模型体积（10~20 MB 级别）并解决训练集时间戳不准确的问题。

---

## 一、 总体架构选型

采用**“离线重型清洗与蒸馏 + 在线低延迟流式推理”**的两阶段架构：

- **离线训练端**：仅在训练准备阶段使用大模型 + 人声分离对含噪数据进行清洗、去伴奏对齐，生成干净的帧级监督信号。
- **在线推理端**：**彻底移除人声分离模块**，仅部署一个经过知识蒸馏的**因果/流式轻量声学模型** + **在线前向强制对齐解码器**。直接读取带伴奏原曲音频流，边输入边实时输出逐字时间戳。

---

## 二、 流式推理端模型设计（目标：10~20 MB）

### 1. 流式声学前端（0 神经网络算力）
- **增量音频预处理**：通过环形缓冲区（Ring Buffer）将输入音频流实时重采样为 **16kHz 单声道**。
  - *可选增强*：同步计算一路中置声道增强/带通滤波（`300Hz ~ 3.4kHz`）以突出人声，与原声道拼接为双通道输入。
- **增量声学特征**：保留帧重叠采样，实时提取 **80 维 Log-Mel 频谱**（帧长 `25ms`，帧移 `10ms`）。
- **因果下采样**：通过 2 层因果（Causal）步长为 2 的卷积层下采样，将输出时间分辨率降为 **20ms / 帧**，兼顾时间精度与 2 倍推理提速。

### 2. 流式主干网络（Streaming Backbone）：`Causal/Chunked Conformer` 或 `单向 DFSMN`
- **流式机制**：
  - 将普通双向注意力替换为 **Chunk-based Causal Attention**（或单向/有限前瞻的 `DFSMN`），卷积模块使用 **因果深度可分离卷积（Causal Depthwise Separable Conv）**。
  - 推理切片（Chunk Size）设为 **`160ms ~ 320ms`**（8~16 帧），右侧前瞻（Lookahead）限制在 **`0 ~ 2 帧`（`0 ~ 40ms`）**。
  - 通过 **KV Cache / Conv Cache** 跨 Chunk 传递历史上下文，避免重复计算。
- **网络规模**：4~6 层，隐藏维度 `192` 或 `256`，参数量 **`8M ~ 15M`**。
- **选型理由**：因果卷积对辅音与起音边界极其敏感，缓存的历史注意力/记忆状态能够抵抗伴奏干扰，且状态化的 Chunk 推理对纯 CPU 极其友好。

### 3. 输出头与在线强制对齐解码（Online CTC Forced Alignment）
- **音素级词表（CTC Head）**：
  - 中文统一转为**拼音（声母 + 韵母）**，英文转为 **ARPAbet 音素**。
  - 总词表规模控制在约 **100 个 Token** 以内，远小于汉字词表，小模型收敛快且天然抗生僻字。
- **在线前向强制对齐（替代全局 Viterbi 回溯）**：
  - 传统全局 Viterbi 需等整首歌算完后从后往前做回溯，无法实时输出。
  - 改为**帧同步在线强制对齐状态机（Frame-synchronous CTC Alignment）**：基于已知歌词音素序列，实时维护当前歌词游标与局部前向路径概率（Token Passing / 局部束搜索）。
  - 检测到当前字起音（Start）即触发流式事件，字尾（End）在有限微延迟窗口（`200ms ~ 500ms` 局部回溯/前瞻）内锁定输出，**不会出现识别错别字**，且单步计算耗时在毫秒级。

---

## 三、 训练与含噪数据清洗流水线

针对“训练样本时间戳不准确”、“原曲伴奏干扰”及“流式模型丢失未来上下文”的问题，训练分为以下 3 步（使用本地 GPU 或租用单卡 **RTX 4090** 约 **1 ~ 3 天**即可完成）：

### Step 1：构建干净验证集
- 准备 **100 ~ 300 小时**（约 1,500 ~ 4,500 首）带歌词音频用于训练。
- **必须手动精标 30 ~ 50 首歌**（覆盖慢歌、快歌、重鼓点等曲风）作为绝对干净的验证集（Dev Set），用于 Early Stopping 和流式真实精度评估，防止模型过拟合训练集的脏标签。

### Step 2：离线教师模型清洗脏数据（仅训练阶段使用）
1. **干声提取**：使用开源人声分离模型（如 **Demucs**）提取训练集的人声干声。
2. **微调教师模型**：基于非流式预训练模型 **Wav2Vec2-base（~95M）** 在干声上做 CTC 微调（按大致句级边界切片，利用双向全局上下文获得高精度边界）。
3. **置信度过滤与重标**：用教师模型反跑全量训练集，剔除对齐置信度最低的 **15% ~ 25% 脏样本**，并用教师模型在干声上输出干净的**帧级后验概率**和**伪标签**。

### Step 3：抗伴奏流式知识蒸馏训练学生模型
- **学生模型输入**：**原始带伴奏音频**（训练时随机混合伴奏、调整信噪比 SNR `0dB ~ 15dB` 做数据增强），并使用与在线推理一致的 **Chunk Causal Mask** 进行流式前向训练。
- **联合监督信号**：
  - `清洗后的 CTC Loss`
  - `KL 散度蒸馏 Loss`：强迫**流式学生模型**看“带伴奏原曲”输出的概率分布，去逼近**非流式教师模型**看“纯干声”输出的概率分布（可配合动态 Chunk 尺寸增强鲁棒性）。
- **收益**：学生模型在推理端**无需人声分离**，即可学会忽略背景音乐，并在仅依赖历史与极短前瞻上下文的情况下继承教师模型的高精度时间边界。

---

## 四、 低性能平台流式推理优化与后处理

### 1. 恒定内存与实时速度优化
- **有状态 Chunk 推理**：取消 20~30 秒长分块，每次仅处理 `160ms ~ 320ms` 音频并更新 Cache，运行时内存峰值可进一步压低至 **80 MB ~ 150 MB**。
- **ONNX Runtime + INT8 量化**：导出包含 `state_in / state_out` 的流式 ONNX 模型并做 INT8 量化，体积压缩至 **10 MB ~ 20 MB**，配置 `intra_op_num_threads` 确保单 Chunk 计算远快于 Chunk 时长（RTF < 0.1）。

### 2. 流式后处理规则（低成本提升体感精度）
- **推理前文本规范化**：统一处理繁简转换、数字转汉字（如 `100` → `一百`）、剔除标点符号及 `男：` / `合：` 等非演唱标注，并预编译为音素状态序列。
- **在线尾音平滑延展**：结合当前帧及极短前瞻窗口的人声频段能量包络，在字尾能量仍高于阈值且未进入下一字起音时适当延展结束时间，无需等待全局静音。
- **系统偏移校准**：在干净验证集上统计流式前瞻与模型固有的均值延迟（通常存在 `20 ~ 40 ms` 固定延迟），推理输出统一做常量偏移补偿。

---

## 五、 最终预期性能指标（流式模式）

| 评估维度 | 预期表现 |
| :--- | :--- |
| **模型文件体积** | **10 MB ~ 20 MB**（INT8 量化流式 ONNX） |
| **运行时内存占用** | **80 MB ~ 150 MB**（纯 CPU，恒定状态内存，无 GPU 依赖） |
| **端到端流式延迟** | **200 ms ~ 500 ms**（Chunk 时长 + 极短局部对齐回溯窗口） |
| **实时率（RTF）** | **< 0.1**（纯 CPU 单核/双核即可跑满实时流） |
| **对齐精度** | 平均绝对误差（MAE）**80 ~ 120 ms**；**200 ms 误差内准确率 80% ~ 85%+** |

---

## 六、 当前数据与工程 TODO

- [x] **验证数据集就绪**：拉取并整理 `jamendolyrics/jam-alt`（79 首带伴奏多曲风歌曲，4.72 小时），生成 `data/manifests/jam_alt.jsonl` 与 101 Token 音素词表 `data/manifests/vocab.json`。
- [ ] **拉取中文主训练集 `M4Singer`**：通过 `scripts/download_open_datasets.py --dataset m4singer` 拉取 `umoubuton/m4singer`（约 9.5 GB，700 首中文流行歌曲，含人工音素/字级标注），并与伴奏混合做 SNR 0~15dB 增强后并入正式训练。
- [ ] **离线教师清洗全量数据**：接入 Demucs + `Wav2Vec2-base` 对大规模训练集做干声对齐与置信度过滤。
- [ ] **全量抗伴奏流式蒸馏训练与校准**：在中文 + 英文全量数据上完成蒸馏训练，并在精标 Dev Set 上做系统偏移校准与精度评测。

---

## 七、 环境要求与快速开始

### 1. 硬件与系统要求
- **Python 版本**：`Python 3.11`（推荐 `3.11.x`）
- **操作系统**：Windows 10/11、Linux 或 macOS
- **训练阶段**：NVIDIA GPU（建议显存 ≥ 8 GB，如 RTX 4060 / T4 / L4 / 4090，支持 CUDA 12.x）
- **推理阶段**：纯 CPU 即可实时运行（双核 CPU、`150 MB` 左右可用内存）

### 2. 核心依赖说明（见 `requirements.txt` / `pyproject.toml`）
- **深度学习与导出**：`torch`、`torchaudio`、`onnx`、`onnxruntime`、`onnxscript`
- **教师模型与干声清洗（仅训练阶段）**：`transformers`、`datasets`、`accelerate`、`demucs`
- **音频特征处理**：`librosa`、`soundfile`、`scipy`、`numpy`
- **文本规范化与音素转换**：`pypinyin`、`g2p-en`、`cn2an`、`opencc-python-reimplemented`
- **训练工具**：`tensorboard`、`tqdm`、`pyyaml`

### 3. 安装环境
```bash
# 1. 创建并激活 Python 3.11 虚拟环境
python -m venv .venv
# Windows PowerShell:
.\.venv\Scripts\Activate.ps1
# Linux/macOS:
# source .venv/bin/activate

# 2. 安装 PyTorch（训练需 CUDA 版；仅 CPU 推理可直接安装 CPU 版）
pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu126

# 3. 安装其余依赖
pip install -r requirements.txt
```

### 4. 数据准备与全链路验证
```bash
# 1. 拉取并整理开源验证数据集 jamendolyrics/jam-alt（约 392 MB）
python scripts/download_open_datasets.py --dataset jam-alt --endpoint https://huggingface.co
python scripts/import_jam_alt.py

# （可选）拉取中文主训练集 M4Singer（约 9.5 GB）
# python scripts/download_open_datasets.py --dataset m4singer --endpoint https://huggingface.co

# 2. 运行 GPU 训练连通性 + 流式 ONNX/INT8 导出 + 纯 CPU 流式对齐验证
python scripts/train_verify.py
```

---

## 八、 开源协议

本项目代码基于 [MIT License](LICENSE) 开源。若使用外部公开数据集（如 `jam-alt`、`M4Singer` 等），请遵守各数据集自身附带的许可协议（如 CC BY / CC BY-NC / CC BY-ND 等）。
