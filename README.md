# RTC-SDD — Tianyan

面向真实通信含噪条件的语音深度伪造检测核心实现。主线为 **w2v-BERT 2.0 + q/v LoRA + AASIST**，结合噪声监督权重、真实非语音噪声／实测 RIR、跨轮次全句覆盖采样和首尾两窗推理。另保留 LFCC／LPCC 双门控支路，作为探索版本。

这是从研究工作区整理出的代码版本。模型计算、增强、损失、采样和选模逻辑来自实际训练实现；命令行入口移除了历史实验目录依赖。**整理后的入口经过 CPU 回归与既有最佳权重兼容性检查，尚未重新完成一次全量训练。** 下列成绩来自原始研究运行，不能视作本仓库重新训练得到的结果。

## 代码结构

| 路径 | 内容 |
|---|---|
| `src/rtc_sdd/backbone.py`, `lora.py`, `model.py` | 固定通用预训练前端、LoRA、官方 AASIST 初始化及训练更新 |
| `src/rtc_sdd/cepstral.py`, `dual_model.py` | 同波形、同帧网格的 LFCC／LPCC 残差融合 |
| `src/rtc_sdd/signal.py`, `augmentation.py` | 弱混合、混响、加噪、WebRTC NS／AGC、Opus、素材分层采样 |
| `src/rtc_sdd/sampling.py`, `data.py` | 完整音频增强、跨轮次覆盖式裁窗、逻辑批次 |
| `src/rtc_sdd/objective.py` | 类别／含噪权重及固定总体归一化 |
| `src/rtc_sdd/split.py`, `inputs.py`, `protocol.py` | 配对隔离、只读白名单及固定含噪验证 |
| `src/rtc_sdd/checkpoint.py`, `runtime.py` | 可变参数检查点、Adam／RNG 恢复、持久训练及正常完成复评 |
| `src/rtc_sdd/averaging.py` | 同训练轨迹的可变参数插值，保护 BN／整数缓冲 |
| `src/rtc_sdd/windows.py`, `inference.py`, `infer.py` | 固定前缀／首尾／首中尾与逐句评分 |
| `configs/` | 主线超参数与双支路探索配置 |
| `tests/` | CPU 回归检查，全部使用合成输入 |
| `baseline/` | 官方源码子模块，固定提交，保持原文件不变 |

## 方案与关键约定

- 输入为 16 kHz 单声道音频。标签 `spoof=0`、`bonafide=1`，输出分数为 `P(spoof)`；`score >= 0.5` 判为伪造。阈值固定 0.5。
- 通用前端固定为 `facebook/w2v-bert-2.0` 的指定 revision。80 维 mel 经官方提取器堆叠为 160 维，编码器输出 1024 维。只训练 24 层注意力 q/v 的 LoRA（rank 8、alpha 16，共 786,432 个参数），其余底座权重冻结。
- 后端沿用官方 AASIST。前两轮仅训练后端；之后训练 LoRA 与后端并冻结 BatchNorm 统计量。使用 BF16 训练，FP32 验证。
- 对完整源音频先做 RawBoost，再做额外通信增强，最后选择 64,600 点（4.0375 秒）视图。长音频跨轮次遍历覆盖网格，包含起点和尾部；短音频沿用重复填充。原始音频文件不裁剪、不改写。
- 额外通信增强仅对离线视图启用：扩展素材路线概率 0.35、旧覆盖路线概率 0.2625，其余旁路。扩展路线保留 50% 新／旧噪声、50% 实测／合成 RIR 的采样平衡。
- 增强顺序为：同标签同语言弱混合 → 可选 RIR → 5–25 dB 加噪 → 增益 0.5 后 WebRTC 处理 → 幅度约束 → 可选 Opus。弱混合、混响及编解码概率均为 0.5；WebRTC 模式从旁路、NS、AGC、NS+AGC 中均匀选取；Opus 比特率为 16／24／32／48 kbps。
- CE 类别权重为 `[0.1, 0.9]`；实际执行额外通信增强的样本再乘 1.5，按固定训练总体联合先验归一化。在线原有通信条件及 RawBoost 本身不会自动设置额外增强标记。
- 推理对同一完整波形取唯一的首尾窗口，平均 **概率**。短音频只投一票。首尾两窗不能保证覆盖长音频中间的全部信息。
- 主选模指标为本地原八条件合并含噪 Macro-F1；常规／综合保护线单独记录。真实素材验证在正常完成后进行，按房间权重合并混淆矩阵，而非平均各条件 F1。

LFCC／LPCC 使用独立的零初始化门控，与前端读取同一增强波形；此方向尚未超过主线总体结果，不能默认视为性能提升。

## 已记录的研究结果

单位为 %，固定 0.5、FP32、首尾两窗。单次研究运行，不是多种子结论。

| 验证来源 | 常规 Macro-F1 | 含噪 Macro-F1 | 综合指标 |
|---|---:|---:|---:|
| 本地固定 Val，主线所选第 34 轮 | 99.3388 | 89.5698 | 92.5005 |
| 官方 Final 已完成提交 | 97.6180 | 92.2734 | 93.8768 |

本地两类 5 dB 困难条件：混响加噪 83.5549%，完整混响通信链 75.1762%。留出真实素材含噪 93.3465%，对应两类 5 dB 为 88.7305%／86.2136%。本地真实素材协议已用于开发，不能称为独立隐藏测试集。

原始主线第 46 轮正常早停，验证选择第 34 轮。上述性能来自前端、监督和数据利用等联合改动，尚无完整消融支持将收益单独归因某一个模块。

另有 0.90×第 34 轮＋0.10×第 46 轮的单模型参数平均候选，本地含噪 89.6350%，比原模型高 0.0652 个百分点；差值重采样区间包含零，尚未证明稳定收益，且未提交官方平台。`averaging.interpolate()` 保留这项后处理计算；调用前必须验证两个检查点属于同一底座和训练轨迹。

## 安装

建议 Linux、Python 3.10；原训练环境为 PyTorch 2.5.1、RTX 4090 24 GB。

```bash
git clone --recurse-submodules https://github.com/Gostyan/rtc-ssd-tianyan.git
cd rtc-ssd-tianyan
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
# 按本机驱动安装匹配的 CUDA PyTorch；以下仅为已使用的版本示例。
python -m pip install torch==2.5.1 torchaudio==2.5.1 --index-url https://download.pytorch.org/whl/cu124
python -m pip install -e .
python -m unittest discover -s tests -v
```

若已有目录，执行 `git submodule update --init baseline`。官方子模块提交固定为 `bb68fcb57672439180b791c43f4496e924efc3c1`。AASIST 通过独立命名空间加载，跳过未使用的 fairseq import，并注入 w2v-BERT；后端源码及磁盘文件保持原样，此路线无需安装 fairseq。

显式下载通用底座（约 2.3 GB；不会在 import 或训练构造时自动下载）：

```bash
python scripts/download_backbone.py --output-dir pretrained/w2v-bert-2.0
```

底座 revision、文件 SHA256 在 `src/rtc_sdd/assets/source_record.json` 中校验。未提供训练好的检测器权重。

## 数据、素材与配置

从官方渠道取得具有使用权限的 RTCFake Train／Dev，放在 `data/RTCFake/data`。开发过程只使用这两部分。

```bash
python scripts/prepare_split.py \
  --data-root data/RTCFake/data \
  --output-dir artifacts/splits/train_val_v1
```

划分以已登记的离线／在线配对为单位，从原 Dev 的完整配对中按语言与标签分层留出 20%；原 Train、其余 Dev 和离线孤立样本进入拟合分区。留出配对两端同时隔离。这个划分下，原完整 Dev 已部分参与训练，不能作为独立验证集使用。身份隔离限于已登记配对，无法保证说话人或更早的共同源录音隔离。

复制配置后填写数据路径、素材清单及校验值。素材音频、素材逐条清单、数据标签和历史运行契约均不在仓库中。清单格式、准备方式和迁移注意事项见 [数据与素材说明](doc/data_and_materials.md)。现有研究环境可复用已冻结的清单和验证协议；新部署需要自行准备并校验这些输入，配置中的 `REPLACE_WITH_...` 必须替换。

## 训练与恢复

以下是使用方式说明，本次代码整理未启动新实验。每次运行使用独立输出目录。

```bash
# 先核对资源、拟合分区、素材和验证协议，不加载模型或训练。
python -m rtc_sdd.runtime --config configs/w2vbert_lora_aasist.yaml --check

# 持久启动；脚本会打印该目录的绝对日志／状态／GPU 监控命令。
bash scripts/launch_train.sh configs/w2vbert_lora_aasist.yaml

# 使用同一配置、同一代码和输入恢复。
bash scripts/launch_train.sh configs/w2vbert_lora_aasist.yaml --resume
```

中断时在更新边界保存；保留异常日志、模型／Adam／Python／NumPy／Torch／CUDA RNG 状态。每轮执行固定 Val；正常早停或达到最大轮数后，对所选最佳模型追加真实素材复评。异常退出时不执行正常完成评估，不自动提交平台。

此版本的训练恢复格式为 `rtc_sdd.core_release.v1`。旧研究运行的恢复文件仍需原冻结入口；旧最佳模型的可变参数权重可用于本版本推理。配置、源码或清单身份变化会阻止恢复，不能用修改 `max_epochs` 的方式绕过恢复检查。

## 推理

```bash
python -m rtc_sdd.infer \
  --config configs/w2vbert_lora_aasist.yaml \
  --checkpoint artifacts/models/best_model.pth \
  --protocol artifacts/inference/audio_keys.txt \
  --audio-root data/RTCFake/data/wav \
  --strategy first_last \
  --output artifacts/inference/scores.txt
```

协议须为每行一个相对音频路径，输出为 `audio_key P(spoof)`。只在显式推理命令中读取指定协议；训练与验证不会自动访问 Progress／Final。仅加载自己生成或可信来源的检查点。

## 复现范围与来源

[整理检查记录](doc/release_checks.md) 记录本次测试与兼容性检查；[源码来源清单](doc/source_provenance.json) 记录原文件校验值。核心算法直接来自已运行实现；便携入口、输入加载和验证调度属于整理时的适配代码。素材来源、划分、软件及底座身份都影响复现，不能用不同素材或重新分配的验证样本宣称精确复现历史分数。

官方基线、AASIST、RawBoost、w2v-BERT、WebRTC 和各素材库的来源说明见 [第三方声明](THIRD_PARTY_NOTICES.md)。数据、权重、环境、日志和凭证均被排除在版本控制之外。
