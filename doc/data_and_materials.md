# 数据与素材输入

训练和选择只允许 RTCFake 的有标签 Train／Dev。数据目录中的 `train_label.txt`、`dev_label.txt` 及 `meta/{train,dev}_offline_online_pairs.csv` 是划分生成器的全部输入；生成器不打开音频。读取训练音频必须命中拟合分区白名单，读取验证音频必须命中留出 Val 白名单。

## 私有运行文件

配置包含以下本地输入，仓库只提供代码与格式说明：

| 配置字段 | 内容 |
|---|---|
| `split_dir` | 生成器的 manifest、train／val rows 和 pairs JSONL |
| `base.augmentation.assets_manifest` | 旧噪声与合成 RIR 清单 |
| `materials.manifest` | 经质量检查的扩展噪声、实测 RIR 清单及旧清单引用 |
| `native_manifest` | 原八条件验证的 `v2_rows` 配对来源与 `v2_rirs` 素材清单 |
| `real_protocol_dir/protocol.json` | 留出真实素材验证的固定源／噪声／房间／麦克风指派 |

`native_manifest` 和真实素材协议不是训练集，不应通过隐藏音频或隐藏元数据生成。当前代码兼容研究工作区既有格式；未提供通用素材下载、人工听审或一键发布素材清单的流程。

## 素材清单格式

旧清单的顶层为 `noise` 和 `rir` 数组。每项至少有 `path`、`sha256`、`filename`、`split`（`train` 或 `dev`）；合成 RIR 还应记录生成设置。

扩展清单的顶层结构：

```json
{
  "status": "Prepared_AutomatedQA",
  "legacy_manifest": {"path": "artifacts/materials/legacy_manifest.json", "sha256": "..."},
  "noise": [],
  "rir": []
}
```

扩展噪声项目包括 `path`、`filename`、`sha256`、`canonical_sha256`、`split`、`group`、`category`、`dedup_group`、`speech_screen.veto`、`technical.passed`。实测 RIR 项目包括上述通用字段，以及 `room_id`、`member`、`channel`、`measured` 和 `metrics.passed`／`metrics.t20_rt60`。RIR 是预处理后 16 kHz 单通道的 NumPy 一维数组，噪声是可读音频。字段中的省略号必须替换成实际 SHA256；该示例本身不能用于训练。

对素材做格式、有效长度、非静音、削波、声学指标及近重复检查；非语音噪声还要筛除明显语音，自动筛查不能被称为人工听审。噪声按原录音／去重组划分，RIR 按房间划分；文件 SHA256 和规范化内容 SHA256 都不得跨训练／验证角色。`verify_isolation()` 会拒绝交叉来源、未通过质量检查、语音筛查否决或未标记实测的 RIR。

本地既有真实素材协议留出 67 条非语音噪声、28 条实测 RIR、2 个房间及 1,493 个 Val 配对。`protocol.freeze_protocol(config, inputs)` 沿用这些固定数量及原分配算法；在新数据上不能静默更改数量后继续声称使用原协议。可用 `inputs.load_inputs(config)` 读取分区后显式调用该函数；生成后将 `protocol.json` 的 `identity` 填入配置。

原八条件包含噪声、混响加噪、加噪+NS/AGC、完整混响通信链，每类在 15／5 dB 验证。噪声为固定种子的白／粉噪声，合成 RIR 必须来自验证角色；`v2_rows` 每项至少有 `offline_id`（如 `offline/en/Dev_....wav`）、`utterance_id`（原在线配对 ID）和 `label`。更换清单顺序会改变 RIR 分配。真实素材协议则固定每条 Val 源的噪声、房间与麦克风，不能各轮重采样。

## 素材来源与采样

原研究扩充了环境／室内非语音噪声及实测房间响应，具体来源、授权和校验信息应保存在本地清单的 provenance 中。发布代码不意味着获得重新分发这些素材的权限。

扩展路线先选旧／新素材池，再按组、类别、原录音、片段层级选择噪声；RIR 按合成／实测、房间、采集位置、通道层级选择。这样可以避免长录音产生的大量片段或某房间的大量通道主导采样。扩展路线与补回旧覆盖路线按固定概率分配，不能把扩展素材路线的频率误写成总增强概率。

## 路径迁移

路径变化会改变 manifest 本身的哈希，即使音频字节不变。迁移时复制本地清单，更新路径，重新计算从旧清单到扩展清单、再到配置的 SHA256 引用，并重建验证协议身份。切勿编辑正在训练使用的原冻结清单。划分生成器的来源记录已适配本仓库，因此新 manifest 总哈希与历史值不同；在数据、种子和算法相同时，四个划分 JSONL 应保持一致。

素材字节、规范化去重组和房间划分保持不变，才可能比较历史协议。新素材或新指派属于新验证协议，应单独标记，不能直接混入旧结果表。
