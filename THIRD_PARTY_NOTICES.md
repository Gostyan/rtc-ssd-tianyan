# Third-party sources and attribution

This repository contains project research code and refers to separately obtained upstream components. No third-party data or pretrained tensors are distributed here. This notice does not replace upstream license terms or grant additional redistribution rights.

- **RTC-SDD official baseline:** <https://github.com/JunXue-tech/RTC-SDD>, pinned commit `bb68fcb57672439180b791c43f4496e924efc3c1`. Kept as a Git submodule. The checked revision has no root LICENSE file; retain its authorship, references and any applicable source terms. The release loader uses its AASIST classes without modifying files on disk.
- **AASIST / SSL anti-spoofing implementation:** the official baseline attributes this frontend/backend implementation to Hemlata Tak and cites Jee-weon Jung et al., “AASIST: Audio Anti-Spoofing Using Integrated Spectro-Temporal Graph Attention Networks,” ICASSP 2022. Preserve the upstream source author and citation blocks. The graph classifier is reused, not claimed as a new architecture.
- **RawBoost:** used through the official baseline's original `utils/RawBoost.py` and `process_rawboost_feature`. RawBoost code is not copied into this package; consult the baseline and original RawBoost project for authorship and terms.
- **w2v-BERT 2.0:** <https://huggingface.co/facebook/w2v-bert-2.0>, Meta/Facebook, revision `da985ba0987f70aaeb84a80f2851cfac8c697a7b`. The pinned model card declares MIT. Model configuration and weight hashes are recorded under `src/rtc_sdd/assets/`; obtain the model separately and retain its model card and license terms.
- **LoRA:** low-rank adaptation follows Hu et al., “LoRA: Low-Rank Adaptation of Large Language Models.” This project implements a small zero-initialized q/v adapter; it does not redistribute PEFT source.
- **PyTorch / TorchAudio / Transformers / NumPy / SciPy / librosa / SoundFile / PyYAML:** separately installed dependencies; their own licenses apply. TorchAudio supplies linear filterbank and DCT utilities for LFCC.
- **WebRTC processing:** installed `webrtc-noise-gain` supplies the actual 10 ms NS/AGC processing; retain that project's and bundled WebRTC's notices.
- **Opus / FFmpeg:** `imageio-ffmpeg` supplies a separate FFmpeg executable; Opus encode/decode occurs through subprocess pipes. Consult the binary build's notices and license configuration.
- **RTCFake speech and augmentation materials:** obtain through authorized original sources. Noise recordings and measured RIRs have source-specific conditions. Preserve download provenance, licenses and attribution in local manifests; this code release does not include or relicense those assets.

Citation for the benchmark, as provided by the official baseline:

```bibtex
@inproceedings{xue2026rtcfake,
  title={Rtcfake: Speech deepfake detection in real-time communication},
  author={Xue, Jun and Yi, Zhuolin and Huang, Yihuan and Ren, Yanzhen and Chen, Yujie and Fan, Cunhang and Su, Zicheng and Zhang, Yongcheng and Cai, Bo},
  booktitle={Findings of the Association for Computational Linguistics: ACL 2026},
  pages={5763--5775},
  year={2026}
}
```
