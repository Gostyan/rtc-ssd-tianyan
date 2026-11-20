"""Pinned local-only general w2v-BERT 2.0 frontend, 160-D mel input/1024-D output."""
import hashlib
import json
from pathlib import Path
import torch
from torch import nn
_REFERENCE = Path(__file__).parent / "assets"

class W2vBertFrontend(nn.Module):
    """Official feature extractor + encoder exposing existing extract_feat().

    Batched equal-length views only. The official CPU/numpy feature extraction
    is not differentiable w.r.t. waveform; encoder parameters remain trainable.
    Thus this adapter cannot train a waveform denoiser in front of it.
    """

    out_dim = 1024

    def __init__(self, encoder, feature_extractor):
        super().__init__()
        if getattr(encoder.config, "hidden_size", None) != 1024:
            raise ValueError("Official 1024-D w2v-BERT encoder required")
        self.model = encoder
        self.feature_extractor = feature_extractor

    def extract_feat(self, waveform):
        if waveform.ndim == 3 and waveform.shape[-1] == 1:
            waveform = waveform.squeeze(-1)
        if waveform.ndim != 2 or waveform.shape[1] < 512:
            raise ValueError("Expected equal-length mono [B,S], at 16000 Hz")
        audio = [item.detach().float().cpu().numpy() for item in waveform]
        features = self.feature_extractor(
            audio, sampling_rate=16000, return_tensors="pt",
            return_attention_mask=True, padding=True,
        )
        if "input_features" not in features:
            raise ValueError("Official mel feature extractor must emit input_features")
        if features["input_features"].ndim != 3 or features["input_features"].shape[-1] != 160:
            raise ValueError("Expected official stride-2 stacking of 80 mel bins")
        parameter = next(self.model.parameters())
        inputs = {key: value.to(parameter.device)
                  for key, value in features.items()
                  if key in {"input_features", "attention_mask"}}
        inputs["input_features"] = inputs["input_features"].to(parameter.dtype)
        frames = self.model(**inputs, return_dict=True).last_hidden_state
        if frames.ndim != 3 or frames.shape[0] != waveform.shape[0] or frames.shape[-1] != 1024:
            raise RuntimeError("Unexpected w2v-BERT output geometry")
        return frames

    @classmethod
    def from_local_general_pretrained(cls, local_dir):
        """Explicit local-only operation, no fallback or remote auto-download.

        Requires the canonical official weight and preprocessing/config SHA.
        Does not accept an externally trained spoof detector or ASR head.
        """
        directory = Path(local_dir)
        if not directory.is_dir():
            raise FileNotFoundError("Local official w2v-BERT weights are not deployed")
        record = json.loads((_REFERENCE / "source_record.json").read_text())
        for name in ("config.json", "preprocessor_config.json", "model.safetensors"):
            path = directory / name
            if not path.is_file():
                raise FileNotFoundError(f"Required local official file missing: {name}")
            expected = (record["model_safetensors"]["sha256"] if name == "model.safetensors"
                        else record["files"][name]["sha256"])
            digest = hashlib.sha256()
            with path.open("rb") as stream:
                for chunk in iter(lambda: stream.read(4 * 1024 * 1024), b""):
                    digest.update(chunk)
            if digest.hexdigest() != expected:
                raise RuntimeError(f"Official general pretrained SHA256 mismatch: {name}")
        try:
            from transformers import AutoFeatureExtractor, Wav2Vec2BertModel
        except ImportError as exc:
            raise RuntimeError("Optional transformers dependency is unavailable; no installation was attempted") from exc
        extractor = AutoFeatureExtractor.from_pretrained(directory, local_files_only=True)
        encoder = Wav2Vec2BertModel.from_pretrained(directory, local_files_only=True,
                                                   use_safetensors=True)
        return cls(encoder, extractor)
