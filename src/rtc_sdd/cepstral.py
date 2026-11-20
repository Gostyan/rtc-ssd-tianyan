"""Optional synchronized, independently gated LFCC and LPCC residuals."""
import torch
from torch import nn
from torch.nn import functional as F
from torchaudio.functional import create_dct, linear_fbanks
from .backbone import W2vBertFrontend

def lpc_from_autocorrelation(r, order=16, ridge=1e-4):
    if r.shape[-1] <= order or order < 1:
        raise ValueError('Autocorrelation must include every requested lag')
    a = torch.ones((*r.shape[:-1], 1), dtype=r.dtype, device=r.device)
    error = (r[..., 0]*(1+ridge)).clamp_min(1e-8)
    for i in range(1, order+1):
        cross = (a[..., 1:]*r[..., 1:i].flip(-1)).sum(-1)
        reflection = (-(r[..., i]+cross)/error).clamp(-.98, .98)
        middle = a[..., 1:]+reflection[..., None]*a[..., 1:].flip(-1)
        a = torch.cat((a[..., :1], middle, reflection[..., None]), -1)
        error = (error*(1-reflection.square())).clamp_min(1e-8)
    return a


def lpc_to_cepstra(a, count=20):
    """Return c1..c_count of log(1/A(z)); deliberately omit log-gain c0."""
    p = a.shape[-1]-1
    coefficients = [torch.zeros_like(a[..., 0])]
    for n in range(1, count+1):
        value = -a[..., n] if n <= p else torch.zeros_like(a[..., 0])
        for k in range(max(1, n-p), n):
            value = value-(k/n)*coefficients[k]*a[..., n-k]
        coefficients.append(value)
    return torch.stack(coefficients[1:], -1)


class LFCCResidual(nn.Module):
    """400-sample frames, hop160, paired into the official 20ms stacked grid."""
    def __init__(self):
        super().__init__()
        self.register_buffer('window', torch.hamming_window(400), persistent=False)
        self.register_buffer('filters', linear_fbanks(257, 0., 8000., 64, 16000), persistent=False)
        self.register_buffer('dct', create_dct(41, 64, 'ortho')[:, 1:], persistent=False)
        self.encoder = nn.Sequential(nn.Conv1d(40, 64, 3, padding=1), nn.GELU(), nn.Conv1d(64, 1024, 1))
        self.norm = nn.LayerNorm(1024)
        self.gate = nn.Parameter(torch.zeros(()))

    def descriptors(self, audio, frames):
        with torch.no_grad(), torch.autocast(audio.device.type, enabled=False):
            audio = audio.float()
            if audio.ndim != 2 or audio.shape[1] < 400:
                raise ValueError('LFCC requires mono [B,S]')
            windows = audio.unfold(1, 400, 160)
            windows = (windows - windows.mean(-1, keepdim=True)) * self.window
            power = torch.fft.rfft(windows, n=512).abs().square()
            features = torch.log((power @ self.filters).clamp_min(1e-10)) @ self.dct
            n = features.shape[1]
            # The official mel extractor right-pads an odd frame count to even.
            if n % 2:
                features = F.pad(features, (0, 0, 0, 1))
            features = features.reshape(len(audio), -1, 2, 40).mean(2)
            if features.shape[1] != frames:
                raise ValueError('LFCC and official stacked-frame timing disagree')
            features = features - features.mean(1, keepdim=True)
            features = (features / features.square().mean(1, keepdim=True).sqrt().clamp_min(.05)).clamp(-8, 8)
            if not bool(torch.isfinite(features).all()):
                raise FloatingPointError('Nonfinite LFCC descriptors')
            return features

    def forward(self, audio, frames):
        features = self.descriptors(audio.to(frames.device), frames.shape[1])
        residual = self.norm(self.encoder(features.transpose(1, 2)).transpose(1, 2)).to(frames.dtype)
        return frames + .25 * self.gate.tanh().to(frames.dtype) * residual


class LPCCResidual(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer('window',torch.hamming_window(400),persistent=False)
        self.encoder=nn.Sequential(nn.Conv1d(20,64,3,padding=1),nn.GELU(),nn.Conv1d(64,1024,1))
        self.norm=nn.LayerNorm(1024)
        self.gate=nn.Parameter(torch.zeros(()))

    def descriptors(self,audio,frames):
        with torch.no_grad(),torch.autocast(audio.device.type,enabled=False):
            x=audio.float()
            if x.ndim!=2 or x.shape[-1]<400:raise ValueError('LPCC requires mono [B,S]')
            windows=x.unfold(1,400,160)
            windows=(windows-windows.mean(-1,keepdim=True))*self.window
            # n_fft >= 2*400-1 gives linear autocorrelation at all requested lags.
            power=torch.fft.rfft(windows,n=1024).abs().square()
            autocorrelation=torch.fft.irfft(power,n=1024)[...,:17]
            values=lpc_to_cepstra(lpc_from_autocorrelation(autocorrelation,16),20)
            if values.shape[1]%2:values=F.pad(values,(0,0,0,1))
            values=values.reshape(len(x),-1,2,20).mean(2)
            if values.shape[1]!=frames:raise ValueError('LPCC/SSL frame alignment differs')
            values=values-values.mean(1,keepdim=True)
            values=(values/values.square().mean(1,keepdim=True).sqrt().clamp_min(.05)).clamp(-8,8)
            if not bool(torch.isfinite(values).all()):raise FloatingPointError('Nonfinite LPCC')
            return values

    def forward(self,audio,frames):
        values=self.descriptors(audio.to(frames.device),frames.shape[1])
        residual=self.norm(self.encoder(values.transpose(1,2)).transpose(1,2)).to(frames.dtype)
        return frames+.25*self.gate.tanh().to(frames.dtype)*residual


class DualResidual(nn.Module):
    def __init__(self):
        super().__init__();self.lfcc=LFCCResidual();self.lpcc=LPCCResidual()

    def forward(self,audio,frames):
        # Each branch sees the identical waveform and a common SSL frame grid.
        result=frames
        for branch in (self.lfcc,self.lpcc):
            values=branch.descriptors(audio.to(frames.device),frames.shape[1])
            residual=branch.norm(branch.encoder(values.transpose(1,2)).transpose(1,2)).to(frames.dtype)
            result=result+.25*branch.gate.tanh().to(frames.dtype)*residual
        return result


class DualFrontend(W2vBertFrontend):
    def __init__(self,base,seed):
        super().__init__(base.model,base.feature_extractor)
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(seed)
            self.fusion=DualResidual().to(next(base.model.parameters()).device)

    def extract_feat(self,audio):
        if audio.ndim==3:audio=audio.squeeze(-1)
        return self.fusion(audio,super().extract_feat(audio))
