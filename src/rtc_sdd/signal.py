"""Waveform primitives: weak mixing, RIR, noise, actual WebRTC and Opus."""
import functools
import subprocess
import librosa
import numpy as np
import soundfile as sf
from scipy.signal import fftconvolve, stft, istft
RATE = 16000

def bounded(x, limit=.98):
    x = np.asarray(x, dtype=np.float64)
    if x.ndim != 1 or not len(x) or not np.isfinite(x).all():
        raise ValueError("Invalid augmented waveform")
    peak = np.max(np.abs(x))
    return (x * min(1., limit / max(peak, 1e-12))).astype(np.float32)


def rms(x):
    return float(np.sqrt(np.mean(np.asarray(x, dtype=np.float64) ** 2)))


def match_length(x, length, rng):
    if len(x) < length:
        x = np.tile(x, (length + len(x) - 1) // len(x))
    start = int(rng.integers(0, len(x) - length + 1))
    return x[start:start + length]


def mix_noise(x, noise, snr):
    noise = np.asarray(noise, dtype=np.float64) - np.mean(noise)
    if rms(noise) < 1e-10 or rms(x) < 1e-10:
        raise ValueError("Silent source or noise")
    scaled = noise * rms(x) / (rms(noise) * 10 ** (snr / 20))
    achieved = 20 * np.log10(rms(x) / rms(scaled))
    return bounded(x + scaled), float(achieved)


def pcm_roundtrip(x):
    return np.rint(np.asarray(x) * 32767).astype('<i2').astype(np.float32) / 32767


def apm(x, ns=0, agc=0, force=False):
    """Actual WebRTC, a fresh state per utterance, 10 ms PCM16 frames."""
    if not ns and not agc and not force:
        return pcm_roundtrip(x)
    from webrtc_noise_gain import AudioProcessor
    processor = AudioProcessor(agc, ns)
    padded = np.pad(x, (0, (-len(x)) % 160))
    data = np.rint(padded * 32767).astype('<i2').tobytes()
    result = b''.join(processor.Process10ms(data[i:i + 320]).audio
                      for i in range(0, len(data), 320))
    return np.frombuffer(result, dtype='<i2').astype(np.float32)[:len(x)] / 32767


def opus_roundtrip(x, bitrate):
    """Ogg Opus stores pre-skip/padding; ffmpeg demux removes encoder delay."""
    import imageio_ffmpeg
    executable = imageio_ffmpeg.get_ffmpeg_exe()
    common = [executable, '-hide_banner', '-loglevel', 'error', '-threads', '1']
    encoded = subprocess.run(common + ['-f', 'f32le', '-ar', str(RATE), '-ac', '1', '-i',
        'pipe:0', '-c:a', 'libopus', '-b:a', str(bitrate), '-application', 'voip',
        '-frame_duration', '20', '-vbr', 'off', '-f', 'ogg', 'pipe:1'],
        input=np.asarray(x, dtype='<f4').tobytes(), capture_output=True, check=True, timeout=30)
    decoded = subprocess.run(common + ['-i', 'pipe:0', '-f', 'f32le', '-ar', str(RATE),
        '-ac', '1', 'pipe:1'], input=encoded.stdout, capture_output=True, check=True, timeout=30)
    y = np.frombuffer(decoded.stdout, dtype='<f4').copy()
    if len(y) != len(x):
        raise ValueError(f"Opus decoded length mismatch: {len(x)} -> {len(y)}")
    return bounded(y)


def reverb(x, h):
    y = fftconvolve(x, h)[:len(x)]
    if rms(y) < 1e-10:
        raise ValueError("Degenerate convolution")
    return bounded(y * rms(x) / rms(y))


def weak_mix(x, reference, weight, spectral=False):
    if weight == 0:
        return np.asarray(x).copy()
    reference = reference * rms(x) / max(rms(reference), 1e-10)
    if not spectral:
        return bounded((1 - weight) * x + weight * reference)
    # Magnitude mixing on the waveform STFT, retaining the primary phase.
    settings = dict(fs=RATE, nperseg=512, noverlap=384)
    _, _, a = stft(x, **settings, boundary='zeros', padded=True)
    _, _, b = stft(reference, **settings, boundary='zeros', padded=True)
    magnitude = (1 - weight) * np.abs(a) + weight * np.abs(b)
    spectrum = magnitude * np.exp(1j * np.angle(a))
    _, y = istft(spectrum, **settings, boundary=True)
    return bounded(y[:len(x)])


@functools.lru_cache(maxsize=160)
def load_noise(path):
    x, rate = sf.read(path, dtype='float32')
    if x.ndim > 1:
        x = x.mean(axis=1)
    if rate != RATE:
        x = librosa.resample(x, orig_sr=rate, target_sr=RATE)
    return x


@functools.lru_cache(maxsize=320)
def load_rir(path):
    return np.load(path)
