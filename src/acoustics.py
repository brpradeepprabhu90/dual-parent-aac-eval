import time
from pathlib import Path
from typing import Tuple

import librosa
import numpy as np
import parselmouth
import torch
from parselmouth.praat import call


def get_acoustic_profile(age: int, gender: str) -> Tuple[float, float, float]:
    """Returns (target_median_f0_hz, formant_shift_ratio, default_blend_ratio)."""
    g = gender.lower()
    if g == "boy":
        if age <= 5:
            return 270.0, 1.18, 0.35
        elif age <= 9:
            return 245.0, 1.13, 0.30
        elif age <= 12:
            return 215.0, 1.08, 0.25
        elif age <= 15:
            return 155.0, 1.02, 0.15
        return 125.0, 1.00, 0.10
    else:
        if age <= 5:
            return 285.0, 1.20, 0.70
        elif age <= 9:
            return 260.0, 1.15, 0.75
        elif age <= 12:
            return 240.0, 1.10, 0.80
        elif age <= 15:
            return 225.0, 1.05, 0.85
        return 215.0, 1.00, 0.85


def blend_linear(a: torch.Tensor, b: torch.Tensor, wa: float, wb: float) -> torch.Tensor:
    """Baseline naive linear interpolation (prone to norm contraction)."""
    return wa * a + wb * b


def blend_norm(a: torch.Tensor, b: torch.Tensor, wa: float, wb: float) -> torch.Tensor:
    """Norm-preserving speaker embedding interpolation."""
    mixed = wa * a + wb * b
    target_norm = wa * a.norm(dim=-1, keepdim=True) + wb * b.norm(dim=-1, keepdim=True)
    return mixed * (target_norm / (mixed.norm(dim=-1, keepdim=True) + 1e-8))


def trim_silence(wav: np.ndarray, sr: int, top_db: int = 30, pad_sec: float = 0.12) -> np.ndarray:
    """Strips trailing/leading silence while preserving a short natural tail."""
    trimmed, _ = librosa.effects.trim(wav, top_db=top_db)
    if len(trimmed) == 0:
        return wav
    pad = np.zeros(int(sr * pad_sec), dtype=np.float32)
    return np.concatenate([pad, trimmed, pad])


def measure_median_f0(wav: np.ndarray, sr: int) -> float:
    """Measures median fundamental frequency (Hz) via Praat."""
    snd = parselmouth.Sound(wav.astype(np.float64), sampling_frequency=sr)
    pitch = call(snd, "To Pitch", 0.0, 75.0, 600.0)
    f0 = call(pitch, "Get quantile", 0.0, 0.0, 0.5, "Hertz")
    return float(f0) if (f0 is not None and not np.isnan(f0) and f0 > 0) else 150.0


def apply_librosa_shift(wav: np.ndarray, sr: int, target_f0: float) -> np.ndarray:
    """Baseline phase-vocoder pitch shift (no vocal-tract formant scaling)."""
    src_f0 = measure_median_f0(wav, sr)
    n_steps = 12.0 * np.log2(max(target_f0, 50.0) / max(src_f0, 50.0))
    n_steps = float(np.clip(n_steps, -12.0, 12.0))
    return librosa.effects.pitch_shift(y=wav, sr=sr, n_steps=n_steps).astype(np.float32)


def apply_praat_shift(wav: np.ndarray, sr: int, target_f0: float, formant_ratio: float) -> np.ndarray:
    """Proposed Praat PSOLA target-F0 and vocal-tract formant shifting."""
    snd = parselmouth.Sound(wav.astype(np.float64), sampling_frequency=sr)
    shifted = call(
        snd,
        "Change gender",
        75.0,
        600.0,
        formant_ratio,
        target_f0,
        1.0,
        1.0,
    )
    return shifted.values[0].astype(np.float32)


def synthesize_ablation_sample(
    model,
    mother_audio: Path,
    father_audio: Path,
    text: str,
    age: int,
    gender: str,
    alpha: float,
    blend_mode: str,
    shift_mode: str,
) -> Tuple[np.ndarray, int, float]:
    """
    Runs one synthesis pass and returns (waveform, sample_rate, rtf).
    blend_mode: 'linear' | 'norm'
    shift_mode: 'librosa' | 'praat'
    """
    target_f0, formant_ratio, _ = get_acoustic_profile(age, gender)
    blender = blend_norm if blend_mode == "norm" else blend_linear

    clean_text = text.strip()
    if clean_text and clean_text[-1] not in ".!?":
        clean_text += "."

    t0 = time.perf_counter()
    with torch.no_grad():
        if alpha >= 0.5:
            first_audio, second_audio = father_audio, mother_audio
            w_first, w_second = (1.0 - alpha), alpha
        else:
            first_audio, second_audio = mother_audio, father_audio
            w_first, w_second = alpha, (1.0 - alpha)

        model.prepare_conditionals(str(first_audio), exaggeration=0.5)
        t3_first = model.conds.t3.speaker_emb.detach().clone()
        gen_first = (
            model.conds.gen["embedding"].detach().clone()
            if "embedding" in model.conds.gen
            else None
        )

        model.prepare_conditionals(str(second_audio), exaggeration=0.5)
        t3_second = model.conds.t3.speaker_emb.detach().clone()
        gen_second = (
            model.conds.gen["embedding"].detach().clone()
            if "embedding" in model.conds.gen
            else None
        )

        model.conds.t3.speaker_emb = blender(t3_first, t3_second, w_first, w_second)
        if gen_first is not None and gen_second is not None:
            model.conds.gen["embedding"] = blender(gen_first, gen_second, w_first, w_second)

        wav = None
        for _ in range(2):
            wav_tensor = model.generate(clean_text, exaggeration=0.6, cfg_weight=0.5)
            candidate = wav_tensor.squeeze().cpu().numpy().astype(np.float32)
            if np.sqrt(np.mean(candidate ** 2)) > 0.005:
                wav = candidate
                break
        if wav is None:
            wav = candidate

    sr = model.sr
    wav = trim_silence(wav, sr, top_db=30, pad_sec=0.12)

    if shift_mode == "praat":
        wav = apply_praat_shift(wav, sr, target_f0, formant_ratio)
    else:
        wav = apply_librosa_shift(wav, sr, target_f0)

    elapsed = time.perf_counter() - t0
    audio_dur = max(len(wav) / float(sr), 1e-6)
    rtf = elapsed / audio_dur
    return wav, sr, rtf