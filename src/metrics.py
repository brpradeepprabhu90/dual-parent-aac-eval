from pathlib import Path
from typing import Tuple

import jiwer
import librosa
import numpy as np
import parselmouth
import torch
import torch.nn.functional as F
from faster_whisper import WhisperModel
from parselmouth.praat import call
from speechbrain.inference.speaker import EncoderClassifier
from speechbrain.utils.fetching import LocalStrategy


TEXT_NORMALIZER = jiwer.Compose(
    [
        jiwer.ToLowerCase(),
        jiwer.RemovePunctuation(),
        jiwer.RemoveMultipleSpaces(),
        jiwer.Strip(),
    ]
)


def measure_f0_from_file(wav_path: Path) -> float:
    snd = parselmouth.Sound(str(wav_path))
    pitch = call(snd, "To Pitch", 0.0, 75.0, 600.0)
    f0 = call(pitch, "Get quantile", 0.0, 0.0, 0.5, "Hertz")
    return float(f0) if (f0 is not None and not np.isnan(f0)) else float("nan")


class ObjectiveEvaluator:
    def __init__(self, device: str = "cuda", whisper_size: str = "large-v3"):
        self.device = device
        compute_type = "float16" if device == "cuda" else "int8"
        self.whisper = WhisperModel(whisper_size, device=device, compute_type=compute_type)
        # LocalStrategy.COPY prevents Windows symlink permission errors
        self.ecapa = EncoderClassifier.from_hparams(
            source="speechbrain/spkrec-ecapa-voxceleb",
            savedir="pretrained_models/spkrec-ecapa-voxceleb",
            run_opts={"device": device},
            local_strategy=LocalStrategy.COPY,
        )
        self._emb_cache = {}

    def transcribe_and_wer(self, wav_path: Path, reference_text: str) -> Tuple[str, float]:
        segments, _ = self.whisper.transcribe(str(wav_path), language="en", beam_size=5)
        hyp = " ".join(seg.text.strip() for seg in segments).strip()
        ref_norm = TEXT_NORMALIZER(reference_text)
        hyp_norm = TEXT_NORMALIZER(hyp)
        err = jiwer.wer(ref_norm, hyp_norm) * 100.0
        return hyp, float(err)

    def get_speaker_embedding(self, wav_path: Path) -> torch.Tensor:
        key = str(wav_path.resolve())
        if key in self._emb_cache:
            return self._emb_cache[key]
        wav, _ = librosa.load(str(wav_path), sr=16000, mono=True)
        signal = torch.from_numpy(wav).unsqueeze(0).to(self.device)
        with torch.no_grad():
            emb = self.ecapa.encode_batch(signal).squeeze()
        emb = F.normalize(emb, p=2, dim=-1)
        self._emb_cache[key] = emb
        return emb

    def speaker_cosine_sim(self, wav_a: Path, wav_b: Path) -> float:
        ea = self.get_speaker_embedding(wav_a)
        eb = self.get_speaker_embedding(wav_b)
        return float(torch.dot(ea, eb).item())