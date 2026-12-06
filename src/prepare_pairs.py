import argparse
import csv
import shutil
import tarfile
import urllib.request
from pathlib import Path

import numpy as np
import soundfile as sf

LIBRISPEECH_URL = "https://www.openslr.org/resources/12/test-clean.tar.gz"


def build_clip(speaker_dir: Path, min_sec: float = 8.0, max_sec: float = 14.0) -> tuple[np.ndarray, int]:
    """Concatenates clean FLAC utterances for one speaker into an 8-14s clip."""
    flacs = sorted(speaker_dir.rglob("*.flac"))
    chunks = []
    sr = 16000
    total_samples = 0

    for flac in flacs:
        wav, file_sr = sf.read(str(flac), dtype="float32")
        if wav.ndim > 1:
            wav = wav.mean(axis=1)
        sr = file_sr
        if chunks:
            chunks.append(np.zeros(int(sr * 0.25), dtype=np.float32))
            total_samples += int(sr * 0.25)
        chunks.append(wav)
        total_samples += len(wav)
        if total_samples / sr >= min_sec:
            break

    audio = np.concatenate(chunks) if chunks else np.zeros(sr, dtype=np.float32)
    max_samples = int(sr * max_sec)
    if len(audio) > max_samples:
        audio = audio[:max_samples]
    return audio, sr


def main():
    parser = argparse.ArgumentParser(description="Build 3-5 public parent pairs from LibriSpeech test-clean")
    parser.add_argument("--num-pairs", type=int, default=5)
    parser.add_argument("--out-dir", type=Path, default=Path("data/pairs"))
    parser.add_argument("--keep-raw", action="store_true", help="Keep downloaded LibriSpeech archive")
    args = parser.parse_args()

    tmp_dir = Path("data/_librispeech_tmp")
    tmp_dir.mkdir(parents=True, exist_ok=True)
    archive_path = tmp_dir / "test-clean.tar.gz"

    if not archive_path.exists():
        print(f"Downloading LibriSpeech test-clean (~346 MB) from {LIBRISPEECH_URL}...")
        urllib.request.urlretrieve(LIBRISPEECH_URL, archive_path)

    libri_root = tmp_dir / "LibriSpeech"
    if not libri_root.exists():
        print("Extracting archive...")
        with tarfile.open(archive_path, "r:gz") as tar:
            tar.extractall(path=tmp_dir)

    speakers_txt = libri_root / "SPEAKERS.TXT"
    females, males = [], []
    for line in speakers_txt.read_text(encoding="utf-8").splitlines():
        if line.startswith(";") or "|" not in line:
            continue
        parts = [p.strip() for p in line.split("|")]
        if len(parts) >= 3 and parts[2] == "test-clean":
            spk_id, sex = parts[0], parts[1].upper()
            if (libri_root / "test-clean" / spk_id).is_dir():
                if sex == "F":
                    females.append(spk_id)
                elif sex == "M":
                    males.append(spk_id)

    females = sorted(females, key=int)[: args.num_pairs]
    males = sorted(males, key=int)[: args.num_pairs]

    args.out_dir.mkdir(parents=True, exist_ok=True)
    manifest_rows = []

    for idx, (f_id, m_id) in enumerate(zip(females, males), start=1):
        pair_name = f"pair_{idx:02d}"
        pair_dir = args.out_dir / pair_name
        pair_dir.mkdir(parents=True, exist_ok=True)

        m_wav, m_sr = build_clip(libri_root / "test-clean" / f_id)
        f_wav, f_sr = build_clip(libri_root / "test-clean" / m_id)

        sf.write(str(pair_dir / "mother.wav"), m_wav, m_sr)
        sf.write(str(pair_dir / "father.wav"), f_wav, f_sr)

        manifest_rows.append(
            {
                "pair_id": pair_name,
                "mother_librispeech_id": f_id,
                "mother_sec": round(len(m_wav) / m_sr, 2),
                "father_librispeech_id": m_id,
                "father_sec": round(len(f_wav) / f_sr, 2),
            }
        )
        print(f"Created {pair_name}: mother={f_id} ({len(m_wav)/m_sr:.1f}s), father={m_id} ({len(f_wav)/f_sr:.1f}s)")

    manifest_path = args.out_dir / "pairs_manifest.csv"
    with open(manifest_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=manifest_rows[0].keys())
        writer.writeheader()
        writer.writerows(manifest_rows)

    if not args.keep_raw:
        shutil.rmtree(tmp_dir, ignore_errors=True)

    print(f"\nDone. Manifest saved to {manifest_path}")


if __name__ == "__main__":
    main()