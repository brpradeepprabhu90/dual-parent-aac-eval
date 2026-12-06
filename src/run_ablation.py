import argparse
from pathlib import Path

import pandas as pd
import soundfile as sf
import torch
from chatterbox.tts import ChatterboxTTS
from tqdm import tqdm

from acoustics import get_acoustic_profile, synthesize_ablation_sample
from metrics import ObjectiveEvaluator, measure_f0_from_file

CONFIGS = [
    ("Baseline A (Linear + librosa)", "linear", "librosa"),
    ("Baseline B (Norm-Pres. + librosa)", "norm", "librosa"),
    ("Proposed (Norm-Pres. + Praat PSOLA)", "norm", "praat"),
]


def discover_pairs(pairs_dir: Path):
    pairs = []
    for sub in sorted(pairs_dir.iterdir()):
        if not sub.is_dir():
            continue
        m = sub / "mother.wav"
        f = sub / "father.wav"
        if m.exists() and f.exists():
            pairs.append((sub.name, m, f))
    if not pairs:
        raise FileNotFoundError(
            f"No parent pairs found in {pairs_dir}. "
            "Add folders like data/pairs/pair_01/ containing mother.wav and father.wav."
        )
    return pairs


def export_latex_table(summary_df: pd.DataFrame, out_path: Path) -> None:
    lines = [
        r"\begin{table}[htbp]",
        r"\centering",
        r"\caption{Three-way objective ablation results across parent pairs, ages, and blend ratios.}",
        r"\label{tab:ablation_results}",
        r"\vspace{0.5em}",
        r"\begin{tabular}{lccccc}",
        r"\toprule",
        r"\textbf{Configuration} & \textbf{WER (\%) $\downarrow$} & \textbf{$\Delta F_0$ (Hz) $\downarrow$} & \textbf{$\text{Sim}_M$ ($\alpha{=}0.5$)} & \textbf{$\text{Sim}_F$ ($\alpha{=}0.5$)} & \textbf{RTF $\downarrow$} \\",
        r"\midrule",
    ]
    for _, row in summary_df.iterrows():
        lines.append(
            f"{row['config']} & {row['mean_wer']:.2f} & {row['mean_f0_err']:.1f} & "
            f"{row['sim_mother_05']:.3f} & {row['sim_father_05']:.3f} & {row['mean_rtf']:.2f} \\\\"
        )
    lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table}"])
    out_path.write_text("\n".join(lines), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description="Run 3-way Dual-Parent Pediatric AAC Ablation")
    parser.add_argument("--pairs-dir", type=Path, default=Path("data/pairs"))
    parser.add_argument("--phrases-file", type=Path, default=Path("data/phrases.txt"))
    parser.add_argument("--out-dir", type=Path, default=Path("results"))
    parser.add_argument("--ages", type=int, nargs="+", default=[4, 7, 11, 14])
    parser.add_argument("--genders", type=str, nargs="+", default=["boy", "girl"])
    parser.add_argument("--alphas", type=float, nargs="+", default=[0.0, 0.25, 0.5, 0.75, 1.0])
    parser.add_argument("--max-phrases", type=int, default=5)
    parser.add_argument("--whisper-model", type=str, default="large-v3")
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Running ablation on {device}...")

    pairs = discover_pairs(args.pairs_dir)
    phrases = [
        line.strip()
        for line in args.phrases_file.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ][: args.max_phrases]

    audio_out = args.out_dir / "audio"
    audio_out.mkdir(parents=True, exist_ok=True)

    tts_model = ChatterboxTTS.from_pretrained(device=device)
    evaluator = ObjectiveEvaluator(device=device, whisper_size=args.whisper_model)

    rows = []
    total_runs = len(pairs) * len(args.ages) * len(args.genders) * len(args.alphas) * len(phrases) * len(CONFIGS)
    pbar = tqdm(total=total_runs, desc="Ablation progress")

    for pair_id, mother_wav, father_wav in pairs:
        for age in args.ages:
            for gender in args.genders:
                target_f0, formant_ratio, _ = get_acoustic_profile(age, gender)
                for alpha in args.alphas:
                    for idx, phrase in enumerate(phrases):
                        for cfg_name, blend_mode, shift_mode in CONFIGS:
                            wav, sr, rtf = synthesize_ablation_sample(
                                model=tts_model,
                                mother_audio=mother_wav,
                                father_audio=father_wav,
                                text=phrase,
                                age=age,
                                gender=gender,
                                alpha=alpha,
                                blend_mode=blend_mode,
                                shift_mode=shift_mode,
                            )
                            slug = f"{pair_id}_age{age}_{gender}_a{int(alpha*100):03d}_p{idx:02d}_{blend_mode}_{shift_mode}.wav"
                            wav_path = audio_out / slug
                            sf.write(str(wav_path), wav, sr)

                            hyp, wer_pct = evaluator.transcribe_and_wer(wav_path, phrase)
                            meas_f0 = measure_f0_from_file(wav_path)
                            f0_err = abs(meas_f0 - target_f0) if pd.notna(meas_f0) else float("nan")
                            sim_m = evaluator.speaker_cosine_sim(wav_path, mother_wav)
                            sim_f = evaluator.speaker_cosine_sim(wav_path, father_wav)

                            rows.append(
                                {
                                    "pair_id": pair_id,
                                    "config": cfg_name,
                                    "age": age,
                                    "gender": gender,
                                    "alpha": alpha,
                                    "phrase_idx": idx,
                                    "target_f0": target_f0,
                                    "measured_f0": meas_f0,
                                    "f0_abs_err": f0_err,
                                    "wer_pct": wer_pct,
                                    "sim_mother": sim_m,
                                    "sim_father": sim_f,
                                    "rtf": rtf,
                                    "reference": phrase,
                                    "hypothesis": hyp,
                                    "wav_file": str(wav_path),
                                }
                            )
                            pbar.update(1)
    pbar.close()

    df = pd.DataFrame(rows)
    df.to_csv(args.out_dir / "ablation_raw.csv", index=False)

    summary_rows = []
    for cfg_name, _, _ in CONFIGS:
        sub = df[df["config"] == cfg_name]
        sub_05 = sub[sub["alpha"] == 0.5]
        summary_rows.append(
            {
                "config": cfg_name,
                "mean_wer": sub["wer_pct"].mean(),
                "mean_f0_err": sub["f0_abs_err"].mean(),
                "sim_mother_05": sub_05["sim_mother"].mean() if len(sub_05) else float("nan"),
                "sim_father_05": sub_05["sim_father"].mean() if len(sub_05) else float("nan"),
                "mean_rtf": sub["rtf"].mean(),
            }
        )

    summary_df = pd.DataFrame(summary_rows)
    summary_df.to_csv(args.out_dir / "ablation_summary.csv", index=False)
    export_latex_table(summary_df, args.out_dir / "table_latex.tex")

    print("\n=== Ablation Summary ===")
    print(summary_df.to_string(index=False))
    print(f"\nSaved LaTeX table to: {args.out_dir / 'table_latex.tex'}")


if __name__ == "__main__":
    main()