import os
from pathlib import Path
import numpy as np
import pandas as pd
import pretty_midi
from tqdm import tqdm

# Target for current U-Net: [1, 64, 128]
H = 64
W = 128
PITCH_MIN = 36                 # C2
PITCH_MAX = PITCH_MIN + H - 1  # inclusive

def midi_to_roll(midi_path: str, fps: int = 32) -> np.ndarray:
    pm = pretty_midi.PrettyMIDI(midi_path)
    roll = pm.get_piano_roll(fs=fps)  # [128, T], velocity 0..127

    # pitch crop
    roll = roll[PITCH_MIN:PITCH_MAX + 1, :]  # [H, T]
    roll = (roll / 127.0).astype(np.float32)

    # time crop/pad to W
    T = roll.shape[1]
    if T >= W:
        roll = roll[:, :W]
    else:
        roll = np.pad(roll, ((0, 0), (0, W - T)), mode="constant")

    return roll

def main():
    root = Path("data/EMOPIA/EMOPIA_1.0")
    midi_dir = root / "midis"
    label_csv = root / "label.csv"
    out_dir = Path("data/EMOPIA_npz")
    out_dir.mkdir(parents=True, exist_ok=True)

    if not label_csv.exists():
        raise FileNotFoundError(f"label.csv not found: {label_csv}")
    if not midi_dir.exists():
        raise FileNotFoundError(f"midis dir not found: {midi_dir}")

    df = pd.read_csv(label_csv)

    # Try to infer columns robustly
    # Common patterns: "midi", "midi_name", "filename" and label like "label", "emotion"
    cols = [c.lower() for c in df.columns]
    # midi column guess
    midi_col = None
    for cand in ["midi", "midi_name", "filename", "file", "mid"]:
        if cand in cols:
            midi_col = df.columns[cols.index(cand)]
            break
    # label column guess
    label_col = None
    for cand in ["label", "emotion", "emo", "class"]:
        if cand in cols:
            label_col = df.columns[cols.index(cand)]
            break

    midi_col = "ID"
    label_col = "4Q"

    rows = []
    n_fail = 0
    n_miss = 0

    for _, r in tqdm(df.iterrows(), total=len(df)):
        midi_name = str(r[midi_col])
        y_raw = int(r[label_col])

        # EMOPIA 4Q 是 1–4 → 转 0–3
        y = y_raw - 1
        # EMOPIA 的 ID 没扩展名，需要补 .mid 或 .midi
        midi_path = midi_dir / (midi_name + ".mid")
        if not midi_path.exists():
            midi_path = midi_dir / (midi_name + ".midi")

        if not midi_path.exists():
            # try adding extension if missing
            if not midi_name.lower().endswith((".mid", ".midi")):
                for ext in [".mid", ".midi"]:
                    cand = midi_dir / (midi_name + ext)
                    if cand.exists():
                        midi_path = cand
                        break

        if not midi_path.exists():
            n_miss += 1
            continue

        try:
            X = midi_to_roll(str(midi_path))
        except Exception:
            n_fail += 1
            continue

        stem = midi_path.stem
        np.savez_compressed(out_dir / f"{stem}.npz", x=X, y=y)
        rows.append({"id": stem, "path": f"{stem}.npz", "y": y})

    meta = pd.DataFrame(rows)
    meta.to_csv(out_dir / "meta.csv", index=False)

    print(f"Saved {len(meta)} samples to {out_dir}")
    print(f"Missing MIDI files: {n_miss}, parse failures: {n_fail}")
    print("Class counts:", meta["y"].value_counts().to_dict())

if __name__ == "__main__":
    main()
