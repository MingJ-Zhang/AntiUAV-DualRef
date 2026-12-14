"""Constants and atomic result writes shared by preprocessing and training."""

import json
import os


TRACKS = 8
CROP = 48
SAMPLES = ("uniform", "paired")
PAIR_COUNT = 4
MOTION_DIM = 13
RAW_DIRECTION = "In the indicated frames, did the marked object move left or right relative to the image borders?"
REL_DIRECTION = "In the indicated frames, did the marked object move left or right relative to the nearby background?"


def save_json(path, data):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def keep_checkpoints(output, latest):
    """Keep the resumable epoch and current selected weights with all score histories."""
    import shutil

    folders = sorted(output.glob("epoch_*"))
    judged = [(json.loads(path.read_text()), directory)
              for directory in folders
              if (path := directory / "selection_score.json").is_file()]
    keep = {output / f"epoch_{latest:02d}"}
    if judged:
        best = max(judged, key=lambda row: (row[0]["motion_acc"], row[0]["vqa_acc"], -row[0]["epoch"]))
        keep.add(best[1])
    for directory in folders:
        if directory in keep or int(directory.name.split("_")[-1]) > latest:
            continue
        for name in ("weights.safetensors", "motion_evidence.safetensors"):
            (directory / name).unlink(missing_ok=True)
        if (directory / "adapter").is_dir():
            shutil.rmtree(directory / "adapter")
