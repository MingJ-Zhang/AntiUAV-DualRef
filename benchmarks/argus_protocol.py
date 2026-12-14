"""Freeze the full-video ARGUS-VQA split without editing the official export."""

import argparse
import hashlib
import json
import os
import random
import re
from collections import Counter
from pathlib import Path


TRACKS = {"answer": "vqa_answer", "reason": "vqa_reason", "sitrep": "situation_report"}
PARTITIONS = ("train", "dev", "test")
EXPECTED_ROWS = {
    "train": {"answer": 6227, "reason": 4557, "sitrep": 208},
    "dev": {"answer": 1289, "reason": 946, "sitrep": 43},
    "test": {"answer": 2009, "reason": 1474, "sitrep": 67},
}


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def write_jsonl(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as output:
        for row in rows:
            output.write(json.dumps(row, ensure_ascii=False) + "\n")
    os.replace(temporary, path)


def sequence_group(sequence):
    parts = sequence.split("_")
    if len(parts) != 4 or not all(part.isdigit() for part in parts):
        raise ValueError(f"Unexpected Anti-UAV sequence name: {sequence}")
    return "_".join(parts[:2])


def official_records(root):
    summary = json.loads((root / "dataset_summary.public.json").read_text(encoding="utf-8"))
    listed = {row["path"]: row for row in summary["tracks"]}
    rows = {"train": [], "test": []}
    for track, task in TRACKS.items():
        for split in rows:
            relative = f"{track}/{split}.jsonl"
            digest = hashlib.sha256()
            keys = set()
            count = 0
            with (root / relative).open("rb") as source:
                for count, raw in enumerate(source, 1):
                    digest.update(raw)
                    row = json.loads(raw)
                    if row["task"] != task or row["metadata"]["split"] != split:
                        raise ValueError(f"Unexpected track or split in {relative}:{count}")
                    metadata = row["metadata"]
                    if metadata.get("level", metadata.get("unit_type")) != "video":
                        continue
                    sample_id = row["sample_id"]
                    if sample_id in keys:
                        raise ValueError(f"Duplicate sample ID in {relative}: {sample_id}")
                    keys.add(sample_id)
                    rows[split].append((track, row))
            expected = listed[relative]
            if count != expected["lines"] or digest.hexdigest() != expected["sha256"]:
                raise ValueError(f"Export checksum or line count disagrees with official manifest: {relative}")
    return rows


def source_index(media_root):
    index = {}
    for split in ("train", "val", "test"):
        for directory in sorted((media_root / split).iterdir()):
            if not directory.is_dir():
                continue
            paths = {name: directory / name for name in (
                "visible.mp4", "infrared.mp4", "visible.json", "infrared.json"
            )}
            if all(path.is_file() for path in paths.values()):
                if directory.name in index:
                    raise ValueError(f"Ambiguous local source: {directory.name}")
                index[directory.name] = paths
    return index


def bind_media(prompt):
    result = []
    declared = 0
    for line in prompt.splitlines():
        if re.match(r"^(?:- Dual-view frames:|Images? \d+[^:]*: \*\*(?:Time-Synced Dual-View|Rebuild Inputs)\*\*)",
                    line):
            result.append("Chronologically sampled synchronized frames. Left: Visible/RGB, "
                          "right: Infrared/IR. In the respective panels, green and red corner "
                          "brackets mark the UAV when its box is available.")
            declared += 1
        elif re.match(r"^(?:- (?:Thermal|Visible) trajectory map for the current evaluation unit|"
                      r"Image \d+: Trajectory map )", line):
            result.append("The trajectory panels are plotted from those same timestamps. "
                          "Green marks the start and cyan marks the end of the plotted path.")
        elif line.startswith("- **Visual Evidence**:") and "(Indices:" in line:
            result.append("- **Visual Evidence**: Refer to the available sampled frames for this phase.")
        else:
            result.append(line)
    if declared != 1:
        raise ValueError(f"Expected one original dual-view declaration, found {declared}")
    return "\n".join(result)


def model_row(track, row):
    messages = row["messages"]
    if [message["role"] for message in messages] != ["user", "assistant"]:
        raise ValueError(f"Unexpected chat roles in {row['sample_id']}")
    images = [path for path in row["images"] if "/dual_view/" in path]
    trajectory = [path for path in row["images"] if path.startswith("trajectory/")]
    if len(images) != 8 or len(trajectory) != 1:
        raise ValueError(f"Unexpected video/trajectory evidence in {row['sample_id']}")
    return {
        "sample_id": row["sample_id"], "track": track,
        "sequence_id": row["metadata"]["sequence_id"],
        "question": bind_media(messages[0]["content"]), "answer": messages[1]["content"],
        "source_question": messages[0]["content"],
        "official_frame_indices": [int(Path(path).stem) for path in images],
        "trajectory_media": trajectory[0],
    }


def export(root, raw_media, output):
    official = official_records(root)
    groups = {
        split: {sequence_group(row["metadata"]["sequence_id"]) for _, row in subset}
        for split, subset in official.items()
    }
    if (len(groups["train"]), len(groups["test"])) != (29, 8) or groups["train"] & groups["test"]:
        raise ValueError("ARGUS-VQA official source groups do not match the checked 29/8 split")
    dev_groups = set(random.Random(42).sample(sorted(groups["train"]), 5))
    groups["train"] -= dev_groups
    groups["dev"] = dev_groups
    rows = {split: [] for split in PARTITIONS}
    references = {track: [] for track in TRACKS}
    for official_split, subset in official.items():
        for track, row in subset:
            record = model_row(track, row)
            split = ("dev" if official_split == "train"
                     and sequence_group(record["sequence_id"]) in dev_groups else official_split)
            rows[split].append(record)
            if split == "test":
                references[track].append(row)
    counts = {split: dict(Counter(row["track"] for row in subset)) for split, subset in rows.items()}
    if counts != EXPECTED_ROWS:
        raise ValueError(f"Unexpected video-level sample coverage: {counts}")
    local = source_index(raw_media.resolve())
    split_ids = {split: sorted({row["sequence_id"] for row in subset}) for split, subset in rows.items()}
    sources = []
    for split, names in split_ids.items():
        for name in names:
            paths = local.get(name)
            if paths is None:
                raise FileNotFoundError(f"Missing local RGB/IR videos or labels for {name}")
            sources.append({
                "id": name, "dataset": "argus", "split": split,
                "group": sequence_group(name),
                "visible_video": str(paths["visible.mp4"]),
                "infrared_video": str(paths["infrared.mp4"]),
                "visible_tracks": str(paths["visible.json"]),
                "infrared_tracks": str(paths["infrared.json"]),
            })
    if len(sources) != 318 or len({r["id"] for r in sources}) != 318:
        raise ValueError("Expected 318 distinct ARGUS-VQA sequences")
    for split, subset in rows.items():
        write_jsonl(output / f"{split}.jsonl", subset)
    for track, subset in references.items():
        write_jsonl(output / "official_test" / f"{track}.jsonl", subset)
    write_json(output / "templates.json", json.loads((root / "templates.json").read_text(encoding="utf-8")))
    write_json(output / "split.json", split_ids)
    write_json(output / "source_manifest.json", sources)
    write_json(output / "protocol_report.json", {
        "source_root": str(root.resolve()),
        "source_media_root": str(raw_media.resolve()),
        "scope": "video",
        "random_seed": 42,
        "groups": {split: sorted(subset) for split, subset in groups.items()},
        "video_counts": {split: len(ids) for split, ids in split_ids.items()},
        "sample_counts": counts,
    })
    print(json.dumps(counts), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, type=Path)
    parser.add_argument("--raw-media", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    export(args.dataset, args.raw_media, args.output)


if __name__ == "__main__":
    main()
