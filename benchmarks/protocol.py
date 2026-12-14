"""Frozen split, shared supervision, and checkpoint selection for all backbones."""

import json
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from statistics import mean

import numpy as np

from common import RAW_DIRECTION, REL_DIRECTION

ROOT = Path(__file__).resolve().parent
REPRO = Path(os.environ.get("DUALREF_SCORE_DIR", str(ROOT)))
sys.path.insert(0, str(REPRO))
from score import accuracy, rank_predictions


@dataclass(frozen=True)
class Item:
    video: str
    cache_mode: str
    question: str
    answer: str
    task: str
    evidence: int = -1
    reference_type: int = -1
    variant: str | None = None
    provenance: str = ""
    sample_id: str = ""


def argus_items(protocol, split):
    return [Item(row["sequence_id"], "paired", row["question"], row["answer"], row["track"],
                 provenance="argus_video", sample_id=row["sample_id"])
            for row in map(json.loads, (protocol / f"{split}.jsonl").read_text().splitlines())]


def build_items(protocol, cache, mode, joint=False):
    if protocol.name == "argus":
        split = json.loads((protocol / "split.json").read_text())
        return [([row], None) for row in argus_items(protocol, "train")], argus_items(protocol, "dev"), split
    split = json.loads((protocol / "split.json").read_text())
    supervision = json.loads((protocol / "supervision.json").read_text())
    refs = json.loads((protocol / "test_reviewed.json").read_text())
    reports = json.loads((cache / "report.json").read_text())
    if set(split["train"]) & set(split["dev"] + split["test"]):
        raise ValueError("Training and evaluation video IDs overlap")
    if not joint and split["dev"] != split["test"]:
        raise ValueError("The TDUAV shared evaluation protocol has changed")
    train = []
    for video in split["train"]:
        with np.load(cache / mode / f"{video}.npz") as metadata:
            weak_pair = int(metadata["weak_pair"])
        for task, question, label in supervision[video]:
            span = weak_pair if task == "motion_description" else -1
            train.append(([Item(video, mode, question, label, task, span)], None))
        if "training_pair" not in reports[video]:
            continue
        record = reports[video]["training_pair"]
        for reference_type, question, key in ((0, RAW_DIRECTION, "image_answer"), (1, REL_DIRECTION, "relative_answer")):
            answer = record[key]
            flipped = "right" if answer == "left" else "left"
            rows = [
                Item(video, "aux", question, answer, "direction", record["pair"],
                     reference_type, f"{video}_original"),
                Item(video, "aux", question, flipped if reference_type == 0 else answer,
                     "direction", record["pair"], reference_type, f"{video}_shift"),
            ]
            train.append((rows, reference_type == 0))
    return train, eval_items(split["dev"], mode, refs), split


def eval_items(videos, mode, refs):
    evaluation = []
    for video in videos:
        ref = refs[video]
        task = "caption" if ref["score_caption"] else "caption_uncertain"
        evaluation.append(Item(video, mode, "Describe the UAV behaviour in the video.", ref["caption"],
                               task, provenance=ref["provenance"]))
        for qa in ref["qa_pairs"]:
            evaluation.append(Item(video, mode, qa["question"], qa["answer"], qa["question_type"],
                                   provenance=ref["provenance"]))
    return evaluation


def diagnostic_items(path):
    rows = []
    for record in json.loads(path.read_text())["cases"]:
        name = record["video_id"]
        for task, label in record["answers"].items():
            if task == "real_direction":
                target = "the visible UAV" if record.get("observability_only") else "the marked object"
                question = (f"When its movement was most clearly visible, did {target} move left "
                            "or right relative to the nearby background?")
                variant = "real"
            else:
                subject, variant = task.split("_", 1)
                question = RAW_DIRECTION if subject == "image" else REL_DIRECTION
            question += " Reply with left, right, or unobservable."
            rows.append(Item(name, "frames", question, label, task, variant=f"{name}_{variant}",
                             provenance=record["dataset"]))
    return rows


def pack_groups(groups, capacity):
    batch, pairs = [], []
    for rows, flip in groups:
        if batch and len(batch) + len(rows) > capacity:
            yield batch, pairs
            batch, pairs = [], []
        if flip is not None:
            pairs.append((len(batch), len(batch) + 1, flip))
        batch.extend(rows)
    if batch:
        yield batch, pairs


def selection_metrics(args, predictions, scores, seconds):
    pred_rows = [json.loads(line) for line in predictions.read_text().splitlines()]
    queried = [x for x in pred_rows if x["task"] not in {"caption", "caption_uncertain"}]
    moves = [x for x in queried if x["task"] == "motion_description"]
    agg = {}
    for provenance in ("", "public_caption_qwen_qa", "reviewed_annotation"):
        rows = [x for x in moves if not provenance or x.get("provenance") == provenance]
        if rows:
            agg[provenance or "motion_acc"] = 100 * mean(accuracy(x, x["prediction"]) for x in rows)
    if args.joint:
        domains = json.loads((args.protocol / "domains.json").read_text())
        partition = {}
        for domain in sorted({domains[x["video_id"]] for x in pred_rows}):
            local = [x for x in queried if domains[x["video_id"]] == domain]
            motion = [x for x in local if x["task"] == "motion_description"]
            if not local or not motion:
                raise ValueError(f"{domain} must have scorable general and motion QA for checkpoint selection")
            partition[domain] = {
                "vqa_acc": 100 * mean(accuracy(x, x["prediction"]) for x in local),
                "motion_acc": 100 * mean(accuracy(x, x["prediction"]) for x in motion),
                "vqa_rows": len(local), "motion_rows": len(motion),
            }
        agg["domains"] = partition
        agg["motion_acc"] = mean(x["motion_acc"] for x in partition.values())
        agg["vqa_acc"] = mean(x["vqa_acc"] for x in partition.values())
    return {**scores, **agg, "seconds_per_question_cached": seconds}


def ranked(output):
    return [json.loads(path.read_text()) for path in sorted(output.glob("epoch_*/selection_score.json"))]


def joint_plateau(rows):
    best, stagnant = float("-inf"), 0
    for candidate in rows:
        score = candidate["motion_acc"]
        stagnant = 0 if score - best >= 0.5 else stagnant + 1
        best = max(score, best)
    return bool(rows and rows[-1]["epoch"] >= 18 and stagnant >= 2)


