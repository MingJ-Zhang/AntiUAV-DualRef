"""Score CAPITA outputs under the reviewed local annotation protocol."""

import argparse
import json
import math
import re
from collections import Counter
from statistics import mean
from pathlib import Path

from nltk.stem import PorterStemmer
from nltk.translate.bleu_score import SmoothingFunction, sentence_bleu
from nltk.translate.meteor_score import meteor_score


STOP = set("a an the is are was were be have has had do does did to of in for and or but it this that they them".split())
STEM = PorterStemmer()
SMOOTH = SmoothingFunction().method4


def keywords(text):
    return {STEM.stem(word) for word in re.findall(r"\b\w+\b", text.lower())
            if word not in STOP and len(word) > 1}


def accuracy(row, prediction):
    reference = row["reference"].lower().strip()
    candidate = prediction.lower().strip()
    if row["task"] == "yes_no":
        first_answer = re.match(r"^(yes|no)\b", candidate)
        return float(first_answer is not None and first_answer[1] == reference)
    terms = keywords(reference)
    if not terms:
        return 0.0
    recall = len(terms & keywords(candidate)) / len(terms)
    return min(1.0, 1.3*recall) if recall > 0.3 else recall


def rank_predictions(path):
    """Rank saved checkpoints by shared-set QA ACC, then caption BLEU-4."""
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    qa = [row for row in rows if row["task"] not in {"caption","caption_uncertain"}]
    captions = [row for row in rows if row["task"]=="caption"]
    bleu4 = []
    for row in captions:
        cand = row["prediction"].lower().split()
        ref = row["reference"].lower().split()
        bleu4.append(sentence_bleu([ref],cand,weights=[.25]*4,smoothing_function=SMOOTH)
                     if len(cand)>=4 else 0.0)
    return {"vqa_acc":100*mean(accuracy(row,row["prediction"]) for row in qa),
            "caption_bleu4":100*mean(bleu4),"qa_rows":len(qa),"caption_rows":len(captions)}


def compute_metrics(rows, predictions, spice_values=None):
    values = {key: [] for key in ("BLEU-1", "BLEU-2", "BLEU-3", "BLEU-4", "METEOR", "ACC")}
    for row, prediction in zip(rows, predictions, strict=True):
        ref = row["reference"].lower().split()
        hyp = prediction.lower().split()
        for n in range(1, 5):
            values[f"BLEU-{n}"].append(
                sentence_bleu([ref], hyp, weights=[1/n]*n, smoothing_function=SMOOTH)
                if len(hyp) >= n else 0.0
            )
        values["METEOR"].append(meteor_score([ref], hyp) if hyp else 0.0)
        if row["task"] != "caption":
            values["ACC"].append(accuracy(row, prediction))
    metrics = {key: 100*mean(items) for key,items in values.items() if items}
    metrics["N"] = len(rows)
    metrics["empty_predictions"] = sum(not text.strip() for text in predictions)
    if spice_values is not None:
        finite = [value for value in spice_values if math.isfinite(value)]
        metrics["SPICE"] = 100*mean(finite) if finite else None
        metrics["SPICE_N"] = len(finite)
    return metrics


def aggregate(rows, predictions, spice):
    _, details = spice.compute_score(
        {i:[row["reference"]] for i,row in enumerate(rows)},
        {i:[text if text.strip() else "empty"] for i,text in enumerate(predictions)},
    )
    scores = [detail["All"]["f"] for detail in details]
    result = {}
    for name, tasks in (
        ("caption", {"caption"}),
        ("vqa", {"yes_no", "uav_size", "environment", "motion_description"}),
        ("yes_no", {"yes_no"}),
        ("uav_size", {"uav_size"}),
        ("environment", {"environment"}),
        ("motion_description", {"motion_description"}),
        ("caption_and_vqa", {"caption", "yes_no", "uav_size", "environment", "motion_description"}),
    ):
        indices = [i for i, row in enumerate(rows) if row["task"] in tasks]
        result[name] = compute_metrics(
            [rows[i] for i in indices], [predictions[i] for i in indices], [scores[i] for i in indices]
        )
    return result


def main():
    from pycocoevalcap.spice.spice import Spice

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--train-labels", type=Path, required=True)
    parser.add_argument("--split", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    all_rows = [json.loads(row) for row in args.predictions.read_text().splitlines()]
    rows = [row for row in all_rows if row["task"] != "caption_uncertain"]
    splits = json.loads(args.split.read_text())
    if set(row["video_id"] for row in all_rows) != set(splits["test"]):
        raise ValueError("Incomplete test coverage")
    if len({(row["video_id"],row["task"]) for row in all_rows}) != len(all_rows):
        raise ValueError("Duplicate predictions")
    train_labels = json.loads(args.train_labels.read_text())
    counts = {}
    for vid in splits["train"]:
        for task, _, answer in train_labels[vid]:
            counts.setdefault(task, Counter()).update([answer])
    baseline = {key:count.most_common(1)[0][0] for key,count in counts.items()}
    spice = Spice()
    metrics = {
        "protocol": "reviewed local references, percentages",
        "generated_prediction_rows": len(all_rows),
        "scored_rows": len(rows),
        "test_caption_reference_variants": len({row["reference"] for row in rows if row["task"]=="caption"}),
        "yes_no_reference_counts": dict(Counter(row["reference"] for row in rows if row["task"]=="yes_no")),
        "majority_train_answers": baseline,
        "capita": aggregate(rows,[row["prediction"] for row in rows],spice),
        "train_frequency_baseline": aggregate(rows,[baseline[row["task"]] for row in rows],spice),
    }
    args.output.write_text(json.dumps(metrics,indent=2,allow_nan=False),encoding="utf-8")
    print(json.dumps(metrics,indent=2,allow_nan=False))


if __name__ == "__main__":
    main()
