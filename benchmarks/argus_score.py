"""Score one ARGUS-VQA run with the upstream reference metric implementation."""

import argparse
import json
import os
import sys
from pathlib import Path

from argus_protocol import EXPECTED_ROWS, TRACKS, write_json


OFFICIAL_REVISION = "7323c2d7964a1de0d05848a28aa2670946d127bb"
DEBERTA_REPO = "microsoft/deberta-xlarge-mnli"
DEBERTA_REVISION = "5b07a9086c1dbb79981ff7b05b4d1ad83b3af51c"


def jsonl(path):
    with path.open(encoding="utf-8") as source:
        return [json.loads(line) for line in source]


def predictions_by_track(path, references):
    expected = {
        (track, row["sample_id"]): row["metadata"]["sequence_id"]
        for track, rows in references.items() for row in rows
    }
    output = {track: {} for track in TRACKS}
    found = set()
    for row in jsonl(path):
        track, sample = row["track"], row["sample_id"]
        key = track, sample
        if key in found or key not in expected or row["sequence_id"] != expected[key]:
            raise ValueError(f"Duplicate, unexpected, or mismatched ARGUS-VQA prediction: {key}")
        if not isinstance(row["prediction"], str):
            raise TypeError(f"Prediction must be text: {key}")
        output[track][sample] = row["prediction"]
        found.add(key)
    if missing := expected.keys() - found:
        raise ValueError(f"Missing {len(missing)} predictions; first is {min(missing)}")
    return output


def metric_runtime(args):
    revision = (args.official / "REPO_REVISION").read_text(encoding="utf-8").strip()
    if revision != OFFICIAL_REVISION:
        raise ValueError(f"Expected the checked ARGUS-VQA source revision, got {revision}")
    model_marker = args.bertscore_model / "verified_weights.json"
    if not model_marker.is_file():
        raise FileNotFoundError(f"No digest verification for the DeBERTa metric model: {args.bertscore_model}")
    model = json.loads(model_marker.read_text(encoding="utf-8"))
    if ((model["repo"], model["revision"]) != (DEBERTA_REPO, DEBERTA_REVISION)
            or not {"config.json", "pytorch_model.bin"} <= model["sha256"].keys()):
        raise ValueError(f"Unexpected DeBERTa provenance in {model_marker}")
    os.environ["ARGUS_USE_MODELSCOPE"] = "0"
    os.environ["ARGUS_NLTK_DATA"] = str(args.nltk_data.resolve())
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    sys.path.insert(0, str(args.official.resolve()))
    from src.fine_tuning.evaluation.metric_resources import validate_nltk_meteor_runtime
    return validate_nltk_meteor_runtime()


def verify_runtime(args):
    runtime = metric_runtime(args)
    from src.fine_tuning.evaluation import evaluate_vqa_answer_rows

    with (args.protocol / "official_test" / "answer.jsonl").open(encoding="utf-8") as source:
        row = next(row for line in source if (row := json.loads(line))["metadata"]["question_type"] == "open")
    target = row["messages"][1]["content"]
    summary = evaluate_vqa_answer_rows(
        [row], prediction_map={row["sample_id"]: target}, template_catalog_path=args.protocol / "templates.json",
        bertscore_model_type=str(args.bertscore_model.resolve()), bertscore_batch_size=args.batch_size,
        bertscore_device=args.device,
    )
    status = summary["bertscore_status"]
    if not status["computed"] or status["num_layers"] != 40 or status["package_version"] != "0.3.13":
        raise RuntimeError(f"Metric-runtime smoke did not compute the expected BERTScore: {status}")
    print(json.dumps({"status": "verified", "bertscore": status, "nltk": runtime}), flush=True)


def score(args):
    resource_status = metric_runtime(args)
    from src.fine_tuning.evaluation import (
        aggregate_overall_scores, evaluate_reason_rows, evaluate_report_rows, evaluate_vqa_answer_rows
    )

    paths = {track: args.protocol / "official_test" / f"{track}.jsonl" for track in TRACKS}
    references = {track: jsonl(path) for track, path in paths.items()}
    counts = {track: len(rows) for track, rows in references.items()}
    if counts != EXPECTED_ROWS["test"]:
        raise ValueError(f"Unexpected video-level test counts: {counts}")
    predictions = predictions_by_track(args.predictions, references)
    functions = {"answer": evaluate_vqa_answer_rows, "reason": evaluate_reason_rows,
                 "sitrep": evaluate_report_rows}
    track_artifacts = {}
    aggregates = {}
    for track, function in functions.items():
        destination = args.output.parent / "argus_official" / track
        options = {}
        if track != "sitrep":
            options["template_catalog_path"] = args.protocol / "templates.json"
        summary = function(references[track], prediction_map=predictions[track], output_dir=destination,
                           bertscore_model_type=str(args.bertscore_model.resolve()),
                           bertscore_device=args.device, bertscore_batch_size=args.batch_size,
                           source_reference_paths=[paths[track]], source_predictions_path=args.predictions,
                           **options)
        aggregates[track] = summary["overall"]["aggregate_scores"]
        track_artifacts[track] = summary.get("artifacts", {})
    overall = aggregate_overall_scores(aggregates["answer"], aggregates["reason"], aggregates["sitrep"])
    result = {
        "dataset": "argus",
        "scope": "video",
        "official_revision": OFFICIAL_REVISION,
        "test_samples": sum(counts.values()),
        "test_by_track": counts,
        "empty_predictions": sum(not text.strip() for rows in predictions.values() for text in rows.values()),
        "A-score": aggregates["answer"]["a_score"],
        "AR-score": aggregates["reason"]["ar_score"],
        "S-score": aggregates["sitrep"]["s_score"],
        "Overall": overall["overall_score"],
        "tracks": aggregates,
        "overall": overall,
        "track_artifacts": track_artifacts,
        "nltk": resource_status,
    }
    if not overall["complete"]:
        destination = args.output.with_suffix(".incomplete.json")
        write_json(destination, result)
        raise RuntimeError(f"Official ARGUS-VQA metrics incomplete; see {destination}")
    write_json(args.output, result)
    print(json.dumps({key: result[key] for key in ("test_samples", "A-score", "AR-score", "S-score", "Overall")}),
          flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--official", type=Path, required=True)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--predictions", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--nltk-data", type=Path, required=True)
    parser.add_argument("--bertscore-model", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--verify-runtime", action="store_true")
    args = parser.parse_args()
    if args.verify_runtime:
        verify_runtime(args)
    else:
        if not args.predictions or not args.output:
            parser.error("--predictions and --output are required for scoring")
        score(args)


if __name__ == "__main__":
    main()
