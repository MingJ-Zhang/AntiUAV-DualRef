"""Prepare identical video inputs, track evidence, and training-only motion pairs."""

import argparse
import csv
import json
import math
import os
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np


from common import CROP, MOTION_DIM, PAIR_COUNT, SAMPLES, TRACKS, save_json


def save_arrays(path, **arrays):
    temporary = path.with_suffix(".tmp.npz")
    np.savez_compressed(temporary, **arrays)
    os.replace(temporary, path)


def read_tracks(path):
    by_frame = defaultdict(dict)
    if path is None:
        return by_frame
    with path.open(newline="", encoding="utf-8") as source:
        for row in csv.reader(source):
            if not row or len(row) < 6:
                continue
            frame, track = int(row[0]) - 1, int(row[1])
            x, y, width, height = map(float, row[2:6])
            if min(width, height) > 0 and np.isfinite([x, y, width, height]).all():
                by_frame[frame][track] = np.array([x, y, x + width, y + height], np.float32)
    return by_frame


def paired_indices(frame_count, fps):
    gap = min(max(1, round(0.24 * fps)), max(1, frame_count // 4 - 1))
    if frame_count < 8:
        raise ValueError("The common sampling protocol requires eight decodable frames")
    points = []
    for start, stop in zip(np.linspace(0, frame_count, 5, dtype=int)[:-1],
                           np.linspace(0, frame_count, 5, dtype=int)[1:], strict=True):
        first = start + (stop - start - gap - 1) // 2
        points.extend((first, first + gap))
    return points


def read_video(path, previous_frames):
    reader = cv2.VideoCapture(str(path))
    try:
        fps = float(reader.get(cv2.CAP_PROP_FPS))
        count = int(reader.get(cv2.CAP_PROP_FRAME_COUNT))
        if not reader.isOpened() or not math.isfinite(fps) or fps <= 0:
            raise RuntimeError(f"Invalid video metadata in {path}")
        uniform = (list(previous_frames) if previous_frames is not None
                   else np.linspace(0, count - 1, 8, dtype=int).tolist())
        schedules = {"uniform": uniform, "paired": paired_indices(count, fps)}
        frames = {}
        for index in sorted({i for values in schedules.values() for i in values}):
            reader.set(cv2.CAP_PROP_POS_FRAMES, index)
            ok, frame = reader.read()
            if not ok:
                raise OSError(f"Cannot decode frame {index} in {path}")
            frames[index] = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        return fps, count, schedules, frames
    finally:
        reader.release()


def bounds(box, shape, factor=1.0):
    h, w = shape[:2]
    center = (box[:2] + box[2:]) / 2
    half = (box[2:] - box[:2]) * (factor / 2)
    a = np.floor(center - half).astype(int)
    b = np.ceil(center + half).astype(int)
    return np.clip([a[0], a[1], b[0], b[1]], 0, [w, h, w, h])


def background_mask(shape, boxes):
    mask = np.full(shape[:2], 255, np.uint8)
    for box in boxes.values():
        a, b, c, d = bounds(box, shape, factor=2.0)
        mask[b:d, a:c] = 0
    return mask


def estimate_background(first, second, first_boxes, second_boxes, method):
    height, width = first.shape[:2]
    scale = min(1.0, 640 / max(height, width))
    size = round(width * scale), round(height * scale)
    one, two = [cv2.resize(cv2.cvtColor(im, cv2.COLOR_RGB2GRAY), size, interpolation=cv2.INTER_AREA)
                for im in (first, second)]
    masks = [cv2.resize(background_mask(im.shape, boxes), size, interpolation=cv2.INTER_NEAREST)
             for im, boxes in ((first, first_boxes), (second, second_boxes))]
    points = cv2.goodFeaturesToTrack(one, maxCorners=300, qualityLevel=0.01,
                                     minDistance=7, mask=masks[0])
    identity = np.eye(2, 3, dtype=np.float32)
    if points is None or len(points) < 12:
        return identity, False, 0.0
    forward, ok, _ = cv2.calcOpticalFlowPyrLK(one, two, points, None)
    if forward is None:
        return identity, False, 0.0
    back, back_ok, _ = cv2.calcOpticalFlowPyrLK(two, one, forward, None)
    if back is None:
        return identity, False, 0.0
    px = np.rint(forward[:, 0]).astype(int)
    x, y = px[:, 0].clip(0, size[0] - 1), px[:, 1].clip(0, size[1] - 1)
    valid = ((ok.ravel() > 0) & (back_ok.ravel() > 0) & (masks[1][y, x] > 0)
             & (px[:, 0] == x) & (px[:, 1] == y)
             & (np.linalg.norm((points - back)[:, 0], axis=1) <= 1.5))
    p, q = points[valid, 0], forward[valid, 0]
    if len(p) < 12:
        return identity, False, 0.0
    if method == "ecc":
        try:
            score, matrix = cv2.findTransformECC(
                one, two, identity.copy(), cv2.MOTION_AFFINE,
                (cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS, 30, 0.001),
                cv2.bitwise_and(*masks),
            )
        except cv2.error:
            return identity, False, 0.0
        if not np.isfinite(matrix).all() or score < 0.75:
            return identity, False, 0.0
        inliers = np.linalg.norm(p @ matrix[:, :2].T + matrix[:, 2] - q, axis=1) <= 2
    else:
        matrix, inliers = cv2.estimateAffinePartial2D(p, q, method=cv2.RANSAC,
                                                       ransacReprojThreshold=2.0)
        if matrix is None or inliers is None:
            return identity, False, 0.0
        inliers = inliers.ravel() > 0
    cells = np.unique((p[inliers] * [3 / size[0], 3 / size[1]]).astype(int), axis=0)
    if inliers.sum() < 12 or inliers.mean() < 0.5 or len(cells) < 3:
        return identity, False, 0.0
    matrix = matrix.astype(np.float32)
    matrix[:, 2] /= scale
    return matrix, True, float(inliers.mean())


def build_evidence(frames, indices, frame_boxes, fps, method, force_track=None):
    tracks = Counter(track for boxes in frame_boxes for track in boxes)
    track_ids = [t for t, _ in sorted(tracks.items(), key=lambda row: (row[0] != force_track, -row[1], row[0]))[:TRACKS]]
    frame_count = len(frames)
    pair_count = frame_count // 2
    crops = np.zeros((frame_count, TRACKS, 2, CROP, CROP, 3), np.uint8)
    local_quality = np.zeros((frame_count, TRACKS, 4), np.float32)
    local_valid = np.zeros((frame_count, TRACKS), np.bool_)
    normalized_boxes = np.zeros((frame_count, TRACKS, 5), np.float32)
    motion = np.zeros((pair_count, TRACKS, MOTION_DIM), np.float32)
    motion_valid = np.zeros((pair_count, TRACKS), np.bool_)
    fit_valid = np.zeros(pair_count, np.bool_)
    height, width = frames[0].shape[:2]
    pixel_scale = np.array([width, height], dtype=np.float32)
    bg_masks = [background_mask(im.shape, boxes) for im, boxes in zip(frames, frame_boxes, strict=True)]
    for t, (im, boxes) in enumerate(zip(frames, frame_boxes, strict=True)):
        for k, track in enumerate(track_ids):
            if track not in boxes:
                continue
            box = boxes[track]
            x, y, x2, y2 = bounds(box, im.shape)
            a, b, c, d = bounds(box, im.shape, 3.0)
            if x2 <= x or y2 <= y or c <= a or d <= b:
                continue
            fg = im[y:y2, x:x2]
            bg = im[b:d, a:c].copy()
            context = bg_masks[t][b:d, a:c] > 0
            bg[~context] = 127
            crops[t, k, 0] = cv2.resize(fg, (CROP, CROP), interpolation=cv2.INTER_LINEAR)
            crops[t, k, 1] = cv2.resize(bg, (CROP, CROP), interpolation=cv2.INTER_LINEAR)
            nominal = max((box[2] - box[0]) * (box[3] - box[1]), 1.0)
            local_quality[t, k] = ((x2 - x) / width, (y2 - y) / height,
                                   min(1.0, fg.shape[0] * fg.shape[1] / nominal), context.mean())
            normalized_boxes[t, k] = (0.0, (x + x2) / (2 * width), (y + y2) / (2 * height),
                                       (x2 - x) / width, (y2 - y) / height)
            local_valid[t, k] = True
    for pair in range(pair_count):
        a, b = 2 * pair, 2 * pair + 1
        dt = (indices[b] - indices[a]) / fps
        mat, good, quality = estimate_background(frames[a], frames[b], frame_boxes[a],
                                                   frame_boxes[b], method)
        fit_valid[pair] = good
        for k, track in enumerate(track_ids):
            if dt <= 0 or not (local_valid[a, k] and local_valid[b, k]):
                continue
            u, v = frame_boxes[a][track], frame_boxes[b][track]
            u_center, v_center = (u[:2] + u[2:]) / 2, (v[:2] + v[2:]) / 2
            raw = (v_center - u_center) / pixel_scale
            bg = (mat[:, :2] @ u_center + mat[:, 2] - u_center) / pixel_scale if good else np.zeros(2)
            rel = raw - bg if good else np.zeros(2)
            sizes = np.log(np.maximum(v[2:] - v[:2], 1) / np.maximum(u[2:] - u[:2], 1))
            motion[pair, k] = (*raw, *bg, *rel, *sizes, dt, quality, float(good),
                                *local_quality[a, k, :2])
            motion_valid[pair, k] = True
    strengths = (np.linalg.norm(motion[:, :, 4:6], axis=-1)
                 * motion_valid * fit_valid[:, None])
    weak_pair = int(np.unravel_index(strengths.argmax(), strengths.shape)[0]) if strengths.max() >= 0.003 else -1
    videos = np.stack([cv2.resize(im, (224, 224), interpolation=cv2.INTER_AREA) for im in frames])
    return dict(frames=videos, crops=crops, local_quality=local_quality, local_valid=local_valid,
                motion=motion, motion_valid=motion_valid, fit_valid=fit_valid, weak_pair=weak_pair,
                boxes=normalized_boxes,
                track_ids=np.array(track_ids, np.int64))


def crop_with_displacement(frames, boxes, shifts, target, validate_frames=None):
    height, width = frames[0].shape[:2]
    margin_x, margin_y = math.ceil(width * 0.065), math.ceil(height * 0.04)
    out_frames, out_boxes = [], []
    for index, (frame, entries, shift) in enumerate(zip(frames, boxes, shifts, strict=True)):
        x = margin_x - shift
        crop = frame[margin_y:height - margin_y, x:x + width - 2 * margin_x].copy()
        shifted = {id_: value - np.array([x, margin_y, x, margin_y], np.float32)
                   for id_, value in entries.items()}
        if target in shifted and (validate_frames is None or index in validate_frames):
            a, b, c, d = bounds(shifted[target], crop.shape, factor=1.35)
            if a < 1 or b < 1 or c >= crop.shape[1] - 1 or d >= crop.shape[0] - 1 or c <= a or d <= b:
                return None
        out_frames.append(crop)
        out_boxes.append(shifted)
    return out_frames, out_boxes


def add_marker(frames, boxes, target, pair):
    for t in (2 * pair, 2 * pair + 1):
        a, b, c, d = bounds(boxes[t][target], frames[t].shape, factor=1.4)
        cv2.rectangle(frames[t], (a, b), (c - 1, d - 1), (255, 170, 30),
                      max(2, round(frames[t].shape[1] / 400)))


def build_training_pair(frames, indices, boxes, fps, raw, method, anchor=None):
    width = frames[0].shape[1]
    movement = raw["motion"]
    qualifying = (raw["motion_valid"] & raw["fit_valid"][:, None]
                  & (np.abs(movement[:, :, 0]) >= 0.003) & (np.abs(movement[:, :, 0]) <= 0.04)
                  & (np.abs(movement[:, :, 4]) >= 0.004))
    if anchor is not None:
        pair_index, target_id = anchor
        if target_id not in raw["track_ids"]:
            return None
        keep = np.zeros_like(qualifying)
        keep[pair_index, raw["track_ids"].tolist().index(target_id)] = True
        qualifying &= keep
    candidates = np.argwhere(qualifying)
    if not len(candidates):
        return None
    pair, k = max(candidates.tolist(), key=lambda x: abs(float(movement[x[0], x[1], 4])))
    target = int(raw["track_ids"][k])
    a, b = 2 * pair, 2 * pair + 1
    sign = 1 if movement[pair, k, 0] > 0 else -1
    shift = int(round(width * 0.034)) * sign
    shifts = [0] * len(frames)
    shifts[a], shifts[b] = shift, -shift
    validate_frames = (a, b) if anchor is not None else None
    original = crop_with_displacement(frames, boxes, [0] * len(frames), target, validate_frames)
    altered = crop_with_displacement(frames, boxes, shifts, target, validate_frames)
    if original is None or altered is None:
        return None
    originals = build_evidence(original[0], indices, original[1], fps, method, target)
    altered_features = build_evidence(altered[0], indices, altered[1], fps, method, target)
    target_index = originals["track_ids"].tolist().index(target)
    delta = originals["motion"][pair, target_index]
    if not originals["fit_valid"][pair] or abs(delta[4]) < 0.004 or delta[0] * sign <= 0:
        return None
    transformed_index = altered_features["track_ids"].tolist().index(target)
    if altered_features["motion"][pair, transformed_index, 0] * sign >= -0.003:
        return None
    for (images, tracks), values in ((original, originals), (altered, altered_features)):
        add_marker(images, tracks, target, pair)
        values["frames"] = np.stack([cv2.resize(im, (224, 224), interpolation=cv2.INTER_AREA)
                                     for im in images])
    return {
        "pair": pair, "track_id": target, "shifts_px": shifts,
        "image_answer": "right" if sign > 0 else "left",
        "relative_answer": "right" if delta[4] > 0 else "left",
    }, originals, altered_features


def prepare_one(job):
    record, previous_frames, output, method = job
    cv2.setNumThreads(1)
    cv2.setRNGSeed(42)
    name = record["id"]
    path = Path(record["video"])
    tracks = read_tracks(Path(record["tracks"]) if record.get("tracks") else None)
    metadata = output / "metadata" / f"{name}.json"
    if metadata.is_file():
        reports = json.loads(metadata.read_text())
        if all((output / mode / f"{name}.npz").is_file() for mode in SAMPLES):
            return name, reports
    fps, count, schedules, images = read_video(path, previous_frames)
    reports = {"dataset": record["dataset"], "track_source": record.get("track_source", "unavailable"),
               "method": method, "sampling": {}}
    for mode, indices in schedules.items():
        sampled = [images[i] for i in indices]
        per_frame = [tracks[i] for i in indices]
        values = build_evidence(sampled, indices, per_frame, fps, method)
        info = dict(fps=fps, frame_count=count, frame_indices=np.array(indices, np.int64))
        save_arrays(output / mode / f"{name}.npz", **values, **info)
        reports["sampling"][mode] = dict(passing_background=int(values["fit_valid"].sum()),
                                          valid_tracks=int(values["local_valid"].sum()), weak_pair=values["weak_pair"])
        if mode == "paired" and record["split"] == "train":
            pair = build_training_pair(sampled, indices, per_frame, fps, values, method)
            if pair is not None:
                aux, original, shifted = pair
                for suffix, bundle in (("original", original), ("shift", shifted)):
                    save_arrays(output / "aux" / f"{name}_{suffix}.npz", **bundle, **info)
                reports["training_pair"] = aux
    save_json(metadata, reports)
    return name, reports


def make_tduav_records(args):
    split = json.loads((args.protocol / "split.json").read_text())
    if split["dev"] != split["test"] or len(set(split["train"]) & set(split["test"])):
        raise ValueError("Expected the established shared TDUAV protocol")
    result = []
    for role in ("train", "test"):
        for name in split[role]:
            index = int(name.rsplit("-", 1)[1])
            tracks = args.reproduction / ("train_gt_links" if index <= 200 else "prepared/reviewed_tracks")
            result.append(dict(id=name, dataset="tduav", split=role,
                               video=str(args.videos / f"{name}.mp4"), tracks=str(tracks / f"{name}.txt"),
                               track_source="public_gt" if index <= 200 else "reviewed_proxy"))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--protocol", type=Path)
    parser.add_argument("--reproduction", type=Path)
    parser.add_argument("--videos", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--method", choices=("lk", "ecc"), default="lk")
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    if args.manifest is None and not all((args.protocol, args.reproduction, args.videos)):
        parser.error("Provide a manifest or the three TDUAV input paths")
    records = json.loads(args.manifest.read_text()) if args.manifest else make_tduav_records(args)
    if len({r["id"] for r in records}) != len(records):
        raise ValueError("Video identifiers must be distinct across datasets")
    for folder in (*SAMPLES, "aux", "metadata"):
        (args.output / folder).mkdir(parents=True, exist_ok=True)
    settings = {"method": args.method, "records": records}
    settings_file = args.output / "input_manifest.json"
    if settings_file.exists() and json.loads(settings_file.read_text()) != settings:
        raise ValueError("Existing cache belongs to different inputs or background method")
    save_json(settings_file, settings)
    work = []
    for record in records:
        old = None
        if args.reproduction and record["dataset"] == "tduav":
            with np.load(args.reproduction / "baselines/frames" / f"{record['id']}.npz") as values:
                old = values["frame_indices"].tolist()
        work.append((record, old, args.output, args.method))
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        reports = {}
        for name, report in pool.map(prepare_one, work):
            reports[name] = report
            if len(reports) % 25 == 0:
                print(f"Prepared {len(reports)}/{len(records)} videos", flush=True)
    save_json(args.output / "report.json", reports)
    print(f"Prepared {len(reports)} videos, {sum('training_pair' in r for r in reports.values())} training pairs",
          flush=True)


if __name__ == "__main__":
    main()
