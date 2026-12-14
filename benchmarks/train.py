"""Train and evaluate the matched single-question Qwen3.5 motion experiments."""

import argparse
import json
import os
import random
import shutil
import time
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file, save_file

from model import CachedVideoQwen, MotionEvidence, multimodal_outputs
from common import keep_checkpoints, save_json
from protocol import (REPRO, build_items, diagnostic_items, eval_items, joint_plateau, pack_groups,
                      rank_predictions, ranked, selection_metrics)
from vision_cache import QUESTION_SLOT
from baselines import run_baseline as original


CONFIGS = {
    "base_uniform":    ("uniform", "off", "off", "off", False, False),
    "base_paired":     ("paired",  "off", "off", "off", False, False),
    "crop_paired":     ("paired",  "mean", "off", "fixed", False, False),
    "full_uniform":    ("uniform", "difference", "corrected", "question", True, True),
    "full_paired":     ("paired",  "difference", "corrected", "question", True, True),
    "no_local":        ("paired",  "off", "corrected", "question", True, True),
    "no_motion":       ("paired",  "difference", "off", "question", True, True),
    "fixed_query":     ("paired",  "difference", "corrected", "fixed", True, True),
    "mean_local":      ("paired",  "mean", "corrected", "question", True, True),
    "raw_motion":      ("paired",  "difference", "raw", "question", True, True),
    "no_local_raw_motion": ("paired", "off", "raw", "question", True, True),
    "identity_fallback": ("paired", "difference", "ungated", "question", True, True),
    "no_span_loss":    ("paired",  "difference", "corrected", "question", False, True),
    "no_pair_loss":    ("paired",  "difference", "corrected", "question", True, False),
}


class Samples:
    def __init__(self, cache, vision, tokenizer):
        self.cache = cache
        self.vision = vision
        self.tokenizer = tokenizer
        self.geo_keys = ("local_quality", "local_valid", "motion", "motion_valid", "fit_valid")

    @lru_cache(maxsize=640)
    def read_clip(self, mode, name):
        path = self.vision / mode / name
        metadata = json.loads(path.with_suffix(".json").read_text())
        stored = load_file(path.with_suffix(".safetensors"))
        return stored["tokens"], stored["grid"], metadata

    @lru_cache(maxsize=160)
    def read_evidence(self, mode, name, need_local):
        with np.load(self.cache / mode / f"{name}.npz") as arrays:
            p = {key: torch.from_numpy(arrays[key]) for key in self.geo_keys}
            if need_local:
                p["crops"] = torch.from_numpy(arrays["crops"])
            idx = arrays["frame_indices"].tolist()
        return p, idx

    @lru_cache(maxsize=20000)
    def encode(self, item):
        name = item.variant or item.video
        tokens, grid, meta = self.read_clip(item.cache_mode, name)
        text = item.question if item.sample_id else "Answer in concise English. " + item.question
        prompt = meta["prompt"].replace(QUESTION_SLOT, text)
        ids = self.tokenizer.encode(prompt, add_special_tokens=False)
        mm = torch.tensor(ids, dtype=torch.long).eq(meta["video_token_id"]).to(torch.int32) * 2
        if int(mm.count_nonzero()) != len(tokens):
            raise RuntimeError(f"Mismatch between native features and question prompt for {name}")
        answer = self.tokenizer.encode(item.answer if item.sample_id else " ".join(item.answer.split()), add_special_tokens=False)
        expected = torch.tensor(answer + [self.tokenizer.eos_token_id], dtype=torch.long)
        question = torch.tensor(self.tokenizer.encode(item.question, add_special_tokens=False), dtype=torch.long)
        return torch.tensor(ids, dtype=torch.long), mm, expected, tokens, grid, question

    def pack(self, items, branch, train):
        groups = [self.encode(item) for item in items]
        lengths = [len(g[0]) + (len(g[2]) if train else 0) for g in groups]
        pad = self.tokenizer.pad_token_id
        ids = torch.full((len(items), max(lengths)), pad, dtype=torch.long)
        types = torch.zeros_like(ids, dtype=torch.int32)
        labels = torch.full_like(ids, -100)
        mask = torch.zeros_like(ids)
        q_ids = torch.full((len(items), max(len(g[-1]) for g in groups)), pad, dtype=torch.long)
        q_mask = torch.zeros_like(q_ids)
        for i, (length, group) in enumerate(zip(lengths, groups, strict=True)):
            prompt, mm, answer, _, _, question = group
            start = ids.shape[1] - length
            end = start + len(prompt)
            ids[i, start:end] = prompt
            types[i, start:end] = mm
            mask[i, start:] = 1
            q_ids[i, :len(question)] = question
            q_mask[i, :len(question)] = 1
            if train:
                ids[i, end:] = answer
                labels[i, end:] = answer
        inputs = dict(input_ids=ids.cuda(), attention_mask=mask.cuda(), mm_token_type_ids=types.cuda(),
                      video_grid_thw=torch.cat([g[4] for g in groups]).cuda())
        tokens = torch.stack([g[3] for g in groups]).cuda()
        aux = edges = None
        indices = None
        if branch is not None:
            cache = [self.read_evidence(row.cache_mode, row.variant or row.video,
                                        branch.local_encoder is not None) for row in items]
            aux = {key: torch.stack([row[0][key] for row in cache]).cuda() for key in cache[0][0]}
            indices = [row[1] for row in cache]
            edges = q_ids.cuda(), q_mask.cuda()
        return inputs, tokens, labels.cuda(), aux, edges, indices, max(len(g[2]) for g in groups)


def microbatches(rows, pairs, capacity):
    pair_at = {a: (b, flip) for a, b, flip in pairs}
    units = []
    i = 0
    while i < len(rows):
        if i in pair_at:
            j, flip = pair_at[i]
            units.append((rows[i:j + 1], flip))
            i = j + 1
        else:
            units.append((rows[i:i + 1], None))
            i += 1
    return pack_groups(units, capacity)


def attach(model, branch, inputs, tokens, aux, q):
    weights = reference = None
    if branch is not None:
        q_ids, q_mask = q
        with torch.no_grad():
            question = model.get_input_embeddings()(q_ids)
            question = (question * q_mask.unsqueeze(-1)).sum(1) / q_mask.sum(1, keepdim=True).clamp_min(1)
        tokens, weights, reference = branch(tokens, question, aux)
    return {**inputs, "mm_encoder_outputs": multimodal_outputs(tokens)}, weights, reference


def batch_loss(model, branch, cache, rows, pairs, use_span, use_pair, direction_ids, sequence_mean=False):
    inputs, tokens, labels, aux, q, _, tail = cache.pack(rows, branch, train=True)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        inputs, weights, reference = attach(model, branch, inputs, tokens, aux, q)
        output = model(**inputs, use_cache=False, logits_to_keep=tail + 1)
        logits = output.logits.float()
        y = labels[:, -tail:]
        shifted = logits[:, :-1].reshape(-1, logits.shape[-1])
        if sequence_mean:
            token_losses = torch.nn.functional.cross_entropy(shifted, y.reshape(-1), reduction="none")
            loss = (token_losses.reshape_as(y).sum(dim=1) / y.ne(-100).sum(dim=1)).mean()
        else:
            loss = torch.nn.functional.cross_entropy(shifted, y.reshape(-1))
        if use_span:
            example = [i for i, row in enumerate(rows) if row.evidence >= 0]
            if example:
                spans = [rows[i].evidence for i in example]
                loss = loss - 0.2 * weights[example, spans].clamp_min(1e-7).log().mean()
            example = [i for i, row in enumerate(rows) if row.reference_type >= 0]
            if example:
                target = torch.tensor([rows[i].reference_type for i in example], device=logits.device)
                loss = loss + 0.1 * torch.nn.functional.cross_entropy(reference[example], target)
        if use_pair and pairs:
            starts = logits.shape[1] - (y != -100).sum(1) - 1
            entries = []
            for a, b, flip in pairs:
                left = logits[a, starts[a], direction_ids].log_softmax(dim=-1)
                right = logits[b, starts[b], direction_ids].log_softmax(dim=-1)
                if flip:
                    right = right.flip(0)
                average = torch.logaddexp(left, right) - np.log(2)
                entries.append(0.5 * ((left.exp() * (left - average)).sum()
                                      + (right.exp() * (right - average)).sum()))
            loss = loss + 0.1 * torch.stack(entries).mean()
    return loss


@torch.inference_mode()
def evaluate(model, branch, cache, rows, batch_size, output, max_tokens, redactions=None):
    model.eval()
    if branch is not None:
        branch.eval()
    out = output.with_suffix(".tmp.jsonl")
    torch.cuda.synchronize()
    started = time.monotonic()
    with out.open("w", encoding="utf-8") as stream:
        for i in range(0, len(rows), batch_size):
            group = rows[i:i + batch_size]
            inputs, cached, _, aux, q, indices, _ = cache.pack(group, branch, train=False)
            if redactions is not None:
                buckets = cached.reshape(cached.shape[0], 4, -1, cached.shape[-1])
                for j, row in enumerate(group):
                    pair = redactions[row.video]
                    buckets[j, pair].zero_()
                    if aux is not None:
                        for field in ("motion", "motion_valid", "fit_valid"):
                            aux[field][j, pair].zero_()
                        for field in ("crops", "local_valid", "local_quality"):
                            if field in aux:
                                aux[field][j, pair * 2:pair * 2 + 2].zero_()
            with torch.autocast("cuda", dtype=torch.bfloat16):
                inputs, weights, reference = attach(model, branch, inputs, cached, aux, q)
                generated = model.generate(**inputs, max_new_tokens=max_tokens, do_sample=False,
                                           pad_token_id=cache.tokenizer.pad_token_id,
                                           use_cache=True)
            prompt_len = inputs["input_ids"].shape[1]
            texts = cache.tokenizer.batch_decode(generated[:, prompt_len:], skip_special_tokens=True)
            for j, (row, answer) in enumerate(zip(group, texts, strict=True)):
                record = {"video_id": row.video, "task": row.task, "question": row.question,
                          "reference": row.answer, "prediction": answer.strip() if row.sample_id else " ".join(answer.split()),
                          "provenance": row.provenance}
                if row.sample_id:
                    record.update(sample_id=row.sample_id, track=row.task, sequence_id=row.video)
                if weights is not None:
                    pair = int(weights[j].argmax())
                    record["evidence_frames_zero_based"] = indices[j][2 * pair:2 * pair + 2]
                    record["evidence_weights"] = weights[j].tolist()
                    record["predicted_reference"] = ("image", "background")[int(reference[j].argmax())]
                print(json.dumps(record, ensure_ascii=False), file=stream)
    torch.cuda.synchronize()
    os.replace(out, output)
    return (time.monotonic() - started) / len(rows)


def checkpoint(model, branch, optimizer, scheduler, output, epoch, history):
    directory = output / f"epoch_{epoch:02d}"
    directory.mkdir(exist_ok=True)
    model.save_pretrained(directory / "adapter")
    if branch is not None:
        save_file({key: value.detach().cpu().contiguous() for key, value in branch.state_dict().items()},
                  directory / "motion_evidence.safetensors")
    info = {"branch": branch.state_dict() if branch is not None else None,
            "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(),
            "rng": torch.get_rng_state(), "cuda_rng": torch.cuda.get_rng_state(),
            "history": history, "epoch": epoch}
    temporary = output / "latest.tmp.pt"
    torch.save(info, temporary)
    os.replace(temporary, output / "latest.pt")


def restore(model, branch, output, optimizer, scheduler):
    if not (output / "latest.pt").exists():
        return [], 0
    saved = torch.load(output / "latest.pt", map_location="cpu", weights_only=True)
    epoch = saved["epoch"]
    directory = output / f"epoch_{epoch:02d}"
    original.set_peft_model_state_dict(model, load_file(directory / "adapter/adapter_model.safetensors"))
    if branch is not None:
        branch.load_state_dict(saved["branch"])
    optimizer.load_state_dict(saved["optimizer"])
    scheduler.load_state_dict(saved["scheduler"])
    torch.set_rng_state(saved["rng"])
    torch.cuda.set_rng_state(saved["cuda_rng"])
    return saved["history"], epoch


def evaluate_epoch(args, model, branch, samples, evaluation, epoch):
    directory = args.output / f"epoch_{epoch:02d}"
    predictions = directory / "test_predictions.jsonl"
    seconds = evaluate(model, branch, samples, evaluation, args.eval_batch, predictions,
                       8 if args.smoke else args.max_tokens)
    if args.smoke:
        print(f"Smoke test generated {len(evaluation)} answers in {seconds*len(evaluation):.2f}s", flush=True)
        return
    with predictions.open(encoding="utf-8") as handle:
        if sum(1 for _ in handle) != len(evaluation):
            raise ValueError("Evaluation coverage mismatch")
    score = {"epoch": epoch, **selection_metrics(args, predictions, rank_predictions(predictions), seconds)}
    save_json(directory / "selection_score.json", score)
    print("Evaluation", json.dumps(score), flush=True)


def load_choice(model, branch, checkpoint):
    original.set_peft_model_state_dict(model, load_file(checkpoint / "adapter/adapter_model.safetensors"))
    if branch is not None:
        branch.load_state_dict(load_file(checkpoint / "motion_evidence.safetensors"))


def diagnostic_redactions(args):
    if not args.redact:
        return None
    rows = [json.loads(line) for line in args.redact_from.read_text().splitlines()]
    predictions = {row["video_id"]: row for row in rows if row["task"] == "real_direction"}
    output = {}
    for item in json.loads(args.diagnostic.read_text())["cases"]:
        name = item["video_id"]
        support = item["reviewed_evidence_pairs"]
        if not support or name not in predictions:
            continue
        indices = item["frame_indices"]
        observed = predictions[name].get("evidence_frames_zero_based")
        matches = [j for j in range(4) if indices[j*2:j*2+2] == observed]
        if len(matches) != 1:
            continue
        selected = matches[0]
        alternatives = [j for j in range(4) if j != selected and j not in support]
        if alternatives:
            output[name] = selected if args.redact == "selected" else alternatives[0]
    if not output:
        raise ValueError("No reviewed video has both a selected and a comparison pair")
    return output


def args_from_command():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--protocol", type=Path, default=REPRO / "baselines/shared_seed42_grouped")
    parser.add_argument("--cache", type=Path, default=Path("cache/tduav"))
    parser.add_argument("--vision", type=Path, default=Path("cache/vision"))
    parser.add_argument("--variant", choices=CONFIGS, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--judge", type=int, nargs="+", default=(6, 9, 12))
    parser.add_argument("--micro", type=int, default=8)
    parser.add_argument("--effective", type=int, default=16)
    parser.add_argument("--eval-batch", type=int, default=8)
    parser.add_argument("--max-tokens", type=int, default=80)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--joint", action="store_true")
    parser.add_argument("--diagnostic", type=Path)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--redact", choices=("selected", "control"))
    parser.add_argument("--redact-from", type=Path)
    return parser.parse_args()


def main():
    args = args_from_command()
    if not (2 <= args.micro <= args.effective):
        raise ValueError("Microbatch must fit at least a video pair and fit the effective batch")
    args.output.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(42)
    torch.set_num_threads(3)
    torch.set_float32_matmul_precision("high")
    if bool(args.diagnostic) != bool(args.checkpoint):
        raise ValueError("Diagnostic mode requires a reviewed manifest and checkpoint")
    if bool(args.redact) != bool(args.redact_from) or (args.redact and not args.diagnostic):
        raise ValueError("Evidence redaction requires diagnostic mode and the original predictions")
    if args.joint:
        args.epochs, args.judge = 36, range(6, 37, 6)
    if not args.smoke and (not args.judge or any(not 1 <= epoch <= args.epochs for epoch in args.judge)):
        raise ValueError("Judge epochs must be within the training schedule")
    spec = {"variant": args.variant, "epochs": args.epochs, "judge": list(args.judge),
            "micro": args.micro, "effective": args.effective, "eval_batch": args.eval_batch,
            "max_tokens": args.max_tokens, "smoke": args.smoke,
            "model": str(args.model.resolve()), "protocol": str(args.protocol.resolve())}
    if args.joint:
        spec["joint"] = True
    if args.diagnostic:
        spec["diagnostic"] = str(args.diagnostic.resolve())
        spec["checkpoint"] = str(args.checkpoint.resolve())
        if args.redact:
            spec["redact"] = args.redact
            spec["redact_from"] = str(args.redact_from.resolve())
    path = args.output / "experiment.json"
    if path.exists():
        saved = json.loads(path.read_text())
        for key in ("micro", "eval_batch"):
            saved[key] = spec[key]
        if saved != spec:
            raise ValueError("Existing run uses different settings")
    save_json(path, spec)

    mode, local, motion, fusion, use_span, use_pair = CONFIGS[args.variant]
    if not args.diagnostic:
        train, evaluation, split = build_items(args.protocol, args.cache, mode, args.joint)
        save_json(args.output / "split.json", split)
    model_args = argparse.Namespace(model=args.model, backbone="qwen35_4b", phase="shared",
                                    gradient_checkpointing=False)
    original.BACKBONES["qwen35_4b"] = CachedVideoQwen
    model, processor = original.setup(model_args)
    branch = (None if fusion == "off" else MotionEvidence(
        model.config.text_config.hidden_size, local, motion, fusion
    ).cuda())
    samples = Samples(args.cache, args.vision, processor.tokenizer)
    if args.diagnostic:
        load_choice(model, branch, args.checkpoint)
        rows = diagnostic_items(args.diagnostic)
        masks = diagnostic_redactions(args)
        if masks is not None:
            rows = [row for row in rows if row.task == "real_direction" and row.video in masks]
            save_json(args.output / "masked_video_tokens_and_pairs.json", masks)
        evaluate(model, branch, samples, rows, args.eval_batch,
                 args.output / "diagnostic_predictions.jsonl", 12, masks)
        return
    params = [p for p in model.parameters() if p.requires_grad]
    param_groups = [{"params": params, "lr": 2e-5}]
    if branch is not None:
        extra = list(branch.parameters())
        params += extra
        param_groups = [{"params": [p for p in model.parameters() if p.requires_grad], "lr": 2e-5},
                        {"params": extra, "lr": 1e-4}]
    save_json(args.output / "data_counts.json", {"train_rows": sum(len(r) for r, _ in train),
                                                "train_pairs": sum(f is not None for _, f in train),
                                                "evaluation_rows": len(evaluation),
                                                "added_parameters": sum(p.numel() for p in branch.parameters()) if branch else 0})
    optimizer = torch.optim.AdamW(param_groups, fused=True)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda step: min(1.0, (step + 1) / 8))
    direction_ids = []
    for label in ("left", "right"):
        ids = processor.tokenizer.encode(label, add_special_tokens=False)
        if len(ids) != 1:
            raise ValueError(f"Direction label does not have one native token: {label}")
        direction_ids.append(ids[0])
    history, trained = restore(model, branch, args.output, optimizer, scheduler)
    if args.smoke:
        qa = [g for g in train if g[1] is not None]
        train = train[:4] + qa[:2]
        evaluation = evaluation[:6]
    if trained and (args.smoke or trained in args.judge):
        directory = args.output / f"epoch_{trained:02d}"
        completed = directory / ("test_predictions.jsonl" if args.smoke else "selection_score.json")
        if not completed.exists():
            evaluate_epoch(args, model, branch, samples, evaluation, trained)
        if args.smoke:
            return
    stop = trained if args.joint and joint_plateau(ranked(args.output)) else args.epochs
    for epoch in range(trained + 1, (1 if args.smoke else stop) + 1):
        now = time.monotonic()
        model.train()
        if branch is not None:
            branch.train()
        order = list(train)
        random.Random(42 + epoch).shuffle(order)
        total, count = 0.0, 0
        for step, (rows, pairs) in enumerate(pack_groups(order, args.effective), 1):
            for subrows, subpairs in microbatches(rows, pairs, args.micro):
                loss = batch_loss(model, branch, samples, subrows, subpairs, use_span, use_pair,
                                  direction_ids)
                if not torch.isfinite(loss):
                    raise RuntimeError(f"Nonfinite training loss at epoch {epoch} step {step}")
                (loss * len(subrows) / len(rows)).backward()
                total += float(loss.detach()) * len(subrows)
                count += len(subrows)
            torch.nn.utils.clip_grad_norm_(params, 1, error_if_nonfinite=True)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad(set_to_none=True)
            if step % 25 == 0 or args.smoke:
                print(f"Epoch {epoch}, update {step}, running loss {total / count:.4f}", flush=True)
        log = {"epoch": epoch, "train_loss": total / count, "updates": step, "samples": count,
               "seconds": round(time.monotonic() - now, 2),
               "peak_gib": round(torch.cuda.max_memory_allocated() / 2 ** 30, 2)}
        history.append(log)
        checkpoint(model, branch, optimizer, scheduler, args.output, epoch, history)
        save_json(args.output / "history.json", history)
        print(json.dumps(log), flush=True)
        if args.smoke or epoch in args.judge:
            evaluate_epoch(args, model, branch, samples, evaluation, epoch)
            if args.smoke:
                return
            if args.joint and joint_plateau(ranked(args.output)):
                keep_checkpoints(args.output, epoch)
                break
        keep_checkpoints(args.output, epoch)
    candidates = ranked(args.output)
    winner = max(candidates, key=lambda x: (x["motion_acc"], x["vqa_acc"], -x["epoch"]))
    picked = args.output / f"epoch_{winner['epoch']:02d}"
    if args.joint:
        load_choice(model, branch, picked)
        refs = json.loads((args.protocol / "test_reviewed.json").read_text())
        test = eval_items(split["test"], mode, refs)
        predictions = args.output / "test_predictions.jsonl"
        seconds = evaluate(model, branch, samples, test, args.eval_batch, predictions, args.max_tokens)
        save_json(args.output / "test_selection_metrics.json",
                  selection_metrics(args, predictions, rank_predictions(predictions), seconds))
    else:
        shutil.copy2(picked / "test_predictions.jsonl", args.output / "test_predictions.jsonl")
    save_json(args.output / "checkpoint_ranking.json",
              {"selected": winner, "candidates": candidates, "shared_eval": True})


if __name__ == "__main__":
    main()
