"""Cache the frozen Qwen3.5 video tower and its native prompt for every clip."""

import argparse
import os
import time
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import save_file
from transformers import AutoProcessor, Qwen3_5ForConditionalGeneration
from transformers.video_utils import VideoMetadata

from common import save_json

QUESTION_SLOT = "Which question should be answered?"


def encode_native(processor, frames, total, fps, indices):
    messages = [{"role": "user", "content": [{"type": "video"}, {"type": "text", "text": QUESTION_SLOT}]}]
    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True,
                                         enable_thinking=False)
    metadata = VideoMetadata(total_num_frames=total, fps=fps, frames_indices=indices)
    return processor(text=[text], videos=[frames], return_tensors="pt",
                     do_sample_frames=False, video_metadata=[metadata])


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--modes", nargs="+", default=("uniform", "paired", "aux"))
    parser.add_argument("--limit", type=int, default=0)
    return parser.parse_args()


@torch.inference_mode()
def main():
    args = parse_args()
    torch.set_num_threads(3)
    torch.set_float32_matmul_precision("high")
    tokenizer = AutoProcessor.from_pretrained(args.model, local_files_only=True)
    model = Qwen3_5ForConditionalGeneration.from_pretrained(
        args.model, local_files_only=True, dtype=torch.bfloat16, device_map={"": 0},
        attn_implementation="sdpa",
    ).eval()
    video_id = model.config.video_token_id
    for mode in args.modes:
        target = args.output / mode
        target.mkdir(parents=True, exist_ok=True)
        clock = time.monotonic()
        files = sorted((args.source / mode).glob("*.npz"))
        if args.limit:
            files = files[:args.limit]
        for i, path in enumerate(files, 1):
            tensor_path = target / f"{path.stem}.safetensors"
            info_path = target / f"{path.stem}.json"
            if tensor_path.is_file() and info_path.is_file():
                continue
            with np.load(path) as data:
                indices = data["frame_indices"].tolist()
                encoded = encode_native(tokenizer, data["frames"], int(data["frame_count"]),
                                        float(data["fps"]), data["frame_indices"].tolist())
            ids = encoded["input_ids"][0]
            expected = ids == video_id
            if not torch.equal(encoded["mm_token_type_ids"][0] == 2, expected):
                raise ValueError("Native processor video token types have changed")
            text = tokenizer.tokenizer.decode(ids.tolist(), skip_special_tokens=False,
                                              clean_up_tokenization_spaces=False)
            if text.count(QUESTION_SLOT) != 1 or tokenizer.tokenizer.encode(
                text, add_special_tokens=False
            ) != ids.tolist():
                raise ValueError("A native prompt cannot be reconstructed from the cached template")
            grid = encoded["video_grid_thw"]
            if int(grid[0, 0]) != len(indices) // 2:
                raise ValueError(f"Unexpected count of temporal feature groups for {path}")
            features = model.get_video_features(
                encoded["pixel_values_videos"].cuda(), grid.cuda(), return_dict=True
            ).pooler_output[0].cpu().contiguous()
            if features.shape[0] != int(expected.sum()):
                raise ValueError("Cached feature count differs from the native video placeholders")
            temporary = tensor_path.with_suffix(".tmp.safetensors")
            save_file({"tokens": features, "grid": grid}, temporary)
            os.replace(temporary, tensor_path)
            save_json(info_path, {"prompt": text, "video_token_id": video_id,
                                  "tokens": len(features), "model": str(args.model.resolve())})
            if i % 50 == 0 or i == len(files):
                print(f"{mode}: {i}/{len(files)} frozen videos in {time.monotonic()-clock:.1f}s",
                      flush=True)


if __name__ == "__main__":
    main()
