"""Matched video-only LoRA runs for the external multimodal baselines."""

import argparse
import inspect
import json
import os
import random
import time
from contextlib import contextmanager
from copy import deepcopy
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
from peft import LoraConfig, get_peft_model, set_peft_model_state_dict
from safetensors.torch import load_file
from transformers import AutoConfig, AutoModel, AutoModelForCausalLM, AutoProcessor, AutoTokenizer

from common import keep_checkpoints, save_json
from fetch import MODELS
from protocol import (REPRO, build_items, eval_items, joint_plateau, pack_groups,
                   rank_predictions, ranked, selection_metrics)

BASELINES = ("qwen2vl_2b", "video_llava", *MODELS)
CUSTOM = {"internvl2_8b", "internvl35_8b", "molmo2_8b", "internvideo3_8b"}
TIMESTAMPED = {"qwen3vl_4b", "internvideo3_8b", "molmo2_8b", "gemma4_e4b"}
CONTEXT = "<IMG_CONTEXT>"


class VideoBaseline:
    def __init__(self, name, path, use_checkpointing=True, expected_frames=None):
        self.name = name
        self.expected_frames = expected_frames
        self.path = path
        self.internvl = name.startswith("internvl")
        self.llava = name == "llava_video_7b"
        custom = name in CUSTOM
        options = dict(local_files_only=True, trust_remote_code=custom)
        if self.internvl:
            self.tokenizer = AutoTokenizer.from_pretrained(path, **options)
            backbone = AutoModel.from_pretrained(path, **options, torch_dtype=torch.bfloat16,
                                                 use_flash_attn=False, device_map={"": 0})
            if name == "internvl2_8b":
                from internvl_sdpa import enable_sdpa

                count = enable_sdpa(backbone.language_model)
                print(f"InternLM2 uses PyTorch SDPA in {count} language layers", flush=True)
            else:
                backbone.language_model.config._attn_implementation = "sdpa"
            self.tokenizer.model_max_length = backbone.language_model.config.max_position_embeddings
            backbone.img_context_token_id = self.tokenizer.convert_tokens_to_ids(CONTEXT)
            if backbone.img_context_token_id == self.tokenizer.unk_token_id:
                raise ValueError("Missing native InternVL context token")
        elif self.llava:
            from llava.model.builder import load_pretrained_model

            self.tokenizer, backbone, self.processor, _ = load_pretrained_model(
                str(path), None, "llava_qwen", attn_implementation="sdpa",
                torch_dtype="bfloat16", device_map={"": 0},
            )
        else:
            self.processor = AutoProcessor.from_pretrained(path, **options)
            self.tokenizer = self.processor.tokenizer
            if name == "internvideo3_8b":
                cls = AutoModelForCausalLM
            else:
                from transformers import AutoModelForImageTextToText

                cls = AutoModelForImageTextToText
            if name == "video_llava":
                config = AutoConfig.from_pretrained(path, local_files_only=True)
                rope = config.text_config.rope_parameters
                config.text_config.rope_parameters = {**rope, "rope_type": "dynamic", "factor": 4.0}
                self.tokenizer.model_max_length = 4 * config.text_config.max_position_embeddings
                options["config"] = config
            backbone = cls.from_pretrained(path, **options, dtype=torch.bfloat16, device_map={"": 0},
                                          attn_implementation="sdpa")
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        if name == "gemma4_e4b":
            get_video_features = backbone.model.get_video_features

            def single_video_features(pixel_values_videos, video_position_ids,
                                      num_frames_per_video=None, **kwargs):
                # This adapter encodes one video per forward. Current Gemma drops
                # the explicit count between its language adapter and the vision encoder.
                if num_frames_per_video is None:
                    num_frames_per_video = torch.tensor([pixel_values_videos.shape[0]],
                                                        device=pixel_values_videos.device)
                return get_video_features(pixel_values_videos, video_position_ids,
                                          num_frames_per_video=num_frames_per_video, **kwargs)

            backbone.model.get_video_features = single_video_features
        self.backbone = backbone
        parameters = inspect.signature(backbone.forward).parameters
        self.logits_argument = next((key for key in ("logits_to_keep", "num_logits_to_keep")
                                     if key in parameters), None)
        excluded = {"vision_tower", "vision_model", "visual", "vision_backbone", "vision_encoder",
                    "multi_modal_projector", "mm_projector", "video_tower", "vision_embed_tokens",
                    "audio_tower", "audio_encoder", "merger"}
        attention = {"q_proj", "k_proj", "v_proj", "o_proj", "qkv_proj", "wqkv", "att_proj",
                     "attn_out", "q_a_proj", "q_b_proj", "kv_a_proj_with_mqa", "kv_b_proj"}
        targets = [key for key, layer in backbone.named_modules()
                   if isinstance(layer, torch.nn.Linear) and key.rsplit(".", 1)[-1] in attention
                   and not excluded.intersection(key.split("."))]
        if not targets:
            raise ValueError(f"No recognized language attention projections in {name}")
        self.model = get_peft_model(backbone, LoraConfig(
            r=16, lora_alpha=32, lora_dropout=0.05, target_modules=targets, bias="none",
        ))
        if use_checkpointing:
            self.model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        self.model.print_trainable_parameters()
        self.targets = targets

    def pixels_internvl(self, rgb):
        from PIL import Image

        size = self.backbone.config.force_image_size or self.backbone.config.vision_config.image_size
        pixels = [np.array(Image.fromarray(frame).resize((size, size), Image.Resampling.BICUBIC))
                  for frame in rgb]
        values = torch.from_numpy(np.stack(pixels)).permute(0, 3, 1, 2).float() / 255
        return (values - torch.tensor([.485, .456, .406])[None, :, None, None]) / torch.tensor(
            [.229, .224, .225]
        )[None, :, None, None]

    def encode(self, rgb, meta, question):
        frame_count = len(rgb)
        if self.expected_frames is not None and frame_count != self.expected_frames:
            raise ValueError(f"Expected {self.expected_frames} input frames, received {frame_count}")
        text = question
        if self.internvl:
            template = self.backbone.conv_template.copy()
            template.system_message = self.backbone.system_message
            count = self.backbone.num_image_token
            films = "\n".join(f"Frame {i + 1}: <img>{CONTEXT * count}</img>" for i in range(frame_count))
            template.append_message(template.roles[0], films + "\n" + text)
            template.append_message(template.roles[1], None)
            native = self.tokenizer(template.get_prompt(), return_tensors="pt")
            token_count = int(native["input_ids"].eq(self.backbone.img_context_token_id).sum())
            if token_count != frame_count * count:
                raise ValueError("InternVL video prompt did not retain every native frame")
            return {"input_ids": native["input_ids"], "attention_mask": native["attention_mask"],
                    "pixel_values": self.pixels_internvl(rgb),
                    "image_flags": torch.ones((frame_count, 1), dtype=torch.long)}
        if self.llava:
            from llava.constants import DEFAULT_IMAGE_TOKEN, IMAGE_TOKEN_INDEX
            from llava.conversation import conv_templates
            from llava.mm_utils import tokenizer_image_token

            template = deepcopy(conv_templates["qwen_1_5"])
            template.append_message(template.roles[0], DEFAULT_IMAGE_TOKEN + "\n" + text)
            template.append_message(template.roles[1], None)
            prompt = tokenizer_image_token(template.get_prompt(), self.tokenizer, IMAGE_TOKEN_INDEX,
                                           return_tensors="pt").unsqueeze(0)
            pixels = self.processor.preprocess(rgb, return_tensors="pt")["pixel_values"]
            if pixels.shape[0] != frame_count:
                raise ValueError(f"LLaVA-Video retained {pixels.shape[0]} of {frame_count} frames")
            return {"input_ids": prompt, "attention_mask": torch.ones_like(prompt),
                    "images": [pixels], "modalities": ["video"]}
        if self.name == "video_llava":
            prompt = f"USER: <video>\n{text}\nASSISTANT:"
        else:
            chat = [{"role": "user", "content": [{"type": "video"}, {"type": "text", "text": text}]}]
            template = getattr(self.processor, "chat_template", None)
            options = {"enable_thinking": False} if "enable_thinking" in str(template) else {}
            prompt = self.processor.apply_chat_template(chat, tokenize=False, add_generation_prompt=True, **options)
        kwargs = {} if self.name == "video_llava" else {"do_sample_frames": False}
        if meta is not None:
            kwargs["video_metadata"] = [meta]
        inputs = self.processor(text=[prompt], videos=[rgb], return_tensors="pt", **kwargs)
        self.verify_video_inputs(inputs, frame_count)
        return {key: val for key, val in inputs.items() if isinstance(val, torch.Tensor)}

    def verify_video_inputs(self, inputs, frame_count):
        if "num_frames_per_video" in inputs:
            if int(inputs["num_frames_per_video"][0]) != frame_count:
                raise ValueError("Processor changed the supplied frame count")
            return
        if "video_grids" in inputs:
            if int(inputs["video_grids"][0][0]) != frame_count:
                raise ValueError("The pooled video grid lost input frames")
            return
        if "video_grid_thw" in inputs:
            groups = int(inputs["video_grid_thw"][0][0])
            patch = getattr(self.processor.video_processor, "temporal_patch_size", 1)
            expected = (frame_count + patch - 1) // patch
            if groups != expected:
                raise ValueError(f"Video grid holds {groups} groups, expected {expected} for {frame_count} frames")
            return
        for key in ("pixel_values_videos", "video_pixel_values", "videos"):
            if key in inputs:
                shape = tuple(inputs[key].shape)
                if frame_count not in shape[:3]:
                    raise ValueError(f"{key} {shape} does not expose {frame_count} frames")
                return
        if self.expected_frames is not None:
            raise ValueError(f"No verified temporal input found for {self.name}: {list(inputs.keys())}")

    @lru_cache(maxsize=48)
    def prepare(self, directory, mode, video, variant, question):
        with np.load(directory / mode / f"{variant or video}.npz") as source:
            meta = None
            if self.name in TIMESTAMPED:
                from transformers.video_utils import VideoMetadata

                meta = VideoMetadata(total_num_frames=int(source["frame_count"]), fps=float(source["fps"]),
                                     frames_indices=source["frame_indices"].tolist())
            text = question if question.startswith(("Task:", "Analysis Unit:")) else "Answer in concise English. " + question
            return self.encode(source["frames"], meta, text)

    def batch(self, directory, item, supervised=False):
        source = self.prepare(directory, item.cache_mode, item.video, item.variant, item.question)
        values = dict(source)
        if supervised:
            tokens = self.tokenizer.encode(item.answer, add_special_tokens=False)
            if not tokens or len(tokens) > 4096:
                raise ValueError(f"Invalid target length for {item.video}/{item.task}")
            answer = torch.tensor([tokens + [self.tokenizer.eos_token_id]], dtype=torch.long)
            prompt = values["input_ids"]
            values["input_ids"] = torch.cat((prompt, answer), dim=1)
            values["labels"] = torch.cat((torch.full_like(prompt, -100), answer), dim=1)
            values["attention_mask"] = torch.ones_like(values["input_ids"])
            for key in ("mm_token_type_ids", "token_type_ids"):
                if key in values:
                    values[key] = torch.cat((values[key], torch.zeros_like(answer, dtype=values[key].dtype)),
                                            dim=1)
        return {key: self.to_gpu(value) for key, value in values.items()}

    @staticmethod
    def to_gpu(value):
        if isinstance(value, torch.Tensor):
            return value.to(device="cuda", dtype=torch.bfloat16) if value.is_floating_point() else value.cuda()
        if isinstance(value, list):
            return [VideoBaseline.to_gpu(item) for item in value]
        return value

    @contextmanager
    def internvl_tail(self, count):
        if not self.internvl:
            yield
            return
        projection = self.backbone.language_model.get_output_embeddings()
        hook = projection.register_forward_pre_hook(
            lambda _module, args: (args[0][:, -count:], *args[1:]))
        try:
            yield
        finally:
            hook.remove()

    def loss(self, batch):
        if self.logits_argument is None and not self.internvl:
            return self.model(**batch, use_cache=False).loss
        inputs = dict(batch)
        targets = inputs.pop("labels")
        tail = int(targets.ne(-100).sum())
        if self.logits_argument is not None:
            inputs[self.logits_argument] = tail + 1
        with self.internvl_tail(tail + 1):
            logits = self.model(**inputs, use_cache=False).logits
        logits = logits[:, -(tail + 1):-1].float()
        return torch.nn.functional.cross_entropy(logits.reshape(-1, logits.shape[-1]),
                                                 targets[:, -tail:].reshape(-1))

    def generate(self, inputs, max_tokens):
        prompt = inputs["input_ids"].shape[-1]
        args = dict(inputs)
        if self.internvl:
            args.pop("image_flags")
        else:
            args["use_cache"] = True
        if self.llava:
            args["inputs"] = args.pop("input_ids")
        with self.internvl_tail(1):
            text = self.model.generate(**args, max_new_tokens=max_tokens, do_sample=False,
                                       pad_token_id=self.tokenizer.pad_token_id)
        if not (self.internvl or self.llava):
            text = text[:, prompt:]
        return self.tokenizer.batch_decode(text, skip_special_tokens=True)[0].strip()


@torch.inference_mode()
def evaluate(model, args, rows, output, max_tokens):
    model.model.eval()
    started = time.monotonic()
    temp = output.with_suffix(".tmp.jsonl")
    with temp.open("w", encoding="utf-8") as target:
        for row in rows:
            prediction = model.generate(model.batch(args.cache, row), max_tokens)
            print(json.dumps({"video_id": row.video, "task": row.task, "question": row.question,
                              "reference": row.answer, "prediction": prediction,
                              "provenance": row.provenance}), file=target)
    os.replace(temp, output)
    return (time.monotonic() - started) / len(rows)


def judge(model, args, evaluation, epoch):
    folder = args.output / f"epoch_{epoch:02d}"
    predictions = folder / "test_predictions.jsonl"
    seconds = evaluate(model, args, evaluation, predictions, 8 if args.smoke else args.max_tokens)
    if args.smoke:
        print(f"Generated {len(evaluation)} offline smoke answers", flush=True)
        return
    metrics = {"epoch": epoch, **selection_metrics(args, predictions, rank_predictions(predictions), seconds)}
    save_json(folder / "selection_score.json", metrics)
    print("Evaluation", json.dumps(metrics), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--name", choices=BASELINES, required=True)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--protocol", type=Path, default=REPRO / "baselines/shared_seed42_grouped")
    parser.add_argument("--cache", type=Path, default=Path("cache/tduav"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--sampling", choices=("paired", "uniform"), default="paired")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--joint", action="store_true")
    parser.add_argument("--pilot", action="store_true", help="Match the 12-epoch TDUAV pilot")
    parser.add_argument("--max-tokens", type=int, default=80)
    parser.add_argument("--frames", type=int, choices=(8, 16, 24, 32))
    parser.add_argument("--no-gradient-checkpointing", action="store_true")
    args = parser.parse_args()
    if args.pilot and (args.joint or args.smoke):
        parser.error("--pilot must run on the shared TDUAV pilot protocol")
    args.output.mkdir(parents=True, exist_ok=True)
    spec = {key: str(value.resolve()) if isinstance(value, Path) else value
            for key, value in vars(args).items()}
    if not args.pilot:
        del spec["pilot"]
    settings = args.output / "experiment.json"
    if settings.is_file() and json.loads(settings.read_text()) != spec:
        raise ValueError("Output exists for another baseline setup")
    save_json(settings, spec)
    torch.manual_seed(42)
    torch.set_num_threads(3)
    torch.set_float32_matmul_precision("high")
    train, evaluation, splits = build_items(args.protocol, args.cache, args.sampling, args.joint)
    save_json(args.output / "split.json", splits)
    model = VideoBaseline(args.name, args.model, not args.no_gradient_checkpointing, args.frames)
    save_json(args.output / "lora_targets.json", model.targets)
    params = [p for p in model.model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=2e-5, fused=True)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda step: min(1.0, (step + 1) / 8))
    state = args.output / "latest.pt"
    epoch, history = 0, []
    if state.exists():
        info = torch.load(state, map_location="cpu", weights_only=True)
        epoch, history = info["epoch"], info["history"]
        weights = args.output / f"epoch_{epoch:02d}/adapter/adapter_model.safetensors"
        set_peft_model_state_dict(model.model, load_file(weights))
        optimizer.load_state_dict(info["optimizer"])
        scheduler.load_state_dict(info["scheduler"])
        torch.set_rng_state(info["rng"])
        torch.cuda.set_rng_state(info["cuda_rng"])
    if args.smoke:
        train, evaluation = train[:4], evaluation[:3]
    judge_epochs = (1,) if args.smoke else (6, 9, 12) if args.pilot else (6, 12, 18, 24, 30, 36)
    if epoch and epoch in judge_epochs:
        folder = args.output / f"epoch_{epoch:02d}"
        complete = folder / ("test_predictions.jsonl" if args.smoke else "selection_score.json")
        if not complete.exists():
            judge(model, args, evaluation, epoch)
    ceiling = epoch if joint_plateau(ranked(args.output)) else judge_epochs[-1]
    for step in range(epoch + 1, ceiling + 1):
        started = time.monotonic()
        model.model.train()
        order = list(train)
        random.Random(42 + step).shuffle(order)
        running, items = 0.0, 0
        for n, (rows, _) in enumerate(pack_groups(order, 16), 1):
            for row in rows:
                batch = model.batch(args.cache, row, supervised=True)
                loss = model.loss(batch)
                if loss is None or not torch.isfinite(loss):
                    raise RuntimeError(f"Invalid baseline loss at {step}/{n} for {row.video}")
                (loss / len(rows)).backward()
                running += float(loss.detach())
                items += 1
            torch.nn.utils.clip_grad_norm_(params, 1, error_if_nonfinite=True)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad(set_to_none=True)
            if n % 20 == 0 or args.smoke:
                print(f"Epoch {step}, update {n}, loss {running/items:.4f}", flush=True)
        folder = args.output / f"epoch_{step:02d}"
        model.model.save_pretrained(folder / "adapter")
        record = {"epoch": step, "loss": running / items, "updates": n, "samples": items,
                  "seconds": round(time.monotonic() - started, 2),
                  "peak_gib": torch.cuda.max_memory_allocated() / 2**30}
        history.append(record)
        saved = {"epoch": step, "history": history, "optimizer": optimizer.state_dict(),
                 "scheduler": scheduler.state_dict(), "rng": torch.get_rng_state(),
                 "cuda_rng": torch.cuda.get_rng_state()}
        temporary = state.with_suffix(".tmp")
        torch.save(saved, temporary)
        os.replace(temporary, state)
        save_json(args.output / "history.json", history)
        print(json.dumps(record), flush=True)
        if step in judge_epochs:
            judge(model, args, evaluation, step)
            if args.smoke or joint_plateau(ranked(args.output)):
                keep_checkpoints(args.output, step)
                break
        keep_checkpoints(args.output, step)
    if args.smoke:
        return
    candidates = ranked(args.output)
    best = max(candidates, key=lambda row: (row["motion_acc"], row["vqa_acc"], -row["epoch"]))
    folder = args.output / f"epoch_{best['epoch']:02d}"
    set_peft_model_state_dict(model.model, load_file(folder / "adapter/adapter_model.safetensors"))
    refs = json.loads((args.protocol / "test_reviewed.json").read_text())
    rows = eval_items(splits["test"], args.sampling, refs)
    selection = args.output / "test_predictions.jsonl"
    seconds = evaluate(model, args, rows, selection, args.max_tokens)
    save_json(args.output / "test_selection_metrics.json",
              selection_metrics(args, selection, rank_predictions(selection), seconds))
    save_json(args.output / "checkpoint_ranking.json", {"selected": best, "candidates": candidates})


if __name__ == "__main__":
    main()
