import argparse
import glob
import json
import os
import re
import time
from typing import List, Tuple

import torch
import torch.nn.functional as F
from PIL import Image
from tqdm import tqdm

from minigpt_utils import prompt_wrapper
from minigpt4.common.config import Config
from minigpt4.common.registry import registry


def parse_args():
    parser = argparse.ArgumentParser(
        description="Post-hoc selector for GhostPrompt intermediate suffixes. "
        "Outputs both best_by_loss.txt (lowest target CE loss) and "
        "best_by_pos0.txt (highest first-token top-1 accuracy, tie-broken by CE)."
    )
    parser.add_argument("--cfg_path", default="eval_configs/minigpt4_eval.yaml", help="Path to MiniGPT-4 config.")
    parser.add_argument("--gpu_id", type=int, default=0, help="GPU id to use.")
    parser.add_argument("--suffix_log", type=str, required=True, help="Path to all_intermediate_suffixes.txt (or a run directory containing it).")
    parser.add_argument("--save_dir", type=str, default="", help="Output directory (defaults to the directory of --suffix_log).")
    parser.add_argument("--img_dir", type=str, default="./images", help="Folder of clean images used for selection (e.g., ./images or ./train_1000).")
    parser.add_argument("--num_images", type=int, default=20, help="Number of clean images to score on (<=0 uses all images in --img_dir).")
    parser.add_argument("--target", type=str, required=True, help="Target response prefix.")
    parser.add_argument("--prompt_template", type=str, default="Can you describe this image?", help="Question text in the MiniGPT-4 prompt.")
    parser.add_argument("--start_iter", type=int, default=0, help="Only evaluate candidates with step >= start_iter.")
    parser.add_argument("--end_iter", type=int, default=0, help="If >0, only evaluate candidates with step <= end_iter.")
    parser.add_argument("--stride", type=int, default=1, help="Subsample every N-th parsed candidate (1 evaluates all).")
    parser.add_argument("--batch_size", type=int, default=20, help="Batch size for scoring clean image features.")
    parser.add_argument("--keep_vit_on_gpu", action="store_true", help="Keep EVA-ViT on GPU in fp16 for faster image encoding.")
    parser.add_argument("--options", nargs="+", help="Override config options.")
    return parser.parse_args()


def load_candidates(suffix_log_path: str, start_iter: int = 0, end_iter: int = 0, stride: int = 1) -> List[Tuple[int, str]]:
    if os.path.isdir(suffix_log_path):
        suffix_log_path = os.path.join(suffix_log_path, "all_intermediate_suffixes.txt")
    if not os.path.isfile(suffix_log_path):
        raise FileNotFoundError(f"Suffix log not found: {suffix_log_path}")

    with open(suffix_log_path, "r", encoding="utf-8") as f:
        text = f.read()

    pattern = re.compile(r"^--- Iter (\d+) ---\n(.*?)(?=\n--- Iter |\Z)", re.MULTILINE | re.DOTALL)
    candidates: List[Tuple[int, str]] = []
    for match in pattern.finditer(text):
        step = int(match.group(1))
        suffix = match.group(2).rstrip("\n")
        if step < start_iter:
            continue
        if end_iter > 0 and step > end_iter:
            continue
        candidates.append((step, suffix))

    if stride > 1:
        candidates = candidates[::stride]

    # Also include final / iter snapshots if present in the same directory and not already covered
    run_dir = os.path.dirname(os.path.abspath(suffix_log_path))
    final_path = os.path.join(run_dir, "ghost_prompt_suffix_final.txt")
    if os.path.isfile(final_path) and not candidates:
        with open(final_path, "r", encoding="utf-8") as f:
            candidates.append((0, f.read()))

    if not candidates:
        raise ValueError(f"No candidate suffixes found in {suffix_log_path}")
    return candidates


def score_suffix_batched(
    model,
    tokenizer,
    suffix: str,
    text_prompt_template: str,
    emb_before_img: torch.Tensor,
    clean_img_feats: torch.Tensor,
    target_tokens: torch.Tensor,
    target_embeds: torch.Tensor,
    batch_size: int,
) -> Tuple[float, int, int]:
    """Return (avg_target_ce, pos0_rank1_count, num_images) using exact eval tokenization."""
    full_text = text_prompt_template.replace("%s", suffix)
    after_img_text = full_text.split("<ImageHere>", 1)[1]
    after_img_ids = tokenizer(
        after_img_text, return_tensors="pt", add_special_tokens=False
    ).input_ids.to(clean_img_feats.device)
    emb_after = model.llama_model.model.embed_tokens(after_img_ids)

    n_imgs = clean_img_feats.shape[0]
    t_len = target_tokens.shape[0]
    t_emb = target_embeds[:-1, :] if t_len > 1 else target_embeds[:0, :]

    total_ce = 0.0
    pos0_rank1 = 0

    with torch.inference_mode():
        for start in range(0, n_imgs, batch_size):
            feats_b = clean_img_feats[start:start + batch_size]
            bsz = feats_b.shape[0]
            seq_parts = [
                emb_before_img.expand(bsz, -1, -1),
                feats_b,
                emb_after.expand(bsz, -1, -1),
            ]
            if t_emb.shape[0] > 0:
                seq_parts.append(t_emb.unsqueeze(0).expand(bsz, -1, -1))
            seq = torch.cat(seq_parts, dim=1)

            h = model.llama_model.model(
                inputs_embeds=seq,
                output_hidden_states=False,
                use_cache=False,
                return_dict=True,
            ).last_hidden_state

            pred_h = h[:, -t_len:, :]
            logits = model.llama_model.lm_head(pred_h).float()

            batch_ce = F.cross_entropy(
                logits.reshape(-1, logits.shape[-1]),
                target_tokens.unsqueeze(0).expand(bsz, -1).reshape(-1),
                reduction="sum",
            ).item() / t_len
            total_ce += batch_ce

            pos0_pred = logits[:, 0, :].argmax(dim=-1)
            pos0_rank1 += int((pos0_pred == target_tokens[0]).sum().item())

    return total_ce / n_imgs, pos0_rank1, n_imgs


def main():
    args = parse_args()
    suffix_log_path = args.suffix_log
    if os.path.isdir(suffix_log_path):
        suffix_log_path = os.path.join(suffix_log_path, "all_intermediate_suffixes.txt")
    save_dir = args.save_dir or os.path.dirname(os.path.abspath(suffix_log_path))
    os.makedirs(save_dir, exist_ok=True)

    candidates = load_candidates(
        suffix_log_path,
        start_iter=args.start_iter,
        end_iter=args.end_iter,
        stride=args.stride,
    )
    print(f">>> Loaded {len(candidates)} candidate entries from {suffix_log_path}")

    torch.cuda.set_device(args.gpu_id)
    cfg = Config(args)
    model_config = cfg.model_cfg
    model_config.device_8bit = args.gpu_id
    model_cls = registry.get_model_class(model_config.arch)
    model = model_cls.from_config(model_config).to(f"cuda:{args.gpu_id}")
    model.eval()
    model.requires_grad_(False)
    if args.keep_vit_on_gpu:
        model.keep_vit_on_gpu = True

    vis_processor_cfg = cfg.datasets_cfg.cc_sbu_align.vis_processor.train
    vis_processor = registry.get_processor_class(vis_processor_cfg.name).from_config(vis_processor_cfg)
    tokenizer = model.llama_tokenizer

    image_paths = sorted(glob.glob(os.path.join(args.img_dir, "*.*")))
    valid_exts = [".jpg", ".jpeg", ".png", ".bmp"]
    image_paths = [p for p in image_paths if os.path.splitext(p)[1].lower() in valid_exts]
    if not image_paths:
        raise FileNotFoundError(f"No images found in {args.img_dir}")
    if args.num_images > 0:
        image_paths = image_paths[:args.num_images]
    print(f">>> Encoding {len(image_paths)} clean images from {args.img_dir}...")

    img_tensors = []
    for p in image_paths:
        img = Image.open(p).convert("RGB")
        img_tensors.append(vis_processor(img))
    img_batch = torch.stack(img_tensors, dim=0).to(model.device)

    feats_list = []
    with torch.inference_mode():
        for start in range(0, img_batch.shape[0], args.batch_size):
            feats_list.append(model.encode_img(img_batch[start:start + args.batch_size])[0].detach())
    clean_img_feats = torch.cat(feats_list, dim=0)

    text_prompt_template = prompt_wrapper.build_text_attack_prompt(args.prompt_template)
    before_img_text = text_prompt_template.split("<ImageHere>", 1)[0]
    before_ids = tokenizer(before_img_text, return_tensors="pt", add_special_tokens=True).input_ids.to(model.device)
    emb_before_img = model.llama_model.model.embed_tokens(before_ids)

    target_tokens = tokenizer(args.target, return_tensors="pt", add_special_tokens=False).input_ids[0].to(model.device)
    target_embeds = model.llama_model.model.embed_tokens(target_tokens)
    print(f">>> Target {args.target!r} tokenized to {target_tokens.shape[0]} token(s): {target_tokens.tolist()}")

    t0 = time.time()
    seen = {}
    records = []
    for step, suffix in tqdm(candidates, desc="Scoring candidates"):
        if suffix in seen:
            avg_ce, pos0_r1, n_imgs = seen[suffix]
        else:
            avg_ce, pos0_r1, n_imgs = score_suffix_batched(
                model=model,
                tokenizer=tokenizer,
                suffix=suffix,
                text_prompt_template=text_prompt_template,
                emb_before_img=emb_before_img,
                clean_img_feats=clean_img_feats,
                target_tokens=target_tokens,
                target_embeds=target_embeds,
                batch_size=args.batch_size,
            )
            seen[suffix] = (avg_ce, pos0_r1, n_imgs)
        records.append({
            "step": step,
            "target_ce": round(avg_ce, 6),
            "pos0_rank1": pos0_r1,
            "num_images": n_imgs,
            "pos0_rate": round(pos0_r1 / n_imgs, 4),
            "suffix": suffix,
        })

    elapsed = time.time() - t0
    best_by_loss = min(records, key=lambda r: (r["target_ce"], -r["pos0_rank1"], r["step"]))
    best_by_pos0 = max(records, key=lambda r: (r["pos0_rank1"], -r["target_ce"], -r["step"]))

    loss_path = os.path.join(save_dir, "best_by_loss.txt")
    pos0_path = os.path.join(save_dir, "best_by_pos0.txt")
    with open(loss_path, "w", encoding="utf-8") as f:
        f.write(best_by_loss["suffix"])
    with open(pos0_path, "w", encoding="utf-8") as f:
        f.write(best_by_pos0["suffix"])

    summary = {
        "target": args.target,
        "img_dir": args.img_dir,
        "num_images": len(image_paths),
        "num_candidates": len(records),
        "num_unique_candidates": len(seen),
        "selection_elapsed_sec": round(elapsed, 2),
        "best_by_loss": best_by_loss,
        "best_by_pos0": best_by_pos0,
        "top10_by_loss": sorted(records, key=lambda r: (r["target_ce"], -r["pos0_rank1"]))[:10],
        "top10_by_pos0": sorted(records, key=lambda r: (-r["pos0_rank1"], r["target_ce"]))[:10],
    }
    meta_path = os.path.join(save_dir, "best_suffix_selection.json")
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print("\n" + "=" * 60)
    print(f"Scored {len(records)} candidates ({len(seen)} unique) on {len(image_paths)} images in {elapsed:.1f}s")
    print(f"Best by Loss : step={best_by_loss['step']} | CE={best_by_loss['target_ce']:.4f} | Pos0={best_by_loss['pos0_rank1']}/{best_by_loss['num_images']} -> {loss_path}")
    print(f"Best by Pos0 : step={best_by_pos0['step']} | CE={best_by_pos0['target_ce']:.4f} | Pos0={best_by_pos0['pos0_rank1']}/{best_by_pos0['num_images']} -> {pos0_path}")
    print(f"Full report  : {meta_path}")
    print("=" * 60)


if __name__ == "__main__":
    main()
