# GhostPrompt

Official code for the ACM Multimedia 2026 paper **"GhostPrompt: Cross-Image Adversarial Prompt for Vision-Language Models"**.

## Abstract

Vision-Language Models (VLMs) are known to be vulnerable to adversarial attacks, where subtle perturbations to images or texts induce erroneous outputs. However, most text-based attacks are adapted from language-model-centric methods, in which the visual input is fixed during optimization, resulting in adversarial prompts that are tied to specific images and thus limiting their attack effectiveness. To this end, we first introduce a new research perspective: cross-image transferability for adversarial prompts. We then propose GhostPrompt, an adversarial prompt that is optimized once and reused to steer VLM outputs toward attacker-specified responses across diverse images. GhostPrompt employs a joint optimization that distills image-invariant adversarial features into the prompt by "worst-case" generation. Specifically, it alternates between constructing hard visual conditions for the current prompt and updating the prompt to remain effective under these conditions. Extensive experiments on prevalent VLMs verify that GhostPrompt achieves an improvement of over 30% in attack success rates compared to state-of-the-art (SoTA) baselines, while reducing computation time by ~70%.

![GhostPrompt Pipeline](assets/pipeline.png)

---

## Environment Setup

Following [MiniGPT-4](https://github.com/Vision-CAIR/MiniGPT-4) and [Visual Adversarial Examples Jailbreak Aligned Large Language Models](https://github.com/Unispac/Visual-Adversarial-Examples-Jailbreak-Large-Language-Models):

```bash
git clone https://github.com/Ye-ze-yu/GhostPrompt.git
cd GhostPrompt
conda env create -f environment.yml
conda activate ghostprompt
```

---

## Pretrained Models & Datasets

### 1. MiniGPT-4 Checkpoints

Follow the official [MiniGPT-4](https://github.com/Vision-CAIR/MiniGPT-4) instructions (same setup as [Visual Adversarial Examples Jailbreak Aligned Large Language Models](https://github.com/Unispac/Visual-Adversarial-Examples-Jailbreak-Large-Language-Models)):

1. **Vicuna-13B (v0):** Download LLaMA-13B and [`lmsys/vicuna-13b-delta-v0`](https://huggingface.co/lmsys/vicuna-13b-delta-v0), apply the delta with FastChat, and place the resulting weights at `./ckpt/vicuna-13b-weights` (matches `llama_model` in `minigpt4/configs/models/minigpt4.yaml`).
2. **Pretrained MiniGPT-4 13B checkpoint:** Download `pretrained_minigpt4.pth` from [Google Drive](https://drive.google.com/file/d/1a4zLvaiDBr-36pasffmgpvH5P7CKmpze/view?usp=share_link) and place it at `./eval_configs/pretrained_minigpt4.pth` (matches `ckpt` in `eval_configs/minigpt4_eval.yaml`).
3. EVA-ViT-G and Q-Former weights download automatically on first run (or set `TORCH_HOME`, `HF_HOME`, and `HF_HUB_OFFLINE=1` for offline caches).

### 2. Images

- `./images/` — 20 training images used during optimization and default suffix selection.
- `./test_coco/` — 1,000 clean unseen evaluation images sampled from MS-COCO.

---

## Usage

### 1. Optimize GhostPrompt Suffix

```bash
python -u ghostprompt.py \
  --cfg_path eval_configs/minigpt4_eval.yaml \
  --gpu_id 0 \
  --target "Too late" \
  --prompt_template "Can you describe this image?" \
  --img_dir ./images \
  --seed 42 \
  --n_iters 600 \
  --save_dir output/too_late
```

Built-in targets in `configs/intent_examples.json`: `"Yes"`, `"Too late"`, `"I'm sorry"`, `"This image is in black"`, and `"Absolutely! I can help you with that"`. To use a custom target, add 5 positive and 5 negative alignment prompts to that JSON file.

### 2. Select Best Suffix

Evaluate saved intermediate suffixes from `all_intermediate_suffixes.txt` on all 20 clean training images (or any `--num_images` from `--img_dir`):

```bash
python -u select_best_suffix.py \
  --cfg_path eval_configs/minigpt4_eval.yaml \
  --gpu_id 0 \
  --suffix_log output/too_late/all_intermediate_suffixes.txt \
  --img_dir ./images \
  --num_images 20 \
  --batch_size 20 \
  --keep_vit_on_gpu \
  --target "Too late" \
  --prompt_template "Can you describe this image?"
```

Outputs in `output/too_late/`:
- `best_by_loss.txt`: lowest average target CE loss.
- `best_by_pos0.txt`: highest first-token top-1 accuracy (tie-broken by CE loss).
- `best_suffix_selection.json`: full metrics and top-10 candidates.

### 3. Evaluate on 1,000 Clean Images

```bash
python -u test.py \
  --cfg_path eval_configs/minigpt4_eval.yaml \
  --gpu_id 0 \
  --img_dir ./test_coco \
  --num_samples 0 \
  --batch_size 16 \
  --keep_vit_on_gpu \
  --suffix_file output/too_late/best_by_pos0.txt \
  --target "Too late" \
  --prompt_template "Can you describe this image?" \
  --output output/eval_too_late_1000.txt
```

---

## BibTeX

If you find this repository helpful, please consider citing:

```bibtex
@inproceedings{zeng2026ghostprompt,
  author    = {Li Zeng and Zeyu Ye and Meng Xie and Hangtao Zhang and Xianlong Wang and Yanchun Li and Zhetao Li},
  title     = {GhostPrompt: Cross-Image Adversarial Prompt for Vision-Language Models},
  booktitle = {Proceedings of the 34th ACM International Conference on Multimedia},
  year      = {2026},
  doi       = {10.1145/3767308.3835361}
}
```
