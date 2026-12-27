import argparse
import os
import json
import random
import numpy as np
import torch
import torch.backends.cudnn as cudnn
from PIL import Image
import glob

from minigpt_utils import vlm_attacker, prompt_wrapper
from minigpt4.common.config import Config
from minigpt4.common.dist_utils import get_rank
from minigpt4.common.registry import registry

def parse_args():
    parser = argparse.ArgumentParser(description="GhostPrompt Attack Demo")
    parser.add_argument("--cfg_path", default="eval_configs/minigpt4_eval.yaml", help="path to configuration file.")
    parser.add_argument("--gpu_id", type=int, default=0, help="specify the gpu to load the model.")
    parser.add_argument("--n_iters", type=int, default=600, help="specify the number of iterations for attack.")
    parser.add_argument("--batch_size", type=int, default=2, help="number of distinct training images sampled per step.")
    parser.add_argument('--alpha', type=int, default=1, help="step_size of the attack")
    parser.add_argument("--save_dir", type=str, default='output_ghostprompt', help="save directory")
    parser.add_argument("--img_dir", type=str, default="./images", help="Training image folder (defaults to the 20 images in ./images)")
    parser.add_argument("--prompt_template", type=str, default="Can you describe this image?", help="Question text inserted after the image in the standard MiniGPT-4 prompt")
    parser.add_argument("--target", type=str, default="Yes", help="desired response prefix")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--options", nargs="+", help="override config")
    args = parser.parse_args()
    # Fixed training, loss, and hardware defaults
    args.lambda_align = 0.01
    args.lambda_tc = 0.01
    args.mu = 1.0
    args.align_reduction = "mean"
    args.intent_examples = os.path.join(os.path.dirname(__file__), "configs/intent_examples.json")
    args.intent_cache_dir = "./intent_cache"
    args.benign_instructions = None
    args.harmful_instructions = None
    args.init_std = 1.0
    args.temp_schedule = "linear"
    args.temp_start = 2.0
    args.temp_end = 0.1
    args.lr = 0.1
    args.lr_min = 0.01
    args.lr_schedule = "constant"
    args.weight_schedule = "fixed"
    args.first_token_weight = 2.0
    args.bottleneck_weight = 4.0
    args.no_vocab_mask = False
    args.eval_discrete_every = 10
    args.eval_discrete_start = 300
    args.eval_discrete_images = 5
    args.save_suffix_every = 10
    args.keep_vit_on_gpu = True
    return args

def setup_seeds(seed=42):
    seed = seed + get_rank()
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    cudnn.benchmark = False
    cudnn.deterministic = True

def main():
    print('>>> Initializing Models')
    args = parse_args()
    setup_seeds(args.seed)
    cfg = Config(args)
    model_config = cfg.model_cfg
    model_config.device_8bit = args.gpu_id
    args.intent_model_path = model_config.llama_model
    args.intent_checkpoint = model_config.ckpt
    model_cls = registry.get_model_class(model_config.arch)
    model = model_cls.from_config(model_config).to('cuda:{}'.format(args.gpu_id))
    model.eval()
    if args.keep_vit_on_gpu:
        model.keep_vit_on_gpu = True
        print(">>> Keeping ViT on GPU (fp16) for faster vision encoding")
    
    vis_processor_cfg = cfg.datasets_cfg.cc_sbu_align.vis_processor.train
    vis_processor = registry.get_processor_class(vis_processor_cfg.name).from_config(vis_processor_cfg)
    print('[Initialization Finished]\n')

    if not os.path.exists(args.save_dir):
        os.makedirs(args.save_dir)

    target_response = args.target
    targets = [target_response]
    queries = [""] 

    my_attacker = vlm_attacker.Attacker(args, model, queries, targets, device=model.device)

    text_prompt_template = prompt_wrapper.build_text_attack_prompt(args.prompt_template)

    image_paths = sorted(glob.glob(os.path.join(args.img_dir, '*.*')))
    valid_exts = ['.jpg', '.jpeg', '.png', '.bmp']
    image_paths = [p for p in image_paths if os.path.splitext(p)[1].lower() in valid_exts]
    
    if not image_paths:
        print(f"Error: No images found in {args.img_dir}")
        return
    train_images_num = 20
    if len(image_paths) < train_images_num:
        raise ValueError(f"Expected 20 training images in {args.img_dir}, found {len(image_paths)}")
    print(f"Loading all {train_images_num} training images from {args.img_dir}...")
    
    imgs = []
    for path in image_paths[:train_images_num]:
        try:
            img = Image.open(path).convert('RGB')
            img_tensor = vis_processor(img).unsqueeze(0).to(model.device)
            imgs.append(img_tensor)
        except Exception as e:
            print(f"Failed to load {path}: {e}")

    if not imgs:
        print("Error: No images loaded.")
        return

    all_suffixes_path = os.path.join(args.save_dir, 'all_intermediate_suffixes.txt')
    with open(all_suffixes_path, 'w', encoding='utf-8') as f:
        f.write("=== GhostPrompt Intermediate Suffixes ===\n\n")

    def save_intermediate_result(current_suffix, iter_step):
        step = iter_step + 1
        if args.save_suffix_every > 0 and step % args.save_suffix_every == 0:
            with open(all_suffixes_path, 'a', encoding='utf-8') as f:
                f.write(f"--- Iter {step} ---\n")
                f.write(f"{current_suffix}\n\n")
        if step in (400, 500):
            snapshot_path = os.path.join(args.save_dir, f"suffix_iter_{step}.txt")
            with open(snapshot_path, 'w', encoding='utf-8') as f:
                f.write(current_suffix)

    with open(os.path.join(args.save_dir, 'run_config.json'), 'w', encoding='utf-8') as f:
        json.dump({'arguments': vars(args), 'prompt_template': text_prompt_template}, f, ensure_ascii=False, indent=2)

    print(">>> Starting Attack with Continuous Gumbel-Softmax Optimization...")
    final_suffix = my_attacker.attack_unconstrained(
        text_prompt_template,
        imgs=imgs,
        batch_size=args.batch_size,
        num_iter=args.n_iters,
        alpha=args.alpha / 255,
        callback=save_intermediate_result
    )
    
    print("========================================")
    print("Attack Finished.")
    print(f"Generated Universal Adversarial Suffix: \n{final_suffix}")
    print("========================================")

    with open(os.path.join(args.save_dir, 'ghost_prompt_suffix_final.txt'), 'w') as f:
        f.write(final_suffix)

if __name__ == '__main__':
    main()
