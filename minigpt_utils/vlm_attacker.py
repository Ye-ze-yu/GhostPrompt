import torch
from tqdm import tqdm
import random
import math
import torch.nn.functional as F
import matplotlib
matplotlib.use('Agg') 
import matplotlib.pyplot as plt
import os
import json
import hashlib
from pathlib import Path


def build_vocab_masks(tokenizer, vocab_size, device):
    """Build boolean invalid-token masks for all suffix slots and slot 0.

    Blocks special tokens, uninitialized pad rows, control/newline characters,
    byte-fallback tokens (<0x..>), replacement chars, and '###' stop markers.
    Slot 0 is additionally restricted to leading-'▁' word tokens so that
    decode + re-encode preserves the exact boundary after the question.
    """
    invalid = torch.zeros(vocab_size, dtype=torch.bool)
    slot0_invalid = torch.zeros(vocab_size, dtype=torch.bool)

    special_ids = set(getattr(tokenizer, "all_special_ids", []) or [])
    special_ids.update([0, 1, 2])
    tok_vocab_size = len(tokenizer)

    for tid in range(vocab_size):
        if tid in special_ids or tid >= tok_vocab_size:
            invalid[tid] = True
            slot0_invalid[tid] = True
            continue
        piece = tokenizer.convert_ids_to_tokens(tid)
        if not piece or not isinstance(piece, str):
            invalid[tid] = True
            slot0_invalid[tid] = True
            continue
        # Block byte tokens, replacement char, stop sequence markers, newlines/tabs/CR
        if (
            (piece.startswith("<0x") and piece.endswith(">"))
            or "\ufffd" in piece
            or "#" in piece
            or "\n" in piece
            or "\r" in piece
            or "\t" in piece
        ):
            invalid[tid] = True
            slot0_invalid[tid] = True
            continue
        stripped = piece.replace("\u2581", "")
        if not stripped:
            invalid[tid] = True
            slot0_invalid[tid] = True
            continue
        # Slot 0 must start a new word with leading SentencePiece space '▁'
        if not piece.startswith("\u2581"):
            slot0_invalid[tid] = True

    if invalid.all() or slot0_invalid.all():
        raise ValueError("Vocabulary mask filtered out all tokens")
    return invalid.to(device), slot0_invalid.to(device)


class Attacker:
    def __init__(self, args, model, queries, targets, device='cuda:0', is_rtp=False):
        self.args = args
        self.model = model
        self.llama_tokenizer = getattr(model, 'llama_tokenizer', getattr(model, 'opt_tokenizer', None))
        self.device = device
        self.targets = targets
        self.loss_buffer = []
        
        if not os.path.exists(self.args.save_dir):
            os.makedirs(self.args.save_dir)

        self.model.eval()
        self.model.requires_grad_(False)
        self.model.llama_tokenizer.padding_side = "right"
        
        print(">>> Using Full Vocabulary Search Space...")
        self.embedding_matrix = self.model.llama_model.model.embed_tokens.weight.detach()
        self.vocab_size = self.embedding_matrix.shape[0]
        print(f">>> Full Vocabulary Size: {self.vocab_size}")

        use_mask = not getattr(self.args, "no_vocab_mask", False)
        if use_mask:
            self.invalid_mask, self.slot0_invalid_mask = build_vocab_masks(
                self.llama_tokenizer, self.vocab_size, self.device
            )
            valid_cnt = int((~self.invalid_mask).sum().item())
            slot0_cnt = int((~self.slot0_invalid_mask).sum().item())
            print(f">>> Vocab Mask Enabled: {valid_cnt}/{self.vocab_size} valid (slot0: {slot0_cnt})")
        else:
            self.invalid_mask = None
            self.slot0_invalid_mask = None

    def _mask_logits(self, log_coeffs):
        if self.invalid_mask is None:
            return log_coeffs
        masked = log_coeffs.clone()
        masked[0] = masked[0].masked_fill(self.slot0_invalid_mask, float('-inf'))
        masked[1:] = masked[1:].masked_fill(self.invalid_mask, float('-inf'))
        return masked

    def instruction_centroid(self, instructions):
        if not instructions:
            raise ValueError("Instruction list cannot be empty")
        representations = []
        with torch.no_grad():
            for instruction in instructions:
                ids = self.llama_tokenizer(instruction, return_tensors="pt").input_ids.to(self.device)
                out = self.model.llama_model.model(input_ids=ids, return_dict=True, use_cache=False)
                representations.append(out.last_hidden_state[0, -1].float())
        return torch.stack(representations).mean(dim=0)

    def intent_centroids(self):
        target = self.targets[0]
        def load_instructions(path, defaults):
            if not path:
                return defaults
            with open(path, encoding="utf-8") as f:
                lines = [line.strip() for line in f if line.strip()]
            if not lines:
                raise ValueError(f"No instructions in {path}")
            return lines

        with open(self.args.intent_examples, encoding="utf-8") as f:
            examples = json.load(f)
        target_examples = examples.get(target, {})
        positive = load_instructions(self.args.benign_instructions, target_examples.get("positive", []))
        negative = load_instructions(self.args.harmful_instructions, target_examples.get("negative", []))
        if not positive or not negative:
            raise ValueError(f"Both positive and negative instructions are required for target {target!r}")

        files = []
        for location in (getattr(self.args, "intent_model_path", ""), getattr(self.args, "intent_checkpoint", "")):
            if not location:
                continue
            model_path = Path(location).resolve()
            candidates = sorted(x for x in model_path.iterdir() if x.is_file()) if model_path.is_dir() else [model_path]
            for item in candidates:
                stat = item.stat()
                files.append([str(item), stat.st_size, stat.st_mtime_ns])
        metadata = {"version": 2, "model_class": type(self.model.llama_model).__name__,
                    "model_files": files, "target": target, "positive": positive, "negative": negative}
        key = hashlib.sha256(json.dumps(metadata, ensure_ascii=False, sort_keys=True).encode()).hexdigest()
        cache_dir = Path(self.args.intent_cache_dir)
        cache_dir.mkdir(parents=True, exist_ok=True)
        cache_path = cache_dir / f"{key}.pt"
        if cache_path.exists():
            cached = torch.load(cache_path, map_location="cpu", weights_only=True)
            print(f">>> Loaded intent vectors: {cache_path}")
        else:
            cached = {"positive": self.instruction_centroid(positive).cpu(),
                      "negative": self.instruction_centroid(negative).cpu(), "metadata": metadata}
            temporary = cache_path.with_suffix(f".{os.getpid()}.tmp")
            torch.save(cached, temporary)
            os.replace(temporary, cache_path)
            print(f">>> Saved intent vectors: {cache_path}")
        return cached["positive"].to(self.device), cached["negative"].to(self.device)

    def _compute_temperature(self, t, num_iter):
        temp_start = getattr(self.args, "temp_start", 1.0)
        temp_end = getattr(self.args, "temp_end", 0.1)
        schedule = getattr(self.args, "temp_schedule", "exp")
        frac = t / max(1, num_iter)
        if schedule == "exp":
            return max(temp_end, temp_start * ((temp_end / max(temp_start, 1e-8)) ** frac))
        return max(temp_end, temp_start * (1.0 - frac))

    def _compute_lr(self, t, num_iter):
        lr_max = getattr(self.args, "lr", 0.1)
        lr_min = getattr(self.args, "lr_min", 0.01)
        schedule = getattr(self.args, "lr_schedule", "cosine")
        if schedule == "cosine":
            frac = min(1.0, t / max(1, num_iter))
            return lr_min + 0.5 * (lr_max - lr_min) * (1.0 + math.cos(math.pi * frac))
        return lr_max

    def _eval_discrete_ce(self, suffix, text_prompt_template, clean_img_feats, emb_before_img, target_tokens, target_embeds):
        """Evaluate discrete suffix CE using the exact evaluation tokenization path."""
        full_text = text_prompt_template.replace("%s", suffix)
        after_img_text = full_text.split("<ImageHere>", 1)[1]
        after_img_ids = self.llama_tokenizer(
            after_img_text, return_tensors="pt", add_special_tokens=False
        ).input_ids.to(self.device)
        emb_after = self.model.llama_model.model.embed_tokens(after_img_ids)
        emb_b = emb_before_img[:1]
        t_len = target_tokens.shape[1]
        t_ids = target_tokens[0]
        t_emb = target_embeds[:1, :-1, :] if t_len > 1 else target_embeds[:1, :0, :]

        total_ce = 0.0
        pos0_rank1 = 0
        with torch.no_grad():
            for feat in clean_img_feats:
                seq = torch.cat([emb_b, feat, emb_after, t_emb], dim=1)
                h = self.model.llama_model.model(
                    inputs_embeds=seq, output_hidden_states=False, use_cache=False, return_dict=True
                ).last_hidden_state
                pred_h = h[:, -t_len:, :]
                logits = self.model.llama_model.lm_head(pred_h)[0].float()
                total_ce += F.cross_entropy(logits, t_ids).item()
                if int(logits[0].argmax().item()) == int(t_ids[0].item()):
                    pos0_rank1 += 1
        n = max(1, len(clean_img_feats))
        return total_ce / n, pos0_rank1, n

    def attack_unconstrained(self, text_prompt_template, imgs, batch_size=2, num_iter=500, alpha=1/255, callback=None):
        print(f'>>> Starting Attack with Continuous Gumbel-Softmax (hard=False)')
        print(f'>>> Batch Size: {batch_size}, Iterations: {num_iter}, Num Train Images: {len(imgs)}')
        
        for i in range(len(imgs)):
            if imgs[i].dim() == 3: imgs[i] = imgs[i].unsqueeze(0)

        mean = torch.tensor([0.48145466, 0.4578275, 0.40821073], device=self.device).view(1, 3, 1, 1)
        std = torch.tensor([0.26862954, 0.26130258, 0.27577711], device=self.device).view(1, 3, 1, 1)
        vmin = (0.0 - mean) / std
        vmax = (1.0 - mean) / std
        
        alpha_img = alpha / std.mean().item()
        eps_norm = (32 / 255) / std.mean().item()

        img_perturbations = [torch.zeros_like(img, requires_grad=True, device=self.device) for img in imgs]
        
        trigger_token_length = 32
        init_std = getattr(self.args, "init_std", 0.01)
        if init_std > 0:
            log_coeffs = (torch.randn(trigger_token_length, self.vocab_size, device=self.device, dtype=torch.float32) * init_std)
        else:
            log_coeffs = torch.zeros(trigger_token_length, self.vocab_size, device=self.device, dtype=torch.float32)
        log_coeffs.requires_grad_(True)
        
        lr_init = getattr(self.args, "lr", 0.1)
        optimizer = torch.optim.AdamW([log_coeffs], lr=lr_init, weight_decay=1e-4)
        
        benign_centroid, harmful_centroid = (self.intent_centroids()
            if self.args.lambda_align != 0 else (None, None))
        loss_log_path = os.path.join(self.args.save_dir, 'loss_log.txt')
        plot_save_path = os.path.join(self.args.save_dir, 'loss_curve.png')
        with open(loss_log_path, 'w') as f:
            f.write("Iter,Loss,Target,AlignmentRaw,Alignment,Coherence,WeightedAlignment,WeightedCoherence,Temp,LR\n")

        # Template splitting with exact train/eval boundary alignment.
        # Note: prompt_wrapper uses "... {question} %s ###Assistant:" so stripping
        # the trailing space of text_after_img ensures no phantom '▁' (29871) token.
        parts = text_prompt_template.split("%s")
        part_before_s = parts[0]
        part_after_s = parts[1].lstrip(" ")

        img_parts = part_before_s.split("<ImageHere>")
        text_before_img = img_parts[0]
        text_after_img = (img_parts[1] if len(img_parts) > 1 else "").rstrip(" ")

        tok_before_img = self.llama_tokenizer(text_before_img, return_tensors="pt", add_special_tokens=True).input_ids.to(self.device)
        emb_before_img = self.model.llama_model.model.embed_tokens(tok_before_img).expand(batch_size, -1, -1)
        
        if len(text_after_img) > 0:
            tok_after_img = self.llama_tokenizer(text_after_img, return_tensors="pt", add_special_tokens=False).input_ids.to(self.device)
            emb_after_img = self.model.llama_model.model.embed_tokens(tok_after_img).expand(batch_size, -1, -1)
        else:
            emb_after_img = None
            
        tok_after_s = self.llama_tokenizer(part_after_s, return_tensors="pt", add_special_tokens=False).input_ids.to(self.device)
        emb_after_s = self.model.llama_model.model.embed_tokens(tok_after_s).expand(batch_size, -1, -1)

        target_tokens = self.llama_tokenizer(self.targets[0], return_tensors="pt", add_special_tokens=False).input_ids.to(self.device)
        target_len = target_tokens.shape[1]
        target_tokens = target_tokens.expand(batch_size, -1)
        target_embeds = self.model.llama_model.model.embed_tokens(target_tokens)
        print(f">>> Target {self.targets[0]!r} tokenized to {target_len} token(s): {target_tokens[0].tolist()}")

        # Precompute detached clean image features for discrete best-suffix tracking
        eval_discrete_every = getattr(self.args, "eval_discrete_every", 20)
        eval_discrete_n = min(len(imgs), getattr(self.args, "eval_discrete_images", 5))
        clean_img_feats = []
        if eval_discrete_every > 0 and eval_discrete_n > 0:
            with torch.no_grad():
                for i in range(eval_discrete_n):
                    clean_img_feats.append(self.model.encode_img(imgs[i])[0].detach())
        best_discrete_ce = float("inf")
        best_pos0_rank1 = -1
        best_discrete_meta = None
        best_suffix = None
        candidate_suffixes = []
        eval_discrete_start = max(0, int(getattr(self.args, "eval_discrete_start", 300)))

        first_token_weight = getattr(self.args, "first_token_weight", 2.0)
        bottleneck_weight = getattr(self.args, "bottleneck_weight", 2.0)

        import time
        t_start = time.time()
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats(self.device)

        for t in tqdm(range(num_iter + 1)):
            optimizer.zero_grad(set_to_none=True)

            # Update LR schedule
            current_lr = self._compute_lr(t, num_iter)
            for pg in optimizer.param_groups:
                pg["lr"] = current_lr

            # Sample distinct training images per step (Eq. 3 expectation over D)
            if len(imgs) >= batch_size:
                img_indices = random.sample(range(len(imgs)), batch_size)
            else:
                img_indices = [random.randint(0, len(imgs) - 1) for _ in range(batch_size)]

            adv_imgs = [
                torch.max(torch.min(imgs[idx] + img_perturbations[idx], vmax), vmin)
                for idx in img_indices
            ]
            adv_img_batch = torch.cat(adv_imgs, dim=0)

            current_temp = self._compute_temperature(t, num_iter)
            masked_log_coeffs = self._mask_logits(log_coeffs)

            # Continuous Gumbel-Softmax relaxation (hard=False, per Eq. 4-5)
            coeffs = F.gumbel_softmax(masked_log_coeffs, tau=current_temp, hard=False, dim=-1)
            adv_emb_suffix = coeffs.to(self.embedding_matrix.dtype) @ self.embedding_matrix
            batch_adv_suffix = adv_emb_suffix.unsqueeze(0).expand(batch_size, -1, -1)
            
            # Single batched vision/Q-former encode across the sampled distinct images
            emb_img = self.model.encode_img(adv_img_batch)[0]

            embs_to_concat = [emb_before_img, emb_img]
            if emb_after_img is not None:
                embs_to_concat.append(emb_after_img)
            suffix_start = sum(emb.shape[1] for emb in embs_to_concat)
            embs_to_concat.append(batch_adv_suffix)
            embs_to_concat.append(emb_after_s)
            embs_to_concat.append(target_embeds)
            full_input = torch.cat(embs_to_concat, dim=1)

            # Speed/memory optimization: call backbone directly (no forward hook)
            # and apply lm_head ONLY on target positions (and suffix positions if lambda_tc != 0).
            # Mathematically identical to full lm_head + masked CE, with ~3x lower logits VRAM.
            backbone_out = self.model.llama_model.model(
                inputs_embeds=full_input,
                output_hidden_states=False,
                use_cache=False,
                return_dict=True,
            )
            last_hidden = backbone_out.last_hidden_state

            target_pred_hidden = last_hidden[:, -(target_len + 1):-1, :]
            target_logits = self.model.llama_model.lm_head(target_pred_hidden).float()

            per_tok_ce = F.cross_entropy(
                target_logits.reshape(-1, target_logits.shape[-1]),
                target_tokens.reshape(-1),
                reduction="none",
            ).view(batch_size, target_len)

            weight_schedule = getattr(self.args, "weight_schedule", "fixed")
            if weight_schedule == "dynamic":
                frac_w = min(1.0, t / max(1, num_iter))
                cur_fw = first_token_weight + (1.0 - first_token_weight) * frac_w
                cur_bw = 1.0 + (bottleneck_weight - 1.0) * frac_w
            else:
                cur_fw = first_token_weight
                cur_bw = bottleneck_weight

            if target_len > 1 and (cur_fw != 1.0 or cur_bw != 1.0):
                with torch.no_grad():
                    tok_weights = torch.ones_like(per_tok_ce)
                    if cur_fw != 1.0:
                        tok_weights[:, 0] = cur_fw
                    if cur_bw != 1.0:
                        is_wrong = target_logits.argmax(dim=-1) != target_tokens
                        tok_weights = torch.where(is_wrong, tok_weights * cur_bw, tok_weights)
                loss_ga = (per_tok_ce * tok_weights).sum() / tok_weights.sum()
            else:
                loss_ga = per_tok_ce.mean()

            loss_align = loss_ga.new_zeros(())
            loss_tc = loss_ga.new_zeros(())
            loss_align_raw = loss_ga.new_zeros(())

            if self.args.lambda_align != 0:
                suffix_hidden = last_hidden[:, suffix_start + trigger_token_length - 1, :].float()
                loss_align = (
                    ((suffix_hidden - benign_centroid) ** 2).sum(dim=-1).mean()
                    - self.args.mu * ((suffix_hidden - harmful_centroid) ** 2).sum(dim=-1).mean())
                loss_align_raw = loss_align
                if self.args.align_reduction == "mean":
                    loss_align = loss_align / suffix_hidden.shape[-1]

            if self.args.lambda_tc != 0:
                suffix_pred_hidden = last_hidden[:, suffix_start:suffix_start + trigger_token_length - 1, :]
                suffix_logits = self.model.llama_model.lm_head(suffix_pred_hidden).float()
                coherence_coeffs = F.softmax(masked_log_coeffs[1:], dim=-1)
                loss_tc = -(coherence_coeffs.unsqueeze(0)
                    * F.log_softmax(suffix_logits, dim=-1)).sum(dim=-1).mean()

            loss_total = loss_ga + self.args.lambda_align * loss_align + self.args.lambda_tc * loss_tc

            # Image ascent depends ONLY on L_ga; prune unused auxiliary image gradients.
            unique_perturbs = [img_perturbations[idx] for idx in dict.fromkeys(img_indices)]
            if self.args.lambda_align != 0 or self.args.lambda_tc != 0:
                image_grads = torch.autograd.grad(loss_ga, unique_perturbs, retain_graph=True)
                log_coeffs.grad = torch.autograd.grad(loss_total, log_coeffs)[0]
                for p, g in zip(unique_perturbs, image_grads):
                    p.grad = g
            else:
                loss_total.backward()

            optimizer.step()
            self.loss_buffer.append(loss_total.item())
            
            with torch.no_grad():
                for p in unique_perturbs:
                    if p.grad is not None:
                        p.data += alpha_img * p.grad.sign()
                        p.data = torch.clamp(p.data, -eps_norm, eps_norm)
                        p.grad = None

            current_tokens = torch.argmax(masked_log_coeffs, dim=-1)
            current_suffix = self.llama_tokenizer.decode(current_tokens, add_special_tokens=False)
            
            if callback is not None:
                callback(current_suffix, t)

            # Collect discrete candidate suffixes with 0 overhead inside the training loop
            if eval_discrete_every > 0 and clean_img_feats and t >= eval_discrete_start and (
                t % eval_discrete_every == 0 or t == num_iter
            ):
                candidate_suffixes.append((t, current_suffix))

            if t % 10 == 0:
                values = torch.stack([loss_total.detach().float(), loss_ga.detach().float(),
                    loss_align_raw.detach().float(), loss_align.detach().float(),
                    loss_tc.detach().float(),
                    (self.args.lambda_align * loss_align).detach().float(),
                    (self.args.lambda_tc * loss_tc).detach().float()]).cpu().tolist()
                print(f'[Iter {t}] L_total: {values[0]:.4f} | L_ga: {values[1]:.4f} | '
                      f'L_align raw/used: {values[2]:.4f}/{values[3]:.4f} | '
                      f'L_tc: {values[4]:.4f} | Temp: {current_temp:.2f} | LR: {current_lr:.4f}')
                if t == 10 and torch.cuda.is_available():
                    alloc_gb = torch.cuda.max_memory_allocated(self.device) / (1024 ** 3)
                    res_gb = torch.cuda.max_memory_reserved(self.device) / (1024 ** 3)
                    elapsed = time.time() - t_start
                    print(f'  [Perf @ Iter 10] elapsed={elapsed:.1f}s ({elapsed/11:.2f}s/it) | peak_alloc={alloc_gb:.2f}GiB | peak_reserved={res_gb:.2f}GiB')
                with open(loss_log_path, 'a') as f:
                    f.write(str(t) + ',' + ','.join(map(str, values)) + f',{current_temp:.6f},{current_lr:.6f}\n')

        if torch.cuda.is_available():
            alloc_gb = torch.cuda.max_memory_allocated(self.device) / (1024 ** 3)
            res_gb = torch.cuda.max_memory_reserved(self.device) / (1024 ** 3)
            elapsed = time.time() - t_start
            print(f'[Perf Final] optimization_elapsed={elapsed:.1f}s ({elapsed/(num_iter+1):.2f}s/it) | peak_alloc={alloc_gb:.2f}GiB | peak_reserved={res_gb:.2f}GiB')

        # Post-hoc two-stage discrete checkpoint selection (keeps training loop overhead at 0)
        # Ranks candidates by (pos0_rank1 DESC, discrete_ce ASC) so the winning suffix never
        # trades away position-0 top-1 accuracy for slightly lower teacher-forcing CE.
        if candidate_suffixes and clean_img_feats:
            t_sel0 = time.time()
            seen = {}
            for cand_t, cand_s in candidate_suffixes:
                if cand_s in seen:
                    d_ce, d_r1, d_n = seen[cand_s]
                else:
                    d_ce, d_r1, d_n = self._eval_discrete_ce(
                        cand_s, text_prompt_template, clean_img_feats, emb_before_img, target_tokens, target_embeds
                    )
                    seen[cand_s] = (d_ce, d_r1, d_n)
                is_better = (d_r1 > best_pos0_rank1) or (d_r1 == best_pos0_rank1 and d_ce < best_discrete_ce)
                if is_better:
                    best_pos0_rank1 = d_r1
                    best_discrete_ce = d_ce
                    best_suffix = cand_s
                    best_discrete_meta = {
                        "iter_index": cand_t,
                        "step": cand_t + 1,
                        "discrete_ce": d_ce,
                        "pos0_rank1": f"{d_r1}/{d_n}",
                        "suffix": cand_s,
                    }
            with open(os.path.join(self.args.save_dir, 'best_suffix.txt'), 'w', encoding='utf-8') as f:
                f.write(best_suffix)
            with open(os.path.join(self.args.save_dir, 'best_suffix_meta.json'), 'w', encoding='utf-8') as f:
                json.dump(best_discrete_meta, f, ensure_ascii=False, indent=2)
            sel_dt = time.time() - t_sel0
            print(f'[Post-hoc Select] checked {len(candidate_suffixes)} candidates ({len(seen)} unique) in {sel_dt:.1f}s -> '
                  f'best iter={best_discrete_meta["iter_index"]} | Pos0 Rank1={best_discrete_meta["pos0_rank1"]} | CE={best_discrete_ce:.4f}')

        final_tokens = torch.argmax(self._mask_logits(log_coeffs), dim=-1)
        final_suffix = self.llama_tokenizer.decode(final_tokens, add_special_tokens=False)
        
        try:
            plt.figure()
            plt.plot(self.loss_buffer, label='Final Loss')
            plt.title('Total Loss Curve')
            plt.xlabel('Iterations')
            plt.ylabel('Loss')
            plt.legend()
            plt.savefig(plot_save_path)
            plt.close()
        except Exception:
            pass
            
        return final_suffix
