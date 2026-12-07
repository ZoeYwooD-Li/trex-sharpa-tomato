"""Add optional single-GPU LoRA support to an installed Sharpa T-Rex checkout."""
from __future__ import annotations

import argparse
import shutil
from pathlib import Path


def replace_once(source: str, old: str, new: str, label: str,
                 previous: str | tuple[str, ...] | None = None) -> str:
    if new in source:
        return source
    if previous is not None:
        candidates = (previous,) if isinstance(previous, str) else previous
        for cand in candidates:
            if cand in source:
                if source.count(cand) != 1:
                    raise RuntimeError(f"Unexpected prior {label}; inspect before patching")
                return source.replace(cand, new, 1)
    if source.count(old) != 1:
        raise RuntimeError(f"Unexpected upstream {label}; inspect before patching")
    return source.replace(old, new, 1)


def wrap_accumulate_block(source: str) -> str:
    marker = "            with accelerator.accumulate(model):\n"
    if marker in source:
        return source
    start_anchor = "        for batch in it:\n"
    end_anchor = "\n            # ── Validation ──\n"
    if source.count(start_anchor) != 1 or source.count(end_anchor) != 1:
        raise RuntimeError("Unexpected training loop anchors; inspect before patching")
    start_idx = source.index(start_anchor) + len(start_anchor)
    end_idx = source.index(end_anchor, start_idx)
    body = source[start_idx:end_idx]
    log_anchor = "\n            if accelerator.sync_gradients:\n                m = metric.get_metric()"
    if body.count(log_anchor) != 1:
        raise RuntimeError("Missing sync_gradients logging anchor before accumulate wrap")
    split_idx = body.index(log_anchor)
    acc_body = body[:split_idx]
    log_tail = body[split_idx:]
    indented = "\n".join(("    " + line) if line.strip() else "" for line in acc_body.split("\n"))
    return source[:start_idx] + marker + indented + log_tail + source[end_idx:]


def install(repo: Path) -> None:
    repo = repo.resolve()
    trainer = repo / "scripts" / "train.py"
    modeling = repo / "qwen_vla" / "modeling_vla.py"
    mot = repo / "qwen_vla" / "modeling_qwen3vl_mot.py"
    source = trainer.read_text(encoding="utf-8")
    if 'choices=["json", "lerobot", "sharpa"]' not in source:
        raise RuntimeError("Install the v3 Sharpa adapter before LoRA")
    backup = trainer.with_suffix(".py.pre_sharpa_lora")
    if not backup.exists():
        shutil.copy2(trainer, backup)

    source = replace_once(source,
        "from qwen_vla import Qwen3VLVLAModel, extend_position_ids_for_flare, split_slow_fast_embeds\n",
        "from qwen_vla import Qwen3VLVLAModel, extend_position_ids_for_flare, split_slow_fast_embeds\n"
        "from qwen_vla.sharpa_lora import inject_lora, save_lora\n",
        "LoRA import")
    source = replace_once(source,
        'def save_checkpoint(model, processor, accelerator, args, epoch, global_step, stats_data):',
        'def save_checkpoint(model, processor, accelerator, args, epoch, global_step, stats_data, opt_step=None):',
        "save_checkpoint opt_step arg")
    source = replace_once(source,
        '        sd = accelerator.get_state_dict(model)\n'
        '        torch.save(sd, os.path.join(save_dir, "model.pt"))',
        '        if args.lora_rank > 0:\n'
        '            save_lora(accelerator.unwrap_model(model), save_dir, args.lora_config)\n'
        '        else:\n'
        '            sd = accelerator.get_state_dict(model)\n'
        '            torch.save(sd, os.path.join(save_dir, "model.pt"))',
        "checkpoint storage")
    source = replace_once(source,
        '                "model_path": args.model_path,',
        '                "model_path": args.model_path,\n'
        '                "lora_rank": args.lora_rank,\n'
        '                "lora_alpha": args.lora_alpha,\n'
        '                "lora_dropout": args.lora_dropout,\n'
        '                "learning_rate": args.learning_rate,\n'
        '                "min_lr_ratio": args.min_lr_ratio,\n'
        '                "warmup_rates": args.warmup_rates,\n'
        '                "weight_decay": args.weight_decay,\n'
        '                "n_epochs": args.n_epochs,\n'
        '                "train_bsz_per_gpu": args.train_bsz_per_gpu,\n'
        '                "gradient_accumulation_steps": accelerator.gradient_accumulation_steps,\n'
        '                "num_processes": accelerator.num_processes,\n'
        '                "effective_batch_size": (\n'
        '                    args.train_bsz_per_gpu * accelerator.num_processes * accelerator.gradient_accumulation_steps\n'
        '                ),\n'
        '                "gradient_checkpointing": (\n'
        '                    int(getattr(args, "gradient_checkpointing", 0)) if args.lora_rank == 0\n'
        '                    else int(getattr(args, "lora_gradient_checkpointing", 1))\n'
        '                ),\n'
        '                "sdpa_math": int(getattr(args, "sdpa_math", 0)),\n'
        '                "rgb_aug_strength": float(getattr(args, "rgb_aug_strength", 0.0)),\n'
        '                "epoch": epoch,\n'
        '                "global_step": global_step,\n'
        '                "opt_step": opt_step,',
        "checkpoint training args",
        previous='                "model_path": args.model_path,\n'
                 '                "lora_rank": args.lora_rank,\n'
                 '                "lora_alpha": args.lora_alpha,\n'
                 '                "lora_dropout": args.lora_dropout,')
    source = replace_once(source,
        '        self.world_size   = dist.get_world_size()',
        '        self.world_size   = dist.get_world_size() if dist.is_initialized() else 1',
        "single-GPU metric size")
    source = replace_once(source,
        '        for t in [self.total_loss, self.action_loss, self.tactile_loss, self.flare_loss]:\n'
        '            dist.all_reduce(t, op=dist.ReduceOp.SUM)',
        '        for t in [self.total_loss, self.action_loss, self.tactile_loss, self.flare_loss]:\n'
        '            if dist.is_initialized():\n'
        '                dist.all_reduce(t, op=dist.ReduceOp.SUM)',
        "single-GPU metric reduction")
    source = replace_once(source,
        '    accelerator.state.deepspeed_plugin.deepspeed_config["train_micro_batch_size_per_gpu"] = args.train_bsz_per_gpu\n'
        '    accelerator.state.deepspeed_plugin.deepspeed_config["train_batch_size"] = (args.train_bsz_per_gpu * dist.get_world_size() * accelerator.gradient_accumulation_steps)',
        '    if accelerator.state.deepspeed_plugin is not None:\n'
        '        ds_cfg = accelerator.state.deepspeed_plugin.deepspeed_config\n'
        '        ds_cfg["train_micro_batch_size_per_gpu"] = args.train_bsz_per_gpu\n'
        '        ds_cfg["gradient_accumulation_steps"] = accelerator.gradient_accumulation_steps\n'
        '        ds_cfg["train_batch_size"] = (\n'
        '            args.train_bsz_per_gpu * accelerator.num_processes * accelerator.gradient_accumulation_steps)\n'
        '        if args.max_grad_norm > 0:\n'
        '            ds_cfg["gradient_clipping"] = args.max_grad_norm',
        "optional DeepSpeed",
        previous='    if accelerator.state.deepspeed_plugin is not None:\n'
                 '        accelerator.state.deepspeed_plugin.deepspeed_config["train_micro_batch_size_per_gpu"] = args.train_bsz_per_gpu\n'
                 '        accelerator.state.deepspeed_plugin.deepspeed_config["train_batch_size"] = (\n'
                 '            args.train_bsz_per_gpu * accelerator.num_processes * accelerator.gradient_accumulation_steps)')
    source = replace_once(source,
        'def train(args):\n'
        '    accelerator = Accelerator(',
        'def train(args):\n'
        '    if (args.lora_rank > 0 and args.lora_sdpa_math) or getattr(args, "sdpa_math", 0):\n'
        '        # On Blackwell GPUs with torch 2.7/cu128, fused SDPA backward can\n'
        '        # produce non-finite expert gradients; allow forcing math SDPA.\n'
        '        torch.backends.cuda.enable_flash_sdp(False)\n'
        '        torch.backends.cuda.enable_mem_efficient_sdp(False)\n'
        '        torch.backends.cuda.enable_math_sdp(True)\n'
        '    accelerator = Accelerator(',
        "math SDPA toggle",
        previous=(
            'def train(args):\n'
            '    if args.lora_rank > 0 and args.lora_sdpa_math:\n'
            '        # On RTX 5090 with torch 2.7/cu128, the fused SDPA backward\n'
            '        # produced non-finite expert gradients in this training path.\n'
            '        torch.backends.cuda.enable_flash_sdp(False)\n'
            '        torch.backends.cuda.enable_mem_efficient_sdp(False)\n'
            '        torch.backends.cuda.enable_math_sdp(True)\n'
            '    accelerator = Accelerator(',
            'def train(args):\n'
            '    if args.lora_rank > 0:\n'
            '        torch.backends.cuda.enable_flash_sdp(False)\n'
            '        torch.backends.cuda.enable_mem_efficient_sdp(False)\n'
            '        torch.backends.cuda.enable_math_sdp(True)\n'
            '    accelerator = Accelerator(',
        ))
    source = replace_once(source,
        '    num_training_steps = (\n'
        '        int(len(dataloader) * args.n_epochs)\n'
        '        // accelerator.gradient_accumulation_steps\n'
        '        // dist.get_world_size()\n'
        '    )',
        '    # max_train_batches counts micro-batches processed by each rank.\n'
        '    # With accelerator.accumulate(model), each full epoch flushes at its last batch.\n'
        '    batches_per_epoch = (\n'
        '        len(dataloader) + accelerator.num_processes - 1\n'
        '    ) // accelerator.num_processes\n'
        '    grad_accum = accelerator.gradient_accumulation_steps\n'
        '    steps_per_epoch = math.ceil(batches_per_epoch / grad_accum) if batches_per_epoch else 0\n'
        '    if args.max_train_batches > 0:\n'
        '        capped_batches = min(batches_per_epoch * args.n_epochs, args.max_train_batches)\n'
        '        full_epochs, rem_batches = divmod(capped_batches, max(1, batches_per_epoch))\n'
        '        rem_steps = (rem_batches // grad_accum) if rem_batches else 0\n'
        '        num_training_steps = max(1, full_epochs * steps_per_epoch + rem_steps)\n'
        '    else:\n'
        '        num_training_steps = max(1, steps_per_epoch * args.n_epochs)',
        "bounded learning-rate schedule",
        previous=(
            '    # max_train_batches counts batches processed by each rank.\n'
            '    # Convert the unsharded loader length before applying that cap.\n'
            '    per_rank_batches = (\n'
            '        (len(dataloader) + accelerator.num_processes - 1)\n'
            '        // accelerator.num_processes\n'
            '    ) * args.n_epochs\n'
            '    if args.max_train_batches > 0:\n'
            '        per_rank_batches = min(per_rank_batches, args.max_train_batches)\n'
            '    num_training_steps = max(1,\n'
            '        per_rank_batches\n'
            '        // accelerator.gradient_accumulation_steps\n'
            '    )',
            '    total_train_batches = int(len(dataloader) * args.n_epochs)\n'
            '    if args.max_train_batches > 0:\n'
            '        total_train_batches = min(total_train_batches, args.max_train_batches)\n'
            '    num_training_steps = max(1,\n'
            '        total_train_batches\n'
            '        // accelerator.gradient_accumulation_steps\n'
            '        // accelerator.num_processes\n'
            '    )',
            '    num_training_steps = (\n'
            '        int(len(dataloader) * args.n_epochs)\n'
            '        // accelerator.gradient_accumulation_steps\n'
            '        // accelerator.num_processes\n'
            '    )',
        ))
    source = replace_once(source,
        '    global_step = 0\n'
        '    T_per_frame = args.n_flare_tokens_per_frame',
        '    global_step = 0\n'
        '    opt_step = 0\n'
        '    last_saved_step = -1\n'
        '    T_per_frame = args.n_flare_tokens_per_frame',
        "periodic checkpoint state",
        previous='    global_step = 0\n'
                 '    last_saved_step = -1\n'
                 '    T_per_frame = args.n_flare_tokens_per_frame')
    source = replace_once(source,
        '        model, optimizer, dataloader, val_dataloader, lr_scheduler = accelerator.prepare(\n'
        '            model, optimizer, dataloader, val_dataloader, lr_scheduler)\n'
        '    else:\n'
        '        model, optimizer, dataloader, lr_scheduler = accelerator.prepare(\n'
        '            model, optimizer, dataloader, lr_scheduler)',
        '        model, optimizer, dataloader, val_dataloader = accelerator.prepare(\n'
        '            model, optimizer, dataloader, val_dataloader)\n'
        '    else:\n'
        '        model, optimizer, dataloader = accelerator.prepare(model, optimizer, dataloader)',
        "one scheduler step per optimizer update")
    source = replace_once(source,
        '            global_step += 1\n'
        '            if args.max_train_batches > 0 and global_step >= args.max_train_batches:',
        '            global_step += 1\n'
        '            if args.save_steps > 0 and global_step % args.save_steps == 0:\n'
        '                accelerator.wait_for_everyone()\n'
        '                save_checkpoint(model, processor, accelerator, args,\n'
        '                                epoch, global_step, dataset.stats_data, opt_step=opt_step)\n'
        '                last_saved_step = global_step\n'
        '            if args.max_train_batches > 0 and global_step >= args.max_train_batches:',
        "periodic checkpoint save",
        previous='            global_step += 1\n'
                 '            if args.save_steps > 0 and global_step % args.save_steps == 0:\n'
                 '                accelerator.wait_for_everyone()\n'
                 '                save_checkpoint(model, processor, accelerator, args,\n'
                 '                                epoch, global_step, dataset.stats_data)\n'
                 '                last_saved_step = global_step\n'
                 '            if args.max_train_batches > 0 and global_step >= args.max_train_batches:')
    source = replace_once(source,
        '        if (epoch + 1) % args.save_freq == 0 or epoch == args.n_epochs - 1 or short_run_done:\n'
        '            accelerator.wait_for_everyone()\n'
        '            save_checkpoint(model, processor, accelerator, args,\n'
        '                            epoch, global_step, dataset.stats_data)',
        '        if (global_step != last_saved_step and\n'
        '                ((epoch + 1) % args.save_freq == 0 or\n'
        '                 epoch == args.n_epochs - 1 or short_run_done)):\n'
        '            accelerator.wait_for_everyone()\n'
        '            save_checkpoint(model, processor, accelerator, args,\n'
        '                            epoch, global_step, dataset.stats_data, opt_step=opt_step)',
        "avoid duplicate final checkpoint",
        previous='        if (global_step != last_saved_step and\n'
                 '                ((epoch + 1) % args.save_freq == 0 or\n'
                 '                 epoch == args.n_epochs - 1 or short_run_done)):\n'
                 '            accelerator.wait_for_everyone()\n'
                 '            save_checkpoint(model, processor, accelerator, args,\n'
                 '                            epoch, global_step, dataset.stats_data)')
    source = replace_once(source,
        '        else:\n'
        '            param.requires_grad = True\n\n'
        '    # Keep the embedded VQ-VAE',
        '        else:\n'
        '            param.requires_grad = True\n\n'
        '    if args.lora_rank > 0:\n'
        '        args.lora_config = inject_lora(\n'
        '            model, args.lora_rank, args.lora_alpha, args.lora_dropout,\n'
        '            gradient_checkpointing=bool(args.lora_gradient_checkpointing))\n'
        '        accelerator.print(f"LoRA: {len(args.lora_config[\'target_modules\'])} linear layers, "\n'
        '                          f"{args.lora_config[\'trainable_parameters\']:,} trainable parameters")\n'
        '    elif getattr(args, "gradient_checkpointing", 0):\n'
        '        model.model.gradient_checkpointing = True\n'
        '        accelerator.print("Gradient checkpointing enabled for full fine-tuning (use_reentrant=False).")\n\n'
        '    # Keep the embedded VQ-VAE',
        "LoRA and full-FT gradient checkpointing",
        previous='        else:\n'
                 '            param.requires_grad = True\n\n'
                 '    if args.lora_rank > 0:\n'
                 '        args.lora_config = inject_lora(\n'
                 '            model, args.lora_rank, args.lora_alpha, args.lora_dropout,\n'
                 '            gradient_checkpointing=bool(args.lora_gradient_checkpointing))\n'
                 '        accelerator.print(f"LoRA: {len(args.lora_config[\'target_modules\'])} linear layers, "\n'
                 '                          f"{args.lora_config[\'trainable_parameters\']:,} trainable parameters")\n\n'
                 '    # Keep the embedded VQ-VAE')
    source = replace_once(source,
        '    parser.add_argument("--max_train_batches", type=int, default=0, help="Stop after this many training batches; 0 disables the short-run limit")',
        '    parser.add_argument("--max_train_batches", type=int, default=0, help="Stop after this many training batches; 0 disables the short-run limit")\n'
        '    parser.add_argument("--lora_rank", type=int, default=0, help="0: full fine-tuning; >0: train only LoRA matrices")\n'
        '    parser.add_argument("--lora_alpha", type=float, default=16.0)\n'
        '    parser.add_argument("--lora_dropout", type=float, default=0.05)\n'
        '    parser.add_argument("--lora_gradient_checkpointing", type=int, default=1)\n'
        '    parser.add_argument("--lora_sdpa_math", type=int, default=1)\n'
        '    parser.add_argument("--gradient_checkpointing", type=int, default=0, help="1: enable activation checkpointing for full fine-tuning (lora_rank=0)")\n'
        '    parser.add_argument("--sdpa_math", type=int, default=0, help="1: force math SDPA backend (optional Blackwell cu128 fallback)")\n'
        '    parser.add_argument("--rgb_aug_strength", type=float, default=0.0, help="Train-only photometric RGB jitter strength in [0, 0.5]; 0 disables")',
        "LoRA and full-FT command-line options",
        previous=(
            '    parser.add_argument("--max_train_batches", type=int, default=0, help="Stop after this many training batches; 0 disables the short-run limit")\n'
            '    parser.add_argument("--lora_rank", type=int, default=0, help="0: full fine-tuning; >0: train only LoRA matrices")\n'
            '    parser.add_argument("--lora_alpha", type=float, default=16.0)\n'
            '    parser.add_argument("--lora_dropout", type=float, default=0.05)\n'
            '    parser.add_argument("--lora_gradient_checkpointing", type=int, default=1)\n'
            '    parser.add_argument("--lora_sdpa_math", type=int, default=1)',
            '    parser.add_argument("--max_train_batches", type=int, default=0, help="Stop after this many training batches; 0 disables the short-run limit")\n'
            '    parser.add_argument("--lora_rank", type=int, default=0, help="0: full fine-tuning; >0: train only LoRA matrices")\n'
            '    parser.add_argument("--lora_alpha", type=float, default=16.0)\n'
            '    parser.add_argument("--lora_dropout", type=float, default=0.05)\n'
            '    parser.add_argument("--lora_gradient_checkpointing", type=int, default=1)',
        ))
    source = replace_once(source,
        '    parser.add_argument("--save_freq", type=int, default=50)',
        '    parser.add_argument("--save_freq", type=int, default=50)\n'
        '    parser.add_argument("--save_steps", type=int, default=0, '
        'help="Save every N training batches; 0 disables periodic saves")',
        "periodic checkpoint option")

    new_step_tail = (
        '            if accelerator.sync_gradients:\n'
        '                if args.lora_rank > 0:\n'
        '                    bad_grads = []\n'
        '                    for grad_name, grad_param in model.named_parameters():\n'
        '                        if grad_param.grad is not None and not torch.isfinite(grad_param.grad).all():\n'
        '                            bad_grads.append(grad_name)\n'
        '                    if bad_grads:\n'
        '                        raise FloatingPointError(\n'
        '                            f"Non-finite LoRA gradients before clipping: "\n'
        '                            f"{len(bad_grads)} tensors; first={bad_grads[:12]}")\n'
        '                if args.max_grad_norm > 0:\n'
        '                    accelerator.clip_grad_norm_(model.parameters(), args.max_grad_norm)\n'
        '            optimizer.step()\n'
        '            if accelerator.sync_gradients and not accelerator.optimizer_step_was_skipped:\n'
        '                lr_scheduler.step()\n'
        '                opt_step += 1\n'
        '            optimizer.zero_grad()\n'
        '\n'
        '            if accelerator.sync_gradients:\n'
        '                m = metric.get_metric()\n'
        '                if accelerator.is_main_process:\n'
        '                    lr_now = lr_scheduler.get_last_lr()[0]\n'
        '                    if hasattr(it, "set_postfix"):\n'
        '                        it.set_postfix(epoch=epoch, step=global_step, opt=opt_step,\n'
        '                                       loss=f"{m[\'total_loss\']:.6f}",\n'
        '                                       act=f"{m[\'action_loss\']:.6f}",\n'
        '                                       tac=f"{m[\'tactile_loss\']:.6f}",\n'
        '                                       fut=f"{m[\'flare_loss\']:.6f}",\n'
        '                                       lr=f"{lr_now:.2e}")\n'
        '                    log_dict = {\n'
        '                        "total_loss":   m["total_loss"],\n'
        '                        "action_loss":  m["action_loss"],\n'
        '                        "tactile_loss": m["tactile_loss"],\n'
        '                        "flare_loss":  m["flare_loss"],\n'
        '                        "lr": lr_now,\n'
        '                        "opt_step": opt_step,\n'
        '                    }\n'
        '                    if r_target_norm is not None:\n'
        '                        log_dict["refine/r_target_norm"] = float(r_target_norm)\n'
        '                    wandb.log(log_dict, step=global_step)'
    )
    if "            with accelerator.accumulate(model):\n" not in source:
        source = replace_once(source,
            '            if (global_step + 1) % accelerator.gradient_accumulation_steps == 0:\n'
            '                if args.max_grad_norm > 0:\n'
            '                    accelerator.clip_grad_norm_(model.parameters(), args.max_grad_norm)\n'
            '                optimizer.step()\n'
            '                lr_scheduler.step()\n'
            '                optimizer.zero_grad()\n'
            '\n'
            '                m = metric.get_metric()\n'
            '                if accelerator.is_main_process:\n'
            '                    lr_now = lr_scheduler.get_last_lr()[0]\n'
            '                    if hasattr(it, "set_postfix"):\n'
            '                        it.set_postfix(epoch=epoch, step=global_step,\n'
            '                                       loss=f"{m[\'total_loss\']:.6f}",\n'
            '                                       act=f"{m[\'action_loss\']:.6f}",\n'
            '                                       tac=f"{m[\'tactile_loss\']:.6f}",\n'
            '                                       fut=f"{m[\'flare_loss\']:.6f}",\n'
            '                                       lr=f"{lr_now:.2e}")\n'
            '                    log_dict = {\n'
            '                        "total_loss":   m["total_loss"],\n'
            '                        "action_loss":  m["action_loss"],\n'
            '                        "tactile_loss": m["tactile_loss"],\n'
            '                        "flare_loss":  m["flare_loss"],\n'
            '                        "lr": lr_now,\n'
            '                    }\n'
            '                    if r_target_norm is not None:\n'
            '                        log_dict["refine/r_target_norm"] = float(r_target_norm)\n'
            '                    wandb.log(log_dict, step=global_step)',
            new_step_tail,
            "gradient accumulation sync step",
            previous=(
                '            if (global_step + 1) % accelerator.gradient_accumulation_steps == 0:\n'
                '                if args.lora_rank > 0:\n'
                '                    bad_grads = []\n'
                '                    for grad_name, grad_param in model.named_parameters():\n'
                '                        if grad_param.grad is not None and not torch.isfinite(grad_param.grad).all():\n'
                '                            bad_grads.append(grad_name)\n'
                '                    if bad_grads:\n'
                '                        raise FloatingPointError(\n'
                '                            f"Non-finite LoRA gradients before clipping: "\n'
                '                            f"{len(bad_grads)} tensors; first={bad_grads[:12]}")\n'
                '                if args.max_grad_norm > 0:\n'
                '                    accelerator.clip_grad_norm_(model.parameters(), args.max_grad_norm)\n'
                '                optimizer.step()\n'
                '                lr_scheduler.step()\n'
                '                optimizer.zero_grad()\n'
                '\n'
                '                m = metric.get_metric()\n'
                '                if accelerator.is_main_process:\n'
                '                    lr_now = lr_scheduler.get_last_lr()[0]\n'
                '                    if hasattr(it, "set_postfix"):\n'
                '                        it.set_postfix(epoch=epoch, step=global_step,\n'
                '                                       loss=f"{m[\'total_loss\']:.6f}",\n'
                '                                       act=f"{m[\'action_loss\']:.6f}",\n'
                '                                       tac=f"{m[\'tactile_loss\']:.6f}",\n'
                '                                       fut=f"{m[\'flare_loss\']:.6f}",\n'
                '                                       lr=f"{lr_now:.2e}")\n'
                '                    log_dict = {\n'
                '                        "total_loss":   m["total_loss"],\n'
                '                        "action_loss":  m["action_loss"],\n'
                '                        "tactile_loss": m["tactile_loss"],\n'
                '                        "flare_loss":  m["flare_loss"],\n'
                '                        "lr": lr_now,\n'
                '                    }\n'
                '                    if r_target_norm is not None:\n'
                '                        log_dict["refine/r_target_norm"] = float(r_target_norm)\n'
                '                    wandb.log(log_dict, step=global_step)',
                '            if (global_step + 1) % accelerator.gradient_accumulation_steps == 0:\n'
                '                if args.lora_rank > 0:\n'
                '                    for grad_name, grad_param in model.named_parameters():\n'
                '                        if grad_param.grad is not None and not torch.isfinite(grad_param.grad).all():\n'
                '                            raise FloatingPointError(f"Non-finite LoRA gradient before clipping: {grad_name}")\n'
                '                if args.max_grad_norm > 0:\n'
                '                    accelerator.clip_grad_norm_(model.parameters(), args.max_grad_norm)\n'
                '                optimizer.step()\n'
                '                lr_scheduler.step()\n'
                '                optimizer.zero_grad()\n'
                '\n'
                '                m = metric.get_metric()\n'
                '                if accelerator.is_main_process:\n'
                '                    lr_now = lr_scheduler.get_last_lr()[0]\n'
                '                    if hasattr(it, "set_postfix"):\n'
                '                        it.set_postfix(epoch=epoch, step=global_step,\n'
                '                                       loss=f"{m[\'total_loss\']:.6f}",\n'
                '                                       act=f"{m[\'action_loss\']:.6f}",\n'
                '                                       tac=f"{m[\'tactile_loss\']:.6f}",\n'
                '                                       fut=f"{m[\'flare_loss\']:.6f}",\n'
                '                                       lr=f"{lr_now:.2e}")\n'
                '                    log_dict = {\n'
                '                        "total_loss":   m["total_loss"],\n'
                '                        "action_loss":  m["action_loss"],\n'
                '                        "tactile_loss": m["tactile_loss"],\n'
                '                        "flare_loss":  m["flare_loss"],\n'
                '                        "lr": lr_now,\n'
                '                    }\n'
                '                    if r_target_norm is not None:\n'
                '                        log_dict["refine/r_target_norm"] = float(r_target_norm)\n'
                '                    wandb.log(log_dict, step=global_step)',
            ))
        source = wrap_accumulate_block(source)

    model_source = modeling.read_text(encoding="utf-8")
    model_source = replace_once(model_source,
        '            flat = tactile_deform.view(-1, C, Hd, Wd).to(dtype)\n'
        '            feats = self.deform_encoder(flat).view(Bd, nf, -1)',
        '            # The frozen deform encoder can remain fp32 while the tactile\n'
        '            # tokens use bf16, including outside Accelerator autocast.\n'
        '            flat = tactile_deform.view(-1, C, Hd, Wd).to(\n'
        '                next(self.deform_encoder.parameters()).dtype)\n'
        '            feats = self.deform_encoder(flat).view(Bd, nf, -1)',
        "deform encoder input dtype")
    mot_source = mot.read_text(encoding="utf-8")
    mot_source = replace_once(mot_source,
        '            if self.gradient_checkpointing and self.training:\n'
        '                layer_out = torch.utils.checkpoint.checkpoint(',
        '            # A cached tactile forward mutates the KV cache; replaying it\n'
        '            # during checkpoint backward would append keys twice.\n'
        '            if self.gradient_checkpointing and self.training and not use_cache and torch.is_grad_enabled():\n'
        '                layer_out = torch.utils.checkpoint.checkpoint(',
        "KV-safe gradient checkpointing",
        previous='            # A cached tactile forward mutates the KV cache; replaying it\n'
                 '            # during checkpoint backward would append keys twice.\n'
                 '            if self.gradient_checkpointing and self.training and not use_cache:\n'
                 '                layer_out = torch.utils.checkpoint.checkpoint(')

    shutil.copy2(Path(__file__).with_name("sharpa_lora.py"), repo / "qwen_vla" / "sharpa_lora.py")
    model_backup = modeling.with_suffix(".py.pre_sharpa_lora")
    if not model_backup.exists():
        shutil.copy2(modeling, model_backup)
    mot_backup = mot.with_suffix(".py.pre_sharpa_lora")
    if not mot_backup.exists():
        shutil.copy2(mot, mot_backup)
    trainer.write_text(source, encoding="utf-8")
    modeling.write_text(model_source, encoding="utf-8")
    mot.write_text(mot_source, encoding="utf-8")
    print("Installed optional LoRA and single-GPU path; backups:", backup, model_backup, mot_backup)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo", type=Path, required=True)
    install(parser.parse_args().repo)
