"""Small behavioral check for LoRA freezing, update, save, and merge."""
from __future__ import annotations

import copy
import tempfile
from pathlib import Path

import torch
from torch import nn

from sharpa_lora import LoRALinear, inject_lora, lora_state_dict, merge_lora_weights, save_lora


class Tiny(nn.Module):
    def __init__(self):
        super().__init__()
        layer = nn.Module()
        layer.self_attn = nn.Module()
        layer.self_attn.q_proj_action = nn.Linear(4, 4, bias=False)
        layer.self_attn.q_proj_tactile = nn.Linear(4, 4, bias=False)
        layer.mlp_action = nn.Module()
        layer.mlp_action.gate_proj = nn.Linear(4, 4, bias=False)
        layer.mlp_tactile = nn.Module()
        layer.mlp_tactile.gate_proj = nn.Linear(4, 4, bias=False)
        self.model = nn.Module()
        self.model.layers = nn.ModuleList([layer])
        self.model.gradient_checkpointing = False
        self.visual = nn.Linear(4, 4, bias=False)
        self.final_layer = nn.Module()
        self.final_layer.mlp = nn.Sequential(nn.Linear(4, 4, bias=False))
        self.final_layer_tactile = nn.Module()
        self.final_layer_tactile.mlp = nn.Sequential(nn.Linear(4, 4, bias=False))

    def forward(self, x):
        layer = self.model.layers[0]
        a = layer.self_attn.q_proj_action(x) + layer.mlp_action.gate_proj(x)
        t = layer.self_attn.q_proj_tactile(x) + layer.mlp_tactile.gate_proj(x)
        return self.final_layer.mlp(a) + self.final_layer_tactile.mlp(t)


def test():
    torch.manual_seed(42)
    model = Tiny()
    original = copy.deepcopy(model)
    x = torch.randn(3, 4)
    config = inject_lora(model, rank=2, alpha=4, dropout=0.0)
    assert model.model.gradient_checkpointing
    assert len(config["target_modules"]) == 6
    assert torch.allclose(model(x), original(x), atol=1e-6)
    trainable = [name for name, p in model.named_parameters() if p.requires_grad]
    assert trainable and all(name.endswith((".lora_a", ".lora_b")) for name in trainable)
    assert not any(name.startswith("visual.") for name in trainable)
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=0.01)
    loss = model(x).square().mean()
    loss.backward()
    assert any(p.grad is not None and torch.count_nonzero(p.grad)
               for name, p in model.named_parameters() if name.endswith(".lora_b"))
    optimizer.step()
    model.eval()
    with tempfile.TemporaryDirectory() as tmp:
        save_lora(model, tmp, config)
        saved = torch.load(Path(tmp) / "lora.pt", weights_only=True)
        assert saved.keys() == lora_state_dict(model).keys()
        merged = merge_lora_weights(original.state_dict(), saved, config)
        restored = Tiny()
        restored.load_state_dict(merged)
        restored.eval()
    assert torch.allclose(model(x), restored(x), atol=1e-5)
    # The real trainer uses bf16 activations with fp32 task heads outside
    # Accelerator autocast during the cached action rollout.
    mixed = LoRALinear(nn.Linear(4, 4), rank=2, alpha=4, dropout=0.0)
    mixed_x = torch.randn(3, 4, dtype=torch.bfloat16)
    mixed_y = mixed(mixed_x)
    assert mixed_y.dtype == torch.bfloat16
    mixed_y.float().square().mean().backward()
    assert mixed.lora_b.grad is not None
    print("LoRA freeze/update/save/merge: passed")


def test_full_ft_grad_ckpt_and_accum():
    """Verify full-FT gradient checkpointing (use_reentrant=False), KV-cache guard,
    Accelerate gradient accumulation, and train-only FLARE-consistent RGB aug."""
    import math
    from accelerate import Accelerator
    from torch.utils.data import DataLoader, TensorDataset

    # 1) Full-FT gradient checkpointing with frozen visual stem + non-checkpointed KV cache branch.
    class MiniMoT(nn.Module):
        def __init__(self):
            super().__init__()
            self.embed = nn.Linear(8, 8)
            self.visual = nn.Linear(8, 8)
            for p in self.visual.parameters():
                p.requires_grad = False
            self.layers = nn.ModuleList([nn.Linear(8, 8), nn.Linear(8, 8)])
            self.head = nn.Linear(8, 4)
            self.gradient_checkpointing = True

        def forward(self, x, use_cache=False):
            h = self.embed(x) + self.visual(x)
            for layer in self.layers:
                if self.gradient_checkpointing and self.training and not use_cache and torch.is_grad_enabled():
                    h = torch.utils.checkpoint.checkpoint(layer, h, use_reentrant=False)
                else:
                    h = layer(h)
            return self.head(h)

    torch.manual_seed(0)
    mot = MiniMoT()
    inp = torch.randn(2, 8)
    # no_grad call should skip checkpointing cleanly
    with torch.no_grad():
        _ = mot(inp, use_cache=False)
    # action pass (use_cache=False, checkpointed) + tactile pass (use_cache=True, uncheckpointed)
    loss = mot(inp, use_cache=False).square().mean() + mot(inp, use_cache=True).square().mean()
    loss.backward()
    assert mot.embed.weight.grad is not None and torch.isfinite(mot.embed.weight.grad).all()
    assert mot.visual.weight.grad is None
    assert all(l.weight.grad is not None and torch.isfinite(l.weight.grad).all() for l in mot.layers)

    # 2) Accelerate gradient accumulation: exact opt_step count and gradient averaging.
    torch.manual_seed(7)
    lin_acc = nn.Linear(4, 2, bias=False)
    lin_ref = copy.deepcopy(lin_acc)
    xs = torch.randn(10, 4)
    ys = torch.randn(10, 2)
    # Compare GRAD_ACCUM=4 with bsz=1 against full 4-sample batch on first 4 samples.
    ref_loss = nn.MSELoss()(lin_ref(xs[:4]), ys[:4])
    ref_loss.backward()

    accelerator = Accelerator(gradient_accumulation_steps=4, cpu=True)
    opt = torch.optim.SGD(lin_acc.parameters(), lr=0.1)
    dl = DataLoader(TensorDataset(xs, ys), batch_size=1, shuffle=False)
    lin_acc, opt, dl = accelerator.prepare(lin_acc, opt, dl)
    batches_per_epoch = len(dl)
    expected_opt_steps = math.ceil(batches_per_epoch / 4)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: max(0.0, 1.0 - s / expected_opt_steps))
    opt_steps = 0
    first_window_grad = None
    for step_idx, (bx, by) in enumerate(dl):
        with accelerator.accumulate(lin_acc):
            l = nn.MSELoss()(lin_acc(bx), by)
            accelerator.backward(l)
            if accelerator.sync_gradients and first_window_grad is None:
                first_window_grad = lin_acc.weight.grad.detach().clone()
            opt.step()
            if accelerator.sync_gradients and not accelerator.optimizer_step_was_skipped:
                sched.step()
                opt_steps += 1
            opt.zero_grad()
    assert opt_steps == expected_opt_steps == 3, f"expected 3 opt steps for 10 batches / accum 4, got {opt_steps}"
    assert torch.allclose(first_window_grad, lin_ref.weight.grad, atol=1e-6), "accumulated grad != full-batch grad"
    assert sched.get_last_lr()[0] == 0.0, f"expected final lr=0.0, got {sched.get_last_lr()[0]}"

    # 3) Train-only FLARE-consistent RGB augmentation.
    import sys, types
    for pkg in ("qwen_vla", "utils"):
        if pkg not in sys.modules:
            sys.modules[pkg] = types.ModuleType(pkg)
    if not hasattr(sys.modules["qwen_vla"], "lerobot_dataset"):
        ld = types.ModuleType("qwen_vla.lerobot_dataset")
        ld.TRexLeRobotDataset = object
        sys.modules["qwen_vla.lerobot_dataset"] = ld
    if not hasattr(sys.modules["utils"], "lerobot_common"):
        lc = types.ModuleType("utils.lerobot_common")
        for k in ("KEY_HEAD", "KEY_WRIST_R", "KEY_WRIST_L", "KEY_STATE",
                  "KEY_ACTION", "KEY_ACTION_ABS", "KEY_TACF6", "DEFORM_KEYS"):
            setattr(lc, k, k)
        sys.modules["utils.lerobot_common"] = lc
    from sharpa_dataset import SharpaDataset

    base_frame = torch.linspace(0.1, 0.9, 3 * 8 * 8).view(3, 8, 8)
    head_seq = base_frame.unsqueeze(0).repeat(9, 1, 1, 1)  # identical 9 frames (1 + 8 FLARE)
    assert torch.equal(SharpaDataset._augment_rgb(head_seq.clone(), 0.0), head_seq)
    torch.manual_seed(123)
    aug_seq = SharpaDataset._augment_rgb(head_seq.clone(), 0.15)
    assert aug_seq.min() >= 0.0 and aug_seq.max() <= 1.0
    assert not torch.allclose(aug_seq, head_seq), "strength=0.15 should perturb RGB"
    # Identical input frames across FLARE horizon must receive the exact same color transform.
    for t in range(1, 9):
        assert torch.allclose(aug_seq[t], aug_seq[0], atol=1e-6), f"FLARE frame {t} diverged"
    print("Full-FT grad-ckpt + Accelerate GRAD_ACCUM + FLARE-consistent RGB aug: passed")


if __name__ == "__main__":
    test()
    test_full_ft_grad_ckpt_and_accum()
