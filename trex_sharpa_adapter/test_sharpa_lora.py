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


def test_stratified_val_and_source_mother_grouping():
    """Verify source-mother grouping for sim episodes, round-robin stratified val coverage,
    and deterministic validation noise (including val_ahat_noise) without mutating global RNG."""
    import sys, types
    import numpy as np
    from prepare_sharpa import _infer_domain_and_group

    # 1) Source-mother grouping
    d1, g1, m1 = _infer_domain_and_group({"source_recording_id": "sim_r001_085_614_s005"}, {"ep_key": "r001_085_614_s005", "base_ep_key": "085_614"}, [{"name": "sim_r001.mcap"}])
    d2, g2, m2 = _infer_domain_and_group({"source_recording_id": "sim_r019_085_614_s199"}, {"ep_key": "r019_085_614_s199"}, [{"name": "sim_r019.mcap"}])
    d3, g3, m3 = _infer_domain_and_group({"source_recording_id": "sim_r004_095_614_s011"}, {"ep_key": "r004_095_614_s011"}, [{"name": "sim_r004.mcap"}])
    d4, g4, m4 = _infer_domain_and_group({"source_recording_id": "sim_r025_100_607_s095"}, {"ep_key": "r025_100_607_s095"}, [{"name": "sim_r025.mcap"}])
    d5, g5, m5 = _infer_domain_and_group({"source_recording_id": "rec_20261101_ep42"}, {}, [{"name": "20261101_ep42.db3"}])
    assert (d1, g1, m1) == ("sim", "sim_mother::085_614", "085_614")
    assert (d2, g2, m2) == ("sim", "sim_mother::085_614", "085_614")
    assert (d3, g3, m3) == ("sim", "sim_mother::095_614", "095_614")
    assert (d4, g4, m4) == ("sim", "sim_mother::100_607", "100_607")
    assert (d5, g5, m5) == ("real", "rec_20261101_ep42", "rec_20261101_ep42")

    # 2) Stratified round-robin validation windows & deterministic noise
    class DummyBase:
        def collate_fn(self, batch):
            B = len(batch)
            na = torch.randn(B, 16, 62)
            return {
                "noisy_actions": na,
                "timesteps": torch.rand(B),
                "time_r": torch.rand(B),
                "eps_r": torch.randn_like(na),
            }

    for pkg in ("qwen_vla", "utils"):
        if pkg not in sys.modules:
            sys.modules[pkg] = types.ModuleType(pkg)
    ld = types.ModuleType("qwen_vla.lerobot_dataset")
    ld.TRexLeRobotDataset = DummyBase
    sys.modules["qwen_vla.lerobot_dataset"] = ld
    if "sharpa_dataset" in sys.modules:
        del sys.modules["sharpa_dataset"]
    if not hasattr(sys.modules["utils"], "lerobot_common"):
        lc = types.ModuleType("utils.lerobot_common")
        for k in ("KEY_HEAD", "KEY_WRIST_R", "KEY_WRIST_L", "KEY_STATE",
                  "KEY_ACTION", "KEY_ACTION_ABS", "KEY_TACF6", "DEFORM_KEYS"):
            setattr(lc, k, k)
        sys.modules["utils.lerobot_common"] = lc
    from sharpa_dataset import SharpaDataset

    eps = [{"segments": [(0, 400 + i * 17)], "domain": "sim" if i == 16 else "real"} for i in range(17)]
    samples = SharpaDataset._build_stratified_val_samples(eps, 32)
    assert len(samples) == 17 * 32 == 544
    # First 17 slots must cover all 17 held-out recordings once each
    assert [ei for ei, _ in samples[:17]] == list(range(17))
    counts = {}
    for ei, _ in samples:
        counts[ei] = counts.get(ei, 0) + 1
    assert all(counts[i] == 32 for i in range(17))

    ds = object.__new__(SharpaDataset)
    ds._is_train = False
    ds._val_noise_seed = 42
    batch_in = [{"_domain_id": 0 if i < 15 else 1, "_sample_key": (i, i * 10)} for i in range(16)]
    torch.manual_seed(999)
    rng_before = torch.get_rng_state().clone()
    out1 = ds.collate_fn(batch_in)
    rng_after1 = torch.get_rng_state().clone()
    assert torch.equal(rng_before, rng_after1), "val collate_fn must not mutate global torch RNG"
    # Even after changing global RNG, val collate_fn must return bit-exact identical noise
    _ = torch.randn(100)
    out2 = ds.collate_fn(batch_in)
    for k in ("noisy_actions", "timesteps", "time_r", "eps_r", "val_ahat_noise", "val_domain_ids"):
        assert torch.equal(out1[k], out2[k]), f"val noise mismatch for {k}"
    assert int((out1["val_domain_ids"] == 0).sum()) == 15
    assert int((out1["val_domain_ids"] == 1).sum()) == 1
    print("Source-mother grouping + stratified val + deterministic noise: passed")


def test_patch_and_best_ckpts_deploy(repo_path: Path | None = None):
    """Test double-install idempotency, py_compile, independent best-action/tactile/joint saving,
    survival across max_ckpts=1 rotation, and check_deploy_checkpoint.py contract."""
    import ast, hashlib, json, os, py_compile, shutil, subprocess, sys, types
    import check_deploy_checkpoint
    import install_adapter, install_lora, install_inference

    adapter_dir = Path(__file__).resolve().parent
    if repo_path is None:
        cand = adapter_dir.parents[2] / "t-rex" / "repo"
        if cand.is_dir():
            repo_path = cand
    if repo_path is None or not repo_path.is_dir():
        print("Patch/best-ckpt deploy test: skipped (no upstream T-Rex repo found)")
        return

    with tempfile.TemporaryDirectory(prefix="trex_best_test_") as tmp_s:
        tmp = Path(tmp_s)
        repo_copy = tmp / "T-Rex"
        shutil.copytree(repo_path, repo_copy, ignore=shutil.ignore_patterns(".git", "__pycache__", "*.pyc"))
        # Clean any pre-existing adapter backups so we test fresh install AND double-install idempotency
        for pat in ("*.pre_sharpa*",):
            for p in repo_copy.rglob(pat):
                p.unlink()
        # Reset modified files if repo_path had them? Run installers twice to verify idempotency!
        for _ in range(2):
            install_adapter.install(repo_copy)
            install_lora.install(repo_copy)
            install_inference.install(repo_copy)

        train_py = repo_copy / "scripts" / "train.py"
        test_py = repo_copy / "scripts" / "test.py"
        py_compile.compile(str(train_py), doraise=True)
        py_compile.compile(str(test_py), doraise=True)

        # Extract the patched save_checkpoint function directly from scripts/train.py
        src = train_py.read_text(encoding="utf-8")
        tree = ast.parse(src)
        save_node = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "save_checkpoint")
        func_src = ast.get_source_segment(src, save_node)
        ns = {"os": os, "shutil": shutil, "json": json, "torch": torch,
              "logger": types.SimpleNamespace(info=lambda *a, **k: None)}
        exec(compile(func_src, str(train_py), "exec"), ns)
        save_checkpoint = ns["save_checkpoint"]

        # Build valid prepared root + model_path fixtures for check_deploy_checkpoint.py
        model_dir = tmp / "qwen_base"
        model_dir.mkdir()
        (model_dir / "config.json").write_text(json.dumps({"model_type": "qwen3_vl"}))

        prep_dir = tmp / "prepared"
        (prep_dir / "robot").mkdir(parents=True)
        for side in ("left", "right"):
            (prep_dir / "robot" / f"{side}.urdf").write_text(f"<robot name='{side}'/>")
        meta = {
            "action_dim": 62, "action_chunk": 16,
            "cameras": {"head": "cam0", "wrist_right": "cam1", "wrist_left": "cam2"},
            "hand_order": [f"j{i}" for i in range(22)],
            "f6_baseline_mode": "unloaded_or_initial",
            "robot_models": {
                side: {
                    "tip_link": f"{side}_fr3v2_link8",
                    "urdf": f"robot/{side}.urdf",
                    "sha256": hashlib.sha256((prep_dir / "robot" / f"{side}.urdf").read_bytes()).hexdigest(),
                }
                for side in ("left", "right")
            },
        }
        (prep_dir / "adapter_metadata.json").write_text(json.dumps(meta))
        stats_data = {
            "rlbench": {
                "action": {"mask": [True] * 62, "q01": [[0.0] * 62] * 16, "q99": [[1.0] * 62] * 16},
                "tactile_f6": {"mask": [True] * 60, "q01": [0.0] * 60, "q99": [1.0] * 60},
            }
        }

        out_dir = tmp / "run_out"
        out_dir.mkdir()

        class FakeProc:
            def save_pretrained(self, d):
                Path(d).mkdir(parents=True, exist_ok=True)
                (Path(d) / "tokenizer.json").write_text("{}")
                (Path(d) / "preprocessor_config.json").write_text("{}")

        class FakeAcc:
            is_main_process = True
            gradient_accumulation_steps = 2
            num_processes = 4
            def wait_for_everyone(self): pass
            def get_state_dict(self, m): return {"w": m.weight.detach().clone()}

        args = types.SimpleNamespace(
            output_dir=str(out_dir), max_ckpts=1, model_path=str(model_dir),
            resume_checkpoint="/ckpt/trex_midtrain", resume_source="midtrain",
            lora_rank=0, lora_alpha=16.0, lora_dropout=0.05,
            learning_rate=2e-5, min_lr_ratio=0.1, warmup_rates=0.06, weight_decay=0.01,
            n_epochs=3, train_bsz_per_gpu=16, gradient_checkpointing=1, sdpa_math=0,
            rgb_aug_strength=0.15, val_windows_per_episode=32,
            action_dim=62, action_chunk=16, use_robot_state=0,
            use_tactile_deform=1, use_tactile_vec=1, tactile_intermediate_size=1536,
            training_stage=2, use_flare=1, n_flare_tokens_per_frame=4, n_flare_steps=8,
            flare_layer_index=-1, use_tactile_code=1, vqvae_codebook_size=64,
            use_tactile_vqvae=1, vqvae_config_dict={"codebook_size": 64, "window": 16},
            cascaded_total_steps=10, cascaded_split_step=6, flare_frame_stride=4,
            data_format="sharpa", lerobot_root=str(prep_dir),
        )
        m = nn.Linear(2, 2, bias=False)
        acc = FakeAcc()
        proc = FakeProc()

        # Simulate 3 validation + periodic save events where action & tactile peak at different steps
        events = [
            (10, 5, 1.0, {"val/real_action_loss": 0.20, "val/real_tactile_loss": 0.40}),
            (20, 10, 2.0, {"val/real_action_loss": 0.15, "val/real_tactile_loss": 0.45}),  # best-action only
            (30, 15, 3.0, {"val/real_action_loss": 0.18, "val/real_tactile_loss": 0.30}),  # best-tactile & best-joint
        ]
        b_act, b_tac, b_jnt = float("inf"), float("inf"), float("inf")
        for gstep, ostep, wval, vm in events:
            with torch.no_grad():
                m.weight.fill_(wval)
            a_s, t_s = vm["val/real_action_loss"], vm["val/real_tactile_loss"]
            j_s = a_s + t_s
            if a_s < b_act:
                b_act = a_s
                save_checkpoint(m, proc, acc, args, 0, gstep, stats_data, opt_step=ostep,
                                save_name="best-action", best_metrics={"global_step": gstep, "metric_value": a_s})
            if t_s < b_tac:
                b_tac = t_s
                save_checkpoint(m, proc, acc, args, 0, gstep, stats_data, opt_step=ostep,
                                save_name="best-tactile", best_metrics={"global_step": gstep, "metric_value": t_s})
            if j_s < b_jnt:
                b_jnt = j_s
                save_checkpoint(m, proc, acc, args, 0, gstep, stats_data, opt_step=ostep,
                                save_name="best-joint", best_metrics={"global_step": gstep, "metric_value": j_s})
            # Periodic save with max_ckpts=1 must rotate old checkpoint-* without touching best-*
            save_checkpoint(m, proc, acc, args, 0, gstep, stats_data, opt_step=ostep)

        periodic = sorted(p.name for p in out_dir.iterdir() if p.name.startswith("checkpoint-"))
        assert periodic == ["checkpoint-0-30"], f"expected max_ckpts=1 rotation, got {periodic}"
        expected_steps = {"best-action": (20, 2.0), "best-tactile": (30, 3.0), "best-joint": (30, 3.0)}
        for tag, (exp_step, exp_w) in expected_steps.items():
            d = out_dir / tag
            assert d.is_dir(), f"missing {tag} after periodic rotation!"
            ta = json.loads((d / "training_args.json").read_text())
            bm = json.loads((d / "best_metrics.json").read_text())
            sd = torch.load(d / "model.pt", weights_only=True)
            assert ta["global_step"] == exp_step and bm["global_step"] == exp_step
            assert ta["best_tag"] == tag and ta["min_lr_ratio"] == 0.1
            assert ta["resume_checkpoint"] == "/ckpt/trex_midtrain" and ta["resume_source"] == "midtrain"
            assert ta["effective_batch_size"] == 128 and ta["val_windows_per_episode"] == 32
            assert float(sd["w"][0, 0]) == exp_w
            # Sparse-expand model.pt in /tmp to verify full check_deploy_checkpoint.py contract
            with open(d / "model.pt", "r+b") as fh:
                fh.truncate(1_000_000_008)
            chk = check_deploy_checkpoint.check(d)
            assert chk["checkpoint_kind"] == "full_finetune" and chk["f6_baseline_mode"] == "unloaded_or_initial"
        print("Patch idempotency + 3-way best ckpt + rotation survival + deploy check: passed")


if __name__ == "__main__":
    test()
    test_full_ft_grad_ckpt_and_accum()
    test_stratified_val_and_source_mother_grouping()
    test_patch_and_best_ckpts_deploy()
