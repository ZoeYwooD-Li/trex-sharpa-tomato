"""Apply the Sharpa inference fixes to a pinned upstream T-Rex checkout.

The installer is intentionally narrow: an unknown upstream layout fails closed.
Run install_adapter.py and install_lora.py first for the training model changes.
"""

from __future__ import annotations

import argparse
from pathlib import Path

UPSTREAM_COMMIT = "ba4047ce3e9f3d2013d60de600e136897e90ccb8"


def replace_once(source: str, old: str, new: str, label: str) -> str:
    if new in source:
        return source
    if source.count(old) != 1:
        raise RuntimeError(f"Unexpected upstream {label}; inspect scripts/test.py")
    return source.replace(old, new, 1)


def patch_source(source: str) -> str:
    source = replace_once(
        source,
        '    sd = torch.load(ckpt_file, map_location="cpu")',
        '    sd = torch.load(ckpt_file, map_location="cpu", weights_only=True, mmap=True)',
        "checkpoint loading",
    )
    source = replace_once(
        source,
        '    print(f"Checkpoint loaded: missing={len(missing)}, unexpected={len(unexpected)}")\n'
        '    if missing:\n'
        '        print(f"  missing (first 10): {missing[:10]}")',
        '    print(f"Checkpoint loaded: missing={len(missing)}, unexpected={len(unexpected)}")\n'
        '    if missing or unexpected:\n'
        '        raise RuntimeError("Checkpoint architecture mismatch: "\n'
        '                           f"missing={missing[:10]}, unexpected={unexpected[:10]}")',
        "checkpoint architecture check",
    )
    source = replace_once(
        source,
        '    dummy_f6    = np.zeros((5, 6), dtype=np.float32) if args.use_tactile_vec else None\n'
        '    dummy_deform = np.zeros((5, 240, 240), dtype=np.float32) if args.use_tactile_deform else None',
        '    n_fingers = 10 if args.action_dim == 62 else 5\n'
        '    dummy_f6    = np.zeros((n_fingers, 6), dtype=np.float32) if args.use_tactile_vec else None\n'
        '    dummy_deform = np.zeros((n_fingers, 240, 240), dtype=np.float32) if args.use_tactile_deform else None',
        "dual-hand tactile warm-up",
    )
    source = replace_once(
        source,
        '    socket.bind(f"tcp://0.0.0.0:{args.port}")',
        '    socket.bind(f"tcp://{args.bind_host}:{args.port}")',
        "inference bind address",
    )
    source = replace_once(
        source,
        '    parser.add_argument("--port", type=int, default=5555)',
        '    parser.add_argument("--port", type=int, default=5555)\n'
        '    parser.add_argument("--bind_host", default="127.0.0.1",\n'
        '                        help="ZMQ bind address; expose only on a trusted network")',
        "bind address option",
    )
    source = replace_once(
        source,
        '        self.f6_buffer: list = []                  # list of [10, 6] np arrays',
        '        self.f6_buffer: list = []                  # list of [10, 6] np arrays\n'
        '        self.f6_baseline = None\n'
        '        self.f6_tare_mode = self._resolve_f6_tare_mode(args)\n'
        '        self.f6_tare_enabled = self.f6_tare_mode != "off"\n'
        '        if self.f6_tare_enabled:\n'
        '            print(f">>> F6 relative-to-t0 tare enabled (mode={self.f6_tare_mode})")',
        "F6 tare state initialization",
    )
    source = replace_once(
        source,
        '    def _rolling_f6_window(self, tactile_f6_input):',
        '    @staticmethod\n'
        '    def _resolve_f6_tare_mode(args):\n'
        '        req = getattr(args, "f6_tare_mode", "auto")\n'
        '        if req != "auto":\n'
        '            return req\n'
        '        meta_path = os.path.join(args.checkpoint_path, "adapter_metadata.json")\n'
        '        if os.path.exists(meta_path):\n'
        '            with open(meta_path, encoding="utf-8") as mf:\n'
        '                meta = json.load(mf)\n'
        '            if meta.get("f6_baseline_mode", "none") != "none":\n'
        '                return "initial_median"\n'
        '        return "off"\n'
        '\n'
        '    def reset_episode(self):\n'
        '        self.f6_baseline = None\n'
        '        self.f6_buffer = []\n'
        '\n'
        '    def _apply_f6_tare(self, tactile_f6_input, payload=None):\n'
        '        if tactile_f6_input is None or not self.f6_tare_enabled:\n'
        '            return tactile_f6_input\n'
        '        arr = np.asarray(tactile_f6_input, dtype=np.float32)\n'
        '        if payload is not None and payload.get("tactile_f6_baseline") is not None:\n'
        '            self.f6_baseline = np.asarray(payload["tactile_f6_baseline"], dtype=np.float32).reshape(-1, 6)\n'
        '        elif self.f6_baseline is None:\n'
        '            if arr.ndim == 3:\n'
        '                self.f6_baseline = np.median(arr[:min(len(arr), 15)], axis=0).astype(np.float32)\n'
        '            else:\n'
        '                self.f6_baseline = arr.reshape(-1, 6).copy()\n'
        '        return arr - self.f6_baseline\n'
        '\n'
        '    def _rolling_f6_window(self, tactile_f6_input):',
        "F6 tare helper methods",
    )
    source = replace_once(
        source,
        '        tac_f6     = payload.get("tactile_f6")\n'
        '        tac_deform = payload.get("tactile_deform", payload.get("tactile_image_deform"))\n'
        '        state_fast = payload.get("state_fast")\n'
        '        task_desc  = payload.get("task_description", "")\n'
        '\n'
        '        with self.lock, torch.inference_mode():',
        '        if mode == "reset":\n'
        '            with self.lock:\n'
        '                self.reset_episode()\n'
        '            return {"status": "success", "mode": "reset", "f6_tare_mode": self.f6_tare_mode}\n'
        '        tac_f6     = payload.get("tactile_f6")\n'
        '        tac_deform = payload.get("tactile_deform", payload.get("tactile_image_deform"))\n'
        '        state_fast = payload.get("state_fast")\n'
        '        task_desc  = payload.get("task_description", "")\n'
        '\n'
        '        with self.lock, torch.inference_mode():\n'
        '            if payload.get("reset_episode"):\n'
        '                self.reset_episode()\n'
        '            tac_f6 = self._apply_f6_tare(tac_f6, payload)',
        "F6 tare dispatch in predict",
    )
    source = replace_once(
        source,
        '    result = server.predict("slow_and_fast", dummy_payload)\n'
        '    print(f"Warm-up output shape: "',
        '    result = server.predict("slow_and_fast", dummy_payload)\n'
        '    server.reset_episode()\n'
        '    print(f"Warm-up output shape: "',
        "reset F6 tare baseline after warmup",
    )
    source = replace_once(
        source,
        '    parser.add_argument("--bind_host", default="127.0.0.1",\n'
        '                        help="ZMQ bind address; expose only on a trusted network")',
        '    parser.add_argument("--bind_host", default="127.0.0.1",\n'
        '                        help="ZMQ bind address; expose only on a trusted network")\n'
        '    parser.add_argument("--f6_tare_mode", default="auto", choices=["auto", "off", "initial_median"],\n'
        '                        help="Per-episode F6 zeroing at inference: auto reads adapter_metadata.json")',
        "F6 tare CLI option",
    )
    return source


def install(repo: Path) -> bool:
    target = repo.resolve() / "scripts" / "test.py"
    original = target.read_text(encoding="utf-8")
    patched = patch_source(original)
    if patched == original:
        return False
    target.write_text(patched, encoding="utf-8")
    return True


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, required=True)
    args = parser.parse_args()
    print("Inference patch installed" if install(args.repo) else "Inference patch already installed")
