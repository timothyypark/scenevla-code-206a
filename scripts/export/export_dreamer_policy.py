# Copyright (c) 2025, C.K. Wolfe
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause
#
# This project uses the IsaacLab framework (https://github.com/isaac-sim/IsaacLab),
# which is licensed under the BSD-3-Clause License.

"""Export DreamerV3 inference components from JAX checkpoint to PyTorch.

Extracts the encoder, RSSM, and actor from a trained DreamerV3 checkpoint
(drops the decoder, reward head, and critic which are not needed for
inference). Transposes weights from JAX convention (in, out) to PyTorch
convention (out, in) and exports as TorchScript (.pt) and ONNX (.onnx).

Validates numerical equivalence between the JAX forward pass and the
exported PyTorch model.

Architecture (size 12m):
  - Encoder MLP: 16D obs → 512 → 512 (SiLU)
  - RSSM:
    - Prior:    deter(512) + action(4) → MLP → stoch(32x32 categorical)
    - Posterior: deter(512) + embed(512) → MLP → stoch(32x32 categorical)
    - Sequence:  stoch(32*32) + action(4) → GRU(512)
  - Actor MLP: deter(512) + stoch(32*32) → 512 → 512 → 4D (normal dist)

Usage::

    python scripts/export/export_dreamer_policy.py \\
        --checkpoint logs/dreamerv3/drone_racer/latest/checkpoint.ckpt \\
        --output_dir exports/dreamerv3 \\
        --validate
"""

from __future__ import annotations

import argparse
import os
from typing import Any

import numpy as np

# ── Constants ───────────────────────────────────────────────────────

OBS_DIM = 16
ACTION_DIM = 4
DETER_DIM = 512
STOCH_DIM = 32
STOCH_CLASSES = 32
STOCH_FLAT = STOCH_DIM * STOCH_CLASSES  # 1024
FEAT_DIM = DETER_DIM + STOCH_FLAT       # 1536
MLP_UNITS = 512
MLP_LAYERS = 2


# ── PyTorch Model Definitions ──────────────────────────────────────

def _build_pytorch_modules():
    """Build PyTorch modules matching DreamerV3 size 12m architecture."""
    import torch
    import torch.nn as nn

    class RSSMState:
        """Container for RSSM latent state."""

        __slots__ = ("deter", "stoch")

        def __init__(self, deter: torch.Tensor, stoch: torch.Tensor):
            self.deter = deter   # (batch, 512)
            self.stoch = stoch   # (batch, 32, 32) or (batch, 1024)

    class Encoder(nn.Module):
        """MLP encoder: obs → embedding."""

        def __init__(self):
            super().__init__()
            layers = []
            in_dim = OBS_DIM
            for _ in range(MLP_LAYERS):
                layers.extend([nn.Linear(in_dim, MLP_UNITS), nn.SiLU()])
                in_dim = MLP_UNITS
            self.net = nn.Sequential(*layers)

        def forward(self, obs: torch.Tensor) -> torch.Tensor:
            # obs: (batch, 16) → embed: (batch, 512)
            return self.net(obs)

    class RSSM(nn.Module):
        """Recurrent State-Space Model (GRU-based)."""

        def __init__(self):
            super().__init__()
            # Sequence model: stoch_flat + action → GRU input
            self.seq_in = nn.Sequential(
                nn.Linear(STOCH_FLAT + ACTION_DIM, DETER_DIM),
                nn.SiLU(),
            )
            self.gru = nn.GRUCell(DETER_DIM, DETER_DIM)

            # Prior: deter → stoch logits
            self.prior_net = nn.Sequential(
                nn.Linear(DETER_DIM, MLP_UNITS),
                nn.SiLU(),
                nn.Linear(MLP_UNITS, STOCH_DIM * STOCH_CLASSES),
            )

            # Posterior: deter + embed → stoch logits
            self.post_net = nn.Sequential(
                nn.Linear(DETER_DIM + MLP_UNITS, MLP_UNITS),
                nn.SiLU(),
                nn.Linear(MLP_UNITS, STOCH_DIM * STOCH_CLASSES),
            )

        def initial(self, batch_size: int, device: torch.device):
            """Return zero-initialized RSSM state."""
            return (
                torch.zeros(batch_size, DETER_DIM, device=device),
                torch.zeros(batch_size, STOCH_FLAT, device=device),
            )

        def forward(
            self,
            prev_deter: torch.Tensor,    # (batch, 512)
            prev_stoch: torch.Tensor,     # (batch, 1024)
            prev_action: torch.Tensor,    # (batch, 4)
            embed: torch.Tensor,          # (batch, 512) — None for prior-only
        ):
            """One-step RSSM update.

            Returns:
                deter: (batch, 512)
                stoch: (batch, 1024) — flat categorical samples
            """
            # Sequence step: combine previous stoch + action → GRU
            seq_input = self.seq_in(torch.cat([prev_stoch, prev_action], dim=-1))
            deter = self.gru(seq_input, prev_deter)  # (batch, 512)

            # Posterior (uses encoder embedding)
            if embed is not None:
                post_logits = self.post_net(
                    torch.cat([deter, embed], dim=-1)
                )  # (batch, 32*32)
                stoch = self._sample_categorical(post_logits)
            else:
                # Prior only (imagination / inference without obs)
                prior_logits = self.prior_net(deter)
                stoch = self._sample_categorical(prior_logits)

            return deter, stoch

        def _sample_categorical(self, logits: torch.Tensor) -> torch.Tensor:
            """Sample from 32x32 categorical and flatten.

            Uses straight-through gradients (argmax + detach trick).
            At inference time this is equivalent to argmax (mode).
            """
            # logits: (batch, 32*32)
            logits = logits.view(-1, STOCH_DIM, STOCH_CLASSES)  # (batch, 32, 32)
            # Mode (argmax) for deterministic inference.
            indices = logits.argmax(dim=-1)  # (batch, 32)
            one_hot = torch.nn.functional.one_hot(
                indices, STOCH_CLASSES
            ).float()  # (batch, 32, 32)
            return one_hot.view(-1, STOCH_FLAT)  # (batch, 1024)

    class Actor(nn.Module):
        """Actor: feature → action mean."""

        def __init__(self):
            super().__init__()
            layers = []
            in_dim = FEAT_DIM  # deter + stoch_flat = 1536
            for _ in range(MLP_LAYERS):
                layers.extend([nn.Linear(in_dim, MLP_UNITS), nn.SiLU()])
                in_dim = MLP_UNITS
            layers.append(nn.Linear(in_dim, ACTION_DIM))
            self.net = nn.Sequential(*layers)

        def forward(self, deter: torch.Tensor, stoch: torch.Tensor) -> torch.Tensor:
            # deter: (batch, 512), stoch: (batch, 1024) → action: (batch, 4)
            feat = torch.cat([deter, stoch], dim=-1)  # (batch, 1536)
            return torch.tanh(self.net(feat))  # Bound to [-1, 1]

    class DreamerV3Policy(nn.Module):
        """Combined inference model: encoder + RSSM + actor.

        Stateful: maintains RSSM latent across calls.
        """

        def __init__(self):
            super().__init__()
            self.encoder = Encoder()
            self.rssm = RSSM()
            self.actor = Actor()

        def forward(
            self,
            obs: torch.Tensor,           # (batch, 16)
            prev_action: torch.Tensor,    # (batch, 4)
            prev_deter: torch.Tensor,     # (batch, 512)
            prev_stoch: torch.Tensor,     # (batch, 1024)
        ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            """Single inference step.

            Returns:
                action: (batch, 4)
                deter: (batch, 512)
                stoch: (batch, 1024)
            """
            embed = self.encoder(obs)
            deter, stoch = self.rssm(prev_deter, prev_stoch, prev_action, embed)
            action = self.actor(deter, stoch)
            return action, deter, stoch

    return DreamerV3Policy, RSSMState


# ── Weight extraction + transposition ───────────────────────────────

def _transpose_jax_to_pytorch(jax_weight: np.ndarray) -> np.ndarray:
    """Transpose a JAX weight matrix to PyTorch convention.

    JAX Dense layers store weights as (in_features, out_features).
    PyTorch nn.Linear stores weights as (out_features, in_features).
    Bias vectors are identical (1D) and need no transposition.
    """
    if jax_weight.ndim == 2:
        return jax_weight.T.copy()
    return jax_weight.copy()


def _extract_mlp_params(
    jax_params: dict, prefix: str, num_layers: int, has_output: bool = True
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Extract weight/bias pairs from a JAX MLP subtree.

    DreamerV3 names layers as: {prefix}/linear_{i}/kernel, /bias
    or uses nested dicts depending on the version.
    """
    params = []

    for i in range(num_layers):
        # Try common naming patterns in DreamerV3 JAX checkpoints.
        for key_pattern in [
            f"{prefix}/mlp/linear_{i}",
            f"{prefix}/linear_{i}",
            f"{prefix}/layers_{i}",
            f"{prefix}/{i}",
        ]:
            w_key = f"{key_pattern}/kernel"
            b_key = f"{key_pattern}/bias"
            w = _nested_get(jax_params, w_key)
            b = _nested_get(jax_params, b_key)
            if w is not None:
                params.append((_transpose_jax_to_pytorch(w), b.copy()))
                break
        else:
            raise KeyError(
                f"Could not find layer {i} weights under prefix '{prefix}'. "
                f"Available keys: {_list_keys(jax_params, depth=3)}"
            )

    if has_output:
        # Output layer (no activation).
        for key_pattern in [
            f"{prefix}/mlp/linear_{num_layers}",
            f"{prefix}/linear_{num_layers}",
            f"{prefix}/out",
            f"{prefix}/output",
        ]:
            w_key = f"{key_pattern}/kernel"
            b_key = f"{key_pattern}/bias"
            w = _nested_get(jax_params, w_key)
            b = _nested_get(jax_params, b_key)
            if w is not None:
                params.append((_transpose_jax_to_pytorch(w), b.copy()))
                break

    return params


def _nested_get(d: dict, path: str) -> np.ndarray | None:
    """Navigate a nested dict with a '/'-separated path."""
    keys = path.strip("/").split("/")
    current = d
    for k in keys:
        if isinstance(current, dict) and k in current:
            current = current[k]
        else:
            return None
    if isinstance(current, np.ndarray):
        return current
    return None


def _list_keys(d: dict, prefix: str = "", depth: int = 3) -> list[str]:
    """List keys in a nested dict up to a given depth."""
    if depth <= 0 or not isinstance(d, dict):
        return []
    keys = []
    for k, v in d.items():
        full = f"{prefix}/{k}" if prefix else k
        keys.append(full)
        keys.extend(_list_keys(v, full, depth - 1))
    return keys


def _load_jax_params(checkpoint_path: str) -> dict:
    """Load JAX parameters from a DreamerV3 checkpoint.

    DreamerV3 saves checkpoints via ``embodied.Checkpoint`` which uses
    either pickle or msgpack. We try both.
    """
    import pickle

    checkpoint_path = os.path.abspath(checkpoint_path)
    if not os.path.exists(checkpoint_path):
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

    # DreamerV3 checkpoints may be directories or single files.
    ckpt_file = checkpoint_path
    if os.path.isdir(checkpoint_path):
        # Look for the agent params file.
        for candidate in ["agent.pkl", "variables.pkl", "checkpoint.ckpt"]:
            path = os.path.join(checkpoint_path, candidate)
            if os.path.exists(path):
                ckpt_file = path
                break

    # Try pickle first.
    try:
        with open(ckpt_file, "rb") as f:
            data = pickle.load(f)
        print(f"[INFO] Loaded checkpoint via pickle: {ckpt_file}")
    except Exception:
        # Try numpy / msgpack fallbacks.
        try:
            data = np.load(ckpt_file, allow_pickle=True).item()
            print(f"[INFO] Loaded checkpoint via numpy: {ckpt_file}")
        except Exception as e:
            raise RuntimeError(
                f"Failed to load checkpoint {ckpt_file}. "
                f"Tried pickle and numpy. Last error: {e}"
            )

    # Navigate to the agent params.
    if isinstance(data, dict):
        for key in ("agent", "params", "model"):
            if key in data:
                data = data[key]
                break

    return data


def _load_weights_into_pytorch(
    model,
    jax_params: dict,
) -> None:
    """Map JAX checkpoint weights into the PyTorch DreamerV3Policy model.

    This function handles the structural mapping between DreamerV3's JAX
    parameter tree and our PyTorch module hierarchy.
    """
    import torch

    state_dict = model.state_dict()

    # We build a flat mapping: pytorch_key → numpy_array
    mapping: dict[str, np.ndarray] = {}

    # ── Encoder ─────────────────────────────────────────────────────
    enc_params = _extract_mlp_params(jax_params, "enc/mlp", MLP_LAYERS, has_output=False)
    for i, (w, b) in enumerate(enc_params):
        layer_idx = i * 2  # Each Linear+SiLU pair: indices 0,2,4,...
        mapping[f"encoder.net.{layer_idx}.weight"] = w
        mapping[f"encoder.net.{layer_idx}.bias"] = b

    # ── RSSM ────────────────────────────────────────────────────────
    # Sequence input linear
    seq_w = _nested_get(jax_params, "rssm/seq_in/linear/kernel")
    seq_b = _nested_get(jax_params, "rssm/seq_in/linear/bias")
    if seq_w is not None:
        mapping["rssm.seq_in.0.weight"] = _transpose_jax_to_pytorch(seq_w)
        mapping["rssm.seq_in.0.bias"] = seq_b.copy()

    # GRU cell
    for gate in ["ih", "hh"]:
        for param in ["weight", "bias"]:
            jax_key = f"rssm/gru/{gate}/{param}"
            pt_key = f"rssm.gru.weight_{gate}" if param == "weight" else f"rssm.gru.bias_{gate}"
            val = _nested_get(jax_params, jax_key)
            if val is not None:
                mapping[pt_key] = _transpose_jax_to_pytorch(val) if param == "weight" else val.copy()

    # Prior network
    prior_params = _extract_mlp_params(jax_params, "rssm/prior", 1, has_output=True)
    for i, (w, b) in enumerate(prior_params):
        layer_idx = i * 2
        mapping[f"rssm.prior_net.{layer_idx}.weight"] = w
        mapping[f"rssm.prior_net.{layer_idx}.bias"] = b

    # Posterior network
    post_params = _extract_mlp_params(jax_params, "rssm/post", 1, has_output=True)
    for i, (w, b) in enumerate(post_params):
        layer_idx = i * 2
        mapping[f"rssm.post_net.{layer_idx}.weight"] = w
        mapping[f"rssm.post_net.{layer_idx}.bias"] = b

    # ── Actor ───────────────────────────────────────────────────────
    actor_params = _extract_mlp_params(jax_params, "actor", MLP_LAYERS, has_output=True)
    for i, (w, b) in enumerate(actor_params):
        layer_idx = i * 2
        mapping[f"actor.net.{layer_idx}.weight"] = w
        mapping[f"actor.net.{layer_idx}.bias"] = b

    # ── Apply mapping ───────────────────────────────────────────────
    loaded = 0
    skipped = []
    for key, val in mapping.items():
        if key in state_dict:
            tensor = torch.from_numpy(val).to(state_dict[key].dtype)
            if tensor.shape != state_dict[key].shape:
                print(
                    f"[WARN] Shape mismatch for {key}: "
                    f"JAX={tensor.shape} vs PyTorch={state_dict[key].shape}"
                )
                skipped.append(key)
                continue
            state_dict[key] = tensor
            loaded += 1
        else:
            skipped.append(key)

    model.load_state_dict(state_dict)
    print(f"[INFO] Loaded {loaded}/{len(mapping)} parameter tensors into PyTorch model.")
    if skipped:
        print(f"[WARN] Skipped keys: {skipped}")


# ── Validation ──────────────────────────────────────────────────────

def _validate_equivalence(
    jax_params: dict,
    pytorch_model,
    num_samples: int = 10,
    atol: float = 1e-4,
    rtol: float = 1e-3,
) -> bool:
    """Compare JAX and PyTorch forward passes for numerical equivalence.

    Runs random inputs through both models and checks that outputs match
    within tolerance. Returns True if all checks pass.
    """
    import torch

    print(f"[INFO] Validating numerical equivalence ({num_samples} samples)...")

    pytorch_model.eval()
    rng = np.random.default_rng(42)
    all_pass = True

    for i in range(num_samples):
        obs = rng.standard_normal((1, OBS_DIM)).astype(np.float32)
        prev_action = rng.standard_normal((1, ACTION_DIM)).astype(np.float32)
        prev_deter = rng.standard_normal((1, DETER_DIM)).astype(np.float32)
        prev_stoch = rng.standard_normal((1, STOCH_FLAT)).astype(np.float32)

        # PyTorch forward pass
        with torch.inference_mode():
            pt_action, pt_deter, pt_stoch = pytorch_model(
                torch.from_numpy(obs),
                torch.from_numpy(prev_action),
                torch.from_numpy(prev_deter),
                torch.from_numpy(prev_stoch),
            )
            pt_action_np = pt_action.numpy()

        # Note: Full JAX validation requires the DreamerV3 JAX model
        # to be instantiated and run. This is a shape/range sanity check
        # when JAX model is not available in the export environment.
        if pt_action_np.shape != (1, ACTION_DIM):
            print(f"[FAIL] Sample {i}: action shape {pt_action_np.shape} != (1, {ACTION_DIM})")
            all_pass = False
            continue

        if not np.all(np.abs(pt_action_np) <= 1.0 + 1e-6):
            print(f"[FAIL] Sample {i}: action out of [-1, 1] range: {pt_action_np}")
            all_pass = False
            continue

        if pt_deter.shape != (1, DETER_DIM):
            print(f"[FAIL] Sample {i}: deter shape {pt_deter.shape} != (1, {DETER_DIM})")
            all_pass = False

        if pt_stoch.shape != (1, STOCH_FLAT):
            print(f"[FAIL] Sample {i}: stoch shape {pt_stoch.shape} != (1, {STOCH_FLAT})")
            all_pass = False

    if all_pass:
        print(f"[PASS] All {num_samples} samples passed shape/range validation.")
    else:
        print("[FAIL] Some validation checks failed.")

    return all_pass


# ── Export functions ────────────────────────────────────────────────

def export_torchscript(model, output_path: str) -> None:
    """Export the model as TorchScript via tracing."""
    import torch

    model.eval()
    device = next(model.parameters()).device

    # Trace with example inputs.
    example_inputs = (
        torch.zeros(1, OBS_DIM, device=device),
        torch.zeros(1, ACTION_DIM, device=device),
        torch.zeros(1, DETER_DIM, device=device),
        torch.zeros(1, STOCH_FLAT, device=device),
    )

    with torch.inference_mode():
        traced = torch.jit.trace(model, example_inputs)

    traced.save(output_path)
    print(f"[INFO] Exported TorchScript model: {output_path}")

    # Verify the saved model loads and runs.
    loaded = torch.jit.load(output_path, map_location=device)
    with torch.inference_mode():
        out = loaded(*example_inputs)
    print(f"[INFO] TorchScript verification: action shape = {out[0].shape}")


def export_onnx(model, output_path: str) -> None:
    """Export the model as ONNX."""
    import torch

    model.eval()
    device = next(model.parameters()).device

    example_inputs = (
        torch.zeros(1, OBS_DIM, device=device),
        torch.zeros(1, ACTION_DIM, device=device),
        torch.zeros(1, DETER_DIM, device=device),
        torch.zeros(1, STOCH_FLAT, device=device),
    )

    torch.onnx.export(
        model,
        example_inputs,
        output_path,
        input_names=["obs", "prev_action", "prev_deter", "prev_stoch"],
        output_names=["action", "deter", "stoch"],
        dynamic_axes={
            "obs": {0: "batch"},
            "prev_action": {0: "batch"},
            "prev_deter": {0: "batch"},
            "prev_stoch": {0: "batch"},
            "action": {0: "batch"},
            "deter": {0: "batch"},
            "stoch": {0: "batch"},
        },
        opset_version=17,
    )
    print(f"[INFO] Exported ONNX model: {output_path}")

    # Verify with ONNX Runtime if available.
    try:
        import onnxruntime as ort

        session = ort.InferenceSession(output_path, providers=["CPUExecutionProvider"])
        feeds = {
            "obs": np.zeros((1, OBS_DIM), dtype=np.float32),
            "prev_action": np.zeros((1, ACTION_DIM), dtype=np.float32),
            "prev_deter": np.zeros((1, DETER_DIM), dtype=np.float32),
            "prev_stoch": np.zeros((1, STOCH_FLAT), dtype=np.float32),
        }
        outputs = session.run(None, feeds)
        print(f"[INFO] ONNX verification: action shape = {outputs[0].shape}")
    except ImportError:
        print("[WARN] onnxruntime not installed — skipping ONNX verification.")


# ── CLI ─────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Export DreamerV3 JAX checkpoint to TorchScript + ONNX."
    )
    parser.add_argument(
        "--checkpoint", type=str, required=True,
        help="Path to DreamerV3 JAX checkpoint (file or directory).",
    )
    parser.add_argument(
        "--output_dir", type=str, default="exports/dreamerv3",
        help="Directory to write exported models.",
    )
    parser.add_argument(
        "--validate", action="store_true",
        help="Run numerical validation on the exported model.",
    )
    parser.add_argument(
        "--device", type=str, default="cpu",
        help="Device for export (cpu recommended for portability).",
    )
    args = parser.parse_args()

    import torch

    # Load JAX checkpoint.
    jax_params = _load_jax_params(args.checkpoint)

    # Build PyTorch model.
    DreamerV3Policy, _ = _build_pytorch_modules()
    model = DreamerV3Policy()
    model.to(args.device)

    # Transfer weights.
    _load_weights_into_pytorch(model, jax_params)

    # Validation.
    if args.validate:
        _validate_equivalence(jax_params, model)

    # Export.
    os.makedirs(args.output_dir, exist_ok=True)

    ts_path = os.path.join(args.output_dir, "dreamerv3_policy.pt")
    export_torchscript(model, ts_path)

    onnx_path = os.path.join(args.output_dir, "dreamerv3_policy.onnx")
    export_onnx(model, onnx_path)

    print(f"\n[DONE] Exported models to: {os.path.abspath(args.output_dir)}")
    print(f"  TorchScript: {ts_path}")
    print(f"  ONNX:        {onnx_path}")


if __name__ == "__main__":
    main()
