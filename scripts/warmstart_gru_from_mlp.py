#!/usr/bin/env python3
"""Warm-start a GRU actor-critic from the converged feed-forward 4x512 policy.

The "GRU arm": an rsl_rl ``ActorCriticRecurrent`` on the SAME 33-D image-corner
observation as the feed-forward ``ActorCritic`` in
``checkpoints/local/model_3645_4x512.pt``, initialised so that it starts out
flying like the feed-forward policy and can then be fine-tuned behind the live
detector with memory to coast through dropouts.

Why a plain copy is impossible
------------------------------
rsl_rl puts the recurrent cell BEFORE the MLP::

    feed-forward : obs(33) -> norm -> actor.0 (512x33)  -> ReLU -> actor.2 ... actor.8 -> mean(4)
    recurrent    : obs(33) -> norm -> memory_a.rnn GRU(33 -> 128) -> actor.0 (512x128) -> ReLU -> actor.2 ... actor.8

so ``actor.0`` changes shape (512x33 -> 512x128) and cannot be loaded, while
``actor.2/4/6/8`` (and ``critic.2/4/6/8``), the log-std and both observation
normalizers keep their shapes and are copied verbatim.

What this script does with the two layers that cannot be copied
---------------------------------------------------------------
``--init passthrough`` (default) builds the GRU as a near-identity map and
folds the source's first layer into the new first layer, so the deep layers
receive (almost) the features they were trained on:

* GRU candidate gate, pass-through units ``j < D`` (D = obs dim, 33 actor /
  56 critic): ``n_j = tanh(s * x_j)``. Input weights ``W_in[:D] = s * I``,
  recurrent weights ``W_hn[:D] = 0`` (no recurrence into these units), bias 0.
* GRU update gate, pass-through units: ``z_j = sigmoid(b)`` with
  ``b = --passthrough-gate-bias`` (-5 -> z = 0.0067), input/recurrent weights
  zeroed. The unit is therefore a 99.3 %-per-step EMA of ``tanh(s x_j)``:
  exact for a constant input, a 0.7 % one-step lag otherwise. (At -3, z =
  0.047, the leak alone tripled the action deviation measured below.)
* GRU memory units ``j >= D`` (95 actor / 72 critic): PyTorch's default
  ``U(-1/sqrt(H), 1/sqrt(H))`` init for all gates, biases 0 except the update
  gate bias ``--memory-gate-bias`` (0 -> z = 0.5). These are the units the
  fine-tune can turn into detector-dropout memory. Fresh.
* Reset gate: default init everywhere (it only gates ``W_hn h``, which is zero
  for the pass-through units, so it is initially inert there). Fresh.
* First MLP layer: ``actor.0.weight[:, :D] = source actor.0.weight / s`` (so
  that ``(W/s) * tanh(s x) ~= W x``), ``actor.0.bias = source bias`` (exact),
  and the columns for the memory units are the default init scaled by
  ``--fresh-scale`` (0.1) so their initial contribution is small. Derived.

The scale ``s`` (``--passthrough-scale``) trades tanh curvature (large s
distorts large normalised inputs) against weight/gradient scaling (small s
makes ``actor.0`` weights and the gradients reaching the GRU 1/s larger; Adam
is per-parameter scale-invariant so only the global grad-norm clip notices).
The functional check printed at the end reports the resulting action / value
deviation against the source on synthetic observations. Calibration on
model_3645_4x512.pt (N(0,1) clipped +-3 in normalised obs space, 1024 obs,
mean |action delta| vs. the source, exploration std 0.08-0.12, action spread
~0.55-0.71):

    s=0.1  gate -3  fresh 0.1 : 0.025   (~22 % of the noise std)
    s=0.1  gate -5  fresh 0.1 : 0.010   (~ 8 %)          <- defaults
    s=0.1  gate -8  fresh 0   : 0.007   (~ 6 %)
    s=0.05 gate -5  fresh 0.1 : 0.005   (~ 4 %, but 20x instead of 10x gradient
                                          inflation into the GRU)
    --init random             : 0.50    (~4.5x the noise std: not the source policy)

``--init random`` leaves the GRU and the first MLP layer at PyTorch's default
initialisation (the literal "fresh" alternative); the deep layers, heads,
log-std and normalizers are still copied. The initial policy is then NOT the
source policy — expect the functional check to report large deviations.

Output
------
``{"model_state_dict": ..., "optimizer_state_dict": {}, "iter": 0, "infos": None}``
in rsl_rl's checkpoint format. The optimizer dict is EMPTY, so load it with
``train.py --checkpoint OUT --weights-only`` (a plain ``--resume``/``runner.load``
would call ``optimizer.load_state_dict({})`` and fail).

The produced state dict is verified here by ``load_state_dict(strict=True)``
into a freshly built ``ActorCriticRecurrent`` with the same configuration.

Usage::

    vendor/env_isaaclab5/bin/python scripts/warmstart_gru_from_mlp.py \\
        checkpoints/local/model_3645_4x512.pt checkpoints/local/model_3645_gru_warm.pt

CPU only. Importing rsl_rl does not start Isaac Sim.
"""

from __future__ import annotations

import argparse
import math
import os

import torch

# rsl_rl is plain torch; this does not launch Isaac Sim / touch the GPU.
from rsl_rl.modules import ActorCritic, ActorCriticRecurrent

EXACT = "exact"  # copied verbatim from the source checkpoint
DERIVED = "derived"  # source tensor rescaled / embedded in a larger fresh tensor
FRESH = "fresh"  # newly initialised, no source counterpart

NORMALIZER_KEYS = ("_mean", "_var", "_std", "count")


def _linear_indices(sd: dict, prefix: str) -> list[int]:
    """Indices ``i`` of ``{prefix}.{i}.weight`` in an rsl_rl MLP state dict."""
    return sorted(int(k.split(".")[1]) for k in sd if k.startswith(prefix + ".") and k.endswith(".weight"))


def _fake_obs(policy_dim: int, critic_only_dim: int):
    """The (obs, obs_groups) rsl_rl constructors need to size the networks."""
    obs = {"policy": torch.zeros(1, policy_dim), "critic": torch.zeros(1, critic_only_dim)}
    obs_groups = {"policy": ["policy"], "critic": ["policy", "critic"]}
    return obs, obs_groups


def _build_recurrent(policy_dim, critic_only_dim, num_actions, actor_dims, critic_dims, args):
    obs, groups = _fake_obs(policy_dim, critic_only_dim)
    return ActorCriticRecurrent(
        obs,
        groups,
        num_actions,
        actor_obs_normalization=True,
        critic_obs_normalization=True,
        actor_hidden_dims=list(actor_dims),
        critic_hidden_dims=list(critic_dims),
        activation=args.activation,
        init_noise_std=1.0,
        noise_std_type="log",
        rnn_type="gru",
        rnn_hidden_dim=args.rnn_hidden_dim,
        rnn_num_layers=1,
    )


def init_gru_passthrough(sd: dict, prefix: str, in_dim: int, hidden: int, args) -> None:
    """Rewrite ``{prefix}.rnn.*`` (already default-initialised) as a near-identity GRU.

    PyTorch gate layout: ``weight_ih_l0`` is ``(3H, in)`` with rows ``[r | z | n]``,
    likewise ``weight_hh_l0`` ``(3H, H)`` and the two bias vectors.
    """
    assert hidden >= in_dim, f"{prefix}: rnn_hidden_dim {hidden} < input dim {in_dim}; cannot pass the input through"
    w_ih = sd[f"{prefix}.rnn.weight_ih_l0"]
    w_hh = sd[f"{prefix}.rnn.weight_hh_l0"]
    b_ih = sd[f"{prefix}.rnn.bias_ih_l0"]
    b_hh = sd[f"{prefix}.rnn.bias_hh_l0"]
    assert w_ih.shape == (3 * hidden, in_dim) and w_hh.shape == (3 * hidden, hidden)
    z0, n0 = hidden, 2 * hidden  # row offsets of the z and n gate blocks

    # Biases: zero everywhere, then the two designed update-gate biases.
    b_ih.zero_()
    b_hh.zero_()
    b_ih[z0 : z0 + in_dim] = args.passthrough_gate_bias
    b_ih[z0 + in_dim : z0 + hidden] = args.memory_gate_bias

    # Update gate, pass-through units: constant z = sigmoid(passthrough_gate_bias).
    w_ih[z0 : z0 + in_dim].zero_()
    w_hh[z0 : z0 + in_dim].zero_()

    # Candidate, pass-through units: n_j = tanh(s * x_j), no recurrence.
    w_ih[n0 : n0 + in_dim].zero_()
    w_ih[n0 : n0 + in_dim, :in_dim] = args.passthrough_scale * torch.eye(in_dim)
    w_hh[n0 : n0 + in_dim].zero_()
    # Reset gate rows and every memory-unit row keep PyTorch's default init.


def init_first_layer_from_source(sd: dict, prefix: str, src_w: torch.Tensor, src_b: torch.Tensor, args) -> None:
    """``{prefix}.0``: source layer folded through the pass-through, fresh columns for memory units."""
    w = sd[f"{prefix}.0.weight"]
    in_dim = src_w.shape[1]
    assert w.shape[0] == src_w.shape[0] and w.shape[1] >= in_dim
    w[:, in_dim:] *= args.fresh_scale
    w[:, :in_dim] = src_w / args.passthrough_scale
    sd[f"{prefix}.0.bias"] = src_b.clone()


@torch.no_grad()
def functional_check(src, gru, crit_mean, crit_std, policy_dim, log_std, args) -> dict:
    """Compare actions/values of the source MLP and the warm GRU on synthetic observations.

    Observations are sampled in NORMALISED space (what the networks see after the
    shared normalizer) and mapped back to raw values with the source's own
    statistics, so both models normalise them identically. ``gauss``: N(0,1)
    clipped to +-3; ``uniform``: U(-3, 3), a stress test for tanh curvature.
    """
    gen = torch.Generator().manual_seed(args.seed + 1)
    src.eval()
    gru.eval()
    B, T = args.check_batch, args.check_steps
    action_std = log_std.exp()

    def sample(dist):
        if dist == "gauss":
            return torch.randn(B, crit_mean.shape[-1], generator=gen).clamp_(-3.0, 3.0)
        return torch.rand(B, crit_mean.shape[-1], generator=gen) * 6.0 - 3.0

    def to_obs(n):
        raw = crit_mean + crit_std * n
        return {"policy": raw[:, :policy_dim], "critic": raw[:, policy_dim:]}

    results = {}
    for dist in ("gauss", "uniform"):
        # (1) single step from a zero hidden state (what every episode start sees)
        gru.reset()
        obs = to_obs(sample(dist))
        a_src, a_gru = src.act_inference(obs), gru.act_inference(obs)
        v_src, v_gru = src.evaluate(obs), gru.evaluate(obs)
        da = (a_gru - a_src).abs()
        step = {
            "action_abs_err_max": da.max(0).values.tolist(),
            "action_abs_err_mean": da.mean(0).tolist(),
            "action_err_over_noise_std_mean": (da.mean(0) / action_std).tolist(),
            "action_batch_std": a_src.std(0).tolist(),
            "value_abs_err_mean": (v_gru - v_src).abs().mean().item(),
            "value_batch_std": v_src.std().item(),
        }
        # (2) a T-step AR(1) trajectory with the hidden state carried, so the
        #     update-gate EMA lag and memory-unit drift show up.
        gru.reset()
        n = sample(dist)
        rho = 0.9
        da_max = torch.zeros(a_src.shape[-1])
        da_sum = torch.zeros(a_src.shape[-1])
        dv_sum = 0.0
        for _ in range(T):
            obs = to_obs(n)
            a_src, a_gru = src.act_inference(obs), gru.act_inference(obs)
            v_src, v_gru = src.evaluate(obs), gru.evaluate(obs)
            da = (a_gru - a_src).abs()
            da_max = torch.maximum(da_max, da.max(0).values)
            da_sum += da.mean(0)
            dv_sum += (v_gru - v_src).abs().mean().item()
            n = rho * n + math.sqrt(1.0 - rho * rho) * sample(dist)
        seq = {
            "action_abs_err_max": da_max.tolist(),
            "action_abs_err_mean": (da_sum / T).tolist(),
            "action_err_over_noise_std_mean": (da_sum / T / action_std).tolist(),
            "value_abs_err_mean": dv_sum / T,
        }
        results[dist] = {"single_step": step, f"sequence_{T}": seq}
    return results


def _fmt(xs):
    if isinstance(xs, float):
        return f"{xs:.4g}"
    return "[" + ", ".join(f"{x:.4g}" for x in xs) + "]"


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("source", help="Feed-forward rsl_rl ActorCritic checkpoint (model_3645_4x512.pt).")
    p.add_argument("out", help="Where to write the ActorCriticRecurrent checkpoint.")
    p.add_argument("--init", choices=("passthrough", "random"), default="passthrough",
                   help="How to initialise the GRU and the first MLP layer (see module docstring).")
    p.add_argument("--rnn-hidden-dim", type=int, default=128, help="GRU hidden size (rnn_hidden_dim).")
    p.add_argument("--activation", default="relu", help="MLP activation of the source and target (relu).")
    p.add_argument("--passthrough-scale", type=float, default=0.1,
                   help="s in n_j = tanh(s x_j); the first MLP layer is rescaled by 1/s.")
    p.add_argument("--passthrough-gate-bias", type=float, default=-5.0,
                   help="Update-gate bias of the pass-through units (z = sigmoid(b); -5 -> 0.0067).")
    p.add_argument("--memory-gate-bias", type=float, default=0.0,
                   help="Update-gate bias of the fresh memory units (0 -> z = 0.5).")
    p.add_argument("--fresh-scale", type=float, default=0.1,
                   help="Multiplier on the default init of the first MLP layer's memory-unit columns.")
    p.add_argument("--std", type=float, nargs=4, default=None, metavar=("ROLL", "PITCH", "YAW", "THRUST"),
                   help="Override the copied action-noise std (default: copy the source log_std exactly).")
    p.add_argument("--normalizer-count", type=float, default=None,
                   help="Rewind both observation normalizers' count (default: copy exactly).")
    p.add_argument("--seed", type=int, default=0, help="Seed for the fresh parts and the functional check.")
    p.add_argument("--check-batch", type=int, default=1024)
    p.add_argument("--check-steps", type=int, default=64)
    p.add_argument("--no-check", action="store_true", help="Skip the functional equivalence check.")
    args = p.parse_args()

    torch.manual_seed(args.seed)

    # ------------------------------------------------------------------ source
    ck = torch.load(args.source, map_location="cpu", weights_only=False)
    src_sd = ck["model_state_dict"]
    a_idx, c_idx = _linear_indices(src_sd, "actor"), _linear_indices(src_sd, "critic")
    policy_dim = src_sd[f"actor.{a_idx[0]}.weight"].shape[1]
    critic_dim = src_sd[f"critic.{c_idx[0]}.weight"].shape[1]
    critic_only_dim = critic_dim - policy_dim
    num_actions = src_sd["log_std"].shape[0]
    actor_dims = [src_sd[f"actor.{i}.weight"].shape[0] for i in a_idx[:-1]]
    critic_dims = [src_sd[f"critic.{i}.weight"].shape[0] for i in c_idx[:-1]]
    assert critic_only_dim > 0, (policy_dim, critic_dim)
    print(f"source: policy obs {policy_dim}, critic obs {critic_dim} (= policy + {critic_only_dim}), "
          f"actions {num_actions}, actor {actor_dims}, critic {critic_dims}, "
          f"iter {ck.get('iter')}, action std {_fmt(src_sd['log_std'].exp().tolist())}")

    # Rebuild the source module and load it strictly: proves the layout assumed below.
    obs, groups = _fake_obs(policy_dim, critic_only_dim)
    src = ActorCritic(obs, groups, num_actions, actor_obs_normalization=True, critic_obs_normalization=True,
                      actor_hidden_dims=actor_dims, critic_hidden_dims=critic_dims, activation=args.activation,
                      init_noise_std=1.0, noise_std_type="log")
    src.load_state_dict(src_sd, strict=True)

    # ------------------------------------------------------------------ target
    gru = _build_recurrent(policy_dim, critic_only_dim, num_actions, actor_dims, critic_dims, args)
    # state_dict() tensors alias the module's parameters; edit them in place.
    sd = gru.state_dict()
    t_a_idx, t_c_idx = _linear_indices(sd, "actor"), _linear_indices(sd, "critic")
    assert t_a_idx == a_idx and t_c_idx == c_idx, (t_a_idx, a_idx, t_c_idx, c_idx)

    provenance: dict[str, str] = {}

    def mark(keys, how):
        for k in keys:
            assert k in sd, k
            provenance[k] = how

    # (a) exact copies: deep MLP layers, output heads, log_std, normalizers.
    for prefix, idx in (("actor", a_idx), ("critic", c_idx)):
        for i in idx[1:]:
            for part in ("weight", "bias"):
                k = f"{prefix}.{i}.{part}"
                assert sd[k].shape == src_sd[k].shape, (k, sd[k].shape, src_sd[k].shape)
                sd[k].copy_(src_sd[k])
                provenance[k] = EXACT
        for part in NORMALIZER_KEYS:
            k = f"{prefix}_obs_normalizer.{part}"
            assert sd[k].shape == src_sd[k].shape, k
            sd[k].copy_(src_sd[k])
            provenance[k] = EXACT
    sd["log_std"].copy_(src_sd["log_std"])
    provenance["log_std"] = EXACT

    # (b) GRU + first MLP layer.
    for prefix, in_dim, i0 in (("actor", policy_dim, a_idx[0]), ("critic", critic_dim, c_idx[0])):
        mem = f"memory_{prefix[0]}"
        rnn_keys = [f"{mem}.rnn.{n}" for n in ("weight_ih_l0", "weight_hh_l0", "bias_ih_l0", "bias_hh_l0")]
        if args.init == "passthrough":
            init_gru_passthrough(sd, mem, in_dim, args.rnn_hidden_dim, args)
            init_first_layer_from_source(sd, prefix, src_sd[f"{prefix}.{i0}.weight"], src_sd[f"{prefix}.{i0}.bias"], args)
            mark(rnn_keys, DERIVED)  # structured: identity block + fresh memory block
            provenance[f"{prefix}.{i0}.weight"] = DERIVED
            provenance[f"{prefix}.{i0}.bias"] = EXACT
        else:
            mark(rnn_keys, FRESH)
            mark([f"{prefix}.{i0}.weight", f"{prefix}.{i0}.bias"], FRESH)

    # (c) optional re-warming knobs (same semantics as scripts/rewarm_checkpoint.py).
    if args.std is not None:
        sd["log_std"].copy_(torch.tensor(args.std, dtype=sd["log_std"].dtype).log())
        provenance["log_std"] = "override"
    if args.normalizer_count is not None:
        for k in ("actor_obs_normalizer.count", "critic_obs_normalizer.count"):
            sd[k].fill_(int(args.normalizer_count))
            provenance[k] = "override"

    missing = [k for k in sd if k not in provenance]
    assert not missing, f"unclassified tensors: {missing}"

    # ------------------------------------------------------------- verification
    out_sd = {k: v.detach().clone().contiguous() for k, v in sd.items()}
    fresh = _build_recurrent(policy_dim, critic_only_dim, num_actions, actor_dims, critic_dims, args)
    result = fresh.load_state_dict(out_sd, strict=True)
    print(f"strict load into a fresh ActorCriticRecurrent: OK ({result}); "
          f"{len(out_sd)} tensors, {sum(v.numel() for v in out_sd.values())} elements")

    print("\nlayer provenance:")
    for k, v in out_sd.items():
        print(f"  {provenance[k]:8s} {k:36s} {tuple(v.shape)}")
    counts = {}
    for v in provenance.values():
        counts[v] = counts.get(v, 0) + 1
    print("  summary:", counts)

    if not args.no_check:
        crit_mean = src_sd["critic_obs_normalizer._mean"]
        crit_std = src_sd["critic_obs_normalizer._std"]
        res = functional_check(src, fresh, crit_mean, crit_std, policy_dim, out_sd["log_std"], args)
        print(f"\nfunctional check vs source (init={args.init}, s={args.passthrough_scale}, "
              f"gate bias {args.passthrough_gate_bias}, fresh scale {args.fresh_scale}); "
              f"action noise std {_fmt(out_sd['log_std'].exp().tolist())}:")
        for dist, blocks in res.items():
            for name, r in blocks.items():
                print(f"  [{dist:7s}] {name:12s} |da| mean {_fmt(r['action_abs_err_mean'])} "
                      f"max {_fmt(r['action_abs_err_max'])}  mean|da|/noise_std {_fmt(r['action_err_over_noise_std_mean'])}"
                      f"  |dv| mean {_fmt(r['value_abs_err_mean'])}"
                      + (f"  (action batch std {_fmt(r['action_batch_std'])}, value batch std {_fmt(r['value_batch_std'])})"
                         if "action_batch_std" in r else ""))

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    torch.save({"model_state_dict": out_sd, "optimizer_state_dict": {}, "iter": 0, "infos": None}, args.out)
    print(f"\nwrote {args.out}  (load with train.py --checkpoint {args.out} --weights-only)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
