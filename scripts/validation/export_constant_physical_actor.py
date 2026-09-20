# Copyright (c) 2026, C.K. Wolfe
# All rights reserved.
# SPDX-License-Identifier: LicenseRef-Proprietary

"""Export a declared constant-command diagnostic, not a learned racing policy."""

import argparse
import json
from pathlib import Path

import torch


class ConstantCommand(torch.nn.Module):
    action: torch.Tensor

    def __init__(self, action: list[float]) -> None:
        super().__init__()
        self.register_buffer("action", torch.tensor(action, dtype=torch.float32))

    def forward(self, observation: torch.Tensor) -> torch.Tensor:
        assert observation.shape[-1] == 39
        return self.action.expand(observation.shape[0], -1)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--action", nargs=4, type=float, required=True)
    args = parser.parse_args()
    assert all(-1 <= x <= 1 for x in args.action)
    args.output.mkdir(parents=True, exist_ok=False)
    torch.jit.script(ConstantCommand(args.action).eval()).save(
        str(args.output / "actor_normalized.pt")
    )
    (args.output / "SOURCE.json").write_text(
        json.dumps({"scope": __doc__, "action": args.action}, indent=2) + "\n"
    )
