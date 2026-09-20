"""Training entry points. Run `python -m train --help` without starting Isaac."""

import argparse
import runpy
import sys

COMMANDS = {
    "betaflight": "train.train_betaflight_policy",
    "evaluate": "train.evaluate_betaflight_training",
    "audit": "train.audit_betaflight_learning",
    "rsl-rl": "train.rsl_rl.train",
    "skrl": "train.skrl.train",
    "play-rsl": "train.rsl_rl.play",
    "play-skrl": "train.skrl.play",
    "pilot": "train.eval_pilot",
    "export": "train.package_physical_actor",
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=COMMANDS)
    parser.add_argument(
        "args", nargs=argparse.REMAINDER, help="arguments for the selected trainer"
    )
    args = parser.parse_args()
    sys.argv = [COMMANDS[args.command], *args.args]
    runpy.run_module(COMMANDS[args.command], run_name="__main__")


if __name__ == "__main__":
    main()
