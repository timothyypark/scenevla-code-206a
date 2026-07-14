# Copyright (c) 2025, Ai Robotics @ Berkeley
# All rights reserved.
#
# SPDX-License-Identifier: LicenseRef-Proprietary
#
# This project uses the IsaacLab framework (https://github.com/isaac-sim/IsaacLab),
# which is licensed under the BSD-3-Clause License.

import argparse

import numpy as np
import onnxruntime as ort

parser = argparse.ArgumentParser(description="ONNX model smoke test: load, inspect, and run dummy inference.")
parser.add_argument("model_path", nargs="?", default="model/checkpoints/policy.onnx", help="Path to ONNX model file.")
args = parser.parse_args()

session = ort.InferenceSession(args.model_path)

# Print input / output details
input_name = session.get_inputs()[0].name
input_shape = session.get_inputs()[0].shape
output_name = session.get_outputs()[0].name
output_shape = session.get_outputs()[0].shape

print(f"Input name: {input_name}, shape: {input_shape}")
print(f"Output name: {output_name}, shape: {output_shape}")

# Dummy input (replace with real state observation later)
dummy_input = np.full([dim if dim is not None else 1 for dim in input_shape], 0.5, dtype=np.float32)

# Run inference
outputs = session.run([output_name], {input_name: dummy_input})
action = outputs[0]

print(f"Input: {dummy_input}")
print(f"Action output: {action}")
