# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

# End-to-end example script for the inference pipeline:
# This script loads a dataset, runs inference, and computes the minADE.
# It can be used to test the inference pipeline.
import os
import torch
import numpy as np
import matplotlib.pyplot as plt

from alpamayo_r1.models.alpamayo_r1 import AlpamayoR1
from alpamayo_r1.load_physical_aiavdataset import load_physical_aiavdataset
from alpamayo_r1 import helper


def visualize_car_movement(pred_xyz, pred_rot, extra, data):
    """
    Visualize the car movement using predicted rotation and XYZ coordinates.

    Args:
        pred_xyz: Predicted XYZ coordinates from the model
        pred_rot: Predicted rotation matrices from the model
        extra: Extra information from the model (e.g., Chain-of-Causation)
        data: Original data containing ground truth information
    """
    def rotate_90cc(xy):
        # Rotate (x, y) by 90 deg CCW -> (y, -x)
        return np.stack([-xy[1], xy[0]], axis=0)

    # Extract ground truth trajectory
    gt_xy = data["ego_future_xyz"].cpu()[0, 0, :, :2].T.numpy()
    gt_xy_rot = rotate_90cc(gt_xy)

    # Plot ground truth trajectory
    plt.figure(figsize=(10, 8))
    plt.plot(*gt_xy_rot, "r-", label="Ground Truth Trajectory", linewidth=2)

    # Plot predicted trajectories
    for i in range(pred_xyz.shape[2]):
        pred_xy = pred_xyz.cpu()[0, 0, i, :, :2].T.numpy()
        pred_xy_rot = rotate_90cc(pred_xy)
        plt.plot(*pred_xy_rot, "o-", label=f"Predicted Trajectory #{i + 1}", markersize=4)

    plt.ylabel("y coordinate (meters)")
    plt.xlabel("x coordinate (meters)")
    plt.title("Car Movement Visualization: Ground Truth vs Predicted Trajectories")
    plt.legend(loc="best")
    plt.grid(True, alpha=0.3)
    plt.axis("equal")

    # Print Chain-of-Causation if available
    if "cot" in extra and len(extra["cot"]) > 0:
        print("Chain-of-Causation (per trajectory):")
        for idx, cot in enumerate(extra["cot"][0]):
            print(f"Trajectory {idx + 1}: {cot}")

    plt.tight_layout()
    plt.savefig("car_movement_visualization.png", dpi=150, bbox_inches='tight')
    plt.show()


local_model_path = os.path.expanduser("~/Alpamayo-R1-10B")
# Example clip ID
clip_id = "030c760c-ae38-49aa-9ad8-f5650a545d26"
print(f"Loading dataset for clip_id: {clip_id}...")
data = load_physical_aiavdataset(clip_id, t0_us=5_100_000)
print("Dataset loaded.")
messages = helper.create_message(data["image_frames"].flatten(0, 1))

#model = AlpamayoR1.from_pretrained("nvidia/Alpamayo-R1-10B", dtype=torch.bfloat16).to("cuda")
print(f"Loading Alpamayo-R1 from {local_model_path}...")
model = AlpamayoR1.from_pretrained(
    local_model_path, 
    dtype=torch.bfloat16
).to("cuda")

processor = helper.get_processor(model.tokenizer)

inputs = processor.apply_chat_template(
    messages,
    tokenize=True,
    add_generation_prompt=False,
    continue_final_message=True,
    return_dict=True,
    return_tensors="pt",
)
model_inputs = {
    "tokenized_data": inputs,
    "ego_history_xyz": data["ego_history_xyz"],
    "ego_history_rot": data["ego_history_rot"],
}

model_inputs = helper.to_device(model_inputs, "cuda")

torch.cuda.manual_seed_all(42)
with torch.autocast("cuda", dtype=torch.bfloat16):
    pred_xyz, pred_rot, extra = model.sample_trajectories_from_data_with_vlm_rollout(
        data=model_inputs,
        top_p=0.98,
        temperature=0.6,
        num_traj_samples=1,  # Feel free to raise this for more output trajectories and CoC traces.
        max_generation_length=256,
        return_extra=True,
    )
print(pred_xyz)
print(pred_rot)
print(extra)
# the size is [batch_size, num_traj_sets, num_traj_samples]
print("Chain-of-Causation (per trajectory):\n", extra["cot"][0])

gt_xy = data["ego_future_xyz"].cpu()[0, 0, :, :2].T.numpy()
pred_xy = pred_xyz.cpu().numpy()[0, 0, :, :, :2].transpose(0, 2, 1)
diff = np.linalg.norm(pred_xy - gt_xy[None, ...], axis=1).mean(-1)
min_ade = diff.min()
print("minADE:", min_ade, "meters")
print(
    "Note: VLA-reasoning models produce nondeterministic outputs due to trajectory sampling, "
    "hardware differences, etc. With num_traj_samples=1 (set for GPU memory compatibility), "
    "variance in minADE is expected. For visual sanity checks, see notebooks/inference.ipynb"
)

# Visualize the car movement
visualize_car_movement(pred_xyz, pred_rot, extra, data)
