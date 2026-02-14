#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Remote multi-camera inference server for Alpamayo-R1.

Client sends 4 camera frames over TCP, server runs inference and returns a driving decision.
Protocol: JSON lines (one JSON object per line).
"""

import argparse
import base64
import io
import json
import os
import socketserver
import time
from collections import deque
from typing import Any

import numpy as np
import torch
from PIL import Image

from alpamayo_r1 import helper
from alpamayo_r1.models.alpamayo_r1 import AlpamayoR1

CAMERA_ORDER = ["front_left", "front_right", "left", "right"]


def _decode_image_from_b64_jpeg(encoded: str) -> torch.Tensor:
    """Decode base64 JPEG to torch tensor in (C, H, W) uint8."""
    raw = base64.b64decode(encoded)
    pil_img = Image.open(io.BytesIO(raw)).convert("RGB")
    arr = np.asarray(pil_img, dtype=np.uint8)
    return torch.from_numpy(arr).permute(2, 0, 1).contiguous()


def _default_ego_history(device: str | torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    """Build zero ego-history placeholders when odometry isn't streamed."""
    ego_history_xyz = torch.zeros((1, 1, 16, 3), dtype=torch.float32, device=device)
    ego_history_rot = torch.eye(3, dtype=torch.float32, device=device).view(1, 1, 1, 3, 3).repeat(
        1, 1, 16, 1, 1
    )
    return ego_history_xyz, ego_history_rot


def _trajectory_to_decision(pred_xyz: torch.Tensor) -> dict[str, float]:
    """Convert first predicted trajectory to coarse steering/throttle/brake commands."""
    traj = pred_xyz[0, 0, 0].detach().float().cpu().numpy()  # (T, 3)
    lookahead_idx = min(4, traj.shape[0] - 1)

    x0 = float(traj[0, 0])
    y0 = float(traj[0, 1])
    xh = float(traj[lookahead_idx, 0])
    yh = float(traj[lookahead_idx, 1])

    steering = float(np.clip(np.arctan2(yh, max(abs(xh), 1e-3)), -0.7, 0.7))
    speed_proxy = float(np.linalg.norm([xh, yh]) / ((lookahead_idx + 1) * 0.1))
    throttle = float(np.clip(speed_proxy / 8.0, 0.0, 1.0))
    brake = 0.2 if x0 < -0.2 else 0.0

    return {
        "steering": steering,
        "throttle": throttle,
        "brake": float(brake),
        "target_x_m": xh,
        "target_y_m": yh,
    }


class InferenceRuntime:
    def __init__(
        self,
        model_path: str,
        num_frames: int,
        top_p: float,
        temperature: float,
        max_generation_length: int,
        num_traj_samples: int,
    ) -> None:
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        model_dtype = torch.bfloat16 if self.device == "cuda" else torch.float32

        self.model = AlpamayoR1.from_pretrained(model_path, dtype=model_dtype).to(self.device)
        self.processor = helper.get_processor(self.model.tokenizer)
        self.num_frames = num_frames
        self.top_p = top_p
        self.temperature = temperature
        self.max_generation_length = max_generation_length
        self.num_traj_samples = num_traj_samples

        self.frame_buffers = {cam: deque(maxlen=num_frames) for cam in CAMERA_ORDER}
        self.sequence_id = 0

    def _buffers_ready(self) -> bool:
        return all(len(self.frame_buffers[cam]) == self.num_frames for cam in CAMERA_ORDER)

    def push_frames(self, frame_bundle: dict[str, str]) -> None:
        for cam in CAMERA_ORDER:
            if cam not in frame_bundle:
                raise ValueError(f"Missing camera frame: {cam}")
            frame_tensor = _decode_image_from_b64_jpeg(frame_bundle[cam])
            self.frame_buffers[cam].append(frame_tensor)

    def infer(self) -> dict[str, Any]:
        if not self._buffers_ready():
            needed = {cam: self.num_frames - len(self.frame_buffers[cam]) for cam in CAMERA_ORDER}
            return {
                "type": "decision",
                "status": "warming_up",
                "missing_frames": needed,
            }

        camera_frames = []
        for cam in CAMERA_ORDER:
            seq = list(self.frame_buffers[cam])
            camera_frames.append(torch.stack(seq, dim=0))  # (T, C, H, W)
        image_frames = torch.stack(camera_frames, dim=0)  # (4, T, C, H, W)

        messages = helper.create_message(image_frames.flatten(0, 1))
        inputs = self.processor.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=False,
            continue_final_message=True,
            return_dict=True,
            return_tensors="pt",
        )

        ego_history_xyz, ego_history_rot = _default_ego_history(self.device)
        model_inputs = {
            "tokenized_data": inputs,
            "ego_history_xyz": ego_history_xyz,
            "ego_history_rot": ego_history_rot,
        }
        model_inputs = helper.to_device(model_inputs, self.device)

        torch.cuda.manual_seed_all(42) if self.device == "cuda" else None
        t0 = time.time()

        if self.device == "cuda":
            with torch.autocast("cuda", dtype=torch.bfloat16):
                pred_xyz, _pred_rot, extra = self.model.sample_trajectories_from_data_with_vlm_rollout(
                    data=model_inputs,
                    top_p=self.top_p,
                    temperature=self.temperature,
                    num_traj_samples=self.num_traj_samples,
                    max_generation_length=self.max_generation_length,
                    return_extra=True,
                )
        else:
            pred_xyz, _pred_rot, extra = self.model.sample_trajectories_from_data_with_vlm_rollout(
                data=model_inputs,
                top_p=self.top_p,
                temperature=self.temperature,
                num_traj_samples=self.num_traj_samples,
                max_generation_length=self.max_generation_length,
                return_extra=True,
            )

        latency_ms = (time.time() - t0) * 1000.0
        decision = _trajectory_to_decision(pred_xyz)
        self.sequence_id += 1

        cot_text = None
        if isinstance(extra, dict) and "cot" in extra and len(extra["cot"]) > 0 and len(extra["cot"][0]) > 0:
            cot_text = str(extra["cot"][0][0])

        return {
            "type": "decision",
            "status": "ok",
            "sequence_id": self.sequence_id,
            "latency_ms": latency_ms,
            "decision": decision,
            "cot": cot_text,
        }


class StreamingHandler(socketserver.StreamRequestHandler):
    def handle(self) -> None:
        self.server: "InferenceTCPServer"
        while True:
            raw = self.rfile.readline()
            if not raw:
                return

            try:
                request = json.loads(raw.decode("utf-8"))
                if request.get("type") != "frame_bundle":
                    raise ValueError("Unsupported message type")

                frames = request.get("frames", {})
                self.server.runtime.push_frames(frames)
                response = self.server.runtime.infer()
            except Exception as exc:
                response = {
                    "type": "decision",
                    "status": "error",
                    "error": str(exc),
                }

            self.wfile.write((json.dumps(response) + "\n").encode("utf-8"))
            self.wfile.flush()


class InferenceTCPServer(socketserver.ThreadingTCPServer):
    allow_reuse_address = True

    def __init__(self, server_address: tuple[str, int], runtime: InferenceRuntime):
        super().__init__(server_address, StreamingHandler)
        self.runtime = runtime


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Alpamayo-R1 remote 4-camera inference server")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=9099)
    parser.add_argument("--model-path", default=os.path.expanduser("~/Alpamayo-R1-10B"))
    parser.add_argument("--num-frames", type=int, default=4, help="History frames kept per camera")
    parser.add_argument("--top-p", type=float, default=0.98)
    parser.add_argument("--temperature", type=float, default=0.6)
    parser.add_argument("--max-generation-length", type=int, default=256)
    parser.add_argument("--num-traj-samples", type=int, default=1)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    runtime = InferenceRuntime(
        model_path=args.model_path,
        num_frames=args.num_frames,
        top_p=args.top_p,
        temperature=args.temperature,
        max_generation_length=args.max_generation_length,
        num_traj_samples=args.num_traj_samples,
    )

    with InferenceTCPServer((args.host, args.port), runtime) as server:
        print(f"Inference server listening on {args.host}:{args.port} (device={runtime.device})")
        server.serve_forever()


if __name__ == "__main__":
    main()
