#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Remote camera client for Alpamayo-R1 inference server.

Captures 4 camera streams (2 front + left + right), sends bundles to server, and prints decisions.
Supports continuous streaming and interactive trigger modes.
"""

import argparse
import base64
import json
import socket
import time
from typing import Any

import cv2
import numpy as np

CAMERA_ORDER = ["front_left", "front_right", "left", "right"]


def _encode_frame_b64_jpeg(frame_bgr: np.ndarray, jpeg_quality: int) -> str:
    ok, buf = cv2.imencode(
        ".jpg",
        frame_bgr,
        [int(cv2.IMWRITE_JPEG_QUALITY), int(np.clip(jpeg_quality, 1, 100))],
    )
    if not ok:
        raise RuntimeError("Failed to encode camera frame")
    return base64.b64encode(buf.tobytes()).decode("ascii")


class CameraSource:
    def __init__(self, source: str, width: int, height: int) -> None:
        self.source = source
        self.width = width
        self.height = height

        parsed_source: Any
        if source.isdigit():
            parsed_source = int(source)
        else:
            parsed_source = source

        self.cap = cv2.VideoCapture(parsed_source)
        if self.cap.isOpened():
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)

    def read(self, cam_name: str) -> np.ndarray:
        if self.cap.isOpened():
            ok, frame = self.cap.read()
            if ok and frame is not None:
                return frame

        # Fallback synthetic frame to keep pipeline alive if camera drops.
        img = np.zeros((self.height, self.width, 3), dtype=np.uint8)
        color_map = {
            "front_left": (0, 80, 255),
            "front_right": (0, 255, 80),
            "left": (255, 120, 0),
            "right": (255, 0, 180),
        }
        img[:] = color_map.get(cam_name, (90, 90, 90))
        cv2.putText(img, f"NO SIGNAL: {cam_name}", (20, self.height // 2), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)
        return img

    def close(self) -> None:
        if self.cap.isOpened():
            self.cap.release()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Remote 4-camera stream client")
    parser.add_argument("--server-host", default="127.0.0.1")
    parser.add_argument("--server-port", type=int, default=9099)
    parser.add_argument("--front-left", default="0", help="Camera index or stream URL")
    parser.add_argument("--front-right", default="1", help="Camera index or stream URL")
    parser.add_argument("--left", default="2", help="Camera index or stream URL")
    parser.add_argument("--right", default="3", help="Camera index or stream URL")
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=384)
    parser.add_argument("--fps", type=float, default=5.0)
    parser.add_argument("--jpeg-quality", type=int, default=80)
    parser.add_argument(
        "--trigger-mode",
        choices=["stream", "key", "command"],
        default="stream",
        help="stream: continuous FPS loop, key: press key to capture+predict, command: type command to capture+predict",
    )
    parser.add_argument(
        "--preview",
        action="store_true",
        help="Show camera preview window in key mode",
    )
    return parser.parse_args()


def _capture_frames_payload(sources: dict[str, CameraSource], jpeg_quality: int) -> dict[str, str]:
    frames_payload = {}
    for cam in CAMERA_ORDER:
        frame = sources[cam].read(cam)
        frames_payload[cam] = _encode_frame_b64_jpeg(frame, jpeg_quality)
    return frames_payload


def _capture_raw_frames(sources: dict[str, CameraSource]) -> dict[str, np.ndarray]:
    return {cam: sources[cam].read(cam) for cam in CAMERA_ORDER}


def _send_request(sock_file_w: Any, sock_file_r: Any, frames_payload: dict[str, str]) -> None:
    request = {
        "type": "frame_bundle",
        "client_time": time.time(),
        "frames": frames_payload,
    }
    sock_file_w.write((json.dumps(request) + "\n").encode("utf-8"))
    sock_file_w.flush()

    line = sock_file_r.readline()
    if not line:
        raise ConnectionError("Server closed connection")

    response = json.loads(line.decode("utf-8"))
    status = response.get("status", "unknown")
    if status == "ok":
        decision = response.get("decision", {})
        print(
            "seq={seq} latency={lat:.1f}ms steer={st:.3f} thr={th:.3f} brk={br:.3f}".format(
                seq=response.get("sequence_id", -1),
                lat=float(response.get("latency_ms", -1.0)),
                st=float(decision.get("steering", 0.0)),
                th=float(decision.get("throttle", 0.0)),
                br=float(decision.get("brake", 0.0)),
            )
        )
    elif status == "warming_up":
        print(f"warming_up missing={response.get('missing_frames')}")
    else:
        print(f"error from server: {response.get('error', response)}")


def _run_stream_mode(args: argparse.Namespace, sources: dict[str, CameraSource], sock_file_w: Any, sock_file_r: Any) -> None:
    frame_interval = 1.0 / max(args.fps, 0.1)
    while True:
        t0 = time.time()
        frames_payload = _capture_frames_payload(sources, args.jpeg_quality)
        _send_request(sock_file_w, sock_file_r, frames_payload)
        dt = time.time() - t0
        sleep_time = frame_interval - dt
        if sleep_time > 0:
            time.sleep(sleep_time)


def _render_preview(raw_frames: dict[str, np.ndarray]) -> None:
    h, w = next(iter(raw_frames.values())).shape[:2]

    def _fit(img: np.ndarray) -> np.ndarray:
        return cv2.resize(img, (w, h), interpolation=cv2.INTER_AREA)

    top = np.hstack([_fit(raw_frames["front_left"]), _fit(raw_frames["front_right"])])
    bottom = np.hstack([_fit(raw_frames["left"]), _fit(raw_frames["right"])])
    grid = np.vstack([top, bottom])

    cv2.putText(
        grid,
        "Press any key to capture+predict | q to quit",
        (16, 34),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.9,
        (255, 255, 255),
        2,
    )
    cv2.imshow("alpamayo_remote_cli", grid)


def _run_key_mode(args: argparse.Namespace, sources: dict[str, CameraSource], sock_file_w: Any, sock_file_r: Any) -> None:
    print("Key mode active: press any key to capture+predict, 'q' to quit.")
    print("Tip: use --preview to see all 4 cameras in one window.")

    while True:
        raw_frames = _capture_raw_frames(sources)

        if args.preview:
            _render_preview(raw_frames)
            key = cv2.waitKey(0) & 0xFF
            if key in (ord("q"), ord("Q")):
                return
        else:
            key_input = input("Press Enter to capture+predict ('q' to quit): ").strip().lower()
            if key_input == "q":
                return

        frames_payload = {
            cam: _encode_frame_b64_jpeg(raw_frames[cam], args.jpeg_quality)
            for cam in CAMERA_ORDER
        }
        _send_request(sock_file_w, sock_file_r, frames_payload)


def _run_command_mode(args: argparse.Namespace, sources: dict[str, CameraSource], sock_file_w: Any, sock_file_r: Any) -> None:
    print("Command mode active.")
    print("Commands: capture (or c), warmup [N], help (or h), quit (or q)")

    while True:
        raw = input("remote-cli> ").strip()
        if not raw:
            continue

        parts = raw.split()
        cmd = parts[0].lower()

        if cmd in {"quit", "q", "exit"}:
            return

        if cmd in {"help", "h"}:
            print("capture|c: capture one frame bundle and run prediction")
            print("warmup N: send N capture requests to fill history buffer quickly")
            print("quit|q: exit client")
            continue

        if cmd in {"capture", "c"}:
            frames_payload = _capture_frames_payload(sources, args.jpeg_quality)
            _send_request(sock_file_w, sock_file_r, frames_payload)
            continue

        if cmd == "warmup":
            count = 1
            if len(parts) > 1:
                try:
                    count = max(1, int(parts[1]))
                except ValueError:
                    print("Invalid warmup count. Use: warmup 4")
                    continue
            for _ in range(count):
                frames_payload = _capture_frames_payload(sources, args.jpeg_quality)
                _send_request(sock_file_w, sock_file_r, frames_payload)
            continue

        print(f"Unknown command: {cmd}. Type 'help'.")


def main() -> None:
    args = parse_args()
    sources = {
        "front_left": CameraSource(args.front_left, args.width, args.height),
        "front_right": CameraSource(args.front_right, args.width, args.height),
        "left": CameraSource(args.left, args.width, args.height),
        "right": CameraSource(args.right, args.width, args.height),
    }

    with socket.create_connection((args.server_host, args.server_port)) as sock:
        sock_file_r = sock.makefile("rb")
        sock_file_w = sock.makefile("wb")
        print(f"Connected to inference server at {args.server_host}:{args.server_port}")

        try:
            if args.trigger_mode == "stream":
                _run_stream_mode(args, sources, sock_file_w, sock_file_r)
            elif args.trigger_mode == "key":
                _run_key_mode(args, sources, sock_file_w, sock_file_r)
            else:
                _run_command_mode(args, sources, sock_file_w, sock_file_r)
        finally:
            for src in sources.values():
                src.close()
            cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
