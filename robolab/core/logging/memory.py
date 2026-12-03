# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Opt-in process memory snapshots for RoboLab environment lifecycle events."""

import json
import logging
import os
import time
from datetime import UTC, datetime
from pathlib import Path

import torch

logger = logging.getLogger(__name__)

_STATUS_FIELDS = ("VmRSS", "VmHWM", "VmPin", "VmLck", "VmSwap")
_SMAPS_FIELDS = ("Pss", "Pss_Anon", "Pss_File", "Pss_Shmem", "Private_Clean", "Private_Dirty")


def _proc_memory(path: str, fields: tuple[str, ...]) -> dict[str, int]:
    values = {}
    with open(path) as source:
        for line in source:
            name, _, value = line.partition(":")
            if name in fields:
                values[name] = int(value.split()[0]) * 1024
    return values


class EnvironmentMemoryLog:
    """Write one JSON record per process and lifecycle event when enabled."""

    def __init__(self, directory: str, device: str, step_interval: int):
        self.path = Path(directory) / f"robolab-memory-{os.getpid()}.jsonl"
        self.device = torch.device(device)
        self.step_interval = step_interval
        self.steps = 0
        self.failed = False

    @classmethod
    def from_config(cls, device: str):
        directory = os.environ.get("ROBOLAB_MEMORY_LOG_DIR")
        if not directory:
            return None
        try:
            interval = int(os.environ.get("ROBOLAB_MEMORY_LOG_STEP_INTERVAL", "0"))
            if interval < 0:
                raise ValueError("step interval must be nonnegative")
            Path(directory).mkdir(parents=True, exist_ok=True)
        except (OSError, ValueError) as error:
            logger.warning("Could not enable RoboLab memory logging: %s", error)
            return None
        return cls(directory, device, interval)

    def snapshot(self, stage: str, **details):
        if self.failed:
            return
        record = {
            "stage": stage,
            "pid": os.getpid(),
            "utc": datetime.now(UTC).isoformat(timespec="milliseconds"),
            "monotonic_ns": time.monotonic_ns(),
            "steps": self.steps,
            "device": str(self.device),
            **details,
        }
        if self.device.type == "cuda" and torch.cuda.is_initialized():
            record["torch_bytes"] = {
                "allocated": torch.cuda.memory_allocated(self.device),
                "reserved": torch.cuda.memory_reserved(self.device),
                "peak_allocated": torch.cuda.max_memory_allocated(self.device),
                "peak_reserved": torch.cuda.max_memory_reserved(self.device),
            }
        host = {}
        for path, fields in (("status", _STATUS_FIELDS), ("smaps_rollup", _SMAPS_FIELDS)):
            try:
                host.update(_proc_memory(f"/proc/self/{path}", fields))
            except OSError as error:
                record[f"{path}_error"] = str(error)
        record["host_bytes"] = host
        record["sample_end_monotonic_ns"] = time.monotonic_ns()
        try:
            with self.path.open("a") as output:
                output.write(json.dumps(record) + "\n")
        except OSError as error:
            self.failed = True
            logger.warning("Could not write RoboLab memory log %s: %s", self.path, error)

    def step(self):
        self.steps += 1
        if self.step_interval and self.steps % self.step_interval == 0:
            self.snapshot("after_step")
