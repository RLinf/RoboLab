# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Opt-in PhysX GPU scene capacity peaks for each RoboLab episode."""

import json
import logging
import os
from pathlib import Path

logger = logging.getLogger(__name__)

_COUNTERS = (
    ("total_aggregate_pairs", "gpu_mem_total_aggregate_pairs", "gpu_total_aggregate_pairs_capacity"),
    ("found_lost_aggregate_pairs", "gpu_mem_found_lost_aggregate_pairs", "gpu_found_lost_aggregate_pairs_capacity"),
    ("rigid_contact_count", "gpu_mem_rigid_contact_count", "gpu_max_rigid_contact_count"),
)


class PhysxCapacityLog:
    """Read the native allocator statistics after each PhysX step."""

    @classmethod
    def start(cls, cfg):
        directory = os.environ.get("ROBOLAB_PHYSX_LOG_DIR")
        if not directory or not str(cfg.sim.device).startswith("cuda"):
            return None
        try:
            return cls(Path(directory), cfg)
        except (AttributeError, ImportError, OSError, RuntimeError) as error:
            logger.warning("Could not enable RoboLab PhysX capacity logging: %s", error)
            return None

    def __init__(self, directory: Path, cfg):
        from isaacsim.core.utils.stage import get_current_stage_id
        from omni.physx import get_physx_interface, get_physx_statistics_interface
        from omni.physx.bindings._physx import PhysicsSceneStats
        from pxr import PhysicsSchemaTools

        directory.mkdir(parents=True, exist_ok=True)
        self._pid = os.getpid()
        self._path = directory / f"robolab-physx-{self._pid}.jsonl"
        self._task = getattr(cfg, "_task_name", type(cfg).__name__)
        self._seed = cfg.seed
        self._gpu = os.environ.get("CUDA_VISIBLE_DEVICES", str(cfg.sim.device))
        self._scene_path = cfg.sim.physics_prim_path
        self._encode_path = PhysicsSchemaTools.sdfPathToInt
        self._get_stage_id = get_current_stage_id
        self._stage_id = None
        self._get_stats = get_physx_statistics_interface().get_physx_scene_statistics
        self._stats = PhysicsSceneStats()
        self._capacities = {capacity: getattr(cfg.sim.physx, capacity) for _, _, capacity in _COUNTERS}
        self._peaks = {}
        self._physics_steps = 0
        self._failed_samples = 0
        self._write_failed = False
        self.report("start")
        self._subscription = get_physx_interface().subscribe_physics_on_step_events(self._sample, False, 0)

    def _sample(self, _dt: float) -> None:
        self._physics_steps += 1
        if self._stage_id is None:
            # PhysX resolves scene path IDs once the USD stage is attached.
            self._stage_id = self._get_stage_id()
            self._scene_id = self._encode_path(self._scene_path)
        if not self._get_stats(self._stage_id, self._scene_id, self._stats):
            self._failed_samples += 1
            return

        increased = False
        for metric, field, _ in _COUNTERS:
            value = getattr(self._stats, field)
            if value > self._peaks.get(metric, -1):
                self._peaks[metric] = value
                increased = True
        if increased:
            self.report("peak")

    def report(self, event: str) -> None:
        """Persist current peaks and sample coverage for this scene."""
        if self._write_failed:
            return
        record = {
            "event": event,
            "pid": self._pid,
            "gpu": self._gpu,
            "task": self._task,
            "seed": self._seed,
            "physics_steps": self._physics_steps,
            "failed_samples": self._failed_samples,
            "peaks": self._peaks,
            "capacities": self._capacities,
        }
        try:
            with self._path.open("a") as output:
                output.write(json.dumps(record) + "\n")
        except OSError as error:
            self._write_failed = True
            logger.warning("Could not write RoboLab PhysX capacity log %s: %s", self._path, error)

    def close(self) -> None:
        """Release the callback before the physics scene is torn down."""
        self._subscription.unsubscribe()
        self.report("close")
