# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from typing import Any

import torch

from robolab.core.sensors.contact_sensor_utils import get_batch_contact_sensor
from robolab.core.task.conditionals import (
    get_wrong_object_grabbed,
    gripper_fully_closed,
    gripper_hit_table,
    gripper_slightly_closed,
    object_grabbed,
    object_upright,
)
from robolab.core.task.predicate_logic import in_contact
from robolab.core.task.status import StatusCode
from robolab.core.utils.isaaclab_compat import as_torch
from robolab.core.world.world_state import get_world


class EventTracker:
    """
    Tracks grasp-related events across multiple parallel environments.

    Uses batched WorldState queries (env_id=None) for efficient per-env event
    detection. All internal state is stored as (num_envs,) tensors.

    Events tracked:
    - WRONG_OBJECT_GRABBED: When gripper grabs an object not in the intended target list
    - GRIPPER_HIT_TABLE: When gripper makes contact with table
    - GRIPPER_FULLY_CLOSED: When gripper closes fully (potential failed grasp)
    - OBJECT_STARTED_MOVING: Non-target object transitioned from stationary to moving
    - OBJECT_BUMPED: When object stops after small movement (< move_threshold), minor collision
    - OBJECT_MOVED: When object stops after significant movement (>= move_threshold), knocked/pushed
    - OBJECT_OUT_OF_SCENE: Object moved outside the workspace bounding box (fell off table)
    - OBJECT_TIPPED_OVER: Object that should be upright has fallen over
    - TARGET_OBJECT_DROPPED: Target object was grabbed but dropped mid-transport
    - GRIPPER_HIT_OBJECT: Gripper collided with a non-target object
    - MULTIPLE_OBJECTS_GRABBED: Gripper is in contact with multiple objects simultaneously

    Each event is recorded only on first occurrence per env. The tracker resets when
    the condition clears, allowing the event to be recorded again if it reoccurs.
    """

    def __init__(
        self,
        num_envs: int = 1,
        device: torch.device = None,
        bump_threshold: float = 0.05,
        move_threshold: float = 0.50,
        velocity_threshold: float = 0.05,
        workspace_center: tuple[float, float, float] = (0.55, 0.0, 0.5),
        workspace_size: tuple[float, float, float] = (2.0, 2.0, 2.0)
    ):
        self.num_envs = num_envs
        self.device = device or torch.device("cpu")
        self.bump_threshold = bump_threshold
        self.move_threshold = move_threshold
        self.velocity_threshold = velocity_threshold

        self.workspace_center = torch.tensor(workspace_center, device=self.device)
        self.workspace_half_size = torch.tensor(workspace_size, device=self.device) / 2.0
        self.reset()

    def reset(self) -> None:
        """Reset all event trackers to initial state for all envs."""
        N, dev = self.num_envs, self.device

        # Per-env wrong object grab tracking (string names, must be dict)
        self._recorded_wrong_object_grab: dict[int, str | None] = {i: None for i in range(N)}
        self._has_recorded_wrong_grab: bool = False

        # Per-env bool tensors
        self._recorded_gripper_hit_table = torch.zeros(N, dtype=torch.bool, device=dev)
        self._recorded_gripper_fully_closed = torch.zeros(N, dtype=torch.bool, device=dev)
        self._recorded_multiple_grab = torch.zeros(N, dtype=torch.bool, device=dev)
        self._target_was_grabbed = torch.zeros(N, dtype=torch.bool, device=dev)
        self._recorded_target_dropped = torch.zeros(N, dtype=torch.bool, device=dev)

        # Per-object per-env state (populated lazily)
        self._object_is_moving: dict[str, torch.Tensor] = {}          # obj -> (N,) bool
        self._position_when_started_moving: dict[str, torch.Tensor] = {}  # obj -> (N, 3)
        self._started_moving_mask: dict[str, torch.Tensor] = {}       # obj -> (N,) bool: which envs have a start pos
        self._recorded_out_of_scene: dict[str, torch.Tensor] = {}     # obj -> (N,) bool
        self._recorded_tipped_objects: dict[str, torch.Tensor] = {}   # obj -> (N,) bool
        self._recorded_gripper_hit_objects: dict[str, torch.Tensor] = {}  # obj -> (N,) bool

    def reset_envs(self, env_ids: list[int]) -> None:
        """Reset event state for specific envs only."""
        for eid in env_ids:
            self._recorded_wrong_object_grab[eid] = None
        self._has_recorded_wrong_grab = any(v is not None for v in self._recorded_wrong_object_grab.values())
        idx = torch.tensor(env_ids, dtype=torch.long, device=self.device)
        self._recorded_gripper_hit_table[idx] = False
        self._recorded_gripper_fully_closed[idx] = False
        self._recorded_multiple_grab[idx] = False
        self._target_was_grabbed[idx] = False
        self._recorded_target_dropped[idx] = False
        for d in (self._object_is_moving, self._position_when_started_moving,
                  self._started_moving_mask, self._recorded_out_of_scene,
                  self._recorded_tipped_objects, self._recorded_gripper_hit_objects):
            for t in d.values():
                t[idx] = 0

    def _is_outside_workspace_batched(self, positions: torch.Tensor) -> torch.Tensor:
        """Check if positions are outside workspace. positions: (N, 3), returns (N,) bool."""
        diff = torch.abs(positions - self.workspace_center)
        return torch.any(diff > self.workspace_half_size, dim=-1)

    def _get_not_intended_mask(
        self,
        obj_name: str,
        per_env_intended: list[set[str]],
        mask_cache: dict[str, tuple[bool, torch.Tensor | None]] | None = None,
    ) -> torch.Tensor | None:
        """Return (N,) bool mask where obj_name is NOT intended, or None if intended everywhere."""
        if mask_cache is not None and obj_name in mask_cache:
            return mask_cache[obj_name][1]
        flags = [obj_name not in per_env_intended[eid] for eid in range(self.num_envs)]
        any_true = any(flags)
        mask = (
            torch.tensor(flags, dtype=torch.bool, device=self.device)
            if any_true
            else None
        )
        if mask_cache is not None:
            mask_cache[obj_name] = (any_true, mask)
        return mask

    def _check_wrong_object_grabbed_batched(
        self,
        env: Any,
        per_env_intended: list[set[str]],
        ignore_set: set[str],
        active_mask: torch.Tensor,
        verbose: bool,
    ) -> list[tuple[str, StatusCode, torch.Tensor]]:
        """Vectorized wrong-object-grabbed detection avoiding N per-env CUDA syncs."""
        events: list[tuple[str, StatusCode, torch.Tensor]] = []
        world = get_world(env)
        contact_objects = getattr(env.cfg, "contact_object_list", None) or []
        candidates = [obj for obj in contact_objects if obj not in ignore_set]
        labels = world.resolve_contact_bodies("gripper")

        wrong_per_env: list[str | None] = [None] * self.num_envs
        any_wrong = False
        if candidates and labels:
            closed_tensors = []
            for label in labels:
                closed = gripper_slightly_closed(env, gripper_name=label, env_id=None)
                if not isinstance(closed, torch.Tensor):
                    closed = torch.full((self.num_envs,), bool(closed), dtype=torch.bool, device=self.device)
                closed_tensors.append(closed & active_mask)
            any_closed_flags = (
                torch.stack(closed_tensors).any(dim=1).tolist()
                if len(closed_tensors) > 1
                else [bool(closed_tensors[0].any().item())]
            )
            for label, closed_active, has_closed in zip(labels, closed_tensors, any_closed_flags):
                if not has_closed:
                    continue
                closed_eids = closed_active.nonzero(as_tuple=False).squeeze(-1).tolist()
                batch_sensor = get_batch_contact_sensor(env.scene, label)
                in_contact_rows: list[list[bool]] | None = None
                if batch_sensor is not None:
                    force_matrix = as_torch(batch_sensor.data.force_matrix_w)
                    if force_matrix.shape[2] == len(candidates):
                        in_contact_nm = (torch.abs(force_matrix) > 0.1).any(dim=-1).any(dim=1)
                        in_contact_rows = in_contact_nm[closed_active].tolist()
                if in_contact_rows is not None:
                    for eid, row in zip(closed_eids, in_contact_rows):
                        if wrong_per_env[eid] is not None:
                            continue
                        intended_set = per_env_intended[eid]
                        for obj, touched in zip(candidates, row):
                            if touched and obj not in intended_set:
                                wrong_per_env[eid] = obj
                                any_wrong = True
                                break
                else:
                    for eid in closed_eids:
                        if wrong_per_env[eid] is not None:
                            continue
                        w = get_wrong_object_grabbed(
                            env,
                            list(per_env_intended[eid]),
                            gripper_name=label,
                            ignore_objects=list(ignore_set),
                            env_id=eid,
                        )
                        if w is not None:
                            wrong_per_env[eid] = w
                            any_wrong = True

        if not any_wrong and not self._has_recorded_wrong_grab:
            return events

        active_list = active_mask.tolist()
        has_any_recorded = False
        for eid in range(self.num_envs):
            if not active_list[eid]:
                if self._recorded_wrong_object_grab[eid] is not None:
                    has_any_recorded = True
                continue
            wrong_obj = wrong_per_env[eid]
            prev_wrong = self._recorded_wrong_object_grab[eid]
            if wrong_obj is not None:
                has_any_recorded = True
                if prev_wrong != wrong_obj:
                    info = f"Wrong object grabbed: '{wrong_obj}' (target objects: {list(per_env_intended[eid])})"
                    mask = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
                    mask[eid] = True
                    events.append((info, StatusCode.WRONG_OBJECT_GRABBED, mask))
                    self._recorded_wrong_object_grab[eid] = wrong_obj
                    if verbose:
                        print(f"[EventTracker] env{eid}: {info}")
            elif prev_wrong is not None:
                info = f"Wrong object that was grabbed is now detached: '{prev_wrong}'"
                mask = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
                mask[eid] = True
                events.append((info, StatusCode.OK, mask))
                if verbose:
                    print(f"[EventTracker] env{eid}: {info}")
                self._recorded_wrong_object_grab[eid] = None
        self._has_recorded_wrong_grab = has_any_recorded
        return events

    def check_events(
        self,
        env: Any,
        per_env_intended: list[set[str]],
        frozen_mask: torch.Tensor | None = None,
        ignore_objects: list[str] = None,
        upright_objects: list[str] = None,
        verbose: bool = False,
    ) -> list[tuple[str, StatusCode, torch.Tensor]]:
        """
        Check for events across all envs using batched queries.

        Args:
            env: The environment object
            per_env_intended: Per-env sets of intended target object names
            frozen_mask: (num_envs,) bool tensor, True for frozen envs to skip
            ignore_objects: Objects to ignore (default: ["table"])
            upright_objects: Objects that should remain upright
            verbose: Whether to print event messages

        Returns:
            List of (info_string, StatusCode, env_mask) where env_mask is (num_envs,) bool
            indicating which envs the event applies to.
        """
        events = []
        if frozen_mask is None:
            frozen_mask = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        active_mask = ~frozen_mask

        if ignore_objects is None:
            ignore_objects = ["table"]
        ignore_set = set(ignore_objects)

        world = get_world(env)

        # --- Wrong object grabbed (batched across all envs) ---
        mask_cache: dict[str, tuple[bool, torch.Tensor | None]] = {}
        events.extend(
            self._check_wrong_object_grabbed_batched(
                env, per_env_intended, ignore_set, active_mask, verbose
            )
        )

        # Collect candidate GPU event masks across all checks and perform a single
        # GPU->CPU sync at the end instead of 15+ per-check .any() syncs.
        pending: list[tuple[Any, StatusCode, torch.Tensor]] = []

        # --- Gripper hit table (batched) ---
        hit_table = gripper_hit_table(env, env_id=None)  # (N,) bool
        new_hit = hit_table & ~self._recorded_gripper_hit_table & active_mask
        self._recorded_gripper_hit_table |= new_hit
        self._recorded_gripper_hit_table &= ~(~hit_table & self._recorded_gripper_hit_table & active_mask)
        pending.append(("Gripper hit table", StatusCode.GRIPPER_HIT_TABLE, new_hit))

        # --- Gripper fully closed (batched) ---
        fully_closed = gripper_fully_closed(env, env_id=None)  # (N,) bool
        new_closed = fully_closed & ~self._recorded_gripper_fully_closed & active_mask
        self._recorded_gripper_fully_closed |= new_closed
        self._recorded_gripper_fully_closed &= ~(~fully_closed & self._recorded_gripper_fully_closed & active_mask)
        pending.append(("Gripper fully closed", StatusCode.GRIPPER_FULLY_CLOSED, new_closed))

        # --- Movement transitions (batched per object) ---
        self._collect_movement_transitions_batched(
            env, per_env_intended, ignore_set, active_mask, mask_cache, pending
        )

        # --- Out of scene (batched per object) ---
        self._collect_out_of_scene_batched(
            env, per_env_intended, ignore_set, active_mask, mask_cache, pending
        )

        # --- Tipped objects (batched per object) ---
        if upright_objects:
            self._collect_tipped_objects_batched(
                env, upright_objects, active_mask, pending
            )

        # --- Target dropped (batched) ---
        self._collect_target_dropped_batched(
            env, per_env_intended, active_mask, mask_cache, pending
        )

        # --- Gripper-object collision (batched per object) ---
        self._collect_gripper_object_collision_batched(
            env, per_env_intended, ignore_set, active_mask, mask_cache, pending
        )

        # --- Multiple objects grabbed (batched) ---
        self._collect_multiple_objects_grabbed_batched(
            env, ignore_set, active_mask, pending
        )

        if pending:
            triggered = torch.stack([m for _, _, m in pending]).any(dim=1).tolist()
            for (msg_or_fn, code, mask), is_set in zip(pending, triggered):
                if not is_set:
                    continue
                msg = msg_or_fn() if callable(msg_or_fn) else msg_or_fn
                events.append((msg, code, mask.clone()))
                if verbose:
                    envs = mask.nonzero(as_tuple=False).squeeze(-1).tolist()
                    print(f"[EventTracker] envs {envs}: {msg}")

        return events

    def _collect_movement_transitions_batched(
        self, env, per_env_intended, ignore_set, active_mask, mask_cache, pending
    ) -> None:
        world = get_world(env)

        for obj_name in world.objects.keys():
            if obj_name in ignore_set:
                continue
            not_intended = self._get_not_intended_mask(obj_name, per_env_intended, mask_cache)
            if not_intended is None:
                continue
            eligible = not_intended & active_mask

            try:
                current_pos, _ = world.get_pose(obj_name, env_id=None)  # (N, 3)
                velocity = world.get_velocity(obj_name, env_id=None)    # (N, 6)
                linear_speed = torch.norm(velocity[:, :3], dim=-1)       # (N,)
                is_moving = linear_speed > self.velocity_threshold

                was_moving = self._object_is_moving.get(obj_name)
                if was_moving is None:
                    was_moving = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
                if obj_name not in self._position_when_started_moving:
                    self._position_when_started_moving[obj_name] = torch.zeros(
                        self.num_envs, 3, device=self.device
                    )
                    self._started_moving_mask[obj_name] = torch.zeros(
                        self.num_envs, dtype=torch.bool, device=self.device
                    )

                started = is_moving & ~was_moving & eligible
                self._position_when_started_moving[obj_name] = torch.where(
                    started.unsqueeze(-1),
                    current_pos,
                    self._position_when_started_moving[obj_name],
                )
                self._started_moving_mask[obj_name] |= started

                stopped_with_start = ~is_moving & was_moving & eligible & self._started_moving_mask[obj_name]
                start_pos = self._position_when_started_moving[obj_name]
                displacement = torch.norm(current_pos - start_pos, dim=-1)  # (N,)

                moved_mask = stopped_with_start & (displacement >= self.move_threshold)
                bumped_mask = (
                    stopped_with_start
                    & (displacement >= self.bump_threshold)
                    & (displacement < self.move_threshold)
                )
                pending.append((
                    lambda o=obj_name, d=displacement, m=moved_mask: f"Object moved: '{o}' displaced {d[m].mean().item():.3f}m",
                    StatusCode.OBJECT_MOVED,
                    moved_mask,
                ))
                pending.append((
                    lambda o=obj_name, d=displacement, m=bumped_mask: f"Object bumped: '{o}' nudged {d[m].mean().item():.3f}m",
                    StatusCode.OBJECT_BUMPED,
                    bumped_mask,
                ))

                self._started_moving_mask[obj_name] &= ~stopped_with_start
                self._object_is_moving[obj_name] = is_moving
            except Exception:
                continue

    def _collect_out_of_scene_batched(
        self, env, per_env_intended, ignore_set, active_mask, mask_cache, pending
    ) -> None:
        world = get_world(env)

        for obj_name in world.objects.keys():
            if obj_name in ignore_set:
                continue
            not_intended = self._get_not_intended_mask(obj_name, per_env_intended, mask_cache)
            if not_intended is None:
                continue
            already_recorded = self._recorded_out_of_scene.get(obj_name)
            if already_recorded is None:
                already_recorded = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
                self._recorded_out_of_scene[obj_name] = already_recorded
            eligible = not_intended & active_mask & ~already_recorded

            try:
                current_pos, _ = world.get_pose(obj_name, env_id=None)  # (N, 3)
                outside = self._is_outside_workspace_batched(current_pos)
                new_outside = outside & eligible
                already_recorded |= new_outside
                pending.append((
                    f"Object out of scene: '{obj_name}'",
                    StatusCode.OBJECT_OUT_OF_SCENE,
                    new_outside,
                ))
            except Exception:
                continue

    def _collect_tipped_objects_batched(
        self, env, upright_objects, active_mask, pending
    ) -> None:
        for obj_name in upright_objects:
            already_recorded = self._recorded_tipped_objects.get(obj_name)
            if already_recorded is None:
                already_recorded = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
                self._recorded_tipped_objects[obj_name] = already_recorded
            eligible = active_mask & ~already_recorded

            try:
                is_upright = object_upright(env, obj_name, tolerance=0.3, env_id=None)
                tipped = ~is_upright & eligible
                already_recorded |= tipped
                pending.append((
                    f"Object tipped over: '{obj_name}'",
                    StatusCode.OBJECT_TIPPED_OVER,
                    tipped,
                ))
            except Exception:
                continue

    def _collect_target_dropped_batched(
        self, env, per_env_intended, active_mask, mask_cache, pending
    ) -> None:
        any_grabbed = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)

        all_intended: set[str] = set()
        for s in per_env_intended:
            all_intended.update(s)

        for obj_name in all_intended:
            try:
                grabbed = object_grabbed(env, obj_name, env_id=None)  # (N,) bool
                not_intended = self._get_not_intended_mask(obj_name, per_env_intended, mask_cache)
                if not_intended is None:
                    any_grabbed |= grabbed
                else:
                    any_grabbed |= grabbed & ~not_intended
            except Exception:
                continue

        dropped = self._target_was_grabbed & ~any_grabbed & active_mask & ~self._recorded_target_dropped
        self._recorded_target_dropped |= dropped
        pending.append((
            "Target object dropped during transport",
            StatusCode.TARGET_OBJECT_DROPPED,
            dropped,
        ))
        self._target_was_grabbed = any_grabbed
        self._recorded_target_dropped &= ~(any_grabbed & self._recorded_target_dropped)

    def _collect_gripper_object_collision_batched(
        self, env, per_env_intended, ignore_set, active_mask, mask_cache, pending
    ) -> None:
        world = get_world(env)

        for obj_name in world.objects.keys():
            if obj_name in ignore_set:
                continue
            not_intended = self._get_not_intended_mask(obj_name, per_env_intended, mask_cache)
            if not_intended is None:
                continue
            already_recorded = self._recorded_gripper_hit_objects.get(obj_name)
            if already_recorded is None:
                already_recorded = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
                self._recorded_gripper_hit_objects[obj_name] = already_recorded
            eligible = not_intended & active_mask & ~already_recorded

            try:
                contact = in_contact(world, "gripper", obj_name, env_id=None)  # (N,) bool
                new_contact = contact & eligible
                already_recorded |= new_contact
                pending.append((
                    f"Gripper hit object: '{obj_name}'",
                    StatusCode.GRIPPER_HIT_OBJECT,
                    new_contact,
                ))
            except Exception:
                continue

    def _collect_multiple_objects_grabbed_batched(
        self, env, ignore_set, active_mask, pending
    ) -> None:
        eligible = active_mask & ~self._recorded_multiple_grab
        world = get_world(env)

        multi = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        for gripper in world.resolve_contact_bodies("gripper"):
            contact_count = torch.zeros(self.num_envs, dtype=torch.int32, device=self.device)
            for obj_name in world.objects.keys():
                if obj_name in ignore_set:
                    continue
                try:
                    contact = in_contact(world, gripper, obj_name, env_id=None)  # (N,) bool
                    contact_count += contact.int()
                except Exception:
                    continue
            multi |= contact_count > 1

        multi = multi & eligible
        self._recorded_multiple_grab |= multi
        pending.append((
            "Multiple objects grabbed",
            StatusCode.MULTIPLE_OBJECTS_GRABBED,
            multi,
        ))
