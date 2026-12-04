# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Shared-scene multi-task environment builder for RoboLab.

Multiple RoboLab tasks that share the same physical USD scene and object set
can run inside a single Isaac Sim process by assigning contiguous slot blocks
of ``num_envs`` to each task and routing instructions, terminations, timeouts,
and subtask state machines per slot.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from copy import deepcopy
from pathlib import Path
from typing import Any

import torch
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.utils import configclass

from robolab.core.environments.config import parse_env_cfg
from robolab.core.task.instruction import select_instruction_fields


def allocate_task_slots(
    tasks: Sequence[str],
    num_envs: int,
    *,
    slot_counts: Sequence[int] | None = None,
    group_size: int = 1,
) -> tuple[list[str], list[int]]:
    """Assign contiguous, group-aligned environment slots to each task.

    Args:
        tasks: Ordered sequence of RoboLab task names.
        num_envs: Total number of parallel environments.
        slot_counts: Optional explicit slot count per entry in ``tasks``.
        group_size: Contiguous group size (e.g. GRPO group size). Every task
            receives an integer multiple of ``group_size`` contiguous slots.

    Returns:
        Tuple of ``(slot_task_names, resolved_slot_counts)``.
    """
    task_list = [str(task) for task in tasks]
    if not task_list:
        raise ValueError("Expected at least one task name in tasks, found empty sequence.")
    if num_envs <= 0:
        raise ValueError(f"Expected num_envs > 0, found {num_envs}.")
    if group_size <= 0:
        raise ValueError(f"Expected group_size > 0, found {group_size}.")
    if num_envs % group_size != 0:
        raise ValueError(
            f"Expected num_envs ({num_envs}) to be divisible by group_size ({group_size})."
        )

    if slot_counts is not None:
        counts = [int(count) for count in slot_counts]
        if len(counts) != len(task_list):
            raise ValueError(
                f"Expected slot_counts length {len(task_list)} to match tasks, found {len(counts)}."
            )
        if any(count <= 0 for count in counts):
            raise ValueError(f"Expected all slot_counts > 0, found {counts}.")
        if sum(counts) != num_envs:
            raise ValueError(
                f"Expected sum(slot_counts) == num_envs ({num_envs}), found {sum(counts)} ({counts})."
            )
        if any(count % group_size != 0 for count in counts):
            raise ValueError(
                f"Expected every slot_count to be a multiple of group_size ({group_size}), found {counts}."
            )
    else:
        num_groups = num_envs // group_size
        if num_groups < len(task_list):
            raise ValueError(
                f"Expected at least {len(task_list)} groups (num_envs // group_size) "
                f"for {len(task_list)} tasks, found {num_groups} "
                f"(num_envs={num_envs}, group_size={group_size})."
            )
        base_groups, remainder = divmod(num_groups, len(task_list))
        counts = [
            (base_groups + (1 if index < remainder else 0)) * group_size
            for index in range(len(task_list))
        ]

    slot_task_names: list[str] = []
    for task_name, count in zip(task_list, counts):
        slot_task_names.extend([task_name] * count)
    return slot_task_names, counts


def extract_scene_usd_path(env_cfg: Any, task_name: str = "") -> str:
    """Return the resolved scene USD path for a parsed RoboLab env config."""
    scene_asset = getattr(getattr(env_cfg, "scene", None), "scene", None)
    usd_path = getattr(getattr(scene_asset, "spawn", None), "usd_path", None)
    if not usd_path:
        label = f" for task {task_name!r}" if task_name else ""
        raise ValueError(f"Expected scene.scene.spawn.usd_path{label}, found {usd_path!r}.")
    return str(Path(usd_path).resolve())


def _active_term_names(manager_cfg: Any) -> set[str]:
    if manager_cfg is None:
        return set()
    return {
        name
        for name, value in vars(manager_cfg).items()
        if not name.startswith("_") and value is not None
    }


def _extract_success_terms(terminations_cfg: Any, task_name: str) -> list[dict[str, Any]]:
    """Collect all non-timeout termination terms for a task."""
    if terminations_cfg is None:
        raise ValueError(f"Expected terminations config for task {task_name!r}, found None.")
    terms: list[dict[str, Any]] = []
    for name, term_cfg in vars(terminations_cfg).items():
        if name.startswith("_") or term_cfg is None:
            continue
        if getattr(term_cfg, "time_out", False):
            continue
        terms.append(
            {
                "name": name,
                "func": term_cfg.func,
                "params": deepcopy(dict(getattr(term_cfg, "params", None) or {})),
            }
        )
    if not terms:
        raise ValueError(
            f"Expected at least one non-timeout termination term for task {task_name!r}, found none."
        )
    return terms


def validate_same_scene_tasks(task_cfgs: Sequence[tuple[str, Any]]) -> str:
    """Verify that all tasks share the same physical scene, object set, and timing.

    Returns:
        The resolved shared scene USD path.
    """
    if not task_cfgs:
        raise ValueError("Expected at least one task config to validate.")

    base_name, base_cfg = task_cfgs[0]
    base_usd = extract_scene_usd_path(base_cfg, base_name)
    base_objects = set(getattr(base_cfg, "contact_object_list", None) or [])
    base_dt = float(base_cfg.sim.dt)
    base_decimation = int(base_cfg.decimation)
    base_event_terms = _active_term_names(getattr(base_cfg, "events", None))
    base_reward_terms = _active_term_names(getattr(base_cfg, "rewards", None))

    for task_name, task_cfg in task_cfgs[1:]:
        task_usd = extract_scene_usd_path(task_cfg, task_name)
        if task_usd != base_usd:
            raise ValueError(
                f"Tasks in a shared-slot RoboLab env must use the same scene USD: "
                f"{base_name!r} uses {base_usd!r}, but {task_name!r} uses {task_usd!r}."
            )
        task_objects = set(getattr(task_cfg, "contact_object_list", None) or [])
        if task_objects != base_objects:
            raise ValueError(
                f"Tasks in a shared-slot RoboLab env must share the same contact_object_list set: "
                f"{base_name!r} has {sorted(base_objects)}, but {task_name!r} has {sorted(task_objects)}."
            )
        task_dt = float(task_cfg.sim.dt)
        task_decimation = int(task_cfg.decimation)
        if task_dt != base_dt or task_decimation != base_decimation:
            raise ValueError(
                f"Tasks in a shared-slot RoboLab env must share sim.dt and decimation: "
                f"{base_name!r} has (dt={base_dt}, decimation={base_decimation}), "
                f"but {task_name!r} has (dt={task_dt}, decimation={task_decimation})."
            )
        task_event_terms = _active_term_names(getattr(task_cfg, "events", None))
        if task_event_terms != base_event_terms:
            raise ValueError(
                f"Tasks in a shared-slot RoboLab env must share event terms: "
                f"{base_name!r} has {sorted(base_event_terms)}, "
                f"but {task_name!r} has {sorted(task_event_terms)}."
            )
        task_reward_terms = _active_term_names(getattr(task_cfg, "rewards", None))
        if task_reward_terms != base_reward_terms:
            raise ValueError(
                f"Tasks in a shared-slot RoboLab env must share reward terms: "
                f"{base_name!r} has {sorted(base_reward_terms)}, "
                f"but {task_name!r} has {sorted(task_reward_terms)}."
            )

    return base_usd


def multi_task_time_out(env: Any, slot_episode_length_s: Sequence[float]) -> torch.Tensor:
    """Evaluate per-slot episode timeout matching IsaacLab's ``mdp.time_out``."""
    cache = getattr(env, "_multi_task_cache", None)
    if cache is None:
        cache = {}
        env._multi_task_cache = cache
    max_steps = cache.get("slot_max_steps")
    if max_steps is None:
        max_steps = torch.tensor(
            [math.ceil(float(length_s) / float(env.step_dt)) for length_s in slot_episode_length_s],
            dtype=env.episode_length_buf.dtype,
            device=env.device,
        )
        cache["slot_max_steps"] = max_steps
    return env.episode_length_buf >= max_steps


def multi_task_success(env: Any, task_groups: Sequence[dict[str, Any]]) -> torch.Tensor:
    """Evaluate each task's success predicates and scatter results to its slots."""
    cache = getattr(env, "_multi_task_cache", None)
    if cache is None:
        cache = {}
        env._multi_task_cache = cache
    group_indices: list[torch.Tensor] | None = cache.get("group_indices")
    if group_indices is None:
        group_indices = [
            torch.tensor(group["slot_indices"], dtype=torch.long, device=env.device)
            for group in task_groups
        ]
        cache["group_indices"] = group_indices

    out = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
    for group, idx_tensor in zip(task_groups, group_indices):
        group_done: torch.Tensor | None = None
        for term in group["terms"]:
            term_res = term["func"](env, **term["params"]).to(device=env.device, dtype=torch.bool)
            group_done = term_res if group_done is None else (group_done | term_res)
        if group_done is not None:
            out[idx_tensor] = group_done[idx_tensor]
    return out


def build_multi_task_env_cfg(
    tasks: Sequence[str],
    *,
    device: str = "cuda:0",
    seed: int = 0,
    num_envs: int = 1,
    env_spacing: float | None = None,
    use_fabric: bool = True,
    eye: tuple[float, float, float] | None = None,
    lookat: tuple[float, float, float] | None = None,
    instruction_type: str | Sequence[str] | None = None,
    slot_counts: Sequence[int] | None = None,
    group_size: int = 1,
) -> Any:
    """Build one RoboLab env config hosting multiple tasks on a shared USD scene."""
    slot_task_names, resolved_counts = allocate_task_slots(
        tasks,
        num_envs,
        slot_counts=slot_counts,
        group_size=group_size,
    )
    unique_tasks = list(dict.fromkeys(tasks))
    parsed_by_task: dict[str, Any] = {}
    for index, task_name in enumerate(unique_tasks):
        parsed_by_task[task_name] = parse_env_cfg(
            task_name,
            device=device,
            seed=seed,
            num_envs=num_envs if index == 0 else 1,
            env_spacing=env_spacing,
            use_fabric=use_fabric,
            eye=eye,
            lookat=lookat,
        )

    validate_same_scene_tasks([(name, parsed_by_task[name]) for name in unique_tasks])

    base_cfg = parsed_by_task[unique_tasks[0]]
    subtasks_by_task = {
        name: getattr(parsed_by_task[name], "subtasks", None) for name in unique_tasks
    }
    contact_lists_by_task = {
        name: list(parsed_by_task[name].contact_object_list) for name in unique_tasks
    }
    instructions_by_task = {
        name: select_instruction_fields(parsed_by_task[name].instruction, instruction_type)
        for name in unique_tasks
    }
    slot_instructions: list[Any] = []
    slot_subtasks: list[Any] = []
    slot_contact_object_lists: list[list[str]] = []
    slot_episode_length_s: list[float] = []
    indices_by_task: dict[str, list[int]] = {name: [] for name in unique_tasks}

    for env_id, task_name in enumerate(slot_task_names):
        task_cfg = parsed_by_task[task_name]
        indices_by_task[task_name].append(env_id)
        slot_instructions.append(instructions_by_task[task_name])
        # Share read-only Subtask objects per unique task so SubtaskCompletionRecorderTerm's
        # batch_cache deduplicates conditionals by id(cond_func) across all slots of a task.
        slot_subtasks.append(subtasks_by_task[task_name])
        slot_contact_object_lists.append(contact_lists_by_task[task_name])
        slot_episode_length_s.append(float(task_cfg.episode_length_s))

    task_groups = [
        {
            "task_name": task_name,
            "slot_indices": indices_by_task[task_name],
            "terms": _extract_success_terms(parsed_by_task[task_name].terminations, task_name),
        }
        for task_name in unique_tasks
    ]

    @configclass
    class MultiTaskTerminationsCfg:
        time_out = DoneTerm(
            func=multi_task_time_out,
            time_out=True,
            params={"slot_episode_length_s": slot_episode_length_s},
        )
        success = DoneTerm(
            func=multi_task_success,
            time_out=False,
            params={"task_groups": task_groups},
        )

    base_cfg.episode_length_s = max(slot_episode_length_s)
    base_cfg.terminations = MultiTaskTerminationsCfg()
    base_cfg.slot_task_names = slot_task_names
    base_cfg.slot_task_counts = {
        task_name: len(indices_by_task[task_name]) for task_name in unique_tasks
    }
    base_cfg.slot_instructions = slot_instructions
    base_cfg.slot_subtasks = slot_subtasks
    base_cfg.slot_contact_object_lists = slot_contact_object_lists
    base_cfg.slot_episode_length_s = slot_episode_length_s
    if base_cfg.subtasks is None:
        base_cfg.subtasks = next((sub for sub in slot_subtasks if sub is not None), None)
    base_cfg._multi_task_names = unique_tasks
    base_cfg._slot_counts_ordered = resolved_counts
    return base_cfg
