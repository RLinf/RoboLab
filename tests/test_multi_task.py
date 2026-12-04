# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from types import SimpleNamespace

import pytest
import torch

from robolab.core.environments.multi_task import (
    allocate_task_slots,
    multi_task_success,
    multi_task_time_out,
    validate_same_scene_tasks,
)


def _fake_cfg(
    *,
    usd_path: str = "/tmp/shared_scene.usda",
    objects: list[str] | None = None,
    dt: float = 1.0 / 120.0,
    decimation: int = 8,
    events: SimpleNamespace | None = None,
    rewards: SimpleNamespace | None = None,
):
    return SimpleNamespace(
        scene=SimpleNamespace(
            scene=SimpleNamespace(spawn=SimpleNamespace(usd_path=usd_path))
        ),
        contact_object_list=objects if objects is not None else ["banana", "bowl", "table"],
        sim=SimpleNamespace(dt=dt),
        decimation=decimation,
        events=events if events is not None else SimpleNamespace(reset=object()),
        rewards=rewards if rewards is not None else SimpleNamespace(),
    )


def test_allocate_task_slots_contiguous_and_group_aligned():
    slots, counts = allocate_task_slots(["A", "B", "C"], num_envs=8, group_size=1)
    assert counts == [3, 3, 2]
    assert slots == ["A", "A", "A", "B", "B", "B", "C", "C"]

    # 7 tasks across 64 envs with GRPO group_size=8 keeps every group pure single-task.
    tasks = [f"T{i}" for i in range(7)]
    slots, counts = allocate_task_slots(tasks, num_envs=64, group_size=8)
    assert counts == [16, 8, 8, 8, 8, 8, 8]
    assert len(slots) == 64
    for g in range(0, 64, 8):
        assert len(set(slots[g : g + 8])) == 1


def test_allocate_task_slots_explicit_counts_and_validation():
    slots, counts = allocate_task_slots(
        ["A", "B"], num_envs=12, slot_counts=[8, 4], group_size=4
    )
    assert counts == [8, 4]
    assert slots == ["A"] * 8 + ["B"] * 4

    with pytest.raises(ValueError, match="divisible by group_size"):
        allocate_task_slots(["A", "B"], num_envs=10, group_size=4)

    with pytest.raises(ValueError, match="at least 3 groups"):
        allocate_task_slots(["A", "B", "C"], num_envs=16, group_size=8)

    with pytest.raises(ValueError, match="multiple of group_size"):
        allocate_task_slots(["A", "B"], num_envs=8, slot_counts=[6, 2], group_size=4)

    with pytest.raises(ValueError, match="sum\\(slot_counts\\)"):
        allocate_task_slots(["A", "B"], num_envs=8, slot_counts=[4, 2], group_size=2)


def test_validate_same_scene_tasks_accepts_reordered_objects_and_rejects_mismatches():
    cfg_a = _fake_cfg(objects=["banana", "bowl", "table"])
    cfg_b = _fake_cfg(objects=["table", "bowl", "banana"])
    usd = validate_same_scene_tasks([("TaskA", cfg_a), ("TaskB", cfg_b)])
    assert usd.endswith("shared_scene.usda")

    with pytest.raises(ValueError, match="same scene USD"):
        validate_same_scene_tasks(
            [("TaskA", cfg_a), ("TaskC", _fake_cfg(usd_path="/tmp/other_scene.usda"))]
        )

    with pytest.raises(ValueError, match="same contact_object_list set"):
        validate_same_scene_tasks(
            [("TaskA", cfg_a), ("TaskC", _fake_cfg(objects=["banana", "table"]))]
        )

    with pytest.raises(ValueError, match="sim.dt and decimation"):
        validate_same_scene_tasks(
            [("TaskA", cfg_a), ("TaskC", _fake_cfg(decimation=4))]
        )

    with pytest.raises(ValueError, match="event terms"):
        validate_same_scene_tasks(
            [
                ("TaskA", cfg_a),
                ("TaskC", _fake_cfg(events=SimpleNamespace(reset=object(), extra=object()))),
            ]
        )


def test_multi_task_success_routes_per_slot_and_ors_multi_terms():
    env = SimpleNamespace(num_envs=4, device=torch.device("cpu"))

    def pred_a(env, flag):
        return torch.tensor(flag, dtype=torch.bool, device=env.device)

    task_groups = [
        {
            "task_name": "TaskA",
            "slot_indices": [0, 1],
            "terms": [
                # Fires on slots 1 and 3, but slot 3 belongs to TaskB and must not leak.
                {"func": pred_a, "params": {"flag": [False, True, False, True]}},
            ],
        },
        {
            "task_name": "TaskB",
            "slot_indices": [2, 3],
            "terms": [
                # Multi-term OR like GrabABagelTask: slot 2 hits term 0, slot 3 stays False.
                {"func": pred_a, "params": {"flag": [True, False, True, False]}},
                {"func": pred_a, "params": {"flag": [False, False, False, False]}},
            ],
        },
    ]
    res = multi_task_success(env, task_groups=task_groups)
    assert res.tolist() == [False, True, True, False]


def test_multi_task_time_out_uses_per_slot_episode_length():
    env = SimpleNamespace(
        num_envs=4,
        device=torch.device("cpu"),
        step_dt=0.5,
        episode_length_buf=torch.tensor([5, 6, 11, 12], dtype=torch.long),
    )
    # Slot limits: ceil(3.0/0.5)=6 for slots 0,1 and ceil(6.0/0.5)=12 for slots 2,3.
    res = multi_task_time_out(env, slot_episode_length_s=[3.0, 3.0, 6.0, 6.0])
    assert res.tolist() == [False, True, False, True]
