# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Regression test for recorder env-slicing across torch dtypes.

Reproduces the crash seen on the IsaacSim 5.1 / torch-cu128 stack when
recording with ``--enable-subtask``: the subtask status codes are a uint16
tensor and, when resident on CUDA, ``tensor[env_ids]`` raises
``RuntimeError: "index_cuda" not implemented for 'UInt16'``. The other tests
never exercised this because they don't enable subtask recording, so the
failure only showed up on OSMO. ``_slice_to_envs`` must slice such tensors
without raising and preserve their dtype.
"""

import pytest
import torch

from robolab.core.logging.recorder_manager import RobolabRecorderManager, _slice_to_envs


@pytest.mark.parametrize("dtype", [torch.uint16, torch.float32, torch.int64])
@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_slice_to_envs_preserves_values_and_dtype(dtype, device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA not available")

    env_ids = torch.tensor([0, 2], device=device)
    # Nested dict mirrors the real recorder payload (e.g. subtask/status).
    value = {
        "subtask": {
            "status": torch.tensor([[10, 11], [20, 21], [30, 31], [40, 41]],
                                    dtype=dtype, device=device),
        },
    }

    sliced = _slice_to_envs(value, env_ids)

    out = sliced["subtask"]["status"]
    assert out.dtype == dtype
    assert out.shape == (2, 2)
    assert out.cpu().tolist() == [[10, 11], [30, 31]]


def test_in_memory_only_resets_and_steps_terms_without_hdf5_export():
    """EXPORT_NONE must still advance and reset in-memory terms (e.g. SubtaskRecorder)."""
    calls: list[tuple[str, object]] = []

    class _FakeSubtaskTerm:
        def record_post_step(self):
            calls.append(("post_step", None))
            return "subtask", torch.zeros(4)

        def reset(self, env_ids=None):
            calls.append(("reset", list(env_ids)))
            return {}

    mgr = object.__new__(RobolabRecorderManager)
    mgr._env = type("_Env", (), {"num_envs": 4})()
    mgr._term_names = ["subtask"]
    mgr._terms = {"subtask": _FakeSubtaskTerm()}
    mgr._in_memory_only = True
    mgr._hdf5_initialized = False

    mgr.record_post_step()
    mgr.reset(torch.tensor([1, 3]))
    mgr.export_episodes([0, 1, 2, 3])

    assert calls == [("post_step", None), ("reset", [1, 3])]
    assert not mgr._hdf5_initialized
