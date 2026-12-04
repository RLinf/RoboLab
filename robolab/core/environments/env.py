# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""RoboLab environment runtime class.

This module contains the RobolabEnv class which extends ManagerBasedRLEnv
with custom recorder manager support and eval-specific behavior:
- Terminated envs are frozen (no auto-reset) so they hold their final state
- Per-env success/failure tracking
- Per-env recording export on termination
"""

import builtins
import logging

import torch
from isaaclab.envs import ManagerBasedRLEnv

from robolab.core.logging.recorder_manager import RobolabRecorderManager
from robolab.core.utils.isaaclab_compat import prepare_env_cfg
from robolab.core.world.world_state import get_world

logger = logging.getLogger(__name__)


class RobolabEnv(ManagerBasedRLEnv):
    """Environment for RoboLab evaluation.

    Extends ManagerBasedRLEnv with:
    - Custom recorder manager (RobolabRecorderManager)
    - Frozen terminated envs: when an env terminates, it holds its final state
      instead of auto-resetting. Actions for frozen envs are zeroed out.
    - Per-env result tracking (success/truncated, termination step)
    """

    def __init__(self, cfg, **kwargs):
        prepare_env_cfg(cfg)
        self._render_on_visual_request = bool(getattr(cfg, "render_on_visual_request", False))
        self._last_visual_step: int | None = None
        self._hoist_decimation: bool | None = None
        super().__init__(cfg, **kwargs)
        self._frozen_envs = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self._pre_step_frozen = self._frozen_envs.clone()  # snapshot before each step()
        self._env_results: dict[int, bool] = {}      # env_id -> True (success) / False (truncated)
        self._env_term_step: dict[int, int] = {}      # env_id -> episode step when terminated
        self._has_stepped = False                     # tracks whether step() has been called
        # Index of the current run (batch of num_envs episodes); set by the eval runner.
        # Episode index = run_index * num_envs + env_id, used to seed per-episode randomization.
        self.run_index = 0

    def load_managers(self):
        """Load managers; replace upstream RecorderManager with the streaming-
        capable RobolabRecorderManager.

        super().load_managers() builds an upstream RecorderManager whose
        constructor eagerly creates the HDF5 file at ``cfg.dataset_filename``
        (default ``data.hdf5``) — we don't want that, because we replace the
        manager below with RobolabRecorderManager (which opens the real
        per-run file lazily via ``set_hdf5_file("run_N.hdf5")``). To suppress
        the eager file creation, temporarily set ``cfg.recorders`` to None
        so upstream's RecorderManager.__init__ takes its
        ``if not cfg: return`` early-exit path; then restore cfg before
        instantiating our manager.
        """
        recorders_cfg = self.cfg.recorders
        self.cfg.recorders = None
        try:
            super().load_managers()
        finally:
            self.cfg.recorders = recorders_cfg

        self.recorder_manager = RobolabRecorderManager(self.cfg.recorders, self)

    def step(self, action, *, render: bool | None = None, compute_obs: bool | None = None):
        """Step the environment. Zero out actions for frozen (terminated) envs.

        When ``render_on_visual_request`` is enabled (or ``render=False`` /
        ``compute_obs=False`` is passed explicitly), intermediate substeps skip
        RTX rendering and redundant image-observation readbacks while preserving
        identical physics, terminations, rewards, and recorder state.
        """
        self._has_stepped = True
        # Snapshot frozen state before step so recorder can detect newly-frozen envs
        self._pre_step_frozen = self._frozen_envs.clone()
        if self._frozen_envs.any():
            action = action.clone()
            action[self._frozen_envs] = 0.0

        do_render = (not self._render_on_visual_request) if render is None else bool(render)
        do_obs = (not self._render_on_visual_request) if compute_obs is None else bool(compute_obs)
        if do_render and do_obs:
            result = super().step(action)
            self._last_visual_step = self._sim_step_counter
            return result

        # Fast path: identical ManagerBasedRLEnv.step() logic without unnecessary
        # intermediate RTX renders or duplicate observation_manager.compute() calls.
        self.action_manager.process_action(action.to(self.device))
        has_recorders = self.recorder_manager is not None and len(self.recorder_manager.active_terms) > 0
        if has_recorders:
            self.recorder_manager.record_pre_step()

        is_rendering = do_render and (self.sim.has_gui() or self.sim.has_rtx_sensors())
        if not is_rendering and self._can_hoist_decimation():
            self.action_manager.apply_action()
            self.scene.write_data_to_sim()
            physx_ctx = getattr(self.sim, "_physics_context", None)
            physx_if = getattr(physx_ctx, "_physx_sim_interface", None)
            use_direct_physx = (
                physx_if is not None
                and getattr(builtins, "ISAACLAB_CALLBACK_EXCEPTION", None) is None
                and not getattr(self.sim, "_anim_recording_enabled", False)
                and self.sim.is_playing()
            )
            if use_direct_physx:
                dt = self.physics_dt
                t_cur = self.sim.current_time
                for _ in range(self.cfg.decimation):
                    self._sim_step_counter += 1
                    physx_if.simulate(dt, t_cur)
                    physx_if.fetch_results()
                if "cuda" in str(self.device):
                    torch.cuda.set_device(self.device)
            else:
                for _ in range(self.cfg.decimation):
                    self._sim_step_counter += 1
                    self.sim.step(render=False)
            self.scene.update(dt=self.step_dt)
        else:
            for _ in range(self.cfg.decimation):
                self._sim_step_counter += 1
                self.action_manager.apply_action()
                self.scene.write_data_to_sim()
                self.sim.step(render=False)
                if is_rendering and self._sim_step_counter % self.cfg.sim.render_interval == 0:
                    self.sim.render()
                    self._last_visual_step = self._sim_step_counter
                self.scene.update(dt=self.physics_dt)

        self.episode_length_buf += 1
        self.common_step_counter += 1
        self.reset_buf = self.termination_manager.compute()
        self.reset_terminated = self.termination_manager.terminated
        self.reset_time_outs = self.termination_manager.time_outs
        self.reward_buf = self.reward_manager.compute(dt=self.step_dt)

        if has_recorders:
            if do_obs and getattr(self.cfg.recorders, "record_policy_observations", None) is not None:
                self.obs_buf = self.observation_manager.compute()
            self.recorder_manager.record_post_step()

        reset_env_ids = self.reset_buf.nonzero(as_tuple=False).squeeze(-1)
        if len(reset_env_ids) > 0:
            if has_recorders:
                self.recorder_manager.record_pre_reset(reset_env_ids)
            self._reset_idx(reset_env_ids)
            self.scene.write_data_to_sim()
            self.sim.forward()
            if do_render and self.sim.has_rtx_sensors() and self.cfg.rerender_on_reset:
                self.sim.render()
                self._last_visual_step = self._sim_step_counter
            if has_recorders:
                self.recorder_manager.record_post_reset(reset_env_ids)

        self.command_manager.compute(dt=self.step_dt)
        if "interval" in self.event_manager.available_modes:
            self.event_manager.apply(mode="interval", dt=self.step_dt)
        if do_obs:
            self.obs_buf = self.observation_manager.compute(update_history=True)
        return self.obs_buf, self.reward_buf, self.reset_terminated, self.reset_time_outs, self.extras

    def _can_hoist_decimation(self) -> bool:
        """Return True when action targets and scene buffers are invariant across decimation substeps."""
        if self._hoist_decimation is not None:
            return self._hoist_decimation
        static_action_types = {
            "JointPositionAction",
            "BinaryJointPositionAction",
            "BinaryJointPositionZeroToOneAction",
        }
        can_hoist = (
            self.cfg.decimation > 1
            and self.scene.cfg.lazy_sensor_update
            and not self.scene.deformable_objects
            and not self.scene.surface_grippers
            and all(
                type(term).__name__ in static_action_types
                for term in self.action_manager._terms.values()
            )
            and all(
                not art.has_external_wrench
                and all(act.is_implicit_model for act in art.actuators.values())
                for art in self.scene.articulations.values()
            )
            and all(
                sensor.cfg.history_length == 0
                and not sensor._is_visualizing
                and not getattr(sensor.cfg, "track_air_time", False)
                for sensor in self.scene.sensors.values()
            )
        )
        self._hoist_decimation = can_hoist
        return can_hoist

    def render_visual_observation(self, *, compute_obs: bool = True):
        """Refresh RTX cameras once for the current physics state and optionally compute obs."""
        if self._last_visual_step != self._sim_step_counter:
            self.sim.render()
            self._last_visual_step = self._sim_step_counter
        if compute_obs:
            self.obs_buf = self.observation_manager.compute(update_history=True)
            return self.obs_buf
        return None

    def reset(self, seed=None, env_ids=None, options=None, *, compute_obs: bool = True):
        """Reset environments, optionally skipping discarded obs/render work on pre-resets."""
        if compute_obs:
            return super().reset(seed=seed, env_ids=env_ids, options=options)
        if env_ids is None:
            env_ids = torch.arange(self.num_envs, dtype=torch.int64, device=self.device)
        if self.recorder_manager is not None:
            self.recorder_manager.record_pre_reset(env_ids)
        if seed is not None:
            self.seed(seed)
        self._reset_idx(env_ids)
        self.scene.write_data_to_sim()
        self.sim.forward()
        if self.recorder_manager is not None:
            self.recorder_manager.record_post_reset(env_ids)
        return self.obs_buf, self.extras

    def _reset_idx(self, env_ids):
        """Override to freeze terminated envs instead of resetting them.

        On initial reset (before any stepping), all envs are reset normally.
        During stepping, when an env terminates:
        1. Mark it as frozen
        2. Record success/failure and termination step
        3. Export its recording data
        4. Skip the actual reset (env holds its final state)
        """
        self._last_visual_step = None
        if not self._has_stepped:
            # Initial reset — let all envs reset normally
            super()._reset_idx(env_ids)
            get_world(self).reset_predicate_state(env_ids)
            return

        # During stepping — freeze newly terminated envs
        for eid in env_ids.tolist():
            if not self._frozen_envs[eid]:
                ep_len = int(self.episode_length_buf[eid].item())
                if ep_len <= 2:
                    # Physics artifact: terminated before the robot could act.
                    # Reset this env normally so it gets a clean start.
                    artifact_ids = torch.tensor([eid], device=self.device, dtype=env_ids.dtype)
                    super()._reset_idx(artifact_ids)
                    get_world(self).reset_predicate_state(artifact_ids)
                    continue
                self._frozen_envs[eid] = True
                self._env_results[eid] = bool(self.termination_manager.terminated[eid])
                self._env_term_step[eid] = ep_len
                # Auto-export recording for this env
                if self.recorder_manager is not None:
                    try:
                        self.recorder_manager.export_episodes(env_ids=[eid])
                    except Exception:
                        logger.exception(
                            "Failed to export recording for env_id=%d at step=%d; episode data may be incomplete.",
                            eid, ep_len,
                        )

        # Only reset non-frozen envs (typically none in eval)
        mask = ~self._frozen_envs[env_ids]
        active_ids = env_ids[mask]
        if len(active_ids) > 0:
            super()._reset_idx(active_ids)
            get_world(self).reset_predicate_state(active_ids)

    @property
    def all_terminated(self) -> bool:
        """True when all envs have terminated."""
        return self._frozen_envs.all().item()

    @property
    def active_env_ids(self) -> list[int]:
        """List of env_ids that are still running."""
        return (~self._frozen_envs).nonzero(as_tuple=False).squeeze(-1).tolist()

    def get_env_results(self) -> list[dict]:
        """Get per-env results after termination."""
        results = []
        for eid in range(self.num_envs):
            results.append({
                'env_id': eid,
                'success': self._env_results.get(eid),
                'step': self._env_term_step.get(eid),
            })
        return results

    def reset_eval_state(self):
        """Reset frozen state for next episode batch."""
        self._frozen_envs[:] = False
        self._pre_step_frozen[:] = False
        self._env_results.clear()
        self._env_term_step.clear()
        self._has_stepped = False
