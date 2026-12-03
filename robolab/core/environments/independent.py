# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""RPent episodes with one manually stepped GPU PhysX scene per workspace."""

import builtins
import weakref
from copy import copy, deepcopy

import carb
import numpy as np
import omni.kit.app
import omni.physics.tensors
import omni.usd
import torch
import warp as wp
from isaaclab.envs import ManagerBasedEnv
from isaaclab.managers import ActionManager, EventManager, TerminationManager
from isaaclab.scene import InteractiveScene
from isaaclab.sensors import ContactSensor
from isaaclab.sim.utils import find_matching_prims
from isaaclab.sim import SimulationContext
from isaacsim.core.prims import XFormPrim
from isaacsim.core.simulation_manager import SimulationManager
from omni.physx import get_physx_interface, get_physx_simulation_interface
from pxr import PhysicsSchemaTools, PhysxSchema, Sdf, Usd, UsdPhysics

from robolab.core.environments.config import apply_single_scene_physx, parse_env_cfg
from robolab.core.environments.runtime import _apply_render_settings, _configure_policy_cameras
from robolab.core.world.world_state import WorldState

CAMERAS = ("over_shoulder_left_camera", "wrist_cam")


def _owned_bodies(root):
    """Attached shapes inherit their rigid body's owner. Static shapes need their own."""
    for prim in Usd.PrimRange(root, Usd.TraverseInstanceProxies()):
        if prim.HasAPI(UsdPhysics.RigidBodyAPI):
            yield prim, UsdPhysics.RigidBodyAPI
        elif prim.HasAPI(UsdPhysics.CollisionAPI):
            ancestor = prim.GetParent()
            while ancestor != root and not ancestor.HasAPI(UsdPhysics.RigidBodyAPI):
                ancestor = ancestor.GetParent()
            if ancestor == root:
                yield prim, UsdPhysics.CollisionAPI


def _partition(scene, primary_path):
    stage = scene.stage
    primary = stage.GetPrimAtPath(primary_path)
    ids = []
    for index, root_path in enumerate(scene.env_prim_paths):
        path = primary.GetPath()
        if index:
            path = Sdf.Path(f"/World/physics_{index}")
            prim = UsdPhysics.Scene.Define(stage, path).GetPrim()
            PhysxSchema.PhysxSceneAPI.Apply(prim)
            for attr in primary.GetAuthoredAttributes():
                target = prim.CreateAttribute(attr.GetName(), attr.GetTypeName(), custom=attr.IsCustom())
                target.Set(attr.Get())
        root = stage.GetPrimAtPath(root_path)
        # Instance proxies are read-only. Expand only instances with an owner to author.
        while True:
            proxies = [p for p, _ in _owned_bodies(root) if p.IsInstanceProxy()]
            if not proxies:
                break
            ancestor = proxies[0]
            while ancestor.IsInstanceProxy():
                ancestor = ancestor.GetParent()
            ancestor.SetInstanceable(False)  # Resolve fresh handles after USD recomposition.
        for prim, api in _owned_bodies(root):
            api(prim).GetSimulationOwnerRel().SetTargets([path])
        ids.append(PhysicsSchemaTools.sdfPathToInt(str(path)))
    return ids


def _bound_asset(template, regex, path):
    cfg = deepcopy(template.cfg)
    cfg.prim_path = cfg.prim_path.replace(regex, path)
    if hasattr(cfg, "filter_prim_paths_expr"):
        cfg.filter_prim_paths_expr = [p.replace(regex, path) for p in cfg.filter_prim_paths_expr]
    for frame in getattr(cfg, "target_frames", []):
        frame.prim_path = frame.prim_path.replace(regex, path)
    spawn = getattr(cfg, "spawn", None)
    if spawn is not None:
        cfg.spawn = None  # Geometry already exists on the shared USD stage.
    item = type(template)(cfg)
    if spawn is not None:
        item.cfg.spawn = spawn
    item._initialize_callback(None)
    if builtins.ISAACLAB_CALLBACK_EXCEPTION is not None:
        exc = builtins.ISAACLAB_CALLBACK_EXCEPTION
        builtins.ISAACLAB_CALLBACK_EXCEPTION = None
        raise exc
    return item


class _Clock:
    """Interface consumed by Isaac Lab managers when the PhysX stage is attached manually."""

    device = "cpu"  # Host-readable tensors; PhysX dynamics and RTX remain on GPU.

    def is_playing(self):
        return True


class _ContactWorld(WorldState):
    """Use actor impulses from the matching PhysX scene for RPent's native predicates.

    Isaac Sim 5.0's stage-level filtered contact tensor reads the primary scene only.
    The PhysX contact callback reports actors from every manually stepped scene.
    """

    def __init__(self, env):
        super().__init__(env)
        scene = env.scene
        paths = {n: getattr(scene.cfg, n).prim_path for n in (env.cfg.contact_object_list or [])}
        paths.update({n: p for n, p in env.cfg.contact_gripper.items() if isinstance(p, str)})
        self.actors = {}
        for name, expr in paths.items():
            expr = expr.replace("{ENV_REGEX_NS}", scene.env_prim_paths[0]).replace(
                scene.env_regex_ns, scene.env_prim_paths[0]
            )
            prims = [p for p in find_matching_prims(expr) if p.HasAPI(UsdPhysics.RigidBodyAPI)]
            if len(prims) != 1:
                raise ValueError(f"Expected one contact body for {name} at {expr}, found {len(prims)}")
            self.actors[name] = PhysicsSchemaTools.sdfPathToInt(str(prims[0].GetPath()))
        self.actor_ids = set(self.actors.values())
        self.impulses = {}

    def receive(self, headers, data):
        # PhysX normals point from actor1 toward actor0. Only the normal impulse
        # contributes to Isaac Lab's filtered contact force, excluding friction.
        for header in headers:
            a, b = header.actor0, header.actor1
            if a not in self.actor_ids or b not in self.actor_ids or not header.num_contact_data:
                continue
            key = (min(a, b), max(a, b))
            total = self.impulses.setdefault(key, np.zeros(3))
            for index in range(header.contact_data_offset, header.contact_data_offset + header.num_contact_data):
                point = data[index]
                normal = np.asarray(point.normal)
                magnitude = abs(np.dot(point.impulse, normal))
                total += normal * (magnitude if a < b else -magnitude)

    def get_contact_force(self, body1, body2, env_id=None):
        a, b = self.actors[body1], self.actors[body2]
        impulse = self.impulses.get((min(a, b), max(a, b)))
        if impulse is None:
            force = torch.zeros(3)
        else:
            force = torch.as_tensor(impulse, dtype=torch.float32) * ((1 if a < b else -1) / self.env.physics_dt)
        return force.unsqueeze(0) if env_id is None else force

    def _in_contact_pair(self, body1, body2, force_threshold, env_id):
        hit = (self.get_contact_force(body1, body2, env_id).abs() > force_threshold).any(dim=-1)
        return hit if env_id is None else hit.item()

    def get_objects_in_contact_with(self, body, candidates, force_threshold=0.1, env_id=None):
        return [name for name in candidates if self.in_contact(body, name, force_threshold, 0)]


class IndependentEpisode:
    """One native RoboLab action manager, termination manager and solver clock."""

    num_envs = 1
    device = "cpu"

    def __init__(self, group, index):
        self.group = weakref.proxy(group)
        self.index = index
        self.cfg = deepcopy(group.cfg)
        self.cfg.scene.num_envs = self.cfg.num_envs = 1
        self.sim = _Clock()
        batch = group.scene
        path = batch.env_prim_paths[index]
        self.scene = scene = copy(batch)
        scene.cfg = self.cfg.scene
        scene.env_prim_paths = [path]
        scene._ALL_INDICES = torch.arange(1)
        scene._default_env_origins = batch.env_origins[index : index + 1].cpu()
        for field in ("_rigid_objects", "_articulations", "_sensors"):
            templates = getattr(batch, field)
            setattr(
                scene,
                field,
                {
                    name: _bound_asset(asset, batch.env_regex_ns, path)
                    for name, asset in templates.items()
                    if name not in CAMERAS and not isinstance(asset, ContactSensor)
                },
            )
        scene._extras = {
            name: XFormPrim(
                getattr(scene.cfg, name).prim_path.replace(batch.env_regex_ns, path), reset_xform_properties=False
            )
            for name in batch.extras
        }
        self.physics_dt = self.cfg.sim.dt
        self.step_dt = self.physics_dt * self.cfg.decimation
        self.max_episode_length = int(np.ceil(self.cfg.episode_length_s / self.step_dt))
        self.episode_length_buf = torch.zeros(1, dtype=torch.long)
        self.common_step_counter = self.ticks = 0
        self.world = _ContactWorld(weakref.proxy(self))
        self.action_manager = ActionManager(self.cfg.actions, self)
        self.event_manager = EventManager(self.cfg.events, self)
        self.termination_manager = TerminationManager(self.cfg.terminations, self)
        self.verdict = None
        if "startup" in self.event_manager.available_modes:
            self.event_manager.apply("startup")

    def reset(self, seed=None):
        if seed is not None:
            ManagerBasedEnv.seed(seed)
        ids = self.scene._ALL_INDICES
        self.scene.reset(ids)
        self.world.reset_predicate_state(ids)
        self.world.impulses.clear()
        self.action_manager.reset(ids)
        self.event_manager.reset(ids)
        self.termination_manager.reset(ids)
        if "reset" in self.event_manager.available_modes:
            self.event_manager.apply("reset", env_ids=ids, global_env_step_count=self.common_step_counter)
        # CPU readback caches use simulation timestamps; a reset can change pose at the same tick.
        robot = self.scene["robot"]
        robot.set_joint_position_target(robot.data.joint_pos.clone())
        self.scene.write_data_to_sim()
        self.scene.update(self.physics_dt)
        self.episode_length_buf.zero_()
        self.ticks = 0
        self.verdict = None
        self.group.invalidate(self.index)

    def step(self, action):
        if self.verdict is not None:
            raise RuntimeError("Episode ended; reset before stepping again")
        self.action_manager.process_action(action.to(self.device))
        for _ in range(self.cfg.decimation):
            self.action_manager.apply_action()
            self.scene.write_data_to_sim()
            self.group.advance(self.index, self.ticks)
            self.ticks += 1
            self.scene.update(self.physics_dt)
        self.episode_length_buf += 1
        self.common_step_counter += 1
        if self.termination_manager.compute().item():
            # Match native RoboLab's early-contact artifact recovery.
            if self.episode_length_buf.item() <= 2:
                self.reset()
            else:
                self.verdict = bool(self.termination_manager.terminated.item())
        if "interval" in self.event_manager.available_modes:
            self.event_manager.apply("interval", dt=self.step_dt)
        self.group.invalidate(self.index)

    def get_env_results(self):
        return [{"success": self.verdict}]

    def render_visual_observation(self):
        self.group.render(self.index)


class _FloatDepth:
    """Keep metric float32 when Replicator delivers a NumPy image during readback."""

    def __init__(self, annotator, device):
        self.annotator = annotator
        self.device = device

    def get_data(self):
        data = self.annotator.get_data()
        if isinstance(data, np.ndarray):
            return wp.array(data, dtype=wp.float32, device=self.device)
        return data

    def detach(self, paths):
        self.annotator.detach(paths)


class IndependentRoboLab:
    """Shared RTX / USD stage for same-task episodes with independent seeds and clocks."""

    @classmethod
    def for_task(cls, task: str, *, seed: int, num_envs: int = 8):
        """Build RPent absolute IK workspaces within an already running Isaac application."""
        from robolab.registrations.droid.auto_env_registrations_abs_ik import auto_register_droid_abs_ik_envs

        if num_envs < 1:
            raise ValueError("num_envs must be positive")
        auto_register_droid_abs_ik_envs(task=task)
        cfg = parse_env_cfg(task, device="cuda:0", seed=seed, num_envs=num_envs)
        cfg.recorders = None
        cfg.render_on_visual_request = True
        return cls(cfg)

    def __init__(self, cfg):
        if SimulationContext.instance() is not None:
            raise RuntimeError("IndependentRoboLab requires a fresh SimulationContext")
        self.cfg = cfg = _configure_policy_cameras(cfg, "rpent")
        cfg.scene.replicate_physics = cfg.scene.clone_in_fabric = False
        cfg.scene.lazy_sensor_update = cfg.render_on_visual_request = True
        # RPent measures the DROID flange and pads from the articulation directly.
        cfg.scene.frames = None
        cfg.sim.use_fabric = False
        apply_single_scene_physx(cfg.sim.physx)
        _apply_render_settings(cfg, "realtime", "performance")
        for name in CAMERAS:
            getattr(cfg.scene, name).data_types = ["rgb", "distance_to_image_plane"]
        self.api = get_physx_simulation_interface()
        self.native = get_physx_interface()
        self.settings = carb.settings.get_settings()
        self._settings_before = {
            k: self.settings.get(k)
            for k in ("/physics/suppressReadback", "/physics/updateToUsd", "/app/player/playSimulations")
        }
        self._closed = False
        self._attached = False
        self.lanes = []
        self._contact_subscription = None
        self._contact_world = None
        self.render_count = 0
        self._dirty = set(range(cfg.scene.num_envs))
        omni.usd.get_context().new_stage()
        try:
            self.context = SimulationContext(cfg.sim)
            self.scene = InteractiveScene(cfg.scene)
            self.ids = _partition(self.scene, cfg.sim.physics_prim_path)
            self.settings.set_bool("/physics/suppressReadback", False)
            self.settings.set_bool("/physics/updateToUsd", True)
            self.settings.set_bool("/app/player/playSimulations", False)
            self._attached = self.api.attach_stage(self.scene.stage_id)
            if not self._attached:
                raise RuntimeError("PhysX failed to attach the RoboLab USD stage")
            for i in range(len(self.ids)):
                self.advance(i, 0)
            # PhysX creates articulation handles at the first fetch for each scene.
            self.view = omni.physics.tensors.create_simulation_view("torch", stage_id=self.scene.stage_id)
            self.view.set_subspace_roots("/")
            SimulationManager._physics_sim_view = self.view
            for name in CAMERAS:
                camera = self.scene[name]
                camera._initialize_impl()
                camera._is_initialized = True
                depth = "distance_to_image_plane"
                camera._annotators[depth] = _FloatDepth(camera._annotators[depth], camera.device)
            for i in range(len(self.ids)):
                self.lanes.append(IndependentEpisode(self, i))
            self._contact_subscription = self.api.subscribe_contact_report_events(self._on_contacts)
        except BaseException:
            self.close()
            raise

    def _on_contacts(self, headers, data):
        if self._contact_world is not None:
            self._contact_world.receive(headers, data)

    def advance(self, index, tick):
        dt = self.cfg.sim.dt
        # RPent reads contacts at the acknowledged control boundary. Reading only
        # that substep preserves the native force units and avoids summing over time.
        if self.lanes and (tick + 1) % self.cfg.decimation == 0:
            self._contact_world = self.lanes[index].world
            self._contact_world.impulses.clear()
        try:
            self.api.simulate_scene(self.ids[index], dt, tick * dt)
            self.api.fetch_results_scene(self.ids[index])
        finally:
            self._contact_world = None

    def invalidate(self, index):
        self._dirty.add(index)

    def render(self, index):
        if index not in self._dirty:
            return
        for lane in self._dirty:
            self.native.update_transformations_scene(self.ids[lane], True, False)
        app = omni.kit.app.get_app()
        for _ in range(8 if self.render_count == 0 else 1):
            app.update()
        for name in CAMERAS:
            camera = self.scene[name]
            camera.update(self.cfg.sim.dt, force_recompute=True)
        self.render_count += 1
        self._dirty.clear()

    def close(self):
        if self._closed:
            return
        self._closed = True
        if self._contact_subscription is not None:
            self._contact_subscription.unsubscribe()
            self._contact_subscription = None
        self.lanes.clear()
        if hasattr(self, "view"):
            self.view.invalidate()
            SimulationManager._physics_sim_view = None
        if self._attached:
            self.api.detach_stage()
        if hasattr(self, "context"):
            self.context.clear_all_callbacks()
            self.context.clear_instance()
        for key, value in self._settings_before.items():
            if value is None:
                self.settings.destroy_item(key)
            else:
                self.settings.set(key, value)
