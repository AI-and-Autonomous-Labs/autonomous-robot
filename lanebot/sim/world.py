"""CARLA connection, synchronous mode, ego vehicle and cleanup (SCRUM-23)."""
from __future__ import annotations

import logging
import math
import random
from typing import List, Optional

from lanebot.interfaces import VehicleState
from lanebot.sim.map_lane import next_straightest

log = logging.getLogger(__name__)

# CARLA 1.0 (Unreal Engine 5) renamed or dropped some 0.9.x blueprints. Old
# configs keep working: a missing id falls back to the closest 1.0 equivalent.
BLUEPRINT_ALIASES = {
    "vehicle.audi.a2": "vehicle.mini.cooper",                    # small hatchback, ~3.8 m
    "vehicle.carlamotors.carlacola": "vehicle.carlacola.actors",  # box truck
    "vehicle.audi.tt": "vehicle.ue4.audi.tt",
    "vehicle.lincoln.mkz_2017": "vehicle.lincoln.mkz",
    "vehicle.mercedes.sprinter": "vehicle.sprinter.mercedes",
    "static.prop.box03": "static.prop.creasedbox01",
}

# Map loads and first-use shader compilation on UE5 can take far longer than a tick.
SLOW_OP_TIMEOUT_S = 180.0


def find_blueprint(world, bp_id: str):
    """blueprint_library.find() with a fallback for ids renamed in CARLA 1.0."""
    lib = world.get_blueprint_library()
    try:
        return lib.find(bp_id)
    except (IndexError, RuntimeError, KeyError):
        alt = BLUEPRINT_ALIASES.get(bp_id)
        if alt is None and bp_id.startswith("walker.pedestrian."):
            walkers = sorted(b.id for b in lib.filter("walker.pedestrian.*"))   # 1.0 numbers start at 0015
            alt = walkers[0] if walkers else None
        if alt is None:
            raise RuntimeError(f"blueprint {bp_id!r} does not exist on this CARLA server")
        log.warning("blueprint %s does not exist in this CARLA version - using %s", bp_id, alt)
        return lib.find(alt)


def _base_map_name(name: str) -> str:
    name = name.split("/")[-1]
    return name[:-4] if name.endswith("_Opt") else name


def resolve_map_name(client, wanted: str) -> str:
    """CARLA 1.0 ships the classic towns only as layered maps: 'Town04' -> 'Town04_Opt'."""
    try:
        available = {m.split("/")[-1] for m in client.get_available_maps()}
    except Exception:
        return wanted
    if wanted in available:
        return wanted
    for cand in (wanted + "_Opt", _base_map_name(wanted)):
        if cand in available:
            log.info("map %s is called %s on this CARLA server", wanted, cand)
            return cand
    raise RuntimeError(f"map {wanted!r} is not available. Available: {sorted(available)}. "
                       "Town01-07 and Town11/13 need the AdditionalMaps content pack on CARLA 1.0.")


class CarlaWorld:
    def __init__(self, cfg: dict):
        import carla
        self.carla = carla
        self.cfg = cfg
        c = cfg["carla"]
        self.client = carla.Client(c["host"], int(c["port"]))
        self.client.set_timeout(float(c["timeout_s"]))
        self.world = None
        self.map = None
        self.ego = None
        self.actors: List = []           # everything we spawned (destroyed in cleanup)
        self.original_settings = None
        self.spawn_transform = None
        random.seed(c.get("seed", 0))

    # --------------------------------------------------------------- setup
    def connect(self):
        c = self.cfg["carla"]
        world = self.client.get_world()
        self._check_version()
        if c.get("reload_map") or _base_map_name(world.get_map().name) != _base_map_name(c["map"]):
            name = resolve_map_name(self.client, c["map"])
            log.info("loading map %s (this can take a while on the first load)", name)
            self.client.set_timeout(max(float(c["timeout_s"]), SLOW_OP_TIMEOUT_S))
            world = self.client.load_world(name)
            self.client.set_timeout(float(c["timeout_s"]))
        self.world = world
        self.map = world.get_map()
        self.original_settings = world.get_settings()
        settings = world.get_settings()
        settings.synchronous_mode = True
        settings.fixed_delta_seconds = float(c["fixed_delta_s"])
        settings.no_rendering_mode = bool(c.get("no_rendering", False))
        world.apply_settings(settings)
        weather = getattr(self.carla.WeatherParameters, c.get("weather", "ClearNoon"), None)
        if weather is not None:
            world.set_weather(weather)
        world.tick()
        return self

    def _check_version(self):
        try:
            client_v, server_v = self.client.get_client_version(), self.client.get_server_version()
        except Exception:
            return
        log.info("CARLA client %s / server %s", client_v, server_v)
        if client_v.split("-")[0] != server_v.split("-")[0]:
            log.warning("client and server versions differ - install the wheel shipped with the server "
                        "(PythonAPI/carla/dist) into this venv")

    def warmup(self, ticks: int = 10):
        """Tick with a long timeout: the first frames of new sensors compile shaders on UE5."""
        self.client.set_timeout(max(float(self.cfg["carla"]["timeout_s"]), SLOW_OP_TIMEOUT_S))
        try:
            for _ in range(ticks):
                self.world.tick()
        finally:
            self.client.set_timeout(float(self.cfg["carla"]["timeout_s"]))

    def spawn_ego(self, spawn_index=None):
        from lanebot.sim.traffic import RUN_ROLES, remove_stale_npcs
        if remove_stale_npcs(self.client, self.world, RUN_ROLES):
            self.world.tick()                    # let the destroyed actors leave the world before spawning
        v = self.cfg["vehicle"]
        bp = find_blueprint(self.world, v["blueprint"])
        if bp.has_attribute("role_name"):
            bp.set_attribute("role_name", v.get("role_name", "hero"))
        spawn_points = self.map.get_spawn_points()
        idx = v["spawn"]["index"] if spawn_index is None else spawn_index
        if idx == "auto":
            idx = choose_spawn_point(self.map, spawn_points, v["spawn"]["min_clear_road_m"],
                                     v["spawn"]["require_left_lane"], self.carla)
        tf = spawn_points[int(idx)]
        shift = int(v["spawn"].get("lane_shift", 0) or 0)
        if shift > 0:                       # start N same-direction lanes further left
            wp = self.map.get_waypoint(tf.location, project_to_road=True, lane_type=self.carla.LaneType.Driving)
            for _ in range(shift):
                left = wp.get_left_lane()
                if left is None or left.lane_type != self.carla.LaneType.Driving or left.lane_id * wp.lane_id <= 0:
                    raise RuntimeError(f"spawn point {idx}: no same-direction lane {shift} to the left")
                wp = left
            tf = self.carla.Transform(self.carla.Location(wp.transform.location.x, wp.transform.location.y,
                                                          tf.location.z), wp.transform.rotation)
        tf.location.z += 0.3
        self.ego = self.world.try_spawn_actor(bp, tf)
        if self.ego is None:
            raise RuntimeError(f"could not spawn ego at spawn point {idx} (occupied?)")
        self.actors.append(self.ego)
        self.spawn_transform = tf
        self.spawn_index = int(idx)
        log.info("ego %s spawned at spawn point %s", bp.id, idx)
        self.warmup(10)                     # let it settle on the road
        return self.ego

    # ---------------------------------------------------------------- state
    def vehicle_state(self) -> VehicleState:
        tf = self.ego.get_transform()
        vel = self.ego.get_velocity()
        fwd = tf.get_forward_vector()
        speed = vel.x * fwd.x + vel.y * fwd.y + vel.z * fwd.z      # signed forward speed
        snap = self.world.get_snapshot()
        return VehicleState(snap.timestamp.elapsed_seconds, float(speed),
                            tf.location.x, tf.location.y, tf.location.z, tf.rotation.yaw)

    def front_bumper_x(self) -> float:
        bb = self.ego.bounding_box
        return float(bb.location.x + bb.extent.x)

    def max_wheel_angle_deg(self) -> float:
        try:
            return float(self.ego.get_physics_control().wheels[0].max_steer_angle)
        except Exception:
            return 70.0

    def follow_with_spectator(self):
        tf = self.ego.get_transform()
        yaw = math.radians(tf.rotation.yaw)
        loc = self.carla.Location(tf.location.x - 9 * math.cos(yaw), tf.location.y - 9 * math.sin(yaw),
                                  tf.location.z + 5)
        self.world.get_spectator().set_transform(
            self.carla.Transform(loc, self.carla.Rotation(pitch=-20, yaw=tf.rotation.yaw)))

    def apply_control(self, throttle: float, steer: float, brake: float, hand_brake: bool = False):
        self.ego.apply_control(self.carla.VehicleControl(
            throttle=float(throttle), steer=float(steer), brake=float(brake), hand_brake=bool(hand_brake)))

    def tick(self) -> int:
        return self.world.tick()

    # -------------------------------------------------------------- cleanup
    def cleanup(self):
        try:
            for a in reversed(self.actors):
                try:
                    if hasattr(a, "stop") and getattr(a, "is_listening", False):
                        a.stop()
                except Exception:
                    pass
            self.client.apply_batch_sync([self.carla.command.DestroyActor(a) for a in self.actors if a is not None])
        except Exception as e:                  # never hide the original error
            log.warning("cleanup: %s", e)
        self.actors.clear()
        if self.world is not None and self.original_settings is not None:
            self.world.apply_settings(self.original_settings)


def choose_spawn_point(cmap, spawn_points, min_clear_m: float, need_left_lane: bool, carla) -> int:
    """Pick the spawn point with the longest junction-free road ahead (and a left lane if required)."""
    best, best_len = 0, -1.0
    for i, sp in enumerate(spawn_points):
        wp = cmap.get_waypoint(sp.location, project_to_road=True, lane_type=carla.LaneType.Driving)
        if wp is None or wp.is_junction:
            continue
        if need_left_lane:
            left = wp.get_left_lane()
            if left is None or left.lane_type != carla.LaneType.Driving or left.lane_id * wp.lane_id <= 0:
                continue
        length, cur = 0.0, wp
        while length < min_clear_m * 1.5:
            cur = next_straightest(cur, 5.0)
            if cur is None or cur.is_junction:
                break
            length += 5.0
        if length > best_len:
            best, best_len = i, length
        if length >= min_clear_m * 1.5:
            break
    log.info("auto spawn point %d (%.0f m clear road)", best, best_len)
    return best
