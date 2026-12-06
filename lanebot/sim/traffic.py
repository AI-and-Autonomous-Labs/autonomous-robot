"""Background city traffic: cars on CARLA's Traffic Manager autopilot, and pedestrians
walking on the sidewalks with CARLA's AI walker controller.

    traffic:
      enabled: true
      vehicles: 30                # NPC cars (spawned at map spawn points, away from the ego)
      walkers: 20                 # pedestrians
      walkers_crossing: 0.05      # fraction of pedestrians that also cross roads
      tm_port: 8000
      min_spawn_distance_m: 25    # no NPC car closer than this to the ego at the start
      distance_to_leading_m: 2.5  # Traffic Manager gap to the car ahead
      speed_difference_pct: 20    # NPCs drive this many % below the speed limit (negative = faster)
      ignore_lights_pct: 0        # % of the time NPCs ignore red lights
      hybrid_physics: false       # only simulate physics near the ego (cheaper with many cars)
      cars_only: true             # no bikes / motorbikes / trucks

The Traffic Manager runs in synchronous mode with LaneBot as the only one ticking the world,
and is seeded from carla.seed, so a run with the same config is repeatable.
"""
from __future__ import annotations

import logging
import random
from typing import List

from lanebot.sim.world import SLOW_OP_TIMEOUT_S

NPC_ROLES = ("autopilot", "scripted", "lanebot_pedestrian")   # role_name of everything LaneBot spawns as traffic
RUN_ROLES = NPC_ROLES + ("hero", "lanebot_obstacle")          # ... plus the ego and the obstacles

log = logging.getLogger(__name__)


class TrafficSpawner:
    def __init__(self, sim, cfg: dict, seed: int = 0):
        import carla
        self.carla = carla
        self.sim = sim
        self.cfg = cfg
        self.seed = int(seed)
        self.rng = random.Random(self.seed)
        self.vehicle_ids: List[int] = []
        self.walker_ids: List[int] = []
        self.controller_ids: List[int] = []
        self.tm = None

    # ------------------------------------------------------------ vehicles
    def spawn(self, ego_location) -> "TrafficSpawner":
        c = self.cfg
        n_veh, n_walk = int(c.get("vehicles", 0)), int(c.get("walkers", 0))
        # the first Traffic Manager tick of a process builds its map cache: can take longer than a normal call
        self.sim.client.set_timeout(SLOW_OP_TIMEOUT_S)
        try:
            remove_stale_npcs(self.sim.client, self.sim.world)
            if n_veh > 0:
                self._spawn_vehicles(ego_location, n_veh)
            if n_walk > 0:
                self._spawn_walkers(n_walk)
        finally:
            self.sim.client.set_timeout(float(self.sim.cfg["carla"]["timeout_s"]))
        log.info("traffic: %d cars, %d pedestrians", len(self.vehicle_ids), len(self.walker_ids))
        return self

    def _setup_tm(self):
        c, carla = self.cfg, self.carla
        tm = self.sim.client.get_trafficmanager(int(c.get("tm_port", 8000)))
        tm.set_synchronous_mode(True)
        tm.set_random_device_seed(self.seed)
        tm.set_global_distance_to_leading_vehicle(float(c.get("distance_to_leading_m", 2.5)))
        tm.global_percentage_speed_difference(float(c.get("speed_difference_pct", 20.0)))
        if c.get("hybrid_physics"):
            tm.set_hybrid_physics_mode(True)
            tm.set_hybrid_physics_radius(70.0)
        self.tm = tm
        return tm

    def _spawn_vehicles(self, ego_location, n: int):
        carla, c = self.carla, self.cfg
        world = self.sim.world
        tm = self._setup_tm()
        bps = [bp for bp in world.get_blueprint_library().filter("vehicle.*")]
        if c.get("cars_only", True):
            bps = [bp for bp in bps if not bp.has_attribute("base_type")
                   or bp.get_attribute("base_type").as_str().lower() == "car"]
            bps = [bp for bp in bps if not bp.has_attribute("number_of_wheels")
                   or bp.get_attribute("number_of_wheels").as_int() == 4]
        bps = sorted(bps, key=lambda b: b.id)
        if not bps:
            log.error("traffic: no vehicle blueprints")
            return
        min_d = float(c.get("min_spawn_distance_m", 25.0))
        points = [sp for sp in self.sim.map.get_spawn_points() if sp.location.distance(ego_location) >= min_d]
        self.rng.shuffle(points)
        if n > len(points):
            log.warning("traffic: only %d free spawn points for %d cars", len(points), n)
        batch = []
        for tf in points[:n]:
            bp = self.rng.choice(bps)
            if bp.has_attribute("color"):
                bp.set_attribute("color", self.rng.choice(bp.get_attribute("color").recommended_values))
            if bp.has_attribute("role_name"):
                bp.set_attribute("role_name", "autopilot")
            batch.append(carla.command.SpawnActor(bp, tf)
                         .then(carla.command.SetAutopilot(carla.command.FutureActor, True, tm.get_port())))
        for resp in self.sim.client.apply_batch_sync(batch, True):
            if resp.error:
                log.debug("traffic: car: %s", resp.error)
            else:
                self.vehicle_ids.append(resp.actor_id)
        ignore = float(c.get("ignore_lights_pct", 0.0))
        if ignore > 0:
            for a in world.get_actors(self.vehicle_ids):
                tm.ignore_lights_percentage(a, ignore)

    # ------------------------------------------------------------- walkers
    def _spawn_walkers(self, n: int):
        carla, c = self.carla, self.cfg
        world, client = self.sim.world, self.sim.client
        world.set_pedestrians_seed(self.seed)
        bps = sorted(world.get_blueprint_library().filter("walker.pedestrian.*"), key=lambda b: b.id)
        if not bps:
            log.error("traffic: no pedestrian blueprints")
            return
        batch, speeds = [], []
        for _ in range(n * 2):                           # navigation points can be taken; try more
            if len(batch) >= n:
                break
            loc = world.get_random_location_from_navigation()
            if loc is None:
                continue
            loc.z += 1.0                                 # on the navmesh itself the spawn "collides" (CARLA 1.0)
            bp = self.rng.choice(bps)
            if bp.has_attribute("is_invincible"):
                bp.set_attribute("is_invincible", "false")
            if bp.has_attribute("role_name"):
                bp.set_attribute("role_name", "lanebot_pedestrian")
            speed = 1.3
            if bp.has_attribute("speed"):
                rec = bp.get_attribute("speed").recommended_values
                speed = float(rec[1]) if len(rec) > 1 else 1.3      # walking, not running
            speeds.append(speed)
            batch.append(carla.command.SpawnActor(bp, carla.Transform(loc)))
        ok_speeds = []
        for resp, sp in zip(client.apply_batch_sync(batch, True), speeds):
            if resp.error:
                log.debug("traffic: pedestrian: %s", resp.error)
            else:
                self.walker_ids.append(resp.actor_id)
                ok_speeds.append(sp)
        ctrl_bp = world.get_blueprint_library().find("controller.ai.walker")
        batch = [carla.command.SpawnActor(ctrl_bp, carla.Transform(), wid) for wid in self.walker_ids]
        for resp in client.apply_batch_sync(batch, True):
            self.controller_ids.append(None if resp.error else resp.actor_id)
        world.tick()
        world.set_pedestrians_cross_factor(float(c.get("walkers_crossing", 0.05)))
        for cid, sp in zip(self.controller_ids, ok_speeds):
            if cid is None:
                continue
            ctrl = world.get_actor(cid)
            ctrl.start()
            ctrl.go_to_location(world.get_random_location_from_navigation())
            ctrl.set_max_speed(sp)

    # --------------------------------------------------------------- query
    def actors(self) -> List:
        """NPC cars and pedestrians (for ground-truth gaps)."""
        ids = self.vehicle_ids + self.walker_ids
        return list(self.sim.world.get_actors(ids)) if ids else []

    # ------------------------------------------------------------- cleanup
    def destroy(self):
        carla, world = self.carla, self.sim.world
        try:
            for cid in self.controller_ids:
                if cid is None:
                    continue
                ctrl = world.get_actor(cid)
                if ctrl is not None:
                    ctrl.stop()
        except Exception as e:
            log.warning("traffic cleanup: %s", e)
        ids = [i for i in self.controller_ids if i is not None] + self.walker_ids + self.vehicle_ids
        if ids:
            try:
                self.sim.client.apply_batch_sync([carla.command.DestroyActor(i) for i in ids])
            except Exception as e:
                log.warning("traffic cleanup: %s", e)
        self.vehicle_ids, self.walker_ids, self.controller_ids = [], [], []
        if self.tm is not None:
            try:
                self.tm.set_synchronous_mode(False)
            except Exception:
                pass


def remove_stale_npcs(client, world, roles=NPC_ROLES) -> int:
    """Destroy actors left behind by a crashed or killed LaneBot run (recognised by their role_name).
    With roles=RUN_ROLES also the ego, the obstacles and detached sensors: call that before spawning the ego."""
    import carla
    stale, walkers = [], set()
    for a in world.get_actors():
        role = a.attributes.get("role_name", "") if hasattr(a, "attributes") else ""
        if roles is RUN_ROLES and a.type_id.startswith("sensor.") and a.parent is None:
            stale.append(a.id)                   # LaneBot's sensors are always attached to the ego
        elif role in roles:
            stale.append(a.id)
            if a.type_id.startswith("walker."):
                walkers.add(a.id)
    for a in world.get_actors().filter("controller.ai.walker"):
        if a.parent is None or a.parent.id in walkers:
            stale.append(a.id)
    if stale:
        log.warning("removing %d actors left over from an earlier run", len(stale))
        client.apply_batch_sync([carla.command.DestroyActor(i) for i in stale])
    return len(stale)
