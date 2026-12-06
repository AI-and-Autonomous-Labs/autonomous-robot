"""Main control loop (SCRUM-39): lane following + obstacle stop as one behaviour.

Per simulation tick (20 Hz, synchronous):

    sensors  -> SensorFrame (camera image, LiDAR in vehicle frame, speed)
    lane     -> LaneEstimate          (vision, the CARLA map, or the planned route; route in junctions)
    obstacle -> ObstacleInfo          (LiDAR in the lane corridor, + speed from the LeadTracker)
    light    -> TrafficLightInfo      (next stop line on the path and its light's state)
    planner  -> PlannerOutput         (state machine: speed cap, target offset)
    speed    -> target speed          (cap + curve limit)
    control  -> steer / throttle / brake -> vehicle
    log      -> one CSV row

Everything except the sim/ package is plain Python, so the same modules are
unit-tested without CARLA.
"""
from __future__ import annotations

import logging
import math
from typing import Optional

from lanebot.control.lateral import LateralController
from lanebot.control.longitudinal import LongitudinalController, SpeedPlanner, kmh
from lanebot.interfaces import DriveState, LaneEstimate, ObstacleInfo, TrafficLightInfo
from lanebot.perception.lane_detector import VisionLaneDetector
from lanebot.perception.obstacle_detector import LidarObstacleDetector
from lanebot.planning.following import LeadTracker
from lanebot.planning.lane_bridge import JunctionHandover, MapLaneBridge
from lanebot.planning.state_machine import BehaviourStateMachine
from lanebot.utils.run_logger import RunLogger

log = logging.getLogger(__name__)


class LaneBotApp:
    def __init__(self, cfg: dict, run_name: Optional[str] = None):
        self.cfg = cfg
        self.run_name = run_name
        self.sim = None
        self.traffic = None
        self.light_override = None
        self.dt = float(cfg["carla"]["fixed_delta_s"])

    # ------------------------------------------------------------------ setup
    def setup(self):
        from lanebot.sim.map_lane import MapLaneReference
        from lanebot.sim.obstacles import ObstacleSpawner
        from lanebot.sim.route import LaneChangeExecutor, RouteLaneReference, RoutePlanner
        from lanebot.sim.scripted import ScriptedActors
        from lanebot.sim.sensors import SensorRig
        from lanebot.sim.traffic import TrafficSpawner
        from lanebot.sim.traffic_lights import LightOverride, TrafficLightMonitor
        from lanebot.sim.world import CarlaWorld

        cfg = self.cfg
        seed = int(cfg["carla"].get("seed", 0))
        self.sim = CarlaWorld(cfg).connect()
        self.sim.spawn_ego()
        self.obstacles = ObstacleSpawner(self.sim).spawn_all(cfg.get("obstacles") or [])
        self.map_ref = MapLaneReference(self.sim.map)
        self.bumper_x = self.sim.front_bumper_x()

        # route through the town (city driving); scripted actors move along it too
        route_cfg = cfg.get("route") or {}
        start_wp = self.map_ref.waypoint(self.sim.spawn_transform.location)
        self.route, self.route_ref = None, None
        if route_cfg.get("enabled"):
            self.route = RoutePlanner(route_cfg, seed).build(start_wp)
            self.route_ref = RouteLaneReference(self.route, route_cfg)
        scripted_specs = cfg.get("scripted_actors") or []
        path = self.route
        if scripted_specs and path is None:     # no route: scripted actors use the straightest road
            path = RoutePlanner({"length_m": 1000, "then": "straight", "step_m": 1.0, "lane_changes": False},
                                seed).build(start_wp)
        self.scripted = ScriptedActors(self.sim, scripted_specs, path)
        traffic_cfg = cfg.get("traffic") or {}
        if traffic_cfg.get("enabled"):
            self.traffic = TrafficSpawner(self.sim, traffic_cfg, seed).spawn(self.sim.spawn_transform.location)
        light_cfg = cfg.get("traffic_lights") or {}
        self.lights = TrafficLightMonitor(self.sim.world, self.sim.map, light_cfg, self.bumper_x) \
            if light_cfg.get("enabled", True) else None
        self.light_override = LightOverride(light_cfg.get("override"))
        self.rig = SensorRig(self.sim, cfg)

        self.lane_source = cfg["lane_detection"]["source"]
        if self.lane_source == "vision" and not cfg["sensors"]["camera"]["enabled"]:
            raise ValueError("lane_detection.source=vision needs sensors.camera.enabled=true")
        self.vision = VisionLaneDetector(cfg["lane_detection"], cfg["sensors"]["camera"]) \
            if cfg["sensors"]["camera"]["enabled"] else None
        self.bridge = MapLaneBridge(cfg["lane_detection"].get("map_bridge") or {})
        self.handover = JunctionHandover(cfg["lane_detection"].get("junction_handover") or {})
        self.lane_cut_x = None              # vehicle-frame x where last frame's obstacle starts
        self.obs_det = LidarObstacleDetector(cfg["obstacle_detection"], self.bumper_x)
        self.lead_tracker = LeadTracker(cfg.get("following") or {})
        self.fsm = BehaviourStateMachine(cfg["safety"], cfg["control"]["speed"], cfg["avoidance"],
                                         cfg.get("following"), light_cfg)
        self.lc_exec = LaneChangeExecutor(self.route, self.fsm.safety) \
            if self.route is not None and self.route.changes else None
        self.lat = LateralController(cfg["control"]["lateral"], self.sim.max_wheel_angle_deg())
        self.speed_planner = SpeedPlanner(cfg["control"]["speed"], cfg["control"]["longitudinal"])
        self.lon = LongitudinalController(cfg["control"]["longitudinal"])
        self.logger = RunLogger(cfg, self.run_name)
        self.display = bool(cfg["display"]["enabled"])

        self._check_sensor_range()
        self.distance = 0.0
        self.start_xy = None
        self.prev_yaw_deg = None
        self.lap_done = False
        self.prev_state = DriveState.FOLLOW_LANE
        self.steer = 0.0
        self.source_m = {}                  # metres driven per lane source (vision / route / map ...)
        self.stats = {"collisions": 0, "lane_invasions": 0, "sq_err": 0.0, "n_err": 0, "max_err": 0.0,
                      "first_detection_m": None, "stop_gap_m": None, "stop_detected_m": None, "ticks": 0,
                      "min_lead_gap_m": float("inf"), "light_stops": 0, "light_stop_gap_m": None,
                      "follow_time_s": 0.0, "max_speed_mps": 0.0, "planned_lane_crossings": 0}
        self.route_done = False
        self._handover_reset_ticks = 0
        self._light_standing = False
        self._last_light = TrafficLightInfo.none()
        self._lc_clear = False             # target lane of a pending lane change is free (last tick)
        self._lc_status, self._lc_cap = "", None
        self._signal_junction = False      # no route: inside / approaching a junction with a traffic light
        return self

    def _check_sensor_range(self):
        cruise = kmh(self.cfg["control"]["speed"]["cruise_kmh"])
        need = self.fsm.safety.brake_trigger_distance(cruise)
        have = min(self.cfg["sensors"]["lidar"]["range_m"], self.cfg["obstacle_detection"]["max_range_m"])
        log.info("braking starts %.1f m before an obstacle at %.0f km/h; detection range %.0f m",
                 need, cruise * 3.6, have)
        if have < need + 5:
            log.warning("detection range is too short for the cruise speed - lower cruise_kmh or raise range")

    # ------------------------------------------------------------------- step
    def step(self) -> dict:
        from lanebot.sim.obstacles import gap_to_obstacles
        cfg, dt = self.cfg, self.dt
        frame = self.rig.tick()
        vs = frame.vehicle
        ego_tf = self.sim.ego.get_transform()
        if self.start_xy is None:
            self.start_xy = (vs.x, vs.y)
        self.distance += max(vs.speed_mps, 0.0) * dt
        motion = None                       # odometry since the last frame: metres driven, yaw change
        if self.prev_yaw_deg is not None:
            motion = (vs.speed_mps * dt, math.radians((vs.yaw_deg - self.prev_yaw_deg + 180) % 360 - 180))
        self.prev_yaw_deg = vs.yaw_deg

        # ---- route lane changes: start when the target lane was clear last tick, else wait in lane
        if self.lc_exec is not None:
            loc = ego_tf.location
            s_now = float(self.route.s[self.route.localize(loc.x, loc.y)])
            self._lc_status, self._lc_cap = self.lc_exec.update(s_now, self._lc_clear, dt)

        # ---- perception
        travelled = max(vs.speed_mps, 0.0) * dt
        gt = self.route_ref.estimate(ego_tf, vs.speed_mps) if self.route_ref else self.map_ref.estimate(ego_tf)
        if self.route is not None:
            in_junction_zone = (self.route.junction_within(self.handover.after_m, self.handover.before_m)
                                or self._lc_status == "active")      # the camera cannot plan a lane change
        elif self.lane_source == "vision" and self.handover.enabled:
            # Without a route only signalised junctions: there the car may stand on the stop line, and the
            # camera then starts from scratch looking at the junction. Through other junctions (highway
            # ramps) the tracked lines carry the car fine, and a detector reset there does more harm.
            near = self.map_ref.junction_within(ego_tf.location, self.handover.after_m, self.handover.before_m)
            ll = self._last_light
            if near and ll.present and ll.distance_m <= self.handover.before_m:
                self._signal_junction = True
            elif not near:
                self._signal_junction = False
            in_junction_zone = near and self._signal_junction
        else:
            in_junction_zone = False
        if self.lane_source == "map":
            lane = gt
        else:
            lane = self.vision.process(frame.image_bgr, want_debug=self.display, max_x_m=self.lane_cut_x,
                                       motion=motion)
            if self.handover.enabled:     # junctions: no paint, steer on the route (or the map's straightest lane)
                lane = self.handover.select(lane, gt, in_junction_zone, travelled,
                                            cross_check=self.route_ref is not None)
                if self.handover.just_left_zone:
                    self.vision.reset()         # the lines it tracked before the junction are gone
                elif self.handover.need_reset and self._handover_reset_ticks <= 0:
                    self.vision.reset()         # locked onto the wrong lines: search again
                    self._handover_reset_ticks = 10
                self._handover_reset_ticks -= 1
            lane = self.bridge.select(lane, gt, travelled)
        light = self.lights.update(ego_tf, self.route) if self.lights else TrafficLightInfo.none()
        self._last_light = light
        if self.lights:
            self.light_override.update(self.lights, light, dt)

        avoiding = self.fsm.state == DriveState.AVOIDING
        corridor_lane = self.map_ref.estimate(ego_tf, use_locked=True) if avoiding else lane
        obstacle = self.lead_tracker.update(self.obs_det.detect(frame.lidar_xyz, corridor_lane), vs.speed_mps, dt)
        self.lane_cut_x = (self.bumper_x + obstacle.distance_m - cfg["lane_detection"]["obstacle_cut_margin_m"]
                           if obstacle.detected else None)

        if self.lc_exec is not None and self._lc_status == "wait":
            self._lc_clear = self._target_lane_clear(frame, lane, ego_tf)

        left_free, obstacle_left = False, None
        if cfg["avoidance"]["enabled"] and self.fsm.state in (DriveState.STOPPED, DriveState.AVOIDING):
            obstacle_left = self.obs_det.detect(frame.lidar_xyz, corridor_lane,
                                                lateral_shift_m=-corridor_lane.lane_width_m)
            left_free = (not obstacle_left.detected) and self.map_ref.left_lane_available(ego_tf.location)

        # ---- planning
        plan = self.fsm.update(lane, obstacle, vs.speed_mps, dt, left_free, obstacle_left, light)
        if plan.state == DriveState.AVOIDING and self.prev_state != DriveState.AVOIDING:
            self.map_ref.lock_current_lane(ego_tf.location)
        if self.prev_state == DriveState.AVOIDING and plan.state != DriveState.AVOIDING:
            self.map_ref.unlock()
            if self.vision is not None:
                self.vision.reset()
        self.prev_state = plan.state

        control_lane = self.map_ref.estimate(ego_tf, use_locked=True) if plan.use_map_lane else lane
        curv = 0.0
        if control_lane.valid:
            curv = abs(control_lane.curvature_1pm)
            if gt.valid and gt.curvature_ahead_1pm is not None:      # route: slow down before a turn
                curv = max(curv, gt.curvature_ahead_1pm)
        cap = plan.speed_cap_mps if self._lc_cap is None else min(plan.speed_cap_mps, self._lc_cap)
        target_speed = self.speed_planner.update(cap, curv, dt, vs.speed_mps)

        # ---- control
        steer = self.lat.update(control_lane, plan.target_offset_m, vs.speed_mps, dt,
                                plan.target_slope, plan.target_curvature)
        throttle, brake = self.lon.update(target_speed, vs.speed_mps, dt, plan.emergency_brake,
                                          cfg["safety"]["stopped_speed_mps"])
        self.sim.apply_control(throttle, steer, brake)
        self.steer = steer
        if cfg["vehicle"].get("spectator_follow", True):
            self.sim.follow_with_spectator()
        self.scripted.update(dt, ego_tf, self.bumper_x)      # scripted lead car / pedestrian: next pose

        # ---- bookkeeping
        gap = gap_to_obstacles(self.sim.ego, self.obstacles) if self.obstacles else float("inf")
        others = self.scripted.actors() + (self.traffic.actors() if self.traffic else [])
        lead_gap = min(gap, gap_to_obstacles(self.sim.ego, others, max_lateral_m=1.5)) if others else gap
        self._update_stats(frame, gt, lane, obstacle, plan, gap, vs, light, lead_gap)
        if self.route is not None and self.route.remaining_m() < 3.0 and not self.route_done:
            self.route_done = True
            log.info("end of the route after %.0f m", self.distance)
        row = {
            "t": vs.timestamp, "frame": frame.frame, "state": plan.state.value,
            "speed_mps": vs.speed_mps, "target_speed_mps": target_speed, "speed_cap_mps": plan.speed_cap_mps,
            "lane_valid": int(lane.valid), "lane_conf": lane.confidence, "lane_source": lane.source,
            "offset_m": lane.offset_m, "heading_deg": math.degrees(lane.heading_err_rad),
            "curvature": lane.curvature_1pm,
            "gt_offset_m": gt.offset_m if gt.valid else "", "gt_heading_deg": math.degrees(gt.heading_err_rad) if gt.valid else "",
            "lane_error_m": (lane.offset_m - gt.offset_m) if (lane.valid and gt.valid) else "",
            "target_offset_m": plan.target_offset_m,
            "obstacle": int(obstacle.detected), "obstacle_dist_m": obstacle.distance_m,
            "obstacle_raw": int(obstacle.raw_detected), "obstacle_points": obstacle.num_points, "gt_gap_m": gap,
            "throttle": throttle, "steer": steer, "brake": brake, "emergency": int(plan.emergency_brake),
            "collisions": frame.collisions, "lane_invasions": frame.lane_invasions,
            "x": vs.x, "y": vs.y, "yaw_deg": vs.yaw_deg, "distance_m": self.distance,
            "lead_speed_mps": "" if obstacle.speed_mps is None else obstacle.speed_mps,
            "light_state": light.state if light.present else "", "light_dist_m": light.distance_m if light.present else "",
            "route_s_m": self.route.progress_m() if self.route is not None else "",
            "in_junction": int(in_junction_zone), "true_lead_gap_m": lead_gap, "lane_change": self._lc_status,
        }
        self.logger.log(row)
        self.last = {"frame": frame, "gt": gt, "lane": lane, "obstacle": obstacle, "plan": plan, "gap": gap,
                     "light": light}
        if self.display:
            self._show(frame, lane, obstacle, plan, vs, gt, light)
        return row

    def _target_lane_clear(self, frame, lane, ego_tf) -> bool:
        """Is the neighbouring lane of a pending lane change free? Ahead: the LiDAR in the shifted corridor.
        Beside and behind (the front LiDAR does not see there): the simulator's actor positions, standing in
        for a blind-spot radar."""
        from lanebot.sim.map_lane import world_to_vehicle
        c = self.lc_exec.current
        if c is None:
            return False
        lat = float(self.route.lat[min(max(self.route.idx, c.i0), c.i_end)])
        shift = -round(lat * 2.0) / 2.0               # target lane centre, vehicle frame (+ = right)
        ahead = self.obs_det.detect(frame.lidar_xyz, lane, lateral_shift_m=shift)
        if ahead.detected and ahead.distance_m < float(self.cfg["route"].get("lane_change_clear_ahead_m", 25.0)):
            return False
        others = self.scripted.actors() + (self.traffic.actors() if self.traffic else [])
        loc, yaw = ego_tf.location, ego_tf.rotation.yaw
        behind = float(self.cfg["route"].get("lane_change_clear_behind_m", 20.0))
        for a in others:
            al = a.get_location()
            x, y = world_to_vehicle(al.x, al.y, loc.x, loc.y, yaw)
            if -behind <= float(x) <= self.bumper_x + 8.0 and abs(float(y) - shift) < 2.0:
                return False
        return True

    def _update_stats(self, frame, gt, lane, obstacle, plan, gap, vs, light=None, lead_gap=float("inf")):
        s = self.stats
        s["ticks"] += 1
        s["max_speed_mps"] = max(s["max_speed_mps"], vs.speed_mps)
        self.source_m[lane.source] = self.source_m.get(lane.source, 0.0) + max(vs.speed_mps, 0.0) * self.dt
        s["min_lead_gap_m"] = min(s["min_lead_gap_m"], lead_gap)
        if plan.state == DriveState.FOLLOW_VEHICLE:
            s["follow_time_s"] += self.dt
        standing = plan.state == DriveState.STOP_AT_LIGHT and vs.speed_mps <= self.cfg["safety"]["stopped_speed_mps"]
        if standing and not self._light_standing:
            s["light_stops"] += 1
            if s["light_stop_gap_m"] is None and light is not None and light.present:
                s["light_stop_gap_m"] = round(light.distance_m, 2)
            log.info("standing at a %s light, %.1f m before the stop line",
                     light.state if light is not None else "?", light.distance_m if light is not None else -1)
        self._light_standing = standing
        s["collisions"] += frame.collisions
        if self._lc_status == "active":
            s["planned_lane_crossings"] += frame.lane_invasions     # crossing the line is the plan here
        else:
            s["lane_invasions"] += frame.lane_invasions
        wp = gt.debug.get("waypoint") if gt.valid else None
        # lane error is not defined inside junctions: the nearest map lane there can be any branch
        if wp is not None and not wp.is_junction and plan.state != DriveState.AVOIDING:
            e = self.map_ref.true_offset(self.sim.ego.get_transform().location, wp)
            if self.route is not None:          # lane-change sections: error from the planned path
                e -= float(self.route.offset[self.route.idx])
            e = abs(e)
            s["sq_err"] += e * e
            s["n_err"] += 1
            s["max_err"] = max(s["max_err"], e)
        if obstacle.detected and s["first_detection_m"] is None and math.isfinite(gap):
            s["first_detection_m"] = round(gap, 2)
        if plan.state == DriveState.STOPPED and s["stop_gap_m"] is None:
            s["stop_gap_m"] = round(gap, 2) if math.isfinite(gap) else None
            s["stop_detected_m"] = round(obstacle.distance_m, 2) if obstacle.detected else None
        if (not self.lap_done and self.distance > self.cfg["run"]["min_lap_m"]
                and math.hypot(vs.x - self.start_xy[0], vs.y - self.start_xy[1]) < 8.0):
            self.lap_done = True
            log.info("lap completed after %.0f m", self.distance)

    def _show(self, frame, lane, obstacle, plan, vs, gt, light=None):
        import cv2
        from lanebot.utils.debug_view import draw_overlay
        if frame.image_bgr is None:
            return
        try:
            img = draw_overlay(frame.image_bgr, lane, self.vision, obstacle, plan, vs.speed_mps, self.steer, gt,
                               light)
            s = self.cfg["display"]["scale"]
            if s != 1.0:
                img = cv2.resize(img, None, fx=s, fy=s)
            cv2.imshow("LaneBot", img)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                raise KeyboardInterrupt
        except cv2.error:
            log.warning("no display available - turning the debug window off")
            self.display = False

    # -------------------------------------------------------------------- run
    def run(self, max_time_s: Optional[float] = None, stop_after_lap: Optional[bool] = None) -> dict:
        max_time = max_time_s if max_time_s is not None else self.cfg["run"]["max_time_s"]
        lap_stop = self.cfg["run"]["stop_after_lap"] if stop_after_lap is None else stop_after_lap
        n_ticks = int(max_time / self.dt)
        try:
            for _ in range(n_ticks):
                self.step()
                if lap_stop and self.lap_done:
                    break
                if self.route_done and self.cfg.get("run", {}).get("stop_at_route_end", True):
                    break
        except KeyboardInterrupt:
            log.info("stopped by user")
        return self.summary()

    def summary(self) -> dict:
        s = self.stats
        return {
            "ticks": s["ticks"], "time_s": round(s["ticks"] * self.dt, 2),
            "distance_m": round(self.distance, 1), "final_state": self.fsm.state.value,
            "collisions": s["collisions"], "lane_invasions": s["lane_invasions"],
            "rms_lane_error_m": round(math.sqrt(s["sq_err"] / s["n_err"]), 3) if s["n_err"] else None,
            "max_lane_error_m": round(s["max_err"], 3),
            "first_detection_gap_m": s["first_detection_m"], "stop_gap_m": s["stop_gap_m"],
            "stop_detected_distance_m": s["stop_detected_m"], "lap_completed": self.lap_done,
            "route_length_m": round(self.route.length, 1) if self.route is not None else None,
            "route_completed": self.route_done,
            "route_turns": [d[1] for d in self.route.decisions] if self.route is not None else [],
            "route_seed": self.route.seed if self.route is not None else None,
            "lane_changes_planned": len(self.route.changes) if self.route is not None else 0,
            "lane_changes_done": self.lc_exec.started if self.lc_exec is not None else 0,
            "lane_change_wait_s": round(self.lc_exec.waited_s, 1) if self.lc_exec is not None else 0.0,
            "min_lead_gap_m": round(s["min_lead_gap_m"], 2) if math.isfinite(s["min_lead_gap_m"]) else None,
            "follow_time_s": round(s["follow_time_s"], 2),
            "light_stops": s["light_stops"], "light_stop_gap_m": s["light_stop_gap_m"],
            "red_light_violations": self.lights.violations if self.lights else 0,
            "light_crossings": [list(c) for c in self.lights.crossings] if self.lights else [],
            "max_speed_kmh": round(s["max_speed_mps"] * 3.6, 1),
            "lane_source_share": {k: round(v / max(self.distance, 1e-6), 3) for k, v in sorted(self.source_m.items())},
            "collision_with": list(getattr(self.rig, "collision_log", [])) if getattr(self, "rig", None) else [],
            "traffic": {"cars": len(self.traffic.vehicle_ids), "pedestrians": len(self.traffic.walker_ids)}
            if self.traffic else None,
            "transitions": [list(t) for t in self.fsm.transitions],
            "log_dir": str(self.logger.dir) if self.logger.dir else None,
        }

    def close(self):
        try:
            if getattr(self, "logger", None) is not None:
                self.logger.write_transitions(self.fsm.transitions)
                self.logger.write_summary(self.summary())
                self.logger.close()
        finally:
            if self.light_override is not None:
                self.light_override.release()
            if self.traffic is not None:
                self.traffic.destroy()
            if self.sim is not None:
                self.sim.cleanup()
            if getattr(self, "display", False):
                try:
                    import cv2
                    cv2.destroyAllWindows()
                except Exception:
                    pass

    def __enter__(self):
        try:
            return self.setup()
        except BaseException:
            self.close()                    # destroy anything already spawned
            raise

    def __exit__(self, *exc):
        self.close()
        return False
