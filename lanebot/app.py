"""Main control loop (SCRUM-39): lane following + obstacle stop as one behaviour.

Per simulation tick (20 Hz, synchronous):

    sensors  -> SensorFrame (camera image, LiDAR in vehicle frame, speed)
    lane     -> LaneEstimate          (vision, or the CARLA map)
    obstacle -> ObstacleInfo          (LiDAR in the lane corridor)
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
from lanebot.interfaces import DriveState, LaneEstimate, ObstacleInfo
from lanebot.perception.lane_detector import VisionLaneDetector
from lanebot.perception.obstacle_detector import LidarObstacleDetector
from lanebot.planning.state_machine import BehaviourStateMachine
from lanebot.utils.run_logger import RunLogger

log = logging.getLogger(__name__)


class LaneBotApp:
    def __init__(self, cfg: dict, run_name: Optional[str] = None):
        self.cfg = cfg
        self.run_name = run_name
        self.sim = None
        self.dt = float(cfg["carla"]["fixed_delta_s"])

    # ------------------------------------------------------------------ setup
    def setup(self):
        from lanebot.sim.map_lane import MapLaneReference
        from lanebot.sim.obstacles import ObstacleSpawner
        from lanebot.sim.sensors import SensorRig
        from lanebot.sim.world import CarlaWorld

        cfg = self.cfg
        self.sim = CarlaWorld(cfg).connect()
        self.sim.spawn_ego()
        self.rig = SensorRig(self.sim, cfg)
        self.obstacles = ObstacleSpawner(self.sim).spawn_all(cfg.get("obstacles") or [])
        self.map_ref = MapLaneReference(self.sim.map)

        self.lane_source = cfg["lane_detection"]["source"]
        if self.lane_source == "vision" and not cfg["sensors"]["camera"]["enabled"]:
            raise ValueError("lane_detection.source=vision needs sensors.camera.enabled=true")
        self.vision = VisionLaneDetector(cfg["lane_detection"], cfg["sensors"]["camera"]) \
            if cfg["sensors"]["camera"]["enabled"] else None
        self.obs_det = LidarObstacleDetector(cfg["obstacle_detection"], self.sim.front_bumper_x())
        self.fsm = BehaviourStateMachine(cfg["safety"], cfg["control"]["speed"], cfg["avoidance"])
        self.lat = LateralController(cfg["control"]["lateral"], self.sim.max_wheel_angle_deg())
        self.speed_planner = SpeedPlanner(cfg["control"]["speed"], cfg["control"]["longitudinal"])
        self.lon = LongitudinalController(cfg["control"]["longitudinal"])
        self.logger = RunLogger(cfg, self.run_name)
        self.display = bool(cfg["display"]["enabled"])

        self._check_sensor_range()
        self.distance = 0.0
        self.start_xy = None
        self.lap_done = False
        self.prev_state = DriveState.FOLLOW_LANE
        self.steer = 0.0
        self.stats = {"collisions": 0, "lane_invasions": 0, "sq_err": 0.0, "n_err": 0, "max_err": 0.0,
                      "first_detection_m": None, "stop_gap_m": None, "stop_detected_m": None, "ticks": 0}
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

        # ---- perception
        gt = self.map_ref.estimate(ego_tf)
        if self.lane_source == "map":
            lane = gt
        else:
            lane = self.vision.process(frame.image_bgr, want_debug=self.display)

        avoiding = self.fsm.state == DriveState.AVOIDING
        corridor_lane = self.map_ref.estimate(ego_tf, use_locked=True) if avoiding else lane
        obstacle = self.obs_det.detect(frame.lidar_xyz, corridor_lane)

        left_free, obstacle_left = False, None
        if cfg["avoidance"]["enabled"] and self.fsm.state in (DriveState.STOPPED, DriveState.AVOIDING):
            obstacle_left = self.obs_det.detect(frame.lidar_xyz, corridor_lane,
                                                lateral_shift_m=-corridor_lane.lane_width_m)
            left_free = (not obstacle_left.detected) and self.map_ref.left_lane_available(ego_tf.location)

        # ---- planning
        plan = self.fsm.update(lane, obstacle, vs.speed_mps, dt, left_free, obstacle_left)
        if plan.state == DriveState.AVOIDING and self.prev_state != DriveState.AVOIDING:
            self.map_ref.lock_current_lane(ego_tf.location)
        if self.prev_state == DriveState.AVOIDING and plan.state != DriveState.AVOIDING:
            self.map_ref.unlock()
            if self.vision is not None:
                self.vision.reset()
        self.prev_state = plan.state

        control_lane = self.map_ref.estimate(ego_tf, use_locked=True) if plan.use_map_lane else lane
        target_speed = self.speed_planner.update(plan.speed_cap_mps,
                                                 control_lane.curvature_1pm if control_lane.valid else 0.0,
                                                 dt, vs.speed_mps)

        # ---- control
        steer = self.lat.update(control_lane, plan.target_offset_m, vs.speed_mps, dt,
                                plan.target_slope, plan.target_curvature)
        throttle, brake = self.lon.update(target_speed, vs.speed_mps, dt, plan.emergency_brake,
                                          cfg["safety"]["stopped_speed_mps"])
        self.sim.apply_control(throttle, steer, brake)
        self.steer = steer
        if cfg["vehicle"].get("spectator_follow", True):
            self.sim.follow_with_spectator()

        # ---- bookkeeping
        gap = gap_to_obstacles(self.sim.ego, self.obstacles) if self.obstacles else float("inf")
        self._update_stats(frame, gt, lane, obstacle, plan, gap, vs)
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
        }
        self.logger.log(row)
        self.last = {"frame": frame, "gt": gt, "lane": lane, "obstacle": obstacle, "plan": plan, "gap": gap}
        if self.display:
            self._show(frame, lane, obstacle, plan, vs, gt)
        return row

    def _update_stats(self, frame, gt, lane, obstacle, plan, gap, vs):
        s = self.stats
        s["ticks"] += 1
        s["collisions"] += frame.collisions
        s["lane_invasions"] += frame.lane_invasions
        if gt.valid and plan.state != DriveState.AVOIDING:
            e = abs(gt.offset_m)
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

    def _show(self, frame, lane, obstacle, plan, vs, gt):
        import cv2
        from lanebot.utils.debug_view import draw_overlay
        if frame.image_bgr is None:
            return
        try:
            img = draw_overlay(frame.image_bgr, lane, self.vision, obstacle, plan, vs.speed_mps, self.steer, gt)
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
