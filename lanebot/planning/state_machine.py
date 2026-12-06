"""Behaviour state machine (SCRUM-38) with brake / stop / resume logic (SCRUM-36),
adaptive cruise behind moving vehicles and traffic lights (city driving).

    FOLLOW_LANE    --moving vehicle within follow range------> FOLLOW_VEHICLE
    FOLLOW_LANE    --standing obstacle within brake trigger--> BRAKING
    FOLLOW_LANE    --red (or stoppable yellow) light ahead---> STOP_AT_LIGHT
    FOLLOW_VEHICLE --lead gone for clear_time----------------> FOLLOW_LANE
    FOLLOW_VEHICLE --lead stopped and we stand still---------> STOPPED
    FOLLOW_VEHICLE --stop line closer than the lead----------> STOP_AT_LIGHT
    BRAKING        --speed ~ 0-------------------------------> STOPPED
    BRAKING        --the obstacle turns out to move----------> FOLLOW_VEHICLE
    BRAKING        --obstacle gone for clear_time------------> FOLLOW_LANE
    STOPPED        --path clear for resume_time--------------> FOLLOW_LANE
    STOPPED        --vehicle ahead drives off----------------> FOLLOW_VEHICLE
    STOPPED        --(avoidance on) waited, left lane free---> AVOIDING
    STOP_AT_LIGHT  --light green (no stop needed any more)---> FOLLOW_LANE
    AVOIDING       --manoeuvre finished----------------------> FOLLOW_LANE
    AVOIDING       --left lane blocked-----------------------> BRAKING
    any            --lane lost for lane_lost_time------------> SAFE_STOP
                     (not while braking/stopped/following an obstacle closer than
                      lane_occlusion_distance_m, which hides the markings itself,
                      nor while standing at a red light)
    SAFE_STOP      --lane back for lane_recover_time---------> FOLLOW_LANE

Whatever the state, the speed cap is the minimum of every active limit (cruise, the
obstacle or lead vehicle, the stop line), so a state only decides what is shown and
which transitions are possible, never whether a limit is ignored.

Pure Python: no CARLA calls, so it is unit-tested in tests/.
"""
from __future__ import annotations

from typing import Optional

from lanebot.control.longitudinal import kmh
from lanebot.interfaces import DriveState, LaneEstimate, ObstacleInfo, PlannerOutput, TrafficLightInfo
from lanebot.planning.avoidance import AvoidanceManeuver
from lanebot.planning.following import FollowingModel
from lanebot.planning.safety import SafetyModel
from lanebot.planning.traffic_light import TrafficLightPolicy


class BehaviourStateMachine:
    def __init__(self, safety_cfg: dict, speed_cfg: dict, avoid_cfg: dict,
                 follow_cfg: Optional[dict] = None, light_cfg: Optional[dict] = None):
        self.cfg = safety_cfg
        if avoid_cfg.get("enabled"):
            # stop further back so there is room to steer out around the obstacle
            safety_cfg = dict(safety_cfg, stop_margin_m=max(safety_cfg["stop_margin_m"], avoid_cfg["stop_gap_m"]))
        self.safety = SafetyModel(safety_cfg)
        self.cruise = kmh(speed_cfg["cruise_kmh"])
        self.avoid_cfg = avoid_cfg
        self.avoidance = AvoidanceManeuver(avoid_cfg)
        self.follow = FollowingModel(follow_cfg or {}, safety_cfg)
        self.lights = TrafficLightPolicy(light_cfg or {}, SafetyModel(safety_cfg))
        self.lead_moving = False
        self.stop_distance = float("inf")    # obstacle distance when we came to a stop
        self.light_stop = False
        self.light = TrafficLightInfo.none()
        self.state = DriveState.FOLLOW_LANE
        self.time_in_state = 0.0
        self.clear_timer = 0.0          # how long no obstacle has been seen
        self.lane_lost_timer = 0.0
        self.lane_ok_timer = 0.0
        self.last_obstacle_distance = float("inf")
        self.transitions = []           # (time, from, to, reason) for logs / tests
        self.t = 0.0

    # ----------------------------------------------------------------- update
    def update(self, lane: LaneEstimate, obstacle: ObstacleInfo, speed_mps: float, dt: float,
               left_lane_free: bool = False, obstacle_left: Optional[ObstacleInfo] = None,
               light: Optional[TrafficLightInfo] = None) -> PlannerOutput:
        self.t += dt
        self.time_in_state += dt
        s = self.safety

        # timers
        if obstacle.detected:
            self.clear_timer = 0.0
            self.last_obstacle_distance = obstacle.distance_m
        else:
            self.clear_timer += dt
        if lane.valid:
            self.lane_ok_timer += dt
            self.lane_lost_timer = 0.0
        else:
            self.lane_lost_timer += dt
            self.lane_ok_timer = 0.0

        st = self.state
        d = obstacle.distance_m
        self.lead_moving = moving = self.follow.is_moving(obstacle, self.lead_moving)
        self.light = light if light is not None else TrafficLightInfo.none()
        self.light_stop = light_stop = self.lights.must_stop(self.light, speed_mps)
        d_light = self.light.distance_m if light_stop else float("inf")
        standing = speed_mps <= self.cfg["stopped_speed_mps"]

        # A close obstacle hides the lane markings from the camera; while we are already
        # braking, stopped or following behind it, losing the lane is expected and must not
        # become SAFE_STOP. Neither is standing at a red light (the junction has no markings).
        occluded = (obstacle.detected and st in (DriveState.BRAKING, DriveState.STOPPED, DriveState.FOLLOW_VEHICLE)
                    and d <= self.cfg.get("lane_occlusion_distance_m", 0.0)) \
            or (st == DriveState.STOP_AT_LIGHT and light_stop and speed_mps < 0.5)

        # lane loss overrides everything except an active map-guided avoidance
        if st != DriveState.AVOIDING and st != DriveState.SAFE_STOP and not occluded \
                and self.lane_lost_timer >= self.cfg["lane_lost_time_s"]:
            self._go(DriveState.SAFE_STOP, "lane lost")
        elif st == DriveState.FOLLOW_LANE:
            if obstacle.detected and moving and d <= self.follow.engage_distance(speed_mps):
                self._go(DriveState.FOLLOW_VEHICLE, f"vehicle ahead at {d:.1f} m, {obstacle.speed_mps:.1f} m/s")
            # +1 m buffer: a car that crept up to the obstacle at low speed must still end in STOPPED
            elif obstacle.detected and not moving and d <= s.brake_trigger_distance(speed_mps) + 1.0:
                self._go(DriveState.BRAKING, f"obstacle at {d:.1f} m")
            elif light_stop and d_light <= self.lights.engage_distance(speed_mps):
                self._go(DriveState.STOP_AT_LIGHT, f"{self.light.state} light, stop line at {d_light:.1f} m")
        elif st == DriveState.FOLLOW_VEHICLE:
            if not obstacle.detected and self.clear_timer >= self.cfg["clear_time_s"]:
                self._go(DriveState.FOLLOW_LANE, "lead vehicle gone")
            elif obstacle.detected and not moving and standing:
                self._enter_stopped(d, f"stopped {d:.1f} m behind vehicle")
            elif light_stop and d_light < d and d_light <= self.lights.engage_distance(speed_mps):
                self._go(DriveState.STOP_AT_LIGHT, f"{self.light.state} light, stop line at {d_light:.1f} m")
        elif st == DriveState.BRAKING:
            if standing and obstacle.detected:
                self._enter_stopped(d, f"stopped {d:.1f} m before obstacle")
            elif obstacle.detected and moving:
                self._go(DriveState.FOLLOW_VEHICLE, f"obstacle moves at {obstacle.speed_mps:.1f} m/s")
            elif self.clear_timer >= self.cfg["clear_time_s"]:
                self._go(DriveState.FOLLOW_LANE, "obstacle gone")
        elif st == DriveState.STOPPED:
            if self.clear_timer >= self.cfg["resume_time_s"]:
                self._go(DriveState.FOLLOW_LANE, "path clear, resuming")
            elif obstacle.detected and moving and d > self.stop_distance + self.follow.drive_off_m:
                self._go(DriveState.FOLLOW_VEHICLE, "vehicle ahead drove off")
            elif (self.avoid_cfg.get("enabled") and left_lane_free and obstacle.detected and not moving
                  and not light_stop and self.time_in_state >= self.avoid_cfg["wait_before_s"]):
                self.avoidance.start(d, lane.lane_width_m if lane.valid else 3.5)
                self._go(DriveState.AVOIDING, "passing on the left")
        elif st == DriveState.STOP_AT_LIGHT:
            if not light_stop:
                why = "light green" if self.light.present and self.light.state == "Green" else "no stop needed"
                self._go(DriveState.FOLLOW_LANE, why)
        elif st == DriveState.AVOIDING:
            if obstacle_left is not None and obstacle_left.detected and \
                    obstacle_left.distance_m <= s.brake_trigger_distance(speed_mps) and self.avoidance.phase == "OUT":
                self.avoidance.stop()
                self._go(DriveState.BRAKING, "left lane blocked, aborting pass")
            elif self.avoidance.done:
                self.avoidance.stop()
                self._go(DriveState.FOLLOW_LANE, "pass complete")
        elif st == DriveState.SAFE_STOP:
            if self.lane_ok_timer >= self.cfg["lane_recover_time_s"]:
                self._go(DriveState.FOLLOW_LANE, "lane recovered")

        return self._output(obstacle, speed_mps, dt)

    # ----------------------------------------------------------------- output
    def _output(self, obstacle: ObstacleInfo, speed: float, dt: float) -> PlannerOutput:
        s = self.safety
        st = self.state
        d = obstacle.distance_m if obstacle.detected else float("inf")

        if st == DriveState.STOPPED:
            return PlannerOutput(st, 0.0, reason="holding")
        if st == DriveState.SAFE_STOP:
            return PlannerOutput(st, 0.0, reason="lane lost")
        if st == DriveState.AVOIDING:
            offset = self.avoidance.update(speed * dt)
            slope, curv = self.avoidance.derivatives(self.avoidance.s)
            return PlannerOutput(st, kmh(self.avoid_cfg["speed_kmh"]), target_offset_m=offset,
                                 target_slope=slope, target_curvature=curv,
                                 use_map_lane=True, reason=self.avoidance.phase)

        cap, reason = self.cruise, "cruise"
        emergency = False
        if obstacle.detected:
            if self.lead_moving:
                cap_o = self.follow.speed_cap(d, obstacle.speed_mps, speed, self.cruise)
            else:
                cap_o = s.approach_speed(d)
            if cap_o < cap:
                cap, reason = cap_o, "following" if self.lead_moving else "obstacle"
            # full brake only while actually closing in (a lead driving away is no emergency)
            closing = obstacle.speed_mps is None or obstacle.speed_mps < speed - 0.5
            emergency = closing and d <= s.emergency_distance(speed)
        elif st == DriveState.BRAKING:
            cap, reason = 0.0, "braking"              # obstacle flickered out: keep braking until clear_time
        if self.light_stop:
            cap_l = self.lights.speed_cap(self.light)
            if cap_l < cap:
                cap, reason = cap_l, f"{self.light.state.lower()} light"
        return PlannerOutput(st, cap, emergency_brake=emergency, reason=reason)

    def _enter_stopped(self, d: float, reason: str):
        self.stop_distance = d
        self._go(DriveState.STOPPED, reason)

    def _go(self, new: DriveState, reason: str):
        if new != self.state:
            self.transitions.append((round(self.t, 2), self.state.value, new.value, reason))
            self.state = new
            self.time_in_state = 0.0
