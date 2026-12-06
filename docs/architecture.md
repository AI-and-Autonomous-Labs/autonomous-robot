# Architecture (SCRUM-38)

## Data flow per tick (20 Hz, CARLA synchronous mode)

```mermaid
flowchart LR
    subgraph CARLA["sim/ (only code that imports carla)"]
        W[CarlaWorld<br/>world.py] --> R[SensorRig<br/>sensors.py]
        M[MapLaneReference<br/>map_lane.py]
        RT[Route / RouteLaneReference<br/>route.py]
        TL[TrafficLightMonitor<br/>traffic_lights.py]
        O[ObstacleSpawner<br/>obstacles.py]
        TR[TrafficSpawner + ScriptedActors<br/>traffic.py, scripted.py]
    end
    R -- "SensorFrame<br/>image, LiDAR (vehicle frame), speed" --> LD[VisionLaneDetector<br/>perception/lane_detector.py]
    R -- SensorFrame --> OD[LidarObstacleDetector<br/>perception/obstacle_detector.py]
    LD -- LaneEstimate --> OD
    RT -- "LaneEstimate (route; in junctions)" --> SM
    OD -- ObstacleInfo --> LT[LeadTracker<br/>planning/following.py]
    LT -- "ObstacleInfo + speed" --> SM
    TL -- TrafficLightInfo --> SM
    M -- "LaneEstimate (ground truth / avoidance)" --> SM
    LD -- LaneEstimate --> SM[BehaviourStateMachine<br/>planning/state_machine.py]
    OD -- ObstacleInfo --> SM
    SM -- PlannerOutput --> SP[SpeedPlanner<br/>control/longitudinal.py]
    SM -- PlannerOutput --> LAT[LateralController<br/>control/lateral.py]
    SP -- target speed --> LON[LongitudinalController]
    LAT -- steer --> W
    LON -- throttle / brake --> W
    SM --> LOG[RunLogger<br/>utils/run_logger.py]
```

`lanebot/app.py` (`LaneBotApp.step`) runs exactly this chain once per tick.

## Interfaces (`lanebot/interfaces.py`)

| Type | Produced by | Consumed by | Key fields |
|---|---|---|---|
| `SensorFrame` | `SensorRig.tick()` | detectors, app | `image_bgr` (HxWx3), `lidar_xyz` (Nx3, vehicle frame), `vehicle.speed_mps`, `collisions` |
| `LaneEstimate` | `VisionLaneDetector.process()` / `MapLaneReference.estimate()` | obstacle detector, state machine, controllers | `valid`, `offset_m`, `heading_err_rad`, `curvature_1pm`, `lane_width_m`, `confidence`, `coeffs` |
| `ObstacleInfo` | `LidarObstacleDetector.detect()` | state machine | `detected`, `distance_m` (bumper gap), `lateral_m`, `num_points` |
| `PlannerOutput` | `BehaviourStateMachine.update()` | speed planner, lateral controller | `state`, `speed_cap_mps`, `target_offset_m`, `target_slope`, `target_curvature`, `use_map_lane`, `emergency_brake` |
| `ControlCommand` | controllers | `CarlaWorld.apply_control()` | `throttle`, `steer`, `brake` |

**Frame and sign conventions** (same as CARLA): vehicle frame x forward, **y right**, z up.
`offset_m > 0` = car is right of the lane centre; `heading_err_rad > 0` = car points right of the lane;
`curvature_1pm > 0` = road bends right; `steer > 0` = steer right. The lane centre in the vehicle frame is
`y(x) = c0 + c1·x + c2·x²`, so offset = −c0, heading error = −atan(c1), curvature = 2·c2/(1+c1²)^1.5.

Because vision and map estimators both output a `LaneEstimate`, `lane_detection.source: map` swaps in
ground-truth lanes without touching anything else: the quickest way to tell a perception bug from a
control bug.

## State machine

```mermaid
stateDiagram-v2
    [*] --> FOLLOW_LANE
    FOLLOW_LANE --> FOLLOW_VEHICLE: moving vehicle within follow range
    FOLLOW_LANE --> STOP_AT_LIGHT: red / stoppable yellow light ahead
    FOLLOW_VEHICLE --> FOLLOW_LANE: lead gone for clear_time
    FOLLOW_VEHICLE --> STOPPED: lead stopped, we stand still
    FOLLOW_VEHICLE --> STOP_AT_LIGHT: stop line closer than the lead
    STOPPED --> FOLLOW_VEHICLE: vehicle ahead drives off
    BRAKING --> FOLLOW_VEHICLE: obstacle turns out to move
    STOP_AT_LIGHT --> FOLLOW_LANE: light green
    FOLLOW_LANE --> BRAKING: standing obstacle within brake trigger distance
    BRAKING --> STOPPED: speed below 0.15 m/s
    BRAKING --> FOLLOW_LANE: obstacle gone for clear_time
    STOPPED --> FOLLOW_LANE: path clear for resume_time
    STOPPED --> AVOIDING: avoidance on, waited, left lane free
    AVOIDING --> FOLLOW_LANE: manoeuvre complete
    AVOIDING --> BRAKING: left lane blocked
    FOLLOW_LANE --> SAFE_STOP: lane lost
    BRAKING --> SAFE_STOP: lane lost
    STOPPED --> SAFE_STOP: lane lost
    SAFE_STOP --> FOLLOW_LANE: lane found again
```

| State | Speed cap | Steering reference |
|---|---|---|
| FOLLOW_LANE | cruise, reduced by `approach_speed(d)` if an obstacle is seen | lane centre |
| FOLLOW_VEHICLE | `v_lead + k·(d − (4 m + 1.5 s·v))`, bounded so a stop still fits if the lead brakes hard | lane centre |
| STOP_AT_LIGHT | `approach_speed` to 1 m before the stop line | lane centre (route in junctions) |
| BRAKING | `approach_speed(d)`; full brake if d < emergency distance | lane centre |
| STOPPED | 0 (holding brake) | lane centre |
| AVOIDING | `avoidance.speed_kmh` | original lane centre (map) + offset profile |
| SAFE_STOP | 0 | last lane estimate, steering decays to straight |

In every state except STOPPED, SAFE_STOP and AVOIDING the speed cap is the minimum of all active
limits (cruise, obstacle or lead vehicle, stop line), so the state only labels the dominant reason.

## City driving

* **Route** (`sim/route.py`): planned from the spawn point through the road graph. About `lookahead_m`
  (100 m) before each junction the planner picks the turn (`route.turns`, then `route.then`) from what the car's
  lane and its same-direction neighbours offer (`then: turn`, the city default: left or right at random, straight
  only where neither exists, preferring a turn not yet taken at that junction so the route does not circle a
  block; a lane that only goes straight on counts its neighbour's junction as a decision point; `route.seed:
  null` gives a new route every run). If the turn needs the neighbour lane, the route gets a
  lane-change section on that lane (a 20 m change, done 10 m before the junction, only where the markings allow
  it). `LaneChangeExecutor` starts the change when the target lane is clear (LiDAR ahead, simulator positions
  beside and behind); until then the car stays in its lane and, at the latest start point, waits. With `route.enabled` the ground-truth lane is the route lane, so
  `lane_detection.source: map` steers through junction turns. With vision lanes, `JunctionHandover`
  (`planning/lane_bridge.py`) uses the route lane from 12 m before a junction until vision has the lane again
  after it and agrees with the route lane (0.35 m, 5°). Everywhere else on the route the camera is
  cross-checked against the map: lost, or off by more than 0.6 m or 5° for 3 frames, and the route lane takes over
  (the camera gets the lane back only where the route bends less than 0.02 1/m: in bends it lags)
  until they agree again. `summary.yaml` reports the share of the distance driven on each lane source.
  Without a route (e.g. Town04) the handover applies only at junctions with a traffic light, using the
  map's straightest lane: after stopping on the stop line the camera sees only the junction and must not
  steer on stray paint. Other junctions (highway ramps) are left to the camera, as before. The route lane gives offset/heading from a short polynomial fit and the steering feed-forward from
  the route's own curvature; the obstacle corridor follows the route points (`lateral_to_path`).
* **Lead vehicles** (`planning/following.py`): the LiDAR distance history gives the obstacle's speed
  (`v_ego + d(distance)/dt`). Faster than 1.5 m/s = a vehicle to follow, otherwise a standing obstacle as before.
* **Traffic lights** (`sim/traffic_lights.py`, `planning/traffic_light.py`): the stop lines of all lights are
  indexed by road/lane; the first one on the path ahead is the light that applies. Its state comes from the
  simulator (V2I-style), not from the camera. Red = stop 1 m before the line; yellow = stop only if a
  comfortable stop still fits (decided once); red-light violations are counted.
* **Traffic** (`sim/traffic.py`): NPC cars on the Traffic Manager (synchronous, seeded) and AI pedestrians.
  `sim/scripted.py` moves a lead car or a crossing pedestrian kinematically for repeatable tests.

## Stopping distance (SCRUM-35)

`d_stop(v, a) = v·t_react + v²/(2a)`, t_react = 0.3 s

* brake trigger = `d_stop(v, 3.0 m/s²) + 3 m` (+1 m buffer in the state machine)
* emergency = `d_stop(v, 6.5 m/s²) + 1 m` -> full brake
* approach speed = the speed from which a 3 m/s² stop still ends 3 m before the obstacle

## Package layout

```
config/            default.yaml (all parameters), city.yaml (Town10HD city preset), scenarios.yaml (tests)
lanebot/
  interfaces.py    shared data types
  app.py           main loop
  sim/             CARLA: world, sensors, obstacles, map lane reference, route, traffic_lights,
                   traffic (Traffic Manager + pedestrians), scripted (lead car / crossing pedestrian)
  perception/      lane_detector, obstacle_detector, camera_geometry
  planning/        state_machine, safety, avoidance, following (ACC), traffic_light, lane_bridge
  control/         pid, lateral, longitudinal
  utils/           run_logger, debug_view
scripts/           command-line tools (one per ticket, see README)
tests/             unit tests + full loop against a fake CARLA
```
