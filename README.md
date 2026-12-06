# LaneBot: lane following and obstacle handling in CARLA

A simulated car in CARLA that **follows its lane** (camera) and **stops for obstacles** in the lane (LiDAR),
then drives on once the path is clear. As a stretch goal it can **pass the obstacle** in the left lane and
return. It also drives **in a city with traffic**: a planned route through junctions, stops at red lights,
follows the car ahead at a time gap, and waits for pedestrians, among NPC cars on CARLA's Traffic Manager
(see [City driving](#city-driving)). Built for the *design future* project at SRH Berlin (Jira project SCRUM,
*AI and Autonomous Lab*).

## Setup (SCRUM-21)

Runs on **CARLA 1.0** (Unreal Engine 5.8). Older 0.9.13+ servers still work: renamed maps and blueprints
are mapped automatically, and the 1.0-only camera options are skipped.

1. Install **CARLA 1.0** plus the **AdditionalMaps** content pack (Town04 is not in the base package):
   ```powershell
   # package: https://downloads.carlasim.com/Windows/CARLA_1.0.zip  (13.9 GB, extract anywhere)
   # maps:    https://downloads.carlasim.com/Windows/AdditionalMaps_1.0.tar.gz  (6.8 GB)
   python <CARLA>\Tools\carla_pack.py install AdditionalMaps_1.0.tar.gz --server <CARLA>
   ```
2. Python environment (CARLA 1.0 ships wheels for Python 3.10-3.15; numpy 2 is fine):
   ```powershell
   py -3.12 -m venv .venv; .venv\Scripts\activate
   pip install <CARLA>\PythonAPI\carla\dist\carla-1.0-cp312-cp312-win_amd64.whl   # must match the server
   pip install -r requirements.txt
   ```
3. Start the server **on the NVIDIA GPU** (laptops with hybrid graphics, see below):
   ```powershell
   scripts\start_carla.bat                 # headless, Medium quality, port 2000
   scripts\start_carla.bat -Window         # with a 1280x720 spectator window
   scripts\start_carla.bat -Stop
   ```
   Set `$env:CARLA_ROOT` (or `-CarlaRoot`) if CARLA is not in `%USERPROFILE%\carla-downloads\CARLA_1.0\...`.
4. Check everything works:
   ```bash
   python -m unittest discover tests          # no CARLA needed: unit tests + full loop on a fake world
   python scripts/manual_drive.py             # needs CARLA running: car drives a short scripted sequence
   python scripts/check_sensors.py            # camera + LiDAR stream check, saves samples to runs/
   ```

## Run

```bash
python scripts/run.py                                # Town04, vision lanes, parked car 70 m ahead
python scripts/run.py --lane-source map              # ground-truth lanes (debug control without perception)
python scripts/run.py --no-obstacles --lap --time 900    # one lap of lane keeping
python scripts/run.py --avoid                        # stretch: pass the parked car on the left
python scripts/run.py --set control.speed.cruise_kmh=40 --set control.lateral.kp=0.3
python scripts/plot_run.py runs/<run-folder>         # plots + lane-keeping statistics
python scripts/run_scenarios.py                      # all test scenarios with pass/fail
python scripts/run.py --config config/city.yaml      # city: Town10HD, 30 cars, 20 pedestrians, traffic lights
```

The debug window shows the detected lane, the lane centre, the obstacle distance, the state and the BEV
threshold mask; press `q` to stop. Every run writes `runs/<time>/` with `log.csv`, `transitions.csv`,
`summary.yaml` and the exact `config.yaml` used.

## GPU and performance (laptop RTX 4060, 8 GB VRAM)

`scripts/start_carla.ps1` keeps CARLA off the integrated GPU in three ways. It sets the Windows per-app GPU
preference to *High performance* for `CarlaUnreal.exe` and the real renderer
`CarlaUnreal\Binaries\Win64\CarlaUnreal-Win64-Shipping.exe`. It starts with `-dx12 -graphicsadapter=-1`
(prefer the discrete GPU). After start-up it checks that the server is in `nvidia-smi` and holds its VRAM on
the NVIDIA adapter; if not, it stops the server with an error. On the development laptop, adapter 0 is the
RTX 4060 and adapter 1 the Radeon 780M (`-GraphicsAdapter 0` pins it explicitly).

Measured on Town04_Opt with the LaneBot rig (800x600 camera + 32-channel LiDAR, 20 Hz synchronous):

| Quality | Sim ticks/s | VRAM in use (incl. ~1 GB desktop) |
|---|---|---|
| `Low` | ~51 | ~5.4 GB (7.5 GB peak while switching maps) |
| `Medium` (default) | ~47 | ~6.5 GB |

`High`/`Epic` turn on Lumen and do not fit well in 8 GB next to the desktop. The tier changes shading only,
not what is in the world. Tips: keep the laptop **plugged in** (on battery the GPU is power-capped); close
GPU-heavy apps (LM Studio models, games) before starting; run off-screen (the LaneBot window already shows the
camera); use `-Quality Low` if VRAM gets tight.

CARLA 1.0 camera look: the default sensor profile (`AutomotiveHDR`) is too flat for the paint thresholds, so
`sensors.camera.post_process_profile` is `Cinematic` and `lane_detection.threshold.l_min` is 140 (was 170 on
0.9.x). Re-check with `scripts/record_samples.py` + `scripts/eval_lane_detector.py` if you change either.

## Configuration

Everything tunable is in [`config/default.yaml`](config/default.yaml): CARLA host/map/weather, vehicle and
spawn point, sensor mounts, lane-detection thresholds, obstacle-detection corridor, PID gains, speed limits,
safety distances, avoidance and run length. Override from the command line with
`--set section.key=value`, or merge a whole file with `--config my.yaml`.

## Which file does which ticket

| Ticket | What | Where |
|---|---|---|
| SCRUM-22 | Repo structure, branching rules | this layout, [`CONTRIBUTING.md`](CONTRIBUTING.md) |
| SCRUM-23 | Spawn vehicle, drive with speed/steering script | `lanebot/sim/world.py`, `scripts/manual_drive.py` |
| SCRUM-24 | Road layout: straight / gentle / sharp curves | `scripts/find_track_segments.py` (CARLA town sections), `config/scenarios.yaml` |
| SCRUM-25 | Config-driven static obstacle spawner | `lanebot/sim/obstacles.py`, `obstacles:` in the config |
| SCRUM-26 | Camera + distance sensor, verify streams | `lanebot/sim/sensors.py`, `scripts/check_sensors.py` |
| SCRUM-27 | Record sample frames / logs | `scripts/record_samples.py` |
| SCRUM-28 | Lane-marking detection (threshold, edges, ROI) | `lanebot/perception/lane_detector.py`, `camera_geometry.py` |
| SCRUM-29 | Lateral offset + heading error, debug overlay | `lane_detector.py`, `lanebot/utils/debug_view.py`, `scripts/eval_lane_detector.py` |
| SCRUM-30 | PID steering with gains in config | `lanebot/control/pid.py`, `lateral.py` |
| SCRUM-31 | Speed reduction in curves, steering limits | `lanebot/control/longitudinal.py` (`SpeedPlanner`), `lateral.py` |
| SCRUM-32 | Tune until a lap stays in lane, lane-error plot | `scripts/run.py --lap`, `scripts/plot_run.py` |
| SCRUM-33 | Obstacle detection from LiDAR in the ego lane | `lanebot/perception/obstacle_detector.py` |
| SCRUM-34 | Noise filter, ignore other lanes, measure range | `obstacle_detector.py`, `scripts/measure_detection_range.py` |
| SCRUM-35 | Safe stopping distance and thresholds | `lanebot/planning/safety.py` |
| SCRUM-36 | Brake/stop logic, resume when clear | `lanebot/planning/state_machine.py` |
| SCRUM-37 | (stretch) Avoidance path | `lanebot/planning/avoidance.py`, `--avoid` |
| SCRUM-38 | Module interfaces, state machine diagram | `lanebot/interfaces.py`, [`docs/architecture.md`](docs/architecture.md) |
| SCRUM-39 | Main control loop | `lanebot/app.py`, `scripts/run.py` |
| SCRUM-40 | Logging of states, distances, lane error | `lanebot/utils/run_logger.py` |
| SCRUM-41 | Test plan | [`docs/test_plan.md`](docs/test_plan.md), `config/scenarios.yaml` |
| SCRUM-42 | Run scenarios, record results | `scripts/run_scenarios.py` |
| SCRUM-43 | README + architecture diagram | this file, `docs/architecture.md` |

Non-code tickets (SCRUM-20 simulator choice, SCRUM-44 demo video, SCRUM-45 slides) have no code; for the
video, record the debug window or the CARLA spectator during `python scripts/run.py`.

## How it works (short)

* **Lane detection**: the camera image is warped to a bird's-eye view using the exact CARLA camera geometry
  (no calibration). White/yellow paint and strong edges are thresholded, the two lane lines are found with
  sliding windows, fitted with parabolas in metres, and averaged into the lane centre. Output: offset, heading
  error, curvature, confidence. If one line is missing, the other is shifted by half the lane width.
* **Obstacle detection**: LiDAR points are transformed to the vehicle frame. The road surface is fitted and
  removed (works on slopes), and only points inside a corridor that follows the detected lane are kept, so
  cars in other lanes are ignored. The nearest cluster with enough points is the obstacle, debounced over a
  few frames.
* **Behaviour**: a state machine (FOLLOW_LANE, BRAKING, STOPPED, AVOIDING, SAFE_STOP) uses the stopping
  distance `v·t + v²/2a` to decide when to brake, and resumes 2 s after the path is clear.
* **Control**: PID on the predicted lateral error plus curvature feed-forward for steering, with speed-dependent
  limits and a rate limit; speed PID for throttle/brake; curve speed limit `v = sqrt(a_lat/κ)`.

See [`docs/architecture.md`](docs/architecture.md) for the data flow, interfaces and sign conventions.

## City driving

`config/city.yaml` switches to **Town10HD_Opt** (base CARLA package) and turns on:

| Feature | What it does | Where |
|---|---|---|
| Traffic | 30 NPC cars on the Traffic Manager (synchronous, seeded, obey lights) + 20 AI pedestrians | `lanebot/sim/traffic.py`, `traffic:` |
| Route | turn decision ~100 m before every junction from all lanes going our way (`route.turns`, then `route.then`: in the city `turn` = left or right at random, a new route every run with `route.seed: null`); a lane change before the junction when the turn needs another lane, started only when that lane is clear; steering follows the route through junction turns | `lanebot/sim/route.py`, `route:` |
| Traffic lights | first stop line on the path ahead + the light's state; stop 1 m before the line on red, decide once on yellow, count red-light violations | `lanebot/sim/traffic_lights.py`, `lanebot/planning/traffic_light.py` |
| Following | lead speed from the LiDAR distance history; adaptive cruise with a 1.5 s time gap, stop behind a stopped car, go when it drives off | `lanebot/planning/following.py`, `following:` |
| Scripted actors | lead car with a speed profile, pedestrian crossing the lane, for repeatable tests | `lanebot/sim/scripted.py`, `scripted_actors:` |

New states: `FOLLOW_VEHICLE` and `STOP_AT_LIGHT` (see [`docs/architecture.md`](docs/architecture.md)).
Scenario S17 tests them; the debug window shows the next light and the lead car's speed.

```bash
python scripts/run.py --config config/city.yaml                               # new random route every run
python scripts/run.py --config config/city.yaml --set route.seed=1234         # replay a route (seed from the log)
python scripts/run.py --config config/city.yaml --set lane_detection.source=vision
python scripts/run.py --config config/city.yaml --set traffic.vehicles=50 --set traffic.walkers=40
python scripts/run.py --config config/city.yaml --set "route.turns=[right,straight]" --set route.then=straight
python scripts/run_scenarios.py --only S17
```

## Known limitations

* Vision lane detection is tuned for CARLA's painted markings in daylight. Night, heavy rain, junctions and
  roads without markings can drop the lane; the car then makes a controlled SAFE_STOP. Tune
  `lane_detection.threshold` with `scripts/eval_lane_detector.py`.
* Without a route (`route.enabled: false`, the Town04 default) the map reference and the obstacle corridor
  assume the car goes straight on at junctions (with camera lanes the car steers on that straightest map lane
  through junctions that have a traffic light). With a route they follow the planned turn.
* Traffic lights are obeyed everywhere, also on the Town04 loop (the lap passes a signalised junction).
* Traffic-light states come from the simulator (like V2I), not from recognising the light in the camera image.
* Camera lane detection is tuned on Town04's highway paint. In Town10HD it often disagrees with the map
  (crosswalks, stop lines, junction paint), so with camera lanes in the city the map cross-check steers most of
  the way: in S17 with `lane_detection.source: vision` the camera steered about 28 % of the distance. Re-tune `lane_detection.threshold` on Town10HD
  (`scripts/record_samples.py --config config/city.yaml --set traffic.enabled=false`, then `scripts/eval_lane_detector.py`) to raise that.
* Lane changes happen only for a planned turn, never to pass slower traffic, and there is no
  unprotected-left-turn logic (oncoming traffic at a left turn is handled only by the obstacle corridor).
* The lane-change clearance check sees ahead with the LiDAR, but beside and behind it uses the simulator's
  actor positions (a stand-in for a blind-spot radar): the front LiDAR cannot see there.
* The LiDAR corridor only sees what is already in the ego lane: a pedestrian stepping out closer than the
  braking distance cannot be avoided.
* Lead-car speed comes from the distance history (~0.3 s to settle), so a car cutting in is first treated as a
  standing obstacle. In junction turns the gap is measured straight ahead, which is conservative.
* `control.lateral.steer_gain_1pm` (city preset) is measured for the Tesla Model 3 at 15–20 km/h; another
  vehicle needs a new value (fit curvature vs. steer from a run's `log.csv`).
* Avoidance is for static obstacles on multi-lane roads in the same direction. It checks the left lane with the
  LiDAR and the map, but not for fast traffic coming from behind.
* The tests use a fake CARLA world (flat straight road). Final tuning (PID gains, thresholds) still has to be
  done in the real simulator.
