# Running LaneBot and watching it drive

There are two things to watch:

- **CARLA spectator window**: the 3D world. The camera follows the car.
- **LaneBot debug window**: the camera image with the detected lane drawn on it, plus the bird's-eye view.

Run every command in a terminal from the project folder.

## 1. Start the CARLA server with a window

The default launch runs off-screen, so there is no window to watch. Restart the server with one:

```
cd C:\Users\musta\lanebot-source\lanebot-carla
scripts\start_carla.bat -Stop
scripts\start_carla.bat -Window
```

Wait for `[carla] ready on 127.0.0.1:2000`. If it runs slowly, add `-Quality Low`.

## 2. Run a drive

The debug window opens by default.

```
.venv\Scripts\python.exe scripts\run.py
```

That is the default setup: a parked car 70 m ahead, drive up and stop. Other runs:

| What | Command |
|---|---|
| Pass the parked car (S11) | `.venv\Scripts\python.exe scripts\run.py --avoid --time 70` |
| Full lap, camera only | `.venv\Scripts\python.exe scripts\run.py --lap --no-obstacles --time 900 --set vehicle.spawn.lane_shift=1` |
| Full lap with the map fallback | the full-lap command plus `--set lane_detection.map_bridge.enabled=true` |
| Steer on map data instead of the camera | add `--lane-source map` |
| City: Town10HD, 30 cars, 20 pedestrians, traffic lights | `.venv\Scripts\python.exe scripts\run.py --config config\city.yaml` |
| City with camera lanes | the city command plus `--set lane_detection.source=vision` |
| City, more traffic, chosen turns | the city command plus `--set traffic.vehicles=50 --set "route.turns=[right,left,left]"` (left turns change lanes first) |

In the city the debug window also shows the next traffic light (state and distance to its stop line) and the
speed of the car ahead. The run ends at the end of the route (`route.length_m`, default 800 m).

Keep `lane_shift=1` for the lap. Without it the car starts in the rightmost lane, which becomes an off-ramp.

Any config value can be overridden with `--set key=value`, for example `--set control.speed.cruise_kmh=40`.

## 3. Run the graded scenarios while watching

The scenario runner hides the debug window unless you pass `--display`:

```
.venv\Scripts\python.exe scripts\run_scenarios.py --display
.venv\Scripts\python.exe scripts\run_scenarios.py --only S11 --display
.venv\Scripts\python.exe scripts\run_scenarios.py --only S12 S13 S14 S15 S16 S17 S18 S19   # city scenarios
```

The results table is printed at the end and saved as `runs\scenarios-<date>-<time>\results.md`.

## 4. Plot a run afterwards

```
.venv\Scripts\python.exe scripts\plot_run.py runs\<run-folder> --show
```

This shows lane error, speed, obstacle distance and driving state over time, and saves `plot.png` in that run folder.

## Memory

This PC has 16 GB of RAM. Close browsers and other heavy apps first. An earlier test run was killed when free memory fell to about 4 GB, and the simulator window plus the debug window use more than a headless run.

Each run first removes actors that an earlier, killed run left behind (its car, obstacles, traffic), so a
crashed run cannot block the next one.

When you are finished, stop the server:

```
scripts\start_carla.bat -Stop
```
