# Test plan (SCRUM-41)

Goal: show that the vehicle drives through a city with traffic: it follows its lane and route, obeys traffic
lights, keeps its distance to other road users and never collides. The scenario is defined in
`config/scenarios.yaml` and run automatically:

```bash
python scripts/run_scenarios.py                 # all
python scripts/run_scenarios.py --only S17      # by name prefix
python scripts/run_scenarios.py --repeat 3      # flakiness check
```

Results go to `runs/scenarios-<time>/results.md`, a table ready to paste into Jira or the report (SCRUM-42).

## Environment

* CARLA (same version on all machines), map **Town10HD_Opt** (`config/city.yaml`), synchronous mode at 20 Hz, weather ClearNoon.
* Ego: `vehicle.tesla.model3` at the spawn point set in `config/city.yaml`.
* Lane source: the planned route on the CARLA map, cross-checked camera lanes optional (`lane_detection.source: vision`).

## Scenarios and pass criteria

| ID | What | Speed | Obstacle | Pass criteria |
|---|---|---|---|---|
| S17 | City traffic on a random route, map/route lanes (Town10HD) | 30 km/h | 30 NPC cars, 20 pedestrians, lights cycling | no collision, 0 red-light violations, ≥ 300 m, ≥ 1 light stop, max offset ≤ 0.6 m, 0 lane invasions, ≥ 1 lane change, left and right turns |

"Gap" is the true bumper distance to the road user ahead, from the simulator, not the detector's estimate.
"Max true offset" is measured against the CARLA map while following the lane (outside junctions).
"Red-light violation" = the front bumper more than 1.5 m past a stop line while that light is red.
S17 drives a new random route every run (left or right at each junction, lane changes where needed); the
route seed is in `summary.yaml`, and `--set route.seed=N` replays that route. Traffic uses the Traffic
Manager with `carla.seed`, so it is repeatable for one server version but sensitive to timing. The highway, obstacle and single-light scenarios used during development were retired once the
city scenario covered them.

## Reference numbers (from `config/default.yaml`)

| Speed km/h | Comfortable stop (3 m/s²) m | Brake trigger m | Emergency distance m |
|---|---|---|---|
| 10 | 2.1 | 5.1 | 2.4 |
| 20 | 6.8 | 9.8 | 5.0 |
| 30 | 14.1 | 17.1 | 8.8 |
| 40 | 23.9 | 26.9 | 13.8 |
| 50 | 36.3 | 39.3 | 20.0 |

The LiDAR detector must see obstacles reliably beyond the brake trigger distance at the cruise speed. Check
with `python scripts/measure_detection_range.py` (and `--blueprint static.prop.trafficcone01`, `--lane left`).

## Component checks before the scenario runs

| Check | Command | Expected |
|---|---|---|
| Unit + fake-CARLA tests | `python -m unittest discover tests` | all pass |
| Sensors stream every tick | `python scripts/check_sensors.py` | RESULT: OK |
| Lane detector accuracy | `python scripts/record_samples.py` then `python scripts/eval_lane_detector.py runs/samples` | lane found > 95 %, mean offset error < 0.15 m |
| Detection range | `python scripts/measure_detection_range.py` | ≥ 90 % detection up to ≥ 40 m |
| Lane-keeping lap | `python scripts/run.py --no-obstacles --lap --time 900` then `python scripts/plot_run.py runs/<run>` | max offset < 0.6 m |

## Recording failures

For each FAIL: keep the run folder (`log.csv`, `plot.png`, `transitions.csv`), run `scripts/plot_run.py`,
and open a Jira bug linked to SCRUM-42 with the scenario ID, the failure reason from `results.md`, and the plot.
