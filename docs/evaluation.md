# Evaluating the guided parking controller

[Overview](../README.md) · [Install](installation.md) · [Train](training.md) · [Measurements](../results/metrics.json)

The same checkpoint serves all scenarios. A Windows client synchronizes four RGB cameras with the physics clock in CARLA 0.9.15. An OpenPI server in Ubuntu under WSL2 predicts ten steering and speed pairs per visual query. The client applies the SAC actor on each simulation tick with fresh vehicle state and the next nominal action.

## Reproduce the runs

After [installing the checkpoint](installation.md), run the commands from the repository root in PowerShell 7. The output directory can be changed with `-ResultRoot`. Use a separate directory for each configuration to keep the CSV files and reports together.

```powershell
$paths = @{
    RunRoot = 'D:/ReversePark-VLA-surround'
    LinuxStorage = '/opt/stationnement/reversepark-surround'
    ResultRoot = 'D:/ReversePark-VLA-surround/benchmark'
}
.\scripts\run_windows_pipeline.ps1 @paths -Stage Evaluate -Split pilot
.\scripts\run_windows_pipeline.ps1 @paths -Stage Evaluate -Split validation
.\scripts\run_windows_pipeline.ps1 @paths -Stage Evaluate -Split test
.\scripts\run_windows_pipeline.ps1 @paths -Stage Evaluate -Split challenge
Invoke-Item "$($paths.ResultRoot)/released-challenge/report/index.html"
```

Use `-Stage Demo -Split challenge -ExampleSeed 3000003` for one wet night maneuver with camera frames and a plot of the measured vehicle footprint. Demo episodes are excluded from aggregate scores.

| Split | Seeds | Purpose |
| --- | --- | --- |
| Pilot | 300000–300007 | Check each new scenario in both directions and tune the final approach |
| Validation | 100000–100019 | Check the controller on the original validation starts |
| Test | 2000000–2000029 | Compare with the earlier release on identical start seeds |
| Challenge | 3000000–3000031 | Evaluate the frozen settings on new starts across four conditions |

The original test seeds have been evaluated previously. The pilot and validation splits were used during development. The new challenge uses disjoint seeds, with eight episodes per condition and four approaches from each side. No evaluation episodes enter training or the SAC replay buffer. Model sampling and simulator timing can cause repeated runs to differ.

## Verify a completed run offline

The launcher checks every `-Stage Evaluate` run with [the trace verifier](../parking/verify_run.py). To repeat this step without starting CARLA or the GPU server, run the following from the repository root with the same `$paths` settings.

```powershell
$run = "$($paths.ResultRoot)/released-challenge"
& "$($paths.RunRoot)/carla-venv-win/Scripts/python.exe" -m parking.verify_run --run $run
Get-Content "$run/report/verified.json"
```

The verifier checks the seed range, scenario assignments, tick order and terminal conditions. It reconstructs the settling counter and expected number of visual calls from the traces, including early replanning after predictive braking. It compares these values to the recorded counters and writes the aggregate statistics to `report/verified.json` on success. It relies on the simulator's recorded contact and footprint flags and the center errors in `evaluation.csv`. The check cannot detect a faulty sensor or independently measure the vehicle bounds.

## Challenge conditions

The [scenario generator](../parking/scenarios.py) assigns a condition by the remainder of the seed divided by four. It alternates the approach direction after each block of four. Standard starting noise is uniform within ±0.18 m on each horizontal axis and ±0.045 rad in yaw.

| Remainder | Profile | Changes relative to the reference course |
| ---: | --- | --- |
| 0 | Offset | Clear noon. Additional x displacement up to 0.35 m, y offset of 0.20–0.32 m and yaw perturbation of 2–5° in either direction. |
| 1 | Narrow | Clear noon. Move the centers of the two parked cars from ±3.00 m to ±2.75 m. Vary their longitudinal positions by up to 0.20 m and headings by up to 2°. |
| 2 | Heavy rain | Hard rain at noon with an Audi TT and a Ford Mustang beside the bay. |
| 3 | Night | Wet, cloudy night with the alternate vehicles and additional start perturbations from the offset profile. |

The marked bay, goal, ego vehicle, sensors and 23-second time limit remain fixed. The benchmark probes sensitivity to these specific changes. It does not cover other maps, moving obstacles, sensor failure or real traffic.

## Visual cadence and final approach

By default, guided evaluation consumes up to four actions from each prediction. The client discards cached actions on reset, a skipped tick or a safety intervention. Use `-ReplanEvery 1` to query the visual server at every tick. This changes only the visual cadence. The SAC actor and collision guard still update at 10 Hz of simulated time. The training data, LoRA tensors and actor weights are unchanged.

The [final approach controller](../parking/precision.py) can take over when the entire measured body is in the bay and the remaining longitudinal distance is at most 45 cm. It allows a straight reverse movement only if lateral error is at most 8 cm, heading error is at most 2°, the speed is low and the projected footprint has clearance. Outside this envelope, the original approach and stopping rules apply. The controller uses the current speed to time braking. After a speed excursion it pauses, waits for near-zero velocity and rechecks alignment and clearance. The predictive collision guard filters every requested movement. At the target the brake remains engaged through the end of the episode.

## Interpreting the report

- A successful park requires six consecutive ticks with the footprint entirely in the bay, heading error at most 8° and absolute speed below 0.055 m/s. Contact disqualifies the episode.
- Center error is the distance between the measured bounding-box center and the prescribed parking target at `(0, −1.88)` m. The same target is used in the original scorer. The geometric midpoint of the painted rectangle is at `(0, −1.735)` m.
- Mean, 95th percentile and maximum errors include all trials. The final brake command is reported separately from predictive braking to avoid an obstacle.
- Visual calls count actual policy requests during the maneuver, excluding the startup warm-up. Fewer calls do not directly measure wall-clock speedup. Simulated duration equals the tick count multiplied by 0.1 seconds.
- Each run writes `evaluation.csv`, `episode_traces.csv`, `evaluation_metadata.json` and an HTML report. The traces distinguish requested actions from actuator commands and include the precision phase, speed and settling counter. The release contains aggregate metrics and selected demo stills only.
