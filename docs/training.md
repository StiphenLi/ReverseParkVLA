# Generate the dataset and train a policy

[Overview](../README.md) · [Installation](installation.md) · [Experiment metrics](../results/metrics.json)

Complete the Windows client and Linux runtime setup first. The commands below run in PowerShell from the repository root. Use the same `$run` and `$work` as in the [installation guide](installation.md). The released checkpoint lives separately from training outputs.

## Generate the camera data

The recordings are generated locally with CARLA 0.9.15. No external driving dataset or dataset account is required. Each simulation tick produces four synchronized 224 × 224 RGB images, a seven-component vehicle state and the two controls applied after filtering. The simulation advances at 10 Hz.

```powershell
$paths = @{ RunRoot = $run; LinuxStorage = $work }
.\scripts\run_windows_pipeline.ps1 @paths -Stage Collect
$manifest = Get-Content "$run/data-check/manifest.json" -Raw | ConvertFrom-Json
$manifest.train, $manifest.validation, $manifest.test | Format-Table total_episodes,total_frames,approach_sides
Invoke-Item "$run/data-check/train-cameras.png"
```

The launcher starts a dedicated simulator, checks the client and runs a geometric expert on seeds 80–87. It stops if the expert parks in fewer than six of eight attempts or if more than two end in collisions. Inspect `carla-expert-check/evaluation.csv` and the traces before diagnosing collection failures. In the recorded run the expert parked in all eight scenarios with zero collisions.

| Split | First seed | Accepted / attempts | Synchronized frames |
| --- | ---: | ---: | ---: |
| Training | 0 | 100 / 100 | 16,860 |
| Validation | 100,000 | 20 / 20 | 3,356 |
| Test | 2,000,000 | 30 / 30 | 5,049 |

The table describes the recorded collection. The simulator can vary between runs. Only successful expert demonstrations are saved. Each frame in the table includes all four images. The 20 and 30 held-out demonstrations check the data pipeline. Closed-loop evaluation resets CARLA on those seeds and lets the policy drive from fresh observations.

## Reuse existing recordings

Place complete local collections under `$run/carla-train/episodes`, `$run/carla-validation/episodes` and `$run/carla-test/episodes`. Each `episode_<seed>.npz` contains the following arrays.

| Key | Shape | Meaning |
| --- | --- | --- |
| `front`, `rear`, `left`, `right` | `N × 224 × 224 × 3` each | RGB unsigned bytes |
| `state` | `N × 7` | Relative goal coordinates, sine and cosine of heading error, speed, steering and approach side |
| `actions` | `N × 2` | Normalized steering and signed target speed |
| `frame`, `timestamp` | `N` each | CARLA tick and simulation time |

Keep each seed in a single split. Use a fresh location for a new collection. Two-camera recordings lack the side observations and must be regenerated. The data audit checks for duplicate episode hashes and seeds, validates timing and generates camera previews.

## Prepare and check the GPU batch

```powershell
.\scripts\run_windows_pipeline.ps1 @paths -Stage Prepare -ReuseCollections
wsl -d Ubuntu-22.04 -- cat "$work/pi05/check.json"
```

Only training episodes are copied into the conversion input. LeRobot stores the front and rear at full resolution. Each side view is reduced to half width by averaging adjacent columns. Left and right then share the third image slot, in that order. This maps four physical cameras to three active OpenPI image inputs. The [observation code](../parking/visual_data.py) is shared by conversion and inference.

The launcher compares the LeRobot source hashes with the audited training manifest and computes normalization statistics on the CPU. The check runs a real transformed batch on CUDA. Look for `gpu_available = true`, all three image tensors shaped `[1, 224, 224, 3]`, and actions shaped `[1, 10, 32]`. The code checks that the `right_wrist_0_rgb` mask is active. The recorded run compared all 50,580 converted image slots and all states and actions against the source arrays.

## Train and validate

```powershell
.\scripts\run_windows_pipeline.ps1 @paths -Stage Train -Steps 4000 -Batch 1
.\scripts\run_windows_pipeline.ps1 @paths -Stage ValidateVisual -CheckpointStep 3999
```

The training run starts from the public π0.5 base with seed 42. Only 22,118,400 of 3,375,552,272 parameters are trainable. The action expert uses LoRA and a horizon of ten ticks. The loss uses the steering and speed channels. The other 30 channels of the pretrained action head have no labels. The learning rate warms up to 0.0001 over 100 updates, then follows a cosine schedule to 0.00001.

The log is `$work/pi05/logs/parking_lora/train.log`. Training checkpoints use zero-based indices. To resume from a completed checkpoint, use the same training command and total step count. For a fresh experiment, choose a new Linux storage directory with the official base in `params`. Never resume a run against changed recordings.

## Train the guided SAC controller

Choose a fresh `$run/carla-guided` output location. This command freezes the visual checkpoint, trains SAC and runs the 20 validation scenarios. For the released experiment we used the reconstructed step 3999. To use that exact visual base after `Install`, replace `-CheckpointStep 3999` with `-UseReleasedBase`.

```powershell
.\scripts\run_windows_pipeline.ps1 @paths -Stage Guided -CheckpointStep 3999 -ResidualSteps 10000
Get-Content "$run/carla-guided/validation/evaluation.json"
Invoke-Item "$run/carla-guided/validation/report/index.html"
```

The [trainer](../parking/train_guided.py) uses supervised initialization and soft actor-critic updates. It draws 32,768 synthetic poses on the training course, adds position and yaw perturbations, and generates noisy nominal controls. It initializes the actor with 3,000 supervised updates. It then collects 10,000 real simulation ticks in CARLA with the camera policy. The training seed is 42 and sampled CARLA seeds are below 100,000. The expert labels corrective actions on training states only.

The two critics estimate the value of a correction. The actor optimizes the lower of the two estimates together with an entropy term and a supervised correction loss. Training rewards progress toward the bay and successful parking. It penalizes time, large corrections, safety interventions, collisions and timeouts.

| Setting | Value |
| --- | --- |
| Hidden layers | 128, 128 with ReLU |
| Online batch size | 128 |
| Actor and critic learning rates | 0.0001 and 0.0004 |
| Discount and target update coefficient | 0.98 and 0.005 |
| Entropy coefficient | 0.005 |
| Online gradient updates | 9,873 |

At inference the [actor](../parking/guided.py) sees the seven state values, two π0.5 controls and three path features. These describe a target up to 1.2 m along the known reverse path and the remaining distance near the bay. The actor can change normalized steering by up to 0.85 and signed speed by up to 0.32. The reverse-only output is clipped to valid control ranges before the unchanged simulator guard checks it. The actor runs deterministically. Visual action sampling and simulator timing can still produce different trajectories.

## Evaluate the selected controller

Guided evaluation uses the [four-tick visual cadence and precise stop](evaluation.md). SAC training continues to sample a new visual action at every tick and uses the original parking stop. The deployment changes require no retraining.

Compare the validation result with the visual baseline on the same 20 seeds. The release required more successful parks and no additional collisions. After selection, run the 30 test scenarios. This command uses the local visual step and its matching actor.

```powershell
.\scripts\run_windows_pipeline.ps1 @paths -Stage Evaluate -Split test -CheckpointStep 3999
.\scripts\run_windows_pipeline.ps1 @paths -Stage Evaluate -Split challenge -CheckpointStep 3999
Invoke-Item "$run/released-test/report/index.html"
```

If the SAC run used `-UseReleasedBase`, evaluate with `-Controller "$run/carla-guided/residual.npz"` in place of `-CheckpointStep 3999`. Omit both flags to evaluate the packaged release. The evaluation CSV records all successes, collisions and timeouts. The local trace CSV includes commands and measured poses for each tick.

## Package an inference checkpoint

From the checkout root in Ubuntu, export a completed visual step with the selected SAC actor. Use a fresh export directory.

```bash
work=/opt/stationnement/reversepark-surround
export PYTHONPATH="$PWD/vendor/openpi/src:$PWD/vendor/openpi/packages/openpi-client/src:$PWD"
py=/opt/stationnement/pi05-venv/bin/python
"$py" -m scripts.checkpoint export --checkpoint "$work/pi05/checkpoints/pi05_central_parking_surround/parking_lora/3999" --controller /mnt/d/ReversePark-VLA-surround/carla-guided/residual.npz --package "$work/export"
"$py" -m scripts.checkpoint install --base "$work/params" --package "$work/export" --output "$work/verified"
```

The checkpoint is a single `policy.npz` archive of numeric arrays. Its companion files are `norm_stats.json` and `manifest.json`. The Linux runtime restores the visual weights and the Windows client reads the six deterministic actor tensors. Training-only weights, logs, episodes and datasets stay local.
