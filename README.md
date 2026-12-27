# ReverseParkVLA

A four-camera reverse parking policy for **CARLA 0.9.15**. The vehicle approaches from either side, reverses into a marked bay between two parked cars and stops. A π0.5 vision-language-action model proposes the next control. A learned Soft Actor-Critic (SAC) controller corrects it using vehicle state and a short preview of the reference path.

[Installation](docs/installation.md) · [Dataset and training](docs/training.md) · [Checkpoint](model/manifest.json) · [Results](results/metrics.json)

## Closed-loop results

**30 of 30 test maneuvers succeeded**, with 0 collisions and 0 timeouts. On the same scenario seeds the visual policy alone parked successfully in 9 of 20 validation episodes and 16 of 30 test episodes. The table reports the released controller. Mean errors include every episode.

| Split | Successful parking | Collisions | Timeouts | Mean center error | Mean heading error |
| --- | ---: | ---: | ---: | ---: | ---: |
| Validation · 100000–100019 | 20/20 (100.0%) | 0 | 0 | 0.367 m | 0.18° |
| Test · 2000000–2000029 | 30/30 (100.0%) | 0 | 0 | 0.368 m | 0.14° |

The release was selected on validation success with zero collisions. The test seeds were also used to benchmark earlier controllers. No test or validation episodes entered the training data or replay buffer. These numbers describe a single generated CARLA layout with variations in starting pose and approach direction. They are not a measure of real-world driving safety.

The entire vehicle must stay in the bay for six consecutive simulation ticks with heading error at most 8°, speed below 0.055 m/s and no contact. The time limit is 230 ticks, or 23 simulated seconds. The predictive collision guard and automatic parking stop were enabled throughout.

## A complete maneuver

The released policy parked on validation seed **100000** in **16.8 simulated seconds**. It finished **0.377 m** from the target center with **0.11°** of heading error. The guard issued 0 predictive brake commands. This separate demonstration is excluded from the scores. [Episode summary](results/example.json)

![Synchronized front, rear, left and right camera frames at the start, midpoint and stop](results/cameras.png)

The line tracks the center of the car. Colored outlines show its measured footprint at the times pictured above. The dashed green box marks the target and the gray boxes show the neighboring cars.

![Measured trajectory and three vehicle poses in the target parking bay](results/trajectory.png)

## Install and run

Follow the [Windows and WSL2 installation guide](docs/installation.md) for the exact commands, paths and disk requirements. Inference needs **no dataset**.

1. Install CARLA 0.9.15 and Python 3.10 on Windows. Install the client with `requirements-carla.txt` and CPU PyTorch.
2. In Ubuntu 22.04 under WSL2, use `python3 scripts/visual_runtime.py setup` for the locked Python 3.11 environment. Run `python3 scripts/visual_runtime.py download` for the official π0.5 base and tokenizer. Copy the base to Linux storage as shown in the guide.
3. From the checkout root in PowerShell 7, install the checkpoint, run the example and evaluate the validation split.

```powershell
$paths = @{ RunRoot = 'D:/ReversePark-VLA-surround'; LinuxStorage = '/opt/stationnement/reversepark-surround' }
.\scripts\run_windows_pipeline.ps1 @paths -Stage Install
.\scripts\run_windows_pipeline.ps1 @paths -Stage Demo -ExampleSeed 100000
.\scripts\run_windows_pipeline.ps1 @paths -Stage Evaluate -Split validation
```

The [single 78.3 MiB checkpoint](model/policy.npz) contains ten LoRA matrices and six tensors for the deterministic SAC actor. Installation checks the package and normalization statistics, restores the visual weights with the official base, and verifies all 61 visual parameter tensors by fingerprint. The optimizer, critics, raw recordings and pretrained base stay outside Git.

The reference machine used an NVIDIA GeForce RTX 4090 reporting 49,140 MiB of memory, Windows Python 3.10.22, and WSL2 with Python 3.11.18 and JAX 0.5.3.

## Generate the dataset and train

CARLA generates all demonstrations locally. [Dataset and training instructions](docs/training.md) cover the camera format, seed ranges, installation of existing local recordings and the reproduction steps.

| Expert recordings | Accepted / attempts | Synchronized ticks |
| --- | ---: | ---: |
| Training | 100 / 100 | 16,860 |
| Validation | 20 / 20 | 3,356 |
| Test | 30 / 30 | 5,049 |

Each tick contains four RGB frames. `Collect` checks the geometric expert, records successful demonstrations and audits all splits. `Prepare` converts only training episodes to LeRobot, computes normalization statistics and verifies a real GPU batch.

```powershell
.\scripts\run_windows_pipeline.ps1 @paths -Stage Collect
.\scripts\run_windows_pipeline.ps1 @paths -Stage Prepare -ReuseCollections
.\scripts\run_windows_pipeline.ps1 @paths -Stage Train -Steps 4000 -Batch 1
.\scripts\run_windows_pipeline.ps1 @paths -Stage ValidateVisual -CheckpointStep 3999
.\scripts\run_windows_pipeline.ps1 @paths -Stage Guided -CheckpointStep 3999 -ResidualSteps 10000
```

## How it works

- **Vision.** The front and rear images keep their full resolution. The two side views share the third active image slot. The model receives these images, seven state values and the instruction *“Reverse into the marked central bay and stop.”*
- **Control.** Every 100 ms of simulation the policy predicts ten steering and signed-speed pairs. The controller uses the first pair and requests another prediction on the next tick.
- **Correction.** SAC observes the proposed controls, state and a 1.2 m preview of the reverse path. It learns from simulator reward and expert targets during training. The deployed actor runs without calling the expert. The result depends on simulator geometry and the known course.

## Development

Run the CPU and interface tests from the checkout root after installing the client.

```powershell
& "$($paths.RunRoot)/carla-venv-win/Scripts/python.exe" -m unittest discover -s . -p "test_*.py"
```

The visual checkpoint was trained from [revision 726fe76](https://github.com/StiphenLi/ReverseParkVLA/commit/726fe769147fa1bb43de3eb81d3288ee9b18d531). The [guided SAC implementation](parking/train_guided.py) and [inference controller](parking/guided.py) are included in this release. See [OpenPI provenance](vendor/ORIGINS.md), [Apache license](vendor/openpi/LICENSE) and [Gemma terms](vendor/openpi/LICENSE_GEMMA.txt).
