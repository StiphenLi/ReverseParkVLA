# ReverseParkVLA

A four-camera reverse parking policy for **CARLA 0.9.15**. The vehicle approaches from either side, reverses into a marked bay between two parked cars and stops. A π0.5 vision-language-action model proposes the next control. A learned Soft Actor-Critic (SAC) controller corrects it using vehicle state and a short preview of the reference path.

[Installation](docs/installation.md) · [Dataset and training](docs/training.md) · [Checkpoint](model/manifest.json) · [Evaluation](docs/evaluation.md) · [Results](results/metrics.json)

## Closed-loop results

The controller parked successfully in **30/30 standard test scenarios** and **32/32 additional scenarios**. These are CARLA measurements on a generated course. Every attempt counts in the error statistics.

| Scenarios | Parked | Collisions | Timeouts | Mean error | P95 error | Heading error | Sim. time |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Validation | 20/20 | 0 | 0 | 0.73 cm | 1.17 cm | 0.13° | 18.49 s |
| Standard test | 30/30 | 0 | 0 | 0.75 cm | 1.29 cm | 0.18° | 18.59 s |
| Challenge | 32/32 | 0 | 0 | 2.14 cm | 3.84 cm | 0.34° | 18.68 s |

### What changed

Mean center error fell from **36.81 cm to 0.75 cm** (98.0% lower). The error decreased on all 30 standard test starts. The recorded starting positions and headings match the [earlier release](https://github.com/StiphenLi/ReverseParkVLA/commit/5d0cece1eeb762be763fee6181c3c81ca8c6e0d4) exactly. Both versions use the same trained weights. A low-speed controller now finishes the maneuver once the vehicle is inside the bay.

The previous guided controller also parked in all 30 cases. Mean heading error increased from 0.14° to 0.18°. In a separate run on the same 30 starts, the visual policy without the guided correction parked in 16 cases. These comparisons measure complete controllers. They do not isolate the contribution of the SAC weights.

The controller averaged **46.8 visual calls per maneuver**, down from 168.8 (72.3% fewer). Mean simulated duration increased from 16.88 s to 18.59 s. Query count measures inference workload. Wall-clock speed depends on the host. The controller held the brake through the last six ticks in all 62 test and challenge episodes.

### Additional conditions

The 32 challenge seeds cover both approach directions in each condition. The pilot and validation episodes are separate. Standard test seeds were used to benchmark the previous controller. The new challenge seeds were reserved for evaluation after development.

| Scenarios | Parked | Collisions | Timeouts | Mean error | P95 error | Heading error | Sim. time |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Offset starts | 8/8 | 0 | 0 | 5.56 cm | 25.58 cm | 0.51° | 18.41 s |
| Narrow spacing | 8/8 | 0 | 0 | 1.01 cm | 2.51 cm | 0.14° | 18.76 s |
| Heavy rain | 8/8 | 0 | 0 | 0.67 cm | 0.97 cm | 0.25° | 19.05 s |
| Wet night | 8/8 | 0 | 0 | 1.33 cm | 3.62 cm | 0.45° | 18.48 s |

**Largest final error.** In 31 of 32 cases the final center was within 5 cm of the target. Offset seed `3000024` finished 38.73 cm away after 11 predictive slowdowns. At the stop, heading error was 2.95°. The car was inside the bay but outside the 2° envelope for the straight final approach. It held the brake and still met the parking criteria. This episode is included in every applicable aggregate.

The entire vehicle must remain in the bay for six consecutive ticks with heading error at most 8°, speed below 0.055 m/s and no collision. The time limit is 23 simulated seconds. Error measures the vehicle center relative to the **prescribed parking target**, which is 14.5 cm behind the midpoint of the painted rectangle. P95 is the 95th percentile. Heading error and duration are means.

The controller uses a known reference path and the simulator's measured state. These results cover one course and one ego vehicle. They do not establish generalization to unfamiliar parking layouts or real-world driving. [Scenario definitions and reproduction commands](docs/evaluation.md)

## A complete maneuver

Validation seed **100000** finished in **18.6 simulated seconds**. The final center error was **0.33 cm** and heading error was **0.27°**. The following images come from a separate demonstration run. [Episode summary](results/example.json)

![Synchronized front, rear, left and right camera observations at the start, midpoint and stop](results/cameras.png)

The line follows the measured vehicle center. Colored outlines correspond to the three camera rows. The dashed box marks the bay, the cross is the target and the gray boxes are the parked vehicles.

![Measured path and vehicle poses during the maneuver](results/trajectory.png)

<details>
<summary>Wet night demonstration on seed 3000003</summary>

The vehicle parked between an Audi TT and a Ford Mustang in 19.0 simulated seconds. The center error was 0.79 cm. The camera frames retain the low visibility of the simulated night scene. [Episode summary](results/night-example.json)

![Four synchronized views of a wet night parking maneuver](results/night-cameras.png)

</details>

## Install and run

Follow the [Windows and WSL2 installation guide](docs/installation.md) for the exact commands, paths and disk requirements. Inference needs **no dataset**.

1. Install CARLA 0.9.15 and Python 3.10 on Windows. Install the client with `requirements-carla.txt` and CPU PyTorch.
2. In Ubuntu 22.04 under WSL2, use `python3 scripts/visual_runtime.py setup` for the locked Python 3.11 environment. Run `python3 scripts/visual_runtime.py download` for the official π0.5 base and tokenizer. Copy the base to Linux storage as shown in the guide.
3. From the checkout root in PowerShell 7, install the checkpoint, run the example and evaluate the validation and challenge splits.

```powershell
$paths = @{ RunRoot = 'D:/ReversePark-VLA-surround'; LinuxStorage = '/opt/stationnement/reversepark-surround' }
.\scripts\run_windows_pipeline.ps1 @paths -Stage Install
.\scripts\run_windows_pipeline.ps1 @paths -Stage Demo -ExampleSeed 100000
.\scripts\run_windows_pipeline.ps1 @paths -Stage Evaluate -Split validation
.\scripts\run_windows_pipeline.ps1 @paths -Stage Evaluate -Split challenge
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
- **Control.** Each visual prediction contains ten steering and signed-speed pairs. The client consumes up to four in sequence and discards the remaining plan after a safety intervention. SAC and the collision guard still run every 100 ms of simulation.
- **Correction.** SAC observes the proposed controls, state and a 1.2 m preview of the reverse path. It learns from simulator reward and expert targets during training. The deployed actor runs without calling the expert. The result depends on simulator geometry and the known course.
- **Final approach.** Once the vehicle is fully inside the bay, a [low-speed controller](parking/precision.py) checks alignment and clearance before moving straight back toward the prescribed target. The predictive brake remains enabled.

## Development

Run the CPU and interface tests from the checkout root after installing the client.

```powershell
& "$($paths.RunRoot)/carla-venv-win/Scripts/python.exe" -m unittest discover -s . -p "test_*.py"
```

The visual checkpoint was trained from [revision 726fe76](https://github.com/StiphenLi/ReverseParkVLA/commit/726fe769147fa1bb43de3eb81d3288ee9b18d531). The [guided SAC implementation](parking/train_guided.py) and [inference controller](parking/guided.py) are included in this release. See [OpenPI provenance](vendor/ORIGINS.md), [Apache license](vendor/openpi/LICENSE) and [Gemma terms](vendor/openpi/LICENSE_GEMMA.txt).
