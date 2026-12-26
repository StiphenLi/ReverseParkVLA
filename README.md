# ReversePark VLA

ReversePark VLA studies reverse parking in simulation. A vision-language-action policy predicts steering and signed speed, and a residual Soft Actor-Critic (SAC) policy learns small corrections. The vehicle starts on either side of a fixed parking bay and must stop fully inside it without contact.

## CPU baseline

Use an isolated Python 3.10–3.12 environment. From the repository root:

```bash
python -m pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
python -m unittest discover -s . -p "test_*.py" -v
python -m parking.experiment demos --episodes 32 --seed 0 --out runs/cpu
python -m parking.experiment train-rl --steps 6000 --seed 42 --out runs/cpu --residual-penalty 50
python -m parking.experiment evaluate --seed 100000 --episodes 20 --compare-rl --model-dir runs/cpu --out runs/cpu-validation
python -m parking.report --run runs/cpu-validation
```

The historical CPU checkpoints can be replayed with `python replay_reference.py`. On the 20 reference seeds, the supplied imitation policy succeeds in all 20 and the supplied residual policy collides in all 20. Evaluate learned residuals against the nominal controller before selecting a policy.

## Reproduce the camera experiment on Windows and WSL2

Follow steps 1–8 in order. Windows runs CARLA and the SAC client. Ubuntu runs the π0.5 model on the NVIDIA GPU. The **parking dataset is generated locally** by driving the geometric expert in CARLA. The downloads are the simulator, software dependencies, pretrained model weights and tokenizer. The reference run used a 24 GB RTX 3090, batch size 1, 4,000 LoRA steps and 10,000 residual SAC steps.

### 1. Install the tools and clone the repository

On Windows with an NVIDIA driver that supports WSL2, open an administrator PowerShell and install the tools you need:

```powershell
winget install --id Git.Git -e
winget install --id Microsoft.PowerShell -e
winget install --id Python.Python.3.10 -e
wsl --install -d Ubuntu-22.04
```

Restart Windows if prompted. Open Ubuntu once to create your Linux username and password. Then open **PowerShell 7** (`pwsh`) as your normal user. Run the remaining PowerShell blocks in the same window. These instructions use a D: drive for downloads and recorded images, and the WSL filesystem for model training. Check free space on both before starting. The simulator archive alone is 7.76 GB and the base parameters are about 12.4 GB. Extraction, camera episodes, environments and training checkpoints require additional space.

```powershell
$ErrorActionPreference = 'Stop'
$PSNativeCommandUseErrorActionPreference = $true
Set-Location $HOME
git clone https://github.com/StiphenLi/ReverseParkVLA.git ReversePark-VLA
Set-Location ReversePark-VLA
$run = 'D:/ReversePark-VLA-surround'
$work = '/opt/stationnement/reversepark-surround'
$repoLinux = (wsl -d Ubuntu-22.04 -- wslpath -a ((Get-Location).Path.Replace('\','/'))).Trim()
New-Item -ItemType Directory -Force $run | Out-Null
Get-PSDrive -PSProvider FileSystem
wsl -l -v
wsl -d Ubuntu-22.04 -- df -h /
wsl -d Ubuntu-22.04 -- nvidia-smi
```

Continue when Ubuntu shows WSL version 2 and the last command lists your GPU. Use a fresh run directory for a new experiment.

### 2. Download CARLA and install the Windows client

Keep the ZIP after extraction. The launcher checks for both the archive and the executable. The benchmark generates its own parking course and uses the standard CARLA package.

```powershell
curl.exe --fail --location --retry 3 --continue-at - --output "$run/CARLA_0.9.15.zip" https://downloads.carlasim.com/Windows/CARLA_0.9.15.zip
if ((Get-Item "$run/CARLA_0.9.15.zip").Length -ne 7755135185) { throw 'Incomplete CARLA archive' }
New-Item -ItemType Directory -Force "$run/carla-windows" | Out-Null
tar.exe -xf "$run/CARLA_0.9.15.zip" -C "$run/carla-windows"
py -3.10 -m venv "$run/carla-venv-win"
$py = "$run/carla-venv-win/Scripts/python.exe"
& $py -m pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cpu
& $py -m pip install -r requirements-carla.txt
& $py -m pip check
& $py -m unittest discover -s . -p "test_*.py" -v
```

CPU PyTorch here runs the SAC client. The visual model uses a separate CUDA-enabled JAX environment in step 4. [CARLA 0.9.15 release](https://github.com/carla-simulator/carla/releases/tag/0.9.15)

### 3. Generate and inspect the camera dataset

Start one dedicated simulator. Leave ports 2000–2002 free before launching it. Wait for the first command block to finish before collecting. The expert check changes the map on this server.

```powershell
$carla = Get-ChildItem "$run/carla-windows" -Recurse -Filter CarlaUE4.exe | Select-Object -First 1
$server = Start-Process $carla.FullName -WorkingDirectory $carla.DirectoryName -ArgumentList '-RenderOffScreen -nosound -unattended -d3d12 -quality-level=Epic -carla-rpc-port=2000' -PassThru
& $py -u -m parking.doctor --carla --out "$run/carla-doctor.json"
```

If the first connection times out while CARLA loads, wait and rerun the doctor command against the same simulator. Then check the expert on eight episodes and collect three independent seed ranges. Only successful expert demonstrations are saved as camera episodes, so the saved count can be smaller than the number attempted.

```powershell
& $py -u -m parking.experiment evaluate --backend carla --policy expert --seed 80 --episodes 8 --out "$run/carla-expert-check"
$expert = (Get-Content "$run/carla-expert-check/evaluation.json" -Raw | ConvertFrom-Json).nominal
if ($expert.success -lt 0.75 -or $expert.collision -gt 0.25) { throw 'Inspect the expert evaluation before collecting' }
& $py -u -m parking.experiment demos --backend carla --seed 0 --episodes 100 --save-images --out "$run/carla-train"
& $py -u -m parking.experiment demos --backend carla --seed 100000 --episodes 20 --save-images --out "$run/carla-validation"
& $py -u -m parking.experiment demos --backend carla --seed 2000000 --episodes 30 --save-images --out "$run/carla-test"
& $py -u -m parking.data_check --train "$run/carla-train/episodes" --validation "$run/carla-validation/episodes" --test "$run/carla-test/episodes" --out "$run/data-check"
Get-Content "$run/data-check/manifest.json"
Invoke-Item "$run/data-check/train-cameras.png"
```

Inspect all four views. Close the dedicated CARLA instance before fine-tuning to release GPU memory. If it is still running, this command stops the process tree started above:

```powershell
if (!$server.HasExited) { taskkill.exe /PID $server.Id /T /F }
```

### 4. Install the Linux training runtime and download the pretrained weights

From the same PowerShell window, enter Ubuntu in the checkout:

```powershell
wsl -d Ubuntu-22.04 --cd $repoLinux
```

Run this block **inside Ubuntu**. It installs the bundled OpenPI environment from its lockfile and downloads the π0.5 base parameters and tokenizer. The Windows launcher expects this specific environment path.

```bash
set -e
sudo apt-get update
sudo apt-get install -y git git-lfs curl build-essential ffmpeg python3-venv
sudo mkdir -p /opt/stationnement
sudo chown "$(id -u):$(id -g)" /opt/stationnement
python3 -m venv ~/.venvs/reversepark-tools
~/.venvs/reversepark-tools/bin/pip install uv
export PATH="$HOME/.venvs/reversepark-tools/bin:$PATH"
export UV_PROJECT_ENVIRONMENT=/opt/stationnement/pi05-venv
export OPENPI_DATA_HOME=/mnt/d/ReversePark-VLA-surround/openpi-cache
python3 scripts/visual_runtime.py setup
python3 scripts/visual_runtime.py download
mkdir -p /opt/stationnement/reversepark-surround/{episodes,params}
cp -a "$OPENPI_DATA_HOME/openpi-assets/checkpoints/pi05_base/params/." /opt/stationnement/reversepark-surround/params/
exit
```

### 5. Convert the training split and verify a real GPU batch

Back in **PowerShell 7**, reuse the completed camera collections. This stage audits all three splits, converts the training split to LeRobot format, calculates normalization statistics and checks a real transformed batch and the LoRA parameter shapes.

```powershell
.\scripts\run_windows_pipeline.ps1 -Stage Prepare -RunRoot $run -LinuxStorage $work -ReuseCollections
wsl -d Ubuntu-22.04 -- cat "$work/pi05/check.json"
```

Confirm that `gpu_available` is true. The converted data lives under `$work/lerobot/local/central_parking_surround` in Ubuntu. The validation and test camera collections remain separate.

### 6. Train the visual policy for 4,000 updates

```powershell
.\scripts\run_windows_pipeline.ps1 -Stage Train -RunRoot $run -LinuxStorage $work -Steps 4000
```

The launcher resumes an existing checkpoint directory. After an interruption with a completed checkpoint, repeat the same command with the same inputs and total step budget. To follow the log from a second PowerShell window:

```powershell
wsl -d Ubuntu-22.04 -- tail -f /opt/stationnement/reversepark-surround/pi05/logs/parking_lora/train.log
```

Wait for training to finish. Completed step directories are under `pi05/checkpoints/pi05_central_parking_surround/parking_lora` inside the Linux work directory.

### 7. Train the residual and run closed-loop validation and test

Evaluate the visual policy on the validation seeds before adding SAC:

```powershell
.\scripts\run_windows_pipeline.ps1 -Stage ValidateVisual -RunRoot $run -LinuxStorage $work
```

By default the launcher selects the latest complete visual checkpoint. Set `-KeepPeriod 500` during LoRA training to retain periodic checkpoints (extra disk space required). Compare them with `ValidateVisual -CheckpointStep <step>` and pass the selected step to the SAC commands.

First check the connection between CARLA, the trained policy and SAC with a short 270-step run. This writes to a separate directory. Then launch the experiment with the published 10,000-step budget:

```powershell
.\scripts\run_windows_pipeline.ps1 -Stage CheckResidual -RunRoot $run -LinuxStorage $work
.\scripts\run_windows_pipeline.ps1 -Stage Residual -RunRoot $run -LinuxStorage $work -ResidualSteps 10000
```

The second command starts CARLA and the latest completed visual checkpoint, trains SAC, then evaluates both policies on the same 20 validation scenarios. It records the selected policy in `policy-selection.json` and automatically runs both policies on 30 held-out test scenarios starting at seed 2000000. Let the command finish through report generation. Repeating the Residual command starts SAC training again. The published reference run completed validation and was interrupted during test.

The launcher uses the parking residual profile for new SAC runs. It preserves the stop and direction requested by the base policy and gradually removes residual authority over the last 1.2 m. Training metadata records the profile and evaluation reads it from the model directory. Keep that metadata with the SAC checkpoint. Archived checkpoints without a profile use their historical action mapping.

Run `ValidateVisual` first. The launcher selects SAC only if validation success improves and the collision rate does not rise. If neither policy qualifies, the selection can be `none`. Both policies still appear in the final comparison. Every evaluated trajectory is available in `episode_traces.csv`, including the requested and applied commands, brake and slowdown events, and whether the car was inside the bay.

### 8. Read the results

```powershell
Get-Content "$run/carla-sac-validation/evaluation.json"
Get-Content "$run/policy-selection.json"
Get-Content "$run/carla-sac-test/evaluation.json"
Invoke-Item "$run/carla-sac-test/report/index.html"
```

The last two commands require a completed test. Each evaluation folder contains aggregate rates in `evaluation.json` and per-scenario outcomes in `evaluation.csv`. Compare parking success, collision and timeout rates together. A small final center error can still occur in a failed attempt if the vehicle did not meet every parking criterion.

## Four-camera policy and collision prevention

Use fresh Windows and Linux run directories when upgrading. Recollect the four views and fine-tune from π0.5 base. The dataset stores each camera separately. The model uses full front and rear views plus a side-by-side image of the left and right views in its third image slot. This keeps the standard three-slot OpenPI input.

CARLA predicts contact against the parked vehicles using their simulator bounding boxes and the ego vehicle's projected footprint. When the requested speed is unsafe, it tries slower commands before braking. It accounts for current momentum at each candidate speed. The controller also holds the vehicle once it is fully in the bay and near the target pose. The existing success conditions still apply. Evaluation records interventions, and the traces include requested and applied commands. `--no-collision-guard` disables predictive braking for a controlled comparison in CARLA. The guard models this scenario's stationary obstacles and approximate braking dynamics.

The published data show two distinct failure modes. Twelve nominal runs timed out with a mean final center error of 0.625 m. Seven ended in contact. The old controller detected contact after the motion step and could request both throttle and brake near zero target speed. These findings motivate better stop handling and lateral views. The logged outcomes alone do not establish why each rollout failed.

Start by benchmarking the four-view model without SAC using the new validation stage. A next experiment is to add expert recovery demonstrations from policy-visited states, including examples near the final stop and alongside the parked cars. Keep the validation and test seed ranges fixed. Introduce SAC only when the nominal policy parks reliably, and retain a residual only if the paired validation improves success without more collisions. Track braking interventions as well as collisions and timeouts.

## Data and evaluation

The visual dataset is generated by the geometric expert in CARLA. Successful episodes contain four synchronized RGB views (front, rear, left, right), vehicle state, applied action and timestamps. The training, validation and test seeds begin at 0, 100,000 and 2,000,000. The text prompt is fixed, and the position of the parking bay is supplied. This benchmark measures parking policies in its simulated scenario family. Reports retain success, collision, timeout, final pose and action traces.

## CARLA validation results

These historical results use the two-camera model. The held-out test was interrupted. The four-camera revision requires a new dataset and training run.

| Policy | Successful | Collisions | Timeouts | Mean center error | Mean heading error |
|---|---:|---:|---:|---:|---:|
| π0.5 | 1/20 | 7/20 | 12/20 | 0.75 m | 3.52° |
| π0.5 + SAC | 0/20 | 9/20 | 11/20 | 1.29 m | 3.87° |

### Successful parking example

On **validation seed 100015**, π0.5 parked successfully in **174 steps** with **0.51 m** of center error, **2.06°** of heading error and no collision. The evaluator saved the numerical outcome for this attempt. Camera frames for the learned policy were not recorded. The sequence below shows the expert demonstration recorded on the same seed, with synchronized front and rear views from the beginning to the end of the maneuver.

![Four time points from the expert reverse-parking demonstration on validation seed 100015, with front and rear camera views](examples/validation-100015/camera-sequence.jpg)

[Per-scenario validation results](examples/validation-100015/evaluation.csv) · [Aggregate validation metrics](examples/validation-100015/evaluation.json)
