# Installation on Windows and WSL2

[Overview](../README.md) · [Dataset and training](training.md) · [Model package](../model/manifest.json)

CARLA and the simulator client run on Windows. The vision policy and its optimizer run in Ubuntu 22.04 under WSL2. Keep the simulator files on a local drive and the OpenPI environment, LeRobot conversion and Orbax checkpoints on the Linux filesystem.

## 1. Check the machine

Install Git, PowerShell 7, a 64-bit Python 3.10 interpreter and an NVIDIA Windows driver with WSL2 support. If Ubuntu 22.04 is missing, run the following in an elevated PowerShell window.

```powershell
wsl --install -d Ubuntu-22.04
```

Restart if Windows requests it. Launch Ubuntu once to create a Linux account. If the distribution shows version 1 in `wsl -l -v`, convert it with `wsl --set-version Ubuntu-22.04 2`.

Use a normal **PowerShell 7.3+** window for the remaining Windows commands. The paths below keep runtime files outside the checkout. If you change the drive, also update the corresponding `/mnt/d` path in Ubuntu.

```powershell
$ErrorActionPreference = 'Stop'
$PSNativeCommandUseErrorActionPreference = $true
$run = 'D:/ReversePark-VLA-surround'
$work = '/opt/stationnement/reversepark-surround'
New-Item -ItemType Directory -Force $run | Out-Null
Get-PSDrive -PSProvider FileSystem
wsl -l -v
nvidia-smi
wsl -d Ubuntu-22.04 -- nvidia-smi
wsl -d Ubuntu-22.04 -- df -h /
git -c core.autocrlf=false clone https://github.com/StiphenLi/ReverseParkVLA.git "$run/ReverseParkVLA"
Set-Location "$run/ReverseParkVLA"
$repoLinux = (wsl -d Ubuntu-22.04 -- wslpath -a ((Get-Location).Path.Replace('\','/'))).Trim()
$py = "$run/carla-venv-win/Scripts/python.exe"
$env:NO_PROXY = "127.0.0.1,localhost,$env:NO_PROXY"
```

For an existing checkout, skip the clone and set the working directory to its root. Keep the variables in this shell. Verify that both GPU commands succeed. The simulator archive is 7.76 GB, and the official base is about 12.4 GB before copying it to Linux. Allow additional space for extraction, environments, the reconstructed model and, for training, two copies of the recordings, the conversion and checkpoints. WSL uses space on the drive holding its virtual disk.

## 2. Install CARLA 0.9.15 and the Windows client

Use the [Windows release of CARLA 0.9.15](https://github.com/carla-simulator/carla/releases/tag/0.9.15). The launcher checks the archive size and extracted executable. Keep both. Skip extraction if your installation is already complete.

```powershell
$zip = "$run/CARLA_0.9.15.zip"
if (!(Test-Path $zip) -or (Get-Item $zip).Length -ne 7755135185) {
    curl.exe --fail --location --retry 3 --continue-at - --output $zip https://downloads.carlasim.com/Windows/CARLA_0.9.15.zip
}
if ((Get-Item $zip).Length -ne 7755135185) { throw 'Incomplete CARLA archive' }
New-Item -ItemType Directory -Force "$run/carla-windows" | Out-Null
tar.exe -xf $zip -C "$run/carla-windows"
py -3.10 -m venv "$run/carla-venv-win"
& $py -m pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cpu
& $py -m pip install -r requirements-carla.txt
& $py -m pip check
& $py -m unittest discover -s . -p "test_*.py"
& $py -m parking.doctor
```

If you use `uv` on Windows, `uv venv --python 3.10 --seed "$run/carla-venv-win"` can replace the `py -3.10` command. The Windows client uses CPU PyTorch. CUDA inference runs in JAX on Linux.

## 3. Install the locked OpenPI runtime

Enter the checkout in Ubuntu from the same PowerShell window.

```powershell
wsl -d Ubuntu-22.04 --cd $repoLinux
```

Run the next block in **Ubuntu**. The bundled [OpenPI source and changes](../vendor/ORIGINS.md) use the committed `uv.lock`. The setup script selects Python 3.11 and uses `uv sync --locked --no-dev`. The download step fetches the PaliGemma tokenizer and `pi05_base` weights from their original public locations. A complete existing cache can be reused.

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
work=/opt/stationnement/reversepark-surround
python3 scripts/visual_runtime.py setup
python3 scripts/visual_runtime.py download
mkdir -p "$work/params"
cp -a "$OPENPI_DATA_HOME/openpi-assets/checkpoints/pi05_base/params/." "$work/params/"
"$UV_PROJECT_ENVIRONMENT/bin/python" -c 'import jax; print(jax.devices("gpu"))'
exit
```

A GPU device must appear. The launcher uses `/opt/stationnement/pi05-venv/bin/python`. The `params` directory must contain `manifest.ocdbt` directly. Do not put a second `params` folder inside it.

## 4. Reconstruct and run the released checkpoint

Return to **PowerShell**. Leave TCP ports 2000–2002 and 8019 available for a dedicated simulator and the local policy. These commands require no recordings or training.

```powershell
$paths = @{ RunRoot = $run; LinuxStorage = $work }
.\scripts\run_windows_pipeline.ps1 @paths -Stage Install
.\scripts\run_windows_pipeline.ps1 @paths -Stage Demo
```

`Install` reads the base on CPU, inserts ten learned LoRA matrices, writes an inference-only Orbax checkpoint under `$work/pi05/released`, then reloads it. The parameter fingerprint and normalization checksum must match the original training checkpoint. An existing installation is verified in place. The Windows client loads the paired SAC actor directly from the same `model/policy.npz` file. The package contains no optimizer state. Use a separate training run for fine-tuning.

`Demo` compiles the policy, starts one CARLA server, runs a closed-loop episode and shuts both services down. The launcher writes `cameras.png`, `trajectory.png`, `example.json` and local traces in `$run/demo-<seed>`. Choose another start with `-ExampleSeed 100005`. Use the [evaluation guide](evaluation.md) to reproduce the camera cadence, final stopping behavior and challenge conditions.

```powershell
.\scripts\run_windows_pipeline.ps1 @paths -Stage Evaluate -Split validation
.\scripts\run_windows_pipeline.ps1 @paths -Stage Evaluate -Split test
.\scripts\run_windows_pipeline.ps1 @paths -Stage Evaluate -Split challenge
Invoke-Item "$run/released-test/report/index.html"
```

## Troubleshooting

| Symptom | What to check |
| --- | --- |
| Missing CUDA device | Confirm WSL version 2 and run `nvidia-smi` in Ubuntu. Verify the locked environment is active and `JAX_PLATFORMS` is unset for inference. |
| Tokenizer or base download interrupted | Check the network and free space. Rerun the download with the same cache path. Copy the complete base to Linux before installing. |
| Checksum mismatch | Check `git status` and `model/manifest.json`. Retrieve the exact package files and official base. Use a fresh Linux storage directory for a different release. |
| Policy fails to start | Inspect `$run/pi05-server.err.log`. The first JAX compile can take several minutes. Check GPU memory and port 8019. |
| CARLA fails to start | Check the archive length, extracted directory, Windows graphics driver and dedicated ports. The backend replaces the simulator map. |
| Old two-camera recordings | Collect into a fresh run directory. Left and right RGB observations must come from the same ticks as front and rear. |
