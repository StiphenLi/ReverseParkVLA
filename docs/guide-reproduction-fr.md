# Reproduction guide

> Pour le parcours visuel actuel à quatre caméras, suivre le [README](../README.md). Les chemins et commandes du parcours visuel ci-dessous documentent la version historique à deux vues.


## 1. Prepare CARLA and the client

Download the dedicated [CARLA 0.9.15 server](https://github.com/carla-simulator/carla/releases/tag/0.9.15), extract it and start it with RGB rendering enabled. The Linux command is `./CarlaUE4.sh -RenderOffScreen -carla-rpc-port=2000`. On Windows use `CarlaUE4.exe -RenderOffScreen -carla-rpc-port=2000`.

Create a Python 3.10 virtual environment for collection and SAC. Install the CPU torch wheel followed by `requirements-carla.txt`. Run the following from the repository root:

```bash
python -m parking.doctor --carla --out runs/carla-doctor.json
python -m parking.experiment evaluate --backend carla --policy expert --seed 80 --episodes 8 --out runs/carla-expert-check
python -m parking.experiment demos --backend carla --seed 0 --episodes 100 --save-images --out runs/carla-train
python -m parking.experiment demos --backend carla --seed 100000 --episodes 20 --save-images --out runs/carla-validation
python -m parking.experiment demos --backend carla --seed 2000000 --episodes 30 --save-images --out runs/carla-test
python -m parking.data_check --train runs/carla-train/episodes --validation runs/carla-validation/episodes --test runs/carla-test/episodes --out runs/data-check
```

The collector saves image episodes that pass the parking success criteria. It logs all outcomes, including failures. Use a fresh output folder when collecting another split.

## 2. Fine-tune π0.5

Use Ubuntu 22.04 or a suitable Linux GPU environment. Keep the CARLA client and the JAX environment separate. Install `uv` and ensure `nvidia-smi` sees the GPU. Allow space for about 12.4 GB of weights and for datasets, conversion and checkpoints. Stop CARLA during fine-tuning if it shares your GPU.

```bash
python3 scripts/visual_runtime.py setup
python3 scripts/visual_runtime.py doctor --work runs/pi05
python3 scripts/visual_runtime.py download
python3 scripts/visual_runtime.py convert --episodes runs/carla-train/episodes
python3 scripts/visual_runtime.py stats --work runs/pi05 --batch 1
python3 scripts/visual_runtime.py check --work runs/pi05 --batch 1
python3 scripts/visual_runtime.py train --work runs/pi05 --batch 1 --steps 4000
```

Use the same experiment, working directory and step budget with `--resume` to resume. Batch size 1 is a starting point for a 24 GB card. Inspect the first real optimizer updates and checkpoint writes. A successful `check` verifies the transformed batch and LoRA shapes.

## 3. Evaluate and train the residual

Start CARLA again, then choose a completed step directory with `params/` and normalization assets.

```bash
python3 scripts/visual_runtime.py serve --checkpoint "$CHECKPOINT"
```

In the CARLA client environment, use the server's local address and run:

```bash
python -m parking.experiment evaluate --backend carla --policy pi05 --seed 100000 --episodes 20 --out runs/pi05-validation
python -m parking.experiment train-rl --backend carla --policy pi05 --steps 30000 --seed 42 --residual-penalty 50 --out runs/carla-sac
python -m parking.experiment evaluate --backend carla --policy pi05 --seed 100000 --episodes 20 --compare-rl --model-dir runs/carla-sac --out runs/carla-sac-validation
python -m parking.report --run runs/carla-sac-validation
python -m parking.experiment evaluate --backend carla --policy pi05 --seed 2000000 --episodes 30 --compare-rl --model-dir runs/carla-sac --out runs/carla-sac-test
```

Compare success, collision and timeout rates on validation before using the residual policy. The test episodes are reserved for the final paired comparison.

## Windows and WSL2 run

The [Windows launcher](../scripts/run_windows_pipeline.ps1) uses PowerShell 7, a dedicated Windows CARLA 0.9.15 server and an Ubuntu 22.04 WSL2 environment. It expects the following layout before launch.

- Extract the Windows server under `D:\ReversePark-VLA\carla-windows` and keep `CARLA_0.9.15.zip` in the run root. Install the Microsoft DirectX June 2010 runtime if legacy DirectX libraries are missing.
- Install the Python 3.10 CARLA client requirements into `D:\ReversePark-VLA\carla-venv-win`. Use CPU PyTorch for this process. The visual trainer uses JAX on CUDA in WSL2.
- Set up the Linux dependencies as above. The launcher uses `/opt/stationnement/pi05-venv/bin/python` and expects the downloaded OpenPI cache at `/mnt/d/ReversePark-VLA/openpi-cache`. Adjust these locations for another machine.
- Start from the repository root with unused ports 2000–2002 and 8019. Use a fresh run directory for new experiments.

```powershell
pwsh -NoProfile -File scripts/run_windows_pipeline.ps1 -RunRoot D:/ReversePark-VLA
```

The launcher checks eight expert rollouts, then attempts 100 training, 20 validation and 30 test demonstrations. The default Prepare stage stops after the data and GPU checks. Train runs 4,000 LoRA steps. Residual starts CARLA and the trained policy for 30,000 SAC steps and paired evaluation. Each stage requires its own command. The expert check uses training seeds 80–87 for calibration. Evaluate generalization on separate seeds.

The Model 3 calibration uses a steering gain of 1.33. At the nominal steering limit, the measured curvature was about 0.185 per meter compared with the bicycle model's 0.247 per meter. Recheck this calibration if changing vehicle physics. The residual penalty of 50 was selected on the CPU validation scenarios. Its effect on π0.5 requires separate closed-loop evaluation.

### Native Linux storage on memory-constrained WSL2

After collecting the three splits, use the native Linux filesystem for conversion, normalization and training. This avoids concurrent checkpoint I/O over the Windows mount. Run the copy commands once from Ubuntu in a fresh directory.

```bash
mkdir -p /opt/stationnement/reversepark
cd /opt/stationnement/reversepark
cp -r /mnt/d/ReversePark-VLA/carla-train/episodes episodes
cp -r /mnt/d/ReversePark-VLA/openpi-cache/openpi-assets/checkpoints/pi05_base/params params
```

From PowerShell in the checkout, reuse the completed camera collections.

```powershell
pwsh -NoProfile -File scripts/run_windows_pipeline.ps1 -ReuseCollections -LinuxStorage /opt/stationnement/reversepark
```

The launcher checks all three original splits again. The native directory contains the converted `lerobot` dataset and the `pi05` work directory. The training log is `pi05/logs/parking_lora/train.log`. The launcher passes the local base weights to the chunked loader and resumes an existing experiment. Use the same training budget and inputs when resuming.


Run each stage separately after preparation. Wait for LoRA training to finish before starting the residual.

```powershell
.\scripts\run_windows_pipeline.ps1 -Stage Train -LinuxStorage /opt/stationnement/reversepark
.\scripts\run_windows_pipeline.ps1 -Stage Residual -LinuxStorage /opt/stationnement/reversepark
```

### Check the RL connection

Run a short CARLA training check before the main residual run if the policy connection timed out.

```powershell
.\scripts\run_windows_pipeline.ps1 -Stage CheckResidual -LinuxStorage /opt/stationnement/reversepark
```

This loads the latest visual checkpoint, waits for the HTTP health check, and runs 270 steps in a timestamped `check-sac-*` directory under the run root. SAC starts updating after 256 steps. The policy server runs inference off the WebSocket event loop to keep responding to pings during JAX compilation. A failed training command stops the pipeline before evaluation. The policy logs are in `pi05-server.err.log` and `pi05-server.out.log` under the run root.
