param([string]$RunRoot='D:/ReversePark-VLA-surround',[int]$Steps=4000,[int]$ResidualSteps=10000,[switch]$ReuseCollections,[string]$LinuxStorage,
      [ValidateRange(1,65536)][int]$Batch=1, [int]$ExampleSeed=100000,
      [ValidateSet('validation','test','challenge','pilot')][string]$Split='validation',
      [ValidateRange(1,10)][int]$ReplanEvery=4,[string]$ResultRoot,
      [ValidateRange(0,2147483647)][int]$KeepPeriod=0,[ValidateRange(0,2147483647)][int]$CheckpointStep,
      [switch]$UseReleasedBase,[string]$Controller,
      [ValidateSet('Install','Demo','Evaluate','Collect','Prepare','Check','Train','Guided','CheckResidual','ValidateVisual','Residual')][string]$Stage='Prepare')
$ErrorActionPreference='Stop'
$PSNativeCommandUseErrorActionPreference=$true
Set-Location (Join-Path $PSScriptRoot '..')
$RunRoot=[IO.Path]::GetFullPath($RunRoot).Replace("\","/")
if (!$ResultRoot) { $ResultRoot=$RunRoot }
$env:PYTHONUTF8='1'
$env:PYTHONDONTWRITEBYTECODE='1'
$env:NO_PROXY="127.0.0.1,localhost,$env:NO_PROXY"
$repo=(Get-Location).Path.Replace("\","/")
$linuxRepo=(wsl.exe -d Ubuntu-22.04 -- wslpath -a $repo).Trim()
$linuxRoot=(wsl.exe -d Ubuntu-22.04 -- wslpath -a $RunRoot).Trim()
$py="$RunRoot/carla-venv-win/Scripts/python.exe"
$weights="$linuxRoot/openpi-cache/openpi-assets/checkpoints/pi05_base/params"
$work="$linuxRoot/pi05"
$datasetHome="$linuxRoot/lerobot"
$episodes="$linuxRoot/carla-train/episodes"
$storage=$RunRoot
if ($LinuxStorage) {
    $work="$LinuxStorage/pi05"
    $datasetHome="$LinuxStorage/lerobot"
    $storage="//wsl.localhost/Ubuntu-22.04$LinuxStorage"
    $weights="$LinuxStorage/params"
    $episodes="$LinuxStorage/episodes"
}
$runtime=@('-d','Ubuntu-22.04','--cd',$linuxRepo,'--','env',"PYTHONPATH=$linuxRepo/vendor/openpi/src:$linuxRepo/vendor/openpi/packages/openpi-client/src:$linuxRepo","OPENPI_DATA_HOME=$linuxRoot/openpi-cache","HF_LEROBOT_HOME=$datasetHome",'XLA_PYTHON_CLIENT_PREALLOCATE=false','PYTHONDONTWRITEBYTECODE=1','/opt/stationnement/pi05-venv/bin/python','-u')
$visual=$runtime+@('pi05_pipeline.py')
$release="$work/released"
function Confirm-Conversion {
    $audit=Get-Content "$RunRoot/data-check/manifest.json" -Raw | ConvertFrom-Json
    $data="$storage/lerobot/local/central_parking_surround"
    $converted=Get-Content "$data/source_manifest.json" -Raw | ConvertFrom-Json
    $info=Get-Content "$data/meta/info.json" -Raw | ConvertFrom-Json
    if (($converted.cameras -join ',') -ne 'front,rear,left,right' -or
        $info.total_episodes -ne $audit.train.total_episodes -or $info.total_frames -ne $audit.train.total_frames -or
        (Compare-Object $audit.train.episodes $converted.sources -Property file,sha256)) {
        throw 'The LeRobot conversion differs from the four-camera training manifest. Use fresh storage.'
    }
}
function Wait-Ready($label,[scriptblock]$predicate,[int]$minutes=180) {
    "Waiting for $label"
    $deadline=(Get-Date).AddMinutes($minutes)
    do { if (& $predicate) { "Ready: $label"; return }; Start-Sleep -Seconds 15 } while ((Get-Date) -lt $deadline)
    throw "Timed out waiting for $label"
}
function Test-Port($port) {
    $client=[Net.Sockets.TcpClient]::new()
    try { $client.Connect('127.0.0.1',$port); return $true }
    catch { return $false }
    finally { $client.Dispose() }
}
function Test-PolicyHealth {
    $client = New-Object System.Net.WebClient
    try {
        $client.Proxy = $null
        return ($client.DownloadString('http://127.0.0.1:8019/healthz').Trim() -eq 'OK')
    } catch { return $false }
    finally { $client.Dispose() }
}
function Start-Carla {
    foreach ($port in 2000,2001,2002) {
        if (Test-Port $port) { throw "CARLA requires an unused dedicated port $port" }
    }
    Start-Process -FilePath $script:carla.FullName -WorkingDirectory $script:carlaRoot -ArgumentList '-RenderOffScreen -nosound -unattended -d3d12 -quality-level=Epic -carla-rpc-port=2000' -WindowStyle Hidden -PassThru
}
function Stop-Owned($p) {
    if ($null -ne $p -and !$p.HasExited) { Stop-Process -InputObject $p; $p.WaitForExit() }
}
$mutex=[Threading.Mutex]::new($false,'ReverseParkVisualPipeline')
if (!$mutex.WaitOne(0)) { throw 'The visual pipeline is already running' }
$server=$null
$policy=$null
try {
    if ($Stage -eq 'Install') {
        & wsl.exe @runtime -m scripts.checkpoint install --base $weights --output $release
        if ($LASTEXITCODE -ne 0) { throw 'Checkpoint verification failed' }
        return
    }
    if ($Stage -eq 'Check') {
        & wsl.exe @visual check --work $work --batch 1 --workers 0 --weights $weights
        if ($LASTEXITCODE -ne 0) { throw 'GPU batch check failed' }
        return
    }
    if ($Stage -eq 'Train') {
        if (!(Test-Path "$storage/pi05/check.json") -or !(Test-Path "$storage/lerobot/local/central_parking_surround/source_manifest.json")) {
            throw 'Prepare the dataset and validate a batch before training.'
        }
        Confirm-Conversion
        $check=Get-Content "$storage/pi05/check.json" -Raw | ConvertFrom-Json
        if (!$check.gpu_available -or !$check.images.right_wrist_0_rgb) {
            throw 'The last setup check did not pass on CUDA with the side cameras enabled.'
        }
        if (!(Test-Path "$storage/pi05/assets/pi05_central_parking_surround/local/central_parking_surround/norm_stats.json")) {
            throw 'Missing normalization statistics.'
        }
        "Starting pi0.5 LoRA training for $Steps steps. Log: $work/logs/parking_lora/train.log"
        $resumeArgs=@()
        if (Test-Path "$storage/pi05/checkpoints/pi05_central_parking_surround/parking_lora") { $resumeArgs=@('--resume') }
        $keepArgs=@()
        if ($KeepPeriod -gt 0) { $keepArgs=@('--keep-period',$KeepPeriod) }
        & wsl.exe @visual train @resumeArgs @keepArgs --work $work --batch $Batch --steps $Steps --workers 0 --weights $weights
        if ($LASTEXITCODE -ne 0) { throw "Training failed ($LASTEXITCODE)" }
        return
    }
    Wait-Ready 'Windows CARLA client' { (Test-Path -LiteralPath $py) -and (Test-Path "$RunRoot/carla-venv-win/Lib/site-packages/carla") -and (Test-Path "$RunRoot/carla-venv-win/Lib/site-packages/stable_baselines3") }
    & $py -c 'import carla, stable_baselines3'
    Wait-Ready 'CARLA Windows extraction' {
        $zip=Get-Item -LiteralPath "$RunRoot/CARLA_0.9.15.zip" -ErrorAction SilentlyContinue
        if (!$zip -or $zip.Length -ne 7755135185) { return $false }
        $script:carla=Get-ChildItem "$RunRoot/carla-windows" -Recurse -File -Filter 'CarlaUE4-Win64-Shipping.exe' -ErrorAction SilentlyContinue | Select-Object -First 1
        $extract=Get-CimInstance Win32_Process -Filter "Name='tar.exe'" | Where-Object CommandLine -Like '*CARLA_0.9.15.zip*'
        return ($null -ne $script:carla -and !$extract)
    }
    $script:carlaRoot=(Get-ChildItem "$RunRoot/carla-windows" -Recurse -File -Filter 'CarlaUE4.exe' | Select-Object -First 1).DirectoryName
    if ($Stage -in 'Collect','Prepare') {
        if ($Stage -eq 'Collect' -or !$ReuseCollections) {
            $server=Start-Carla
            Wait-Ready 'CARLA RPC' { if($server.HasExited){throw "CARLA exited with code $($server.ExitCode)"}; Test-Port 2000 } 5
            & $py -u -m parking.doctor --carla --out "$RunRoot/carla-doctor.json"
            & $py -u -m parking.experiment evaluate --backend carla --policy expert --seed 80 --episodes 8 --out "$RunRoot/carla-expert-check"
            $expert=(Get-Content "$RunRoot/carla-expert-check/evaluation.json" -Raw | ConvertFrom-Json).nominal
            if ($expert.success -lt 0.75 -or $expert.collision -gt 0.25) { throw 'Expert preflight failed; see closed-loop traces' }
            foreach($collection in @(@{name='train';seed=0;n=100},@{name='validation';seed=100000;n=20},@{name='test';seed=2000000;n=30})){
                $folder="$RunRoot/carla-$($collection.name)"
                if (!(Test-Path "$folder/collection.json")) {
                    & $py -u -m parking.experiment demos --backend carla --seed $collection.seed --episodes $collection.n --save-images --out $folder
                }
            }
        }
        Stop-Owned $server
        $server=$null
        & $py -u -m parking.data_check --train "$RunRoot/carla-train/episodes" --validation "$RunRoot/carla-validation/episodes" --test "$RunRoot/carla-test/episodes" --out "$RunRoot/data-check"
        if ($Stage -eq 'Collect') { return }
        Wait-Ready 'the pretrained pi0.5 checkpoint' { Test-Path "$RunRoot/openpi-cache/openpi-assets/checkpoints/pi05_base/params" }
        if (!(Test-Path "$storage/lerobot/local/central_parking_surround/source_manifest.json")) {
            if ($LinuxStorage) {
                & wsl.exe -d Ubuntu-22.04 -- mkdir -p $episodes
                $sourceEpisodes = (wsl.exe -d Ubuntu-22.04 -- wslpath -a "$RunRoot/carla-train/episodes").Trim()
                & wsl.exe -d Ubuntu-22.04 -- cp -a "$sourceEpisodes/." "$episodes/"
            }
            & wsl.exe @visual convert --episodes $episodes
        }
        Confirm-Conversion
        # Normalization only needs CPU arrays. Reserve CUDA for the batch check.
        $statsCommand = foreach ($arg in $visual) {
            $arg
            if ($arg -eq 'env') { 'JAX_PLATFORMS=cpu' }
        }
        & wsl.exe @statsCommand stats --work $work --batch 1 --workers 0
        if ($LASTEXITCODE -ne 0) { throw 'Normalization failed' }
        & wsl.exe @visual check --work $work --batch 1 --workers 0 --weights $weights
        if ($LASTEXITCODE -ne 0) { throw 'GPU batch check failed' }
        return
    }
    $useRelease=$Stage -in 'Demo','Evaluate'
    $warmupArgs=@()
    if (($useRelease -and !$PSBoundParameters.ContainsKey('CheckpointStep')) -or ($Stage -eq 'Guided' -and $UseReleasedBase)) {
        if (!(Test-Path "$storage/pi05/released/params")) { throw 'Run -Stage Install first' }
        $linuxCheckpoint=$release
    } else {
        $checkpointRoot="$storage/pi05/checkpoints/pi05_central_parking_surround/parking_lora"
        $selectStep = $PSBoundParameters.ContainsKey('CheckpointStep')
        $ckpt=Get-ChildItem $checkpointRoot -Directory | Where-Object {
            $_.Name -match '^\d+$' -and
            (Test-Path (Join-Path $_.FullName 'params')) -and
            (Test-Path (Join-Path $_.FullName 'assets/local/central_parking_surround/norm_stats.json')) -and
            (!$selectStep -or [long]$_.Name -eq $CheckpointStep)
        } | Sort-Object { [long]$_.Name } -Descending | Select-Object -First 1
        if (!$ckpt) { throw 'LoRA did not produce a completed checkpoint' }
        $linuxCheckpoint="$work/checkpoints/pi05_central_parking_surround/parking_lora/$($ckpt.Name)"
        $warmup = if ($LinuxStorage) { Get-ChildItem "$storage/episodes" -Filter 'episode_*.npz' | Select-Object -First 1 }
                  else { Get-ChildItem "$RunRoot/carla-train/episodes" -Filter 'episode_*.npz' | Select-Object -First 1 }
        if ($warmup) { $warmupArgs=@('--warmup-episode',"$episodes/$($warmup.Name)") }
    }
    if (Test-Port 8019) { throw 'Policy server requires an unused port 8019' }
    # Bound pinned host memory during restore on WSL2.
    $visual = foreach ($arg in $visual) {
        $arg
        if ($arg -eq 'env') { 'OPENPI_SERIAL_RESTORE=1'; 'XLA_PYTHON_CLIENT_ALLOCATOR=default' }
    }
    $serveArgs=$visual+@('serve','--work',$work,'--batch','1','--port','8019','--checkpoint',$linuxCheckpoint)+$warmupArgs
    $quotedArgs=foreach ($arg in $serveArgs) { if ($arg -match '\s') { '"'+$arg+'"' } else { $arg } }
    $policy=Start-Process -FilePath wsl.exe -ArgumentList $quotedArgs -RedirectStandardOutput "$RunRoot/pi05-server.out.log" -RedirectStandardError "$RunRoot/pi05-server.err.log" -WindowStyle Hidden -PassThru
    Wait-Ready 'the trained policy WebSocket' { if($policy.HasExited){throw 'Policy server exited; inspect pi05-server.err.log'}; Test-PolicyHealth } 15
    $server=Start-Carla
    Wait-Ready 'CARLA RPC after restart' { if($server.HasExited){throw 'CARLA exited after restart'}; Test-Port 2000 } 5
    if ($Stage -eq 'Guided') {
        $guided="$RunRoot/carla-guided"
        & $py -u -m parking.train_guided --steps $ResidualSteps --seed 42 --pi-port 8019 --out $guided
        & $py -u -m parking.experiment evaluate --backend carla --policy pi05 --pi-port 8019 --guided "$guided/residual.npz" --seed 100000 --episodes 20 --out "$guided/validation"
        & $py -u -m parking.report --run "$guided/validation"
        return
    }
    if ($useRelease) {
        if (!$Controller) {
            if ($PSBoundParameters.ContainsKey('CheckpointStep')) {
                $Controller="$RunRoot/carla-guided/residual.npz"
            } else {
                $Controller="$repo/model/policy.npz"
                $expected=(Get-Content "$repo/model/manifest.json" -Raw | ConvertFrom-Json).files.'policy.npz'
                if ((Get-FileHash $Controller).Hash -ne $expected) { throw 'Policy package checksum mismatch' }
            }
        }
        if (!(Test-Path -LiteralPath $Controller)) { throw 'Missing learned SAC controller' }
        $mode=@('--guided',$Controller,'--replan-every',$ReplanEvery)
        if ($Split -in 'challenge','pilot') { $mode+='--challenge' }
        if ($Stage -eq 'Demo') {
            & $py -u -m parking.experiment evaluate --backend carla --policy pi05 --pi-port 8019 @mode --seed $ExampleSeed --episodes 1 --illustrate --out "$ResultRoot/demo-$ExampleSeed"
        } else {
            $start,$count=switch ($Split) {
                validation {100000,20}
                test {2000000,30}
                pilot {300000,8}
                challenge {3000000,32}
            }
            & $py -u -m parking.experiment evaluate --backend carla --policy pi05 --pi-port 8019 @mode --seed $start --episodes $count --out "$ResultRoot/released-$Split"
            & $py -u -m parking.report --run "$ResultRoot/released-$Split"
            & $py -u -m parking.verify_run --run "$ResultRoot/released-$Split"
        }
        return
    }
    if ($Stage -eq 'ValidateVisual') {
        & $py -u -m parking.experiment evaluate --backend carla --policy pi05 --pi-port 8019 --seed 100000 --episodes 20 --out "$RunRoot/carla-visual-validation"
        & $py -u -m parking.report --run "$RunRoot/carla-visual-validation"
        return
    }
    if ($Stage -eq 'CheckResidual') {
        $probeDir = Join-Path $RunRoot ("check-sac-" + (Get-Date -Format 'yyyyMMdd-HHmmss'))
        "Testing SAC in $probeDir"
        & $py -u -m parking.experiment train-rl --backend carla --policy pi05 --pi-port 8019 --seed 42 --steps 270 --residual-profile parking-v1 --residual-penalty 50 --save-rl-every 50 --out $probeDir
        if ($LASTEXITCODE -ne 0) { throw 'SAC preflight failed' }
        return
    }
    'Starting closed-loop residual SAC training'
    & $py -u -m parking.experiment train-rl --backend carla --policy pi05 --pi-port 8019 --seed 42 --steps $ResidualSteps --residual-profile parking-v1 --residual-penalty 50 --save-rl-every 5000 --out "$RunRoot/carla-sac"
    if ($LASTEXITCODE -ne 0) { throw "SAC training failed ($LASTEXITCODE). Check pi05-server.err.log." }
    & $py -u -m parking.experiment evaluate --backend carla --policy pi05 --pi-port 8019 --seed 100000 --episodes 20 --compare-rl --model-dir "$RunRoot/carla-sac" --out "$RunRoot/carla-sac-validation"
    if ($LASTEXITCODE -ne 0) { throw "Policy evaluation failed ($LASTEXITCODE)" }
    $paired=Get-Content "$RunRoot/carla-sac-validation/evaluation.json" -Raw | ConvertFrom-Json
    $winner = 'none'
    if ($paired.nominal.success -gt 0) { $winner = 'nominal' }
    if ($paired.residual.success -gt $paired.nominal.success -and $paired.residual.collision -le $paired.nominal.collision) {
        $winner = 'residual'
    }
    @{selected=$winner;validation=$paired} | ConvertTo-Json -Depth 6 | Set-Content "$RunRoot/policy-selection.json"
    & $py -u -m parking.experiment evaluate --backend carla --policy pi05 --pi-port 8019 --seed 2000000 --episodes 30 --compare-rl --model-dir "$RunRoot/carla-sac" --out "$RunRoot/carla-sac-test"
    if ($LASTEXITCODE -ne 0) { throw "Policy evaluation failed ($LASTEXITCODE)" }
    & $py -u -m parking.report --run "$RunRoot/carla-sac-test"
    if ($LASTEXITCODE -ne 0) { throw "Report generation failed ($LASTEXITCODE)" }
} finally {
    Stop-Owned $policy
    Stop-Owned $server
    $mutex.ReleaseMutex()
    $mutex.Dispose()
}
