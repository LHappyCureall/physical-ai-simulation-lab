[CmdletBinding()]
param(
    [ValidateSet('Verify','Smoke','Full')]
    [string]$Mode = 'Verify',
    [string]$IsaacRoot = $env:ISAAC_SIM_ROOT,
    [string]$AnalysisPython = $env:PROBE_PYTHON,
    [ValidatePattern('^[a-zA-Z0-9][a-zA-Z0-9_-]*$')]
    [string]$RunName = ('run_' + (Get-Date -Format 'yyyyMMdd_HHmmss'))
)

$ErrorActionPreference = 'Stop'
$originalPythonPath = $env:PYTHONPATH
Push-Location -LiteralPath $PSScriptRoot
try {
    if (-not $AnalysisPython) {
        $localEnv = Join-Path $HOME 'miniconda3\envs\orcalab\python.exe'
        if (Test-Path -LiteralPath $localEnv) { $AnalysisPython = $localEnv }
        else { $AnalysisPython = 'python' }
    }
    function Invoke-ProbeAnalysis {
        & $AnalysisPython -B @args
        if ($LASTEXITCODE -ne 0) { throw "Python failed ($LASTEXITCODE) for $args" }
    }

    if (-not $IsaacRoot) { $IsaacRoot = 'C:\omninverse' }
    if ($Mode -eq 'Verify') {
        # V23 and V25 use torch even for CPU replay. Prefer the analysis
        # environment, falling back to the local Kit bundle when available.
        $torchFound = & $AnalysisPython -B -c "import importlib.util; print(int(importlib.util.find_spec('torch') is not None))"
        if ($torchFound -eq '0') {
            $bundle = Join-Path $IsaacRoot 'extsDeprecated\omni.isaac.ml_archive\pip_prebundle'
            if (-not (Test-Path -LiteralPath (Join-Path $bundle 'torch\__init__.py'))) {
                throw 'Install requirements-world.txt in the analysis environment for the V23 and V25 CPU audits.'
            }
            $env:PYTHONPATH = if ($originalPythonPath) { $originalPythonPath + [IO.Path]::PathSeparator + $bundle } else { $bundle }
        }
        Invoke-ProbeAnalysis -m unittest discover -s tests -v
        Invoke-ProbeAnalysis -m probe_push.verify reference
        Invoke-ProbeAnalysis -m probe_push.franka_verify reference/franka/initial
        Invoke-ProbeAnalysis -m probe_push.franka_verify reference/franka
        Invoke-ProbeAnalysis -m probe_push.franka_verify reference/franka/confirm
        Invoke-ProbeAnalysis -m world_lab.audit reference/world
        Invoke-ProbeAnalysis -m visual_lab.audit reference/visual
        Invoke-ProbeAnalysis -m asset_lab.audit reference/assets
        Invoke-ProbeAnalysis -m asset_lab.bay_audit reference/bay
        Invoke-ProbeAnalysis -m scene_lab.audit reference/scene
        Invoke-ProbeAnalysis -m scene_lab.motion_score reference/motion/dev dev
        Invoke-ProbeAnalysis -m scene_lab.motion_score reference/motion/test test
        Invoke-ProbeAnalysis -m scene_lab.motion_jitter reference/motion/test reference/motion/jitter
        Invoke-ProbeAnalysis -m joint_lab.audit reference/joint
        Invoke-ProbeAnalysis -m impact_lab.audit reference/impact
        Invoke-ProbeAnalysis -m graph_lab.audit reference/graph
        Invoke-ProbeAnalysis -m pose_lab.audit reference/pose
        Invoke-ProbeAnalysis -m unified_lab.audit reference/unified
        Invoke-ProbeAnalysis -m object_lab.audit reference/objects
        Invoke-ProbeAnalysis -m constrained_lab.audit reference/constrained
        Invoke-ProbeAnalysis -m spatial_lab.audit reference/spatial
        Invoke-ProbeAnalysis -m recursive_lab.audit reference/recursive
        Invoke-ProbeAnalysis -m implicit_lab.audit reference/implicit
        Invoke-ProbeAnalysis -m coupled_lab.audit reference/coupled
        Invoke-ProbeAnalysis -m adjoint_lab.audit reference/adjoint
        Invoke-ProbeAnalysis -m shooting_lab.audit reference/shooting
        Invoke-ProbeAnalysis -m fidelity_lab.audit reference/fidelity
        Invoke-ProbeAnalysis -m reach_lab.audit reference/reach
        return
    }

    $kitPython = Join-Path $IsaacRoot 'python.bat'
    if (-not (Test-Path -LiteralPath $kitPython)) {
        throw 'Set ISAAC_SIM_ROOT to the Isaac Sim folder containing python.bat.'
    }
    if ($Mode -eq 'Full') {
        Invoke-ProbeAnalysis -c 'import numpy, mujoco, matplotlib'
    }
    $runs = Join-Path $PSScriptRoot 'runs'
    New-Item -Path $runs -ItemType Directory -Force | Out-Null
    $out = Join-Path $runs $RunName
    if (Test-Path -LiteralPath $out) { throw "Already exists. Choose a new RunName for $out" }

    function Invoke-ProbeKit([string]$Job, [string]$Marker) {
        $log = Join-Path $runs ($RunName + '_' + $Job + '.log')
        Write-Host "Starting Isaac Sim $Job. Log at $log"
        & $kitPython -B -u (Join-Path $PSScriptRoot 'isaac_run.py') $Job --out $out *> $log
        if ($LASTEXITCODE -ne 0 -or -not (Test-Path -LiteralPath (Join-Path $out $Marker))) {
            Get-Content -LiteralPath $log -Tail 20
            throw "Kit did not finish $Job. See $log"
        }
    }
    if ($Mode -eq 'Smoke') {
        Invoke-ProbeKit 'smoke' 'isaac_complete.txt'
        Write-Host "Diagnostic scenes and traces at $out"
        return
    }
    Invoke-ProbeKit 'run' 'isaac_complete.txt'
    Invoke-ProbeAnalysis -m probe_push.experiment $out
    Invoke-ProbeKit 'followup' 'followup_complete.txt'
    Invoke-ProbeAnalysis -m probe_push.followup $out
    Invoke-ProbeAnalysis -m probe_push.verify $out
    Invoke-ProbeAnalysis -m probe_push.report $out
    Invoke-ProbeAnalysis -m probe_push.figure $out
    Invoke-ProbeKit 'validate' 'usd_complete.txt'
    Write-Host "Run complete. Open $(Join-Path $out 'replay.html')"
} finally {
    $env:PYTHONPATH = $originalPythonPath
    Pop-Location
}
