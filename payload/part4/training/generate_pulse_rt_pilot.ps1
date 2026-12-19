param(
    [Parameter(Mandatory = $true)]
    [string]$BlenderExe,
    [Parameter(Mandatory = $true)]
    [string]$OutputData,
    [switch]$ConfirmGeneratedContentRights,
    [int]$Resolution = 128,
    [int]$NoisySpp = 4,
    [int]$ReferenceSpp = 64,
    [int]$TrainScenes = 6,
    [int]$ValidationScenes = 2,
    [int]$TestScenes = 2
)
$ErrorActionPreference = "Stop"
if (-not (Test-Path -LiteralPath $BlenderExe -PathType Leaf)) { throw "Blender executable not found: $BlenderExe" }
if (-not $ConfirmGeneratedContentRights) {
    throw "Inspect the procedural-scene generator and confirm your rights for commercial use and ML training; then pass -ConfirmGeneratedContentRights."
}
if ($Resolution -lt 64 -or ($Resolution % 64) -ne 0) { throw "Resolution must be a multiple of 64." }
if ($NoisySpp -lt 1 -or $ReferenceSpp -le $NoisySpp) { throw "Reference SPP must exceed noisy SPP." }
if ($TrainScenes -lt 1 -or $ValidationScenes -lt 1 -or $TestScenes -lt 1) {
    throw "TrainScenes, ValidationScenes and TestScenes must all be at least one."
}
if ($TestScenes -lt 100) {
    Write-Warning "The independent test split has fewer than 100 scenes and will not pass the RTX Neural research coverage gate."
}

$TrainingDir = $PSScriptRoot
$SceneGenerator = Join-Path $TrainingDir "generate_pulse_rt_scene.py"
$RenderScript = Join-Path $TrainingDir "render_blender_rt_denoise.py"
$AuditScript = Join-Path $TrainingDir "audit_rt_denoise_dataset.py"
foreach ($Path in @($SceneGenerator, $RenderScript, $AuditScript)) {
    if (-not (Test-Path -LiteralPath $Path -PathType Leaf)) { throw "Required PULSE script missing: $Path" }
}
$OutputData = [System.IO.Path]::GetFullPath($OutputData)
New-Item -ItemType Directory -Force -Path $OutputData | Out-Null
if (Test-Path -LiteralPath (Join-Path $OutputData "rt_denoise_manifest.json")) {
    throw "Output folder already has an RTX manifest. Use a new empty folder for this pilot."
}
$Workspace = Join-Path $env:TEMP ("pulse-rt-pilot-" + [guid]::NewGuid().ToString("N"))
New-Item -ItemType Directory -Force -Path $Workspace | Out-Null

$Scenes = @()
$TrainStyles = @("studio", "warm", "cool", "industrial", "neon")
$ValStyles = @("warm", "cool", "studio", "neon", "industrial")
$TestStyles = @("industrial", "neon", "cool", "warm", "studio")
for ($i = 1; $i -le $TrainScenes; $i++) {
    $style = $TrainStyles[($i - 1) % $TrainStyles.Count]
    $Scenes += [pscustomobject]@{ Split = "train"; SceneId = "pulse-proc-train-$i"; Seed = 1100 + $i; Style = $style }
}
for ($i = 1; $i -le $ValidationScenes; $i++) {
    $style = $ValStyles[($i - 1) % $ValStyles.Count]
    $Scenes += [pscustomobject]@{ Split = "validation"; SceneId = "pulse-proc-validation-$i"; Seed = 2200 + $i; Style = $style }
}
for ($i = 1; $i -le $TestScenes; $i++) {
    $style = $TestStyles[($i - 1) % $TestStyles.Count]
    $Scenes += [pscustomobject]@{ Split = "test"; SceneId = "pulse-proc-test-$i"; Seed = 3300 + $i; Style = $style }
}

try {
    foreach ($Scene in $Scenes) {
        $BlendFile = Join-Path $Workspace ($Scene.SceneId + ".blend")
        Write-Host ""
        Write-Host "[PULSE RTX] Generate $($Scene.SceneId) ($($Scene.Split))"
        & $BlenderExe --background --factory-startup --python $SceneGenerator -- --output $BlendFile --seed $Scene.Seed --style $Scene.Style --resolution $Resolution --objects 16 --cycles-device CPU
        if ($LASTEXITCODE -ne 0) { throw "Scene generation failed for $($Scene.SceneId), exit $LASTEXITCODE." }

        Write-Host "[PULSE RTX] Render low/high SPP pairs for $($Scene.SceneId)"
        & $BlenderExe --background $BlendFile --python $RenderScript -- --output $OutputData --scene-id $Scene.SceneId --source-group-id $Scene.SceneId --split $Scene.Split --source-url "https://github.com/brawlstarsssss4567-crypto/pulse-hud/blob/pulse-black-hole-foundation/payload/part4/training/generate_pulse_rt_scene.py" --attribution "PULSE Procedural Scene Generator; no third-party assets loaded" --license "CC0-1.0 (procedural output; user-confirmed)" --commercial-use-allowed --training-use-confirmed --noisy-spp $NoisySpp --reference-spp $ReferenceSpp --resolution-x $Resolution --resolution-y $Resolution --radiance-peak 64 --depth-far 100
        if ($LASTEXITCODE -ne 0) { throw "Render capture failed for $($Scene.SceneId), exit $LASTEXITCODE." }
        Remove-Item -LiteralPath $BlendFile -Force
    }

    Write-Host ""
    Write-Host "[PULSE RTX] Audit the pilot dataset"
    & $BlenderExe --background --python $AuditScript -- --data $OutputData --output (Join-Path $OutputData "rt_denoise_audit.json")
    if ($LASTEXITCODE -ne 0) { throw "RTX dataset audit failed, exit $LASTEXITCODE." }
    Write-Host ""
    Write-Host "[PULSE RTX] Pilot dataset ready at $OutputData"
}
finally {
    if (Test-Path -LiteralPath $Workspace) { Remove-Item -LiteralPath $Workspace -Recurse -Force }
}
