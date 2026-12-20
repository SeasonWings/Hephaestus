# Build a local comparison player without opening the user's working project.
[CmdletBinding()]
param(
    [Parameter(Mandatory)] [string] $Hitomiri,
    [Parameter(Mandatory)] [string] $Editor,
    [Parameter(Mandatory)] [string] $Work
)
$ErrorActionPreference = 'Stop'
$source = (Resolve-Path -LiteralPath (Join-Path $Hitomiri 'Unity')).Path
$editorPath = (Resolve-Path -LiteralPath $Editor).Path
$workPath = $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($Work)
$project = Join-Path $workPath 'Unity'
if ($workPath.StartsWith($source + '\', [StringComparison]::OrdinalIgnoreCase) -or
    $workPath -eq $source -or (Test-Path -LiteralPath $project)) {
    throw 'Use a fresh -Work folder outside the HITOMIRI Unity project.'
}
$version = Get-Content -LiteralPath (Join-Path $source 'ProjectSettings\ProjectVersion.txt') -First 1
if ($version -ne 'm_EditorVersion: 6000.3.27f2' -or
    (Get-Item -LiteralPath $editorPath).VersionInfo.FileVersion -notlike '6000.3.27.*') {
    throw 'Use the pinned Unity 6000.3.27f2 Editor and a matching HITOMIRI checkout.'
}
New-Item -ItemType Directory -Path $project -Force | Out-Null
foreach ($part in @('Assets', 'Packages', 'ProjectSettings')) {
    $folder = Join-Path $source $part
    Copy-Item -LiteralPath $folder -Destination $project -Recurse -Force
}
$assets = Join-Path $project 'Assets\HITOMIRI'
Copy-Item -LiteralPath (Join-Path $PSScriptRoot 'BuildCapture.cs') -Destination (Join-Path $assets 'Editor')
Copy-Item -LiteralPath (Join-Path $PSScriptRoot 'HephaestusCapture.cs') -Destination (Join-Path $assets 'Validation')
$profile = Join-Path $workPath 'userdata'
$log = Join-Path $workPath 'build.log'
New-Item -ItemType Directory -Path $profile -Force | Out-Null
$arguments = @(
    '-batchmode', '-force-d3d11', '-projectPath', ('"{0}"' -f $project), '-buildTarget', 'Win64',
    '-logFile', ('"{0}"' -f $log), '-hitomiri-data-root', ('"{0}"' -f $profile),
    '-executeMethod', 'Hephaestus.Validation.BuildCapture.Build', '-quit'
)
$process = Start-Process -FilePath $editorPath -WorkingDirectory $project -WindowStyle Hidden -ArgumentList $arguments -PassThru -Wait
$player = Join-Path $project 'Builds\Capture\HITOMIRI.exe'
if ($process.ExitCode -ne 0 -or -not (Test-Path -LiteralPath $player -PathType Leaf) -or
    -not (Select-String -LiteralPath $log -SimpleMatch -Pattern 'HITOMIRI field probe built.' -Quiet)) {
    throw "Player build failed. See $log"
}
Write-Output $player
