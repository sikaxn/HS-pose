param([switch]$PackageOnly)

$ErrorActionPreference = 'Stop'
$root = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path
$python = Join-Path $root '.venv\Scripts\python.exe'
if (-not (Test-Path -LiteralPath $python)) {
    throw "Missing virtual environment: $python"
}

Push-Location $root
try {
    if (-not $PackageOnly) {
        & $python -m PyInstaller --noconfirm --clean HS-Pose.spec
        if ($LASTEXITCODE -ne 0) { throw 'PyInstaller failed' }
    }

    $release = Join-Path $root 'dist\HS-Pose'
    if (-not (Test-Path -LiteralPath (Join-Path $release 'HS-Pose.exe'))) {
        throw "Missing PyInstaller output: $release"
    }

    # PyQt5 ships older copies of these VC++ runtimes. If loaded first, they
    # prevent CUDA PyTorch's c10.dll from initializing after AI is enabled.
    # The newer copies at _internal are shared by both Qt and PyTorch.
    foreach ($name in 'MSVCP140.dll', 'MSVCP140_1.dll', 'VCRUNTIME140.dll', 'VCRUNTIME140_1.dll') {
        $shared = Join-Path $release "_internal\$name"
        $qtCopy = Join-Path $release "_internal\PyQt5\Qt5\bin\$name"
        if (-not (Test-Path -LiteralPath $shared)) { throw "Missing shared runtime: $shared" }
        if (Test-Path -LiteralPath $qtCopy) {
            $sharedInfo = (Get-Item -LiteralPath $shared).VersionInfo
            $qtInfo = (Get-Item -LiteralPath $qtCopy).VersionInfo
            $sharedVersion = [version]::new($sharedInfo.FileMajorPart, $sharedInfo.FileMinorPart, $sharedInfo.FileBuildPart, $sharedInfo.FilePrivatePart)
            $qtVersion = [version]::new($qtInfo.FileMajorPart, $qtInfo.FileMinorPart, $qtInfo.FileBuildPart, $qtInfo.FilePrivatePart)
            if ($sharedVersion -lt $qtVersion) { throw "Shared runtime is older than PyQt's copy: $name" }
            Remove-Item -LiteralPath $qtCopy
        }
    }

    & $python release_tools\check_bundle.py $release
    if ($LASTEXITCODE -ne 0) { throw 'Bundled GStreamer check failed' }

    & $python release_tools\prepare_release.py $release
    if ($LASTEXITCODE -ne 0) { throw 'Release preparation failed' }

    $zip = Join-Path $root 'dist\HS-Pose-Windows-x64.zip'
    if (Test-Path -LiteralPath $zip) { Remove-Item -LiteralPath $zip }
    & tar.exe -a -c -f $zip -C (Join-Path $root 'dist') HS-Pose
    if ($LASTEXITCODE -ne 0) { throw 'ZIP creation failed' }
    Get-FileHash -Algorithm SHA256 -LiteralPath $zip | Format-List
}
finally {
    Pop-Location
}
