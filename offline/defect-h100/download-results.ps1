param(
    [Parameter(Mandatory=$true)][string]$PodHost,
    [Parameter(Mandatory=$true)][int]$Port,
    [Parameter(Mandatory=$true)][string]$Destination,
    [string]$KeyPath="$HOME\.ssh\id_ed25519",
    [string]$RemoteDirectory="/workspace/TRAXIS/outputs/defect-h100-study"
)
# Explicit manual file transfer only. Never changes pod lifecycle.
$ErrorActionPreference="Stop"
New-Item -ItemType Directory -Force -Path $Destination | Out-Null
& scp -r -P $Port -i $KeyPath "root@${PodHost}:$RemoteDirectory" $Destination
if ($LASTEXITCODE -ne 0) { throw "Transfer failed. Completed remote results were left untouched." }
$RunFolderName=($RemoteDirectory.TrimEnd('/') -split '/')[-1]
& python -m examples.verify_defect_archive --directory (Join-Path $Destination $RunFolderName)
if ($LASTEXITCODE -ne 0) { throw "Copied files need verification. Remote data and pod state were left untouched." }
Write-Output "Results copied and verified. Pod state was not changed."
