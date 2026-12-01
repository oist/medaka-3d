# Keep already-running Astra graph owners at the same below-normal priority.
# Old worker modules predate the corrected 64-bit ctypes HANDLE declaration.
$ErrorActionPreference = 'Stop'
$astraRoot = $PSScriptRoot
$astraGraphRoot = Join-Path $astraRoot '_outputs/models/graphs'
$astraExpected = Import-Csv -LiteralPath (Join-Path $astraRoot '_outputs/results/tables/execution_graph_audit.csv')
$astraAuditPath = Join-Path $astraRoot '_outputs/checks/priority_watch.jsonl'
[System.Diagnostics.Process]::GetCurrentProcess().PriorityClass = 'BelowNormal'
while ($true) {
    foreach ($astraLock in Get-ChildItem -LiteralPath $astraGraphRoot -Filter '*.lock') {
        if (-not (Test-Path -LiteralPath $astraLock.FullName)) { continue }
        $astraOwnerText = Get-Content -LiteralPath $astraLock.FullName -ErrorAction SilentlyContinue
        if (-not $astraOwnerText) { continue }
        $astraOwnerPid = [int]$astraOwnerText
        $astraOwner = Get-Process -Id $astraOwnerPid -ErrorAction SilentlyContinue
        if ($null -eq $astraOwner) { continue }
        if ($astraOwner.StartTime -gt $astraLock.CreationTime) { continue }
        if ($astraOwner.PriorityClass -ne 'BelowNormal') {
            $astraBefore = [string]$astraOwner.PriorityClass
            $astraOwner.PriorityClass = 'BelowNormal'
            [pscustomobject]@{time=[DateTime]::UtcNow.ToString('o');job=$astraLock.BaseName;pid=$astraOwnerPid;before=$astraBefore;after=[string]$astraOwner.PriorityClass} |
                ConvertTo-Json -Compress | Add-Content -LiteralPath $astraAuditPath -Encoding utf8
        }
    }
    $astraPending = @($astraExpected | Where-Object {
        -not (Test-Path -LiteralPath (Join-Path $astraGraphRoot ($_.graph_key+'.json'))) -or
        -not (Test-Path -LiteralPath (Join-Path $astraGraphRoot ($_.graph_key+'.npz')))
    })
    if ($astraPending.Count -eq 0) { break }
    Start-Sleep -Seconds 10
}
Write-Output 'All registered graph artifacts are present; Astra priority watcher finished.'
