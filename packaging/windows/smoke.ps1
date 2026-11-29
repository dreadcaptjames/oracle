# Launch ORACLE.exe, check it serves and answers, and that it is still running afterwards.
param([Parameter(Mandatory)] [string] $Exe)
$ErrorActionPreference = 'Stop'
$log = "$env:LOCALAPPDATA\ORACLE\oracle.log"
$p = Start-Process $Exe -PassThru
$ok = $false
foreach ($i in 1..60) {
  try { Invoke-RestMethod http://127.0.0.1:47777/api/status | Out-Null; $ok = $true; break } catch { Start-Sleep 1 }
  if ($p.HasExited) { break }
}
if (-not $ok) {
  Write-Host "ORACLE did not start (exit code: $($p.ExitCode))"; if (Test-Path $log) { Get-Content $log }; exit 1
}
$r = Invoke-RestMethod -Method Post http://127.0.0.1:47777/api/ask -Body '{"question":"derivative of x^3"}'
Write-Host "answer: $($r.answer)"
if ($r.answer -notmatch '3') { throw "unexpected answer" }
Start-Sleep 10
if ($p.HasExited) { Write-Host "ORACLE exited after starting"; if (Test-Path $log) { Get-Content $log }; exit 1 }
Stop-Process -Id $p.Id -Force
Start-Sleep 2
if (Test-Path $log) { Get-Content $log -Tail 30 }
Write-Host "smoke test passed"
