# Run the publish hub runner at every Windows logon. It starts the Chrome bridge itself when needed.
# Run from the checkout that holds media_overload.env and the social credentials.
$repo = Split-Path -Parent $PSScriptRoot
$python = Join-Path $repo "agentic\.venv\Scripts\pythonw.exe"
if (-not (Test-Path $python)) { throw "Python not found: $python" }

$action = New-ScheduledTaskAction -Execute $python -Argument "-m agentic.app.publish_hub watch" -WorkingDirectory $repo
$trigger = New-ScheduledTaskTrigger -AtLogOn -User "$env:USERDOMAIN\$env:USERNAME"
$settings = New-ScheduledTaskSettingsSet -ExecutionTimeLimit ([TimeSpan]::Zero) -MultipleInstances IgnoreNew `
    -RestartCount 3 -RestartInterval (New-TimeSpan -Minutes 5) -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries

Register-ScheduledTask -TaskName "mediaoverload-publish-hub" -Action $action -Trigger $trigger -Settings $settings -Force | Out-Null
Start-ScheduledTask -TaskName "mediaoverload-publish-hub"
Write-Output "Registered and started mediaoverload-publish-hub; log: $repo\logs\publish_hub.log"
