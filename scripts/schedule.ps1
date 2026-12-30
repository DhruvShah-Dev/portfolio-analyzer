# Adds two tasks to Windows Task Scheduler that keep the US portfolio analyzer up to date. Run again after changing a time.
#   powershell -ExecutionPolicy Bypass -File scripts\schedule.ps1            add or replace
#   powershell -ExecutionPolicy Bypass -File scripts\schedule.ps1 -Remove    take them away
# Times are this computer's time and assume New York. They run only while you are logged in (a locked screen is fine).
param([switch]$Remove)
$root = Split-Path $PSScriptRoot
$tasks = @(
    @{ Name = 'Portfolio US update'; Mode = 'main';  At = '6:30pm'; Days = 'Monday','Tuesday','Wednesday','Thursday','Friday' }
    @{ Name = 'Portfolio US check';  Mode = 'check'; At = '8:00am'; Days = 'Tuesday','Wednesday','Thursday','Friday','Saturday' }
)
foreach ($t in $tasks) {
    if (Get-ScheduledTask -TaskName $t.Name -ErrorAction SilentlyContinue) { Unregister-ScheduledTask -TaskName $t.Name -Confirm:$false }
    if ($Remove) { "removed $($t.Name)"; continue }
    $python = (Get-Command pythonw.exe -ErrorAction Stop).Source
    $action = New-ScheduledTaskAction -Execute $python -Argument "`"$root\scripts\auto.py`" $($t.Mode)" -WorkingDirectory $root
    $trigger = New-ScheduledTaskTrigger -Weekly -DaysOfWeek $t.Days -At $t.At
    $settings = New-ScheduledTaskSettingsSet -WakeToRun -StartWhenAvailable -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries -MultipleInstances IgnoreNew -ExecutionTimeLimit (New-TimeSpan -Hours 6)
    Register-ScheduledTask -TaskName $t.Name -Action $action -Trigger $trigger -Settings $settings -Description "Updates the US portfolio analyzer: scripts\auto.py $($t.Mode)" -ErrorAction Stop | Out-Null
    "added $($t.Name): $($t.At), $($t.Days -join ' ')"
}
