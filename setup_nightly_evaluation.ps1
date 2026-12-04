param(
    [datetime]$At = '23:00'
)

$ErrorActionPreference = 'Stop'
$project = $PSScriptRoot
$python = Join-Path $project '.venv\Scripts\python.exe'
$runner = Join-Path $project 'evaluate_nightly.py'
foreach ($required in @($python, $runner, (Join-Path $project 'rag.py'), (Join-Path $project 'gold_questions_50.csv'))) {
    if (-not (Test-Path -LiteralPath $required -PathType Leaf)) {
        throw "Required file missing: $required"
    }
}

$taskName = 'NIST RAG Nightly Evaluation'
if (Get-ScheduledTask -TaskName $taskName -ErrorAction SilentlyContinue) {
    throw "The task '$taskName' already exists. Edit its trigger in Task Scheduler."
}

$action = New-ScheduledTaskAction -Execute $python -Argument ('-X utf8 -u "{0}"' -f $runner) -WorkingDirectory $project
$trigger = New-ScheduledTaskTrigger -Daily -At $At
$settings = New-ScheduledTaskSettingsSet -StartWhenAvailable -MultipleInstances IgnoreNew
$account = [System.Security.Principal.WindowsIdentity]::GetCurrent().Name
$principal = New-ScheduledTaskPrincipal -UserId $account -LogonType Interactive

Register-ScheduledTask -TaskName $taskName -Action $action -Trigger $trigger -Settings $settings -Principal $principal | Out-Null
Write-Host ("Registered '{0}' for {1} local time. Keep Windows signed in and Ollama running." -f $taskName, $At.ToString('HH:mm'))
