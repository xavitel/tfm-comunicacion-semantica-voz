[CmdletBinding()]
param(
    [string]$Region = "eu-south-2",
    [string]$InstanceId = "i-0d42b6d90be4caf04",
    [int]$LocalPort = 8502,
    [int]$RemotePort = 8502,
    [int]$SsmWaitSeconds = 600
)

$ErrorActionPreference = "Stop"
$identity = aws sts get-caller-identity --output json | ConvertFrom-Json
Write-Host "AWS: $($identity.Arn)"

function Get-InstanceState {
    return (aws ec2 describe-instances --region $Region --instance-ids $InstanceId --query "Reservations[0].Instances[0].State.Name" --output text).Trim()
}

$state = Get-InstanceState
Write-Host "Estado EC2 detectado: $state"
switch ($state) {
    "running" {
        Write-Host "La VM ya está arrancada; se reutilizará."
    }
    "pending" {
        Write-Host "La VM ya está arrancando; esperando a que termine…"
        aws ec2 wait instance-running --region $Region --instance-ids $InstanceId
    }
    "stopping" {
        Write-Host "La VM se está deteniendo; esperando para arrancarla de nuevo…"
        aws ec2 wait instance-stopped --region $Region --instance-ids $InstanceId
        aws ec2 start-instances --region $Region --instance-ids $InstanceId --output text | Out-Null
        aws ec2 wait instance-running --region $Region --instance-ids $InstanceId
    }
    "stopped" {
        Write-Host "La VM está detenida; arrancándola…"
        aws ec2 start-instances --region $Region --instance-ids $InstanceId --output text | Out-Null
        aws ec2 wait instance-running --region $Region --instance-ids $InstanceId
    }
    default {
        throw "La VM está en estado '$state'. No es seguro iniciar el laboratorio desde ese estado."
    }
}

$deadline = (Get-Date).AddSeconds($SsmWaitSeconds)
$online = ""
do {
    Start-Sleep -Seconds 5
    $online = (aws ssm describe-instance-information --region $Region --filters "Key=InstanceIds,Values=$InstanceId" --query "InstanceInformationList[0].PingStatus" --output text 2>$null).Trim()
    if ($online -eq "Online") { break }
    Write-Host "Esperando a SSM… estado actual: $online"
} while ((Get-Date) -lt $deadline)

if ($online -ne "Online") {
    $health = aws ec2 describe-instance-status --region $Region --instance-ids $InstanceId --include-all-instances --query "InstanceStatuses[0].{system:SystemStatus.Status,instance:InstanceStatus.Status}" --output json
    throw "La VM está arrancada pero SSM no se ha conectado tras $SsmWaitSeconds segundos. Salud EC2: $health"
}
Write-Host "SSM está Online."

$remote = @"
cd /opt/semantic-voice-communication/experiments/network_robustness/largesc
if [ ! -f /opt/largesc-web/app/app.py ]; then echo 'Ejecuta publish-largesc-lab.ps1 antes del primer arranque.'; exit 2; fi
# The bracketed pattern matches Streamlit but not this SSM shell command.
# Without it, pkill can terminate the deploy shell before it starts the new app.
pkill -f '[s]treamlit run app.py.*8502' || true
cd /opt/largesc-web/app
nohup env PYTHONPATH=/opt/largesc-web/app/src:/opt/largesc-web/site-packages LARGESC_PREPARED_DIR=/opt/largesc-web/prepared VOICEEXP_AUDIO_DIR=/opt/largesc-web/library LARGESC_WEB_RUNS_DIR=/opt/largesc-web/runs LARGESC_WEB_LIBRARY_DIR=/opt/largesc-web/saved-tests LARGESC_ECAPA_CACHE=/opt/largesc-web/ecapa-cache /opt/semantic-voice-communication/experiments/network_robustness/largesc/.venv/bin/python -m streamlit run app.py --server.port 8502 --server.address 127.0.0.1 --server.fileWatcherType none > /opt/largesc-web/streamlit.log 2>&1 &
"@
$parametersFile = Join-Path $env:TEMP "largesc-ssm-commands-$PID.json"
try {
    @{ commands = @($remote) } | ConvertTo-Json -Depth 4 -Compress |
        Set-Content -LiteralPath $parametersFile -Encoding ascii
    $command = aws ssm send-command --region $Region --instance-ids $InstanceId --document-name AWS-RunShellScript --parameters "file://$parametersFile" --query Command.CommandId --output text
    if ($LASTEXITCODE -ne 0 -or [string]::IsNullOrWhiteSpace($command)) {
        throw "No se pudo solicitar el arranque del servidor en la VM."
    }
} finally {
    Remove-Item -LiteralPath $parametersFile -ErrorAction SilentlyContinue
}
Write-Host "Servidor solicitado: $command"
Write-Host "Abriendo túnel local http://localhost:$LocalPort"
# Session Manager 1.2.835 can hang while connecting its internal AF_UNIX
# socket on Windows, before opening LocalPort. A socket path longer than
# the AF_UNIX limit makes its NewListener use the built-in TCP fallback.
# Scope the temporary directory override to this tunnel process only.
$tunnelTemp = Join-Path $env:LOCALAPPDATA "VoiceExp\ssm-tunnel\temporary-files-for-windows-port-forwarding-with-tcp-fallback"
New-Item -ItemType Directory -Path $tunnelTemp -Force | Out-Null
$previousTemp = $env:TEMP
$previousTmp = $env:TMP
$previousPath = $env:PATH
try {
    $env:TEMP = $tunnelTemp
    $env:TMP = $tunnelTemp
    $env:PATH = "C:\Program Files\Amazon\SessionManagerPlugin\bin;" + $env:PATH
    aws ssm start-session --region $Region --target $InstanceId --document-name AWS-StartPortForwardingSession --parameters "portNumber=$RemotePort,localPortNumber=$LocalPort"
    if ($LASTEXITCODE -ne 0) {
        throw "El túnel SSM terminó con un error."
    }
} finally {
    $env:TEMP = $previousTemp
    $env:TMP = $previousTmp
    $env:PATH = $previousPath
}
