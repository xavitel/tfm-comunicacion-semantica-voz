[CmdletBinding()]
param(
    [string]$Region = "eu-south-2",
    [string]$InstanceId = "i-0d42b6d90be4caf04"
)

$ErrorActionPreference = "Stop"
$python = "/opt/semantic-voice-communication/experiments/network_robustness/largesc/.venv/bin/python"
$command = @"
set -u
cd /opt/largesc-web/app
PYTHONPATH=/opt/largesc-web/app/src:/opt/largesc-web/site-packages $python -c 'from largesc_mimi_lab.types import ContentKind; print("Import OK:", ContentKind.SPEECH)'
find /opt/largesc-web/app/src -type d -name __pycache__ -prune -exec rm -rf {} +
pid=`$(pgrep -f 'streamlit run app.py --server.port 8502' | head -n 1 || true)
echo "Previous Streamlit PID: `${pid:-none}"
if [ -n "`$pid" ]; then kill "`$pid"; fi
sleep 3
nohup env PYTHONPATH=/opt/largesc-web/app/src:/opt/largesc-web/site-packages LARGESC_PREPARED_DIR=/opt/largesc-web/prepared VOICEEXP_AUDIO_DIR=/opt/largesc-web/library LARGESC_WEB_RUNS_DIR=/opt/largesc-web/runs LARGESC_WEB_LIBRARY_DIR=/opt/largesc-web/saved-tests LARGESC_ECAPA_CACHE=/opt/largesc-web/ecapa-cache $python -m streamlit run app.py --server.port 8502 --server.address 127.0.0.1 --server.fileWatcherType none > /opt/largesc-web/streamlit.log 2>&1 &
sleep 8
pgrep -af 'streamlit run app.py --server.port 8502' || true
tail -n 30 /opt/largesc-web/streamlit.log || true
"@
$parameters = @{ commands = @($command) } | ConvertTo-Json -Compress
$parametersFile = Join-Path $env:TEMP "largesc-restart-parameters.json"
[System.IO.File]::WriteAllText($parametersFile, $parameters, [System.Text.UTF8Encoding]::new($false))
$id = aws ssm send-command --region $Region --instance-ids $InstanceId --document-name AWS-RunShellScript --parameters "file://$parametersFile" --query Command.CommandId --output text
if ($LASTEXITCODE -ne 0 -or [string]::IsNullOrWhiteSpace($id)) { throw "AWS SSM no aceptó el reinicio." }
Write-Host "Reinicio enviado: $id"
Start-Sleep -Seconds 12
aws ssm get-command-invocation --region $Region --command-id $id --instance-id $InstanceId --output json
