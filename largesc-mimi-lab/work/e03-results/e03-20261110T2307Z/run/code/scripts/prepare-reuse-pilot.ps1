& python "$PSScriptRoot\prepare-reuse-pilot.py"
if ($LASTEXITCODE -ne 0) { throw "No se pudo generar el corpus sintético del piloto." }
