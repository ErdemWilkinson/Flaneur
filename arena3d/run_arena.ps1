# Launch Flaneur 3D Flight Arena (native Python or WSL fallback via FLANEUR_PYTHON env)
$port = 8765
$serverPath = Join-Path $PSScriptRoot "server.py"
$python = if ($env:FLANEUR_PYTHON) { $env:FLANEUR_PYTHON } else { "python" }
Start-Process "http://127.0.0.1:$port"
& $python $serverPath --port $port
