# Launch Flaneur 3D Flight Arena (WSL Python backend + default browser)
$port = 8765
Start-Process "http://127.0.0.1:$port"
wsl -d Ubuntu-22.04 -e bash -lc "/opt/tfgpu/bin/python '/mnt/c/Users/erdem/OneDrive/Masaüstü/AI EĞİTİM/Posibrain/arena3d/server.py' --port $port"
