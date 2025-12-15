"""
Web dashboard application.

This module provides a web-based dashboard for monitoring
hydrofoil simulations in real-time.
"""

from pathlib import Path

# HTML template for the dashboard
DASHBOARD_HTML = """
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Hydrofoil Electric Boat Dashboard</title>
    <style>
        * { margin: 0; padding: 0; box-sizing: border-box; }
        body {
            font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
            background: #1a1a2e;
            color: #eee;
            min-height: 100vh;
        }
        .header {
            background: #16213e;
            padding: 1rem 2rem;
            border-bottom: 2px solid #0f3460;
        }
        .header h1 { font-size: 1.5rem; color: #e94560; }
        .container { display: grid; grid-template-columns: 1fr 300px; gap: 1rem; padding: 1rem; }
        .main-panel { display: grid; grid-template-rows: auto 1fr; gap: 1rem; }
        .gauge-row { display: grid; grid-template-columns: repeat(4, 1fr); gap: 1rem; }
        .gauge {
            background: #16213e;
            border-radius: 8px;
            padding: 1rem;
            text-align: center;
        }
        .gauge-value { font-size: 2rem; font-weight: bold; color: #e94560; }
        .gauge-label { font-size: 0.8rem; color: #888; margin-top: 0.5rem; }
        .gauge-unit { font-size: 1rem; color: #666; }
        .visualization {
            background: #16213e;
            border-radius: 8px;
            min-height: 400px;
            position: relative;
        }
        .sidebar { display: flex; flex-direction: column; gap: 1rem; }
        .panel {
            background: #16213e;
            border-radius: 8px;
            padding: 1rem;
        }
        .panel h3 {
            font-size: 0.9rem;
            color: #888;
            margin-bottom: 1rem;
            text-transform: uppercase;
        }
        .control-group { margin-bottom: 1rem; }
        .control-group label { display: block; margin-bottom: 0.5rem; font-size: 0.85rem; }
        .slider { width: 100%; }
        .btn {
            width: 100%;
            padding: 0.75rem;
            border: none;
            border-radius: 4px;
            cursor: pointer;
            font-weight: bold;
            margin-bottom: 0.5rem;
        }
        .btn-primary { background: #e94560; color: white; }
        .btn-secondary { background: #0f3460; color: white; }
        .status-list { list-style: none; }
        .status-list li {
            display: flex;
            justify-content: space-between;
            padding: 0.5rem 0;
            border-bottom: 1px solid #0f3460;
        }
        .status-value { color: #e94560; font-weight: bold; }
        #canvas { width: 100%; height: 100%; }
        .connection-status {
            position: fixed;
            bottom: 1rem;
            right: 1rem;
            padding: 0.5rem 1rem;
            border-radius: 4px;
            font-size: 0.8rem;
        }
        .connected { background: #1e8449; }
        .disconnected { background: #922b21; }
    </style>
</head>
<body>
    <div class="header">
        <h1>Hydrofoil Electric Boat Dashboard</h1>
    </div>

    <div class="container">
        <div class="main-panel">
            <div class="gauge-row">
                <div class="gauge">
                    <div class="gauge-value" id="speed">0.0</div>
                    <div class="gauge-unit">m/s</div>
                    <div class="gauge-label">SPEED</div>
                </div>
                <div class="gauge">
                    <div class="gauge-value" id="height">0.00</div>
                    <div class="gauge-unit">m</div>
                    <div class="gauge-label">RIDE HEIGHT</div>
                </div>
                <div class="gauge">
                    <div class="gauge-value" id="power">0</div>
                    <div class="gauge-unit">kW</div>
                    <div class="gauge-label">POWER</div>
                </div>
                <div class="gauge">
                    <div class="gauge-value" id="battery">100</div>
                    <div class="gauge-unit">%</div>
                    <div class="gauge-label">BATTERY</div>
                </div>
            </div>

            <div class="visualization">
                <canvas id="canvas"></canvas>
            </div>
        </div>

        <div class="sidebar">
            <div class="panel">
                <h3>Controls</h3>
                <div class="control-group">
                    <label>Throttle: <span id="throttle-value">50</span>%</label>
                    <input type="range" class="slider" id="throttle" min="0" max="100" value="50">
                </div>
                <div class="control-group">
                    <label>Steering: <span id="steering-value">0</span></label>
                    <input type="range" class="slider" id="steering" min="-100" max="100" value="0">
                </div>
                <button class="btn btn-primary" id="start-btn">Start Simulation</button>
                <button class="btn btn-secondary" id="stop-btn">Stop</button>
            </div>

            <div class="panel">
                <h3>Status</h3>
                <ul class="status-list">
                    <li>
                        <span>Mode</span>
                        <span class="status-value" id="mode">Displacement</span>
                    </li>
                    <li>
                        <span>Pitch</span>
                        <span class="status-value" id="pitch">0.0°</span>
                    </li>
                    <li>
                        <span>Roll</span>
                        <span class="status-value" id="roll">0.0°</span>
                    </li>
                    <li>
                        <span>Distance</span>
                        <span class="status-value" id="distance">0 m</span>
                    </li>
                    <li>
                        <span>Time</span>
                        <span class="status-value" id="time">0:00</span>
                    </li>
                </ul>
            </div>

            <div class="panel">
                <h3>Energy</h3>
                <ul class="status-list">
                    <li>
                        <span>Energy Used</span>
                        <span class="status-value" id="energy">0 Wh</span>
                    </li>
                    <li>
                        <span>Efficiency</span>
                        <span class="status-value" id="efficiency">- Wh/km</span>
                    </li>
                    <li>
                        <span>Range</span>
                        <span class="status-value" id="range">- km</span>
                    </li>
                </ul>
            </div>
        </div>
    </div>

    <div class="connection-status disconnected" id="connection">Disconnected</div>

    <script>
        // Dashboard JavaScript
        const API_BASE = window.location.origin + '/api';
        let simId = null;
        let updateInterval = null;
        let distance = 0;
        let energyUsed = 0;

        // Initialize
        document.getElementById('throttle').addEventListener('input', (e) => {
            document.getElementById('throttle-value').textContent = e.target.value;
            sendControl();
        });

        document.getElementById('steering').addEventListener('input', (e) => {
            document.getElementById('steering-value').textContent = e.target.value;
            sendControl();
        });

        document.getElementById('start-btn').addEventListener('click', startSimulation);
        document.getElementById('stop-btn').addEventListener('click', stopSimulation);

        async function startSimulation() {
            try {
                // Create simulation
                const response = await fetch(API_BASE + '/simulations', {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify({ duration: 300 })
                });
                const data = await response.json();
                simId = data.id;

                // Start it
                await fetch(API_BASE + '/simulations/' + simId + '/start', {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify({ throttle: document.getElementById('throttle').value / 100 })
                });

                setConnected(true);
                startUpdates();
            } catch (err) {
                console.error('Failed to start:', err);
            }
        }

        function stopSimulation() {
            if (simId) {
                fetch(API_BASE + '/simulations/' + simId + '/stop', { method: 'POST' });
            }
            stopUpdates();
            setConnected(false);
        }

        function startUpdates() {
            updateInterval = setInterval(updateDashboard, 100);
        }

        function stopUpdates() {
            if (updateInterval) {
                clearInterval(updateInterval);
                updateInterval = null;
            }
        }

        async function updateDashboard() {
            if (!simId) return;

            try {
                const response = await fetch(API_BASE + '/simulations/' + simId);
                const data = await response.json();

                if (data.state) {
                    updateGauges(data.state);
                }
            } catch (err) {
                console.error('Update failed:', err);
            }
        }

        function updateGauges(state) {
            document.getElementById('speed').textContent = state.speed.toFixed(1);
            document.getElementById('height').textContent = state.height.toFixed(2);

            // Update mode based on height
            const mode = state.height > 0.1 ? 'Foiling' : 'Displacement';
            document.getElementById('mode').textContent = mode;

            // Attitude
            const pitch = state.attitude[1] * 180 / Math.PI;
            const roll = state.attitude[0] * 180 / Math.PI;
            document.getElementById('pitch').textContent = pitch.toFixed(1) + '°';
            document.getElementById('roll').textContent = roll.toFixed(1) + '°';

            // Time
            const mins = Math.floor(state.time / 60);
            const secs = Math.floor(state.time % 60);
            document.getElementById('time').textContent = mins + ':' + secs.toString().padStart(2, '0');
        }

        async function sendControl() {
            if (!simId) return;

            const throttle = document.getElementById('throttle').value / 100;
            const steering = document.getElementById('steering').value / 100;

            await fetch(API_BASE + '/simulations/' + simId + '/control', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ throttle, steering })
            });
        }

        function setConnected(connected) {
            const el = document.getElementById('connection');
            el.className = 'connection-status ' + (connected ? 'connected' : 'disconnected');
            el.textContent = connected ? 'Connected' : 'Disconnected';
        }

        // Canvas visualization
        const canvas = document.getElementById('canvas');
        const ctx = canvas.getContext('2d');

        function resizeCanvas() {
            canvas.width = canvas.parentElement.clientWidth;
            canvas.height = canvas.parentElement.clientHeight;
        }

        window.addEventListener('resize', resizeCanvas);
        resizeCanvas();

        // Simple boat visualization
        let boatX = 100;
        let boatY = 200;
        let boatAngle = 0;
        let trail = [];

        function drawBoat() {
            ctx.clearRect(0, 0, canvas.width, canvas.height);

            // Draw water
            ctx.fillStyle = '#0a2463';
            ctx.fillRect(0, 0, canvas.width, canvas.height);

            // Draw grid
            ctx.strokeStyle = '#1a3a6e';
            ctx.lineWidth = 1;
            for (let x = 0; x < canvas.width; x += 50) {
                ctx.beginPath();
                ctx.moveTo(x, 0);
                ctx.lineTo(x, canvas.height);
                ctx.stroke();
            }
            for (let y = 0; y < canvas.height; y += 50) {
                ctx.beginPath();
                ctx.moveTo(0, y);
                ctx.lineTo(canvas.width, y);
                ctx.stroke();
            }

            // Draw trail
            ctx.strokeStyle = '#e94560';
            ctx.lineWidth = 2;
            ctx.beginPath();
            trail.forEach((p, i) => {
                if (i === 0) ctx.moveTo(p.x, p.y);
                else ctx.lineTo(p.x, p.y);
            });
            ctx.stroke();

            // Draw boat
            ctx.save();
            ctx.translate(boatX, boatY);
            ctx.rotate(boatAngle);

            ctx.fillStyle = '#e94560';
            ctx.beginPath();
            ctx.moveTo(20, 0);
            ctx.lineTo(-15, -10);
            ctx.lineTo(-10, 0);
            ctx.lineTo(-15, 10);
            ctx.closePath();
            ctx.fill();

            ctx.restore();

            requestAnimationFrame(drawBoat);
        }

        drawBoat();
    </script>
</body>
</html>
"""


def create_dashboard(output_dir: str = "./static") -> str:
    """
    Create dashboard static files.

    Args:
        output_dir: Output directory for static files

    Returns:
        Path to index.html
    """
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    index_path = output_path / "index.html"
    with open(index_path, "w") as f:
        f.write(DASHBOARD_HTML)

    return str(index_path)


def serve_dashboard(port: int = 5000) -> None:
    """
    Serve the dashboard.

    Args:
        port: Server port
    """
    from hydrofoil.api.server import run_server

    # Create dashboard files
    static_dir = create_dashboard()
    static_folder = str(Path(static_dir).parent)

    print(f"Dashboard available at http://localhost:{port}")
    run_server(port=port, static_folder=static_folder)
