"""
audio_server.py — broadcasts alert text to any browser on the same network.
The phone browser connects once and receives alerts as spoken speech via
the Web Speech API — no app install needed.
"""

from flask import Flask, Response, render_template_string
import queue
import time

app = Flask(__name__)
alert_queue = queue.Queue()

HTML = """
<!DOCTYPE html>
<html>
<head>
  <title>RIANS Audio</title>
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <style>
    body { 
      background: #111; color: #fff; 
      font-family: sans-serif; 
      display: flex; flex-direction: column;
      align-items: center; justify-content: center;
      height: 100vh; margin: 0; text-align: center;
    }
    #status { font-size: 14px; color: #888; margin-bottom: 20px; }
    #alert  { font-size: 22px; font-weight: bold; padding: 20px; }
    .high   { color: #ff4444; }
    .medium { color: #ffaa00; }
    button  { 
      margin-top: 30px; padding: 16px 32px; 
      font-size: 18px; border-radius: 8px;
      background: #1D9E75; color: white; border: none;
      cursor: pointer;
    }
  </style>
</head>
<body>
  <div id="status">Waiting for alerts...</div>
  <div id="alert">—</div>
  <button onclick="startListening()">Tap to Enable Audio</button>

  <script>
    // User must tap button first — browsers block autoplay until interaction
    let speechReady = false;

    function startListening() {
      speechReady = true;
      document.querySelector('button').textContent = 'Audio Active';
      document.querySelector('button').style.background = '#444';
      document.getElementById('status').textContent = 'Listening for alerts...';
      speak('RIANS audio ready');
    }

    function speak(text) {
      if (!speechReady) return;
      const u = new SpeechSynthesisUtterance(text);
      u.rate  = 1.1;
      u.pitch = 1.0;
      u.volume = 1.0;
      window.speechSynthesis.cancel();   // cancel any ongoing speech
      window.speechSynthesis.speak(u);
    }

    // Server-Sent Events — laptop pushes alerts to this page in real time
    const evtSource = new EventSource('/stream');

    evtSource.onmessage = function(e) {
      const data = JSON.parse(e.data);
      const alertDiv = document.getElementById('alert');
      alertDiv.textContent = data.message;
      alertDiv.className = data.level.toLowerCase();
      document.getElementById('status').textContent = 
        new Date().toLocaleTimeString();
      speak(data.message);
    };

    evtSource.onerror = function() {
      document.getElementById('status').textContent = 
        'Connection lost — reload page';
    };
  </script>
</body>
</html>
"""

@app.route('/')
def index():
    return render_template_string(HTML)

@app.route('/stream')
def stream():
    """Server-Sent Events endpoint — phone browser listens here."""
    def event_generator():
        while True:
            try:
                # Wait up to 1s for a new alert
                item = alert_queue.get(timeout=1.0)
                yield f"data: {item}\n\n"
            except queue.Empty:
                # Send a keepalive comment so connection stays open
                yield ": keepalive\n\n"
    return Response(event_generator(),
                    mimetype='text/event-stream',
                    headers={
                        'Cache-Control': 'no-cache',
                        'X-Accel-Buffering': 'no',
                    })


def push_alert(message: str, level: str) -> None:
    """Called from audio_alert.py to push an alert to the phone."""
    import json
    alert_queue.put(json.dumps({
        "message": message,
        "level":   level,
        "time":    time.strftime("%H:%M:%S"),
    }))


def start_server(host='0.0.0.0', port=5050) -> None:
    """Start Flask in a background thread so it doesn't block main.py."""
    import threading
    t = threading.Thread(
        target=lambda: app.run(host=host, port=port,
                               threaded=True, use_reloader=False),
        daemon=True,
    )
    t.start()
    print(f"Audio server running — open http://<your-laptop-ip>:5050 on phone")