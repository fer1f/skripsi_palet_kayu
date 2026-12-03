from flask import Flask, render_template, Response, jsonify
import threading
import time

app = Flask(__name__)

lock = threading.Lock()
latest_jpeg = None

data = {
    "lux": None,
    "confidence": 0.0,
    "pwm": 0,
    "detected": False,
    "object_count": 0,
    "state": "IDLE",
    "status": "MENUNGGU OBJEK",
    "infer_ms": 0.0,
    "fps": 0.0,
    "camera": "STARTING",
    "mqtt": "CONNECTING",
    "updated": None
}


# ============================================================
# 1. MENERIMA FRAME KAMERA
# ============================================================

def update_frame(jpeg):
    global latest_jpeg

    with lock:
        latest_jpeg = jpeg


# ============================================================
# 2. MENERIMA DATA SISTEM
# ============================================================

def update_data(values):
    with lock:
        data.update(values)


# ============================================================
# 3. HALAMAN DASHBOARD
# ============================================================

@app.route("/")
def index():
    return render_template("index.html")


# ============================================================
# 4. API STATUS
# ============================================================

@app.route("/api/status")
def status():

    with lock:
        snapshot = data.copy()

    return jsonify(snapshot)


# ============================================================
# 5. STREAM KAMERA MJPEG
# ============================================================

@app.route("/video_feed")
def video_feed():

    def generate():

        while True:

            with lock:
                frame = latest_jpeg

            if frame is not None:

                yield (
                    b"--frame\r\n"
                    b"Content-Type: image/jpeg\r\n"
                    b"Content-Length: " +
                    str(len(frame)).encode() +
                    b"\r\n\r\n" +
                    frame +
                    b"\r\n"
                )

            else:

                time.sleep(0.1)

            time.sleep(0.04)

    return Response(
        generate(),
        mimetype="multipart/x-mixed-replace; boundary=frame"
    )


# ============================================================
# 6. MENJALANKAN DASHBOARD
# ============================================================

def start_dashboard():

    t = threading.Thread(
        target=lambda: app.run(
            host="0.0.0.0",
            port=5000,
            threaded=True,
            debug=False,
            use_reloader=False
        ),
        daemon=True
    )

    t.start()

    return t
