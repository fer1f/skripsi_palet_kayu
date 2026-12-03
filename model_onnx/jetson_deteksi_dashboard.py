import argparse
import os
import sys
import time
import csv
from datetime import datetime

import cv2
import numpy as np
import onnxruntime as ort


# ============================================================
# 1. KONFIGURASI DASHBOARD
# ============================================================

DASHBOARD_PATH = os.path.expanduser(
    "~/skripsi/dashboard_jetson_starter"
)

sys.path.insert(0, DASHBOARD_PATH)

from app import start_dashboard, update_frame, update_data


# ============================================================
# 2. IMPORT MODUL DETEKSI DAN KENDALI ADAPTIF
# ============================================================

import jetson_deteksi_adaptif_revisi as det


# ============================================================
# 3. PROGRAM UTAMA
# ============================================================

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument("--model", required=True)
    parser.add_argument("--kamera", type=int, default=0)
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--lebar", type=int, default=640)
    parser.add_argument("--tinggi", type=int, default=480)

    args = parser.parse_args()

    cap = None
    log_file = None
    kontrol_led = None

    try:

        # ====================================================
        # 1. IDENTIFIKASI MODEL DAN TARGET CONFIDENCE
        # ====================================================

        nama_model = os.path.basename(args.model)

        conf_target = det.tentukan_conf_target(args.model)

        print("\n========================================")
        print(" KONFIGURASI SISTEM DETEKSI PALET")
        print("========================================")
        print("Model              :", nama_model)
        print("Confidence deteksi :", args.conf)
        print("Target confidence  : %.3f" % conf_target)
        print("========================================\n")

        # ====================================================
        # 2. JALANKAN DASHBOARD
        # ====================================================

        print("Menjalankan dashboard Flask...")

        start_dashboard()

        time.sleep(1)

        # ====================================================
        # 3. INISIALISASI SENSOR DAN LED
        # ====================================================

        print("Menginisialisasi I2C...")

        det.init_i2c()
        det.init_pca9685()

        kontrol_led = det.KendaliAdaptif(
            conf_target=conf_target
        )

        print("Sensor BH1750 berhasil diinisialisasi.")
        print("PCA9685 berhasil diinisialisasi.")

        # ====================================================
        # 4. INISIALISASI MODEL ONNX
        # ====================================================

        print("\nMemuat model:", args.model)

        tersedia = ort.get_available_providers()

        providers = (
            ["CUDAExecutionProvider", "CPUExecutionProvider"]
            if "CUDAExecutionProvider" in tersedia
            else ["CPUExecutionProvider"]
        )

        sess = ort.InferenceSession(
            args.model,
            providers=providers
        )

        print("Provider digunakan:", sess.get_providers())

        nama_input = sess.get_inputs()[0].name

        # Warm-up model
        print("Melakukan warm-up model...")

        sess.run(
            None,
            {
                nama_input: np.zeros(
                    (1, 3, det.IMGSZ, det.IMGSZ),
                    np.float32
                )
            }
        )

        print("Model ONNX berhasil dimuat.")

        # ====================================================
        # 5. INISIALISASI KAMERA
        # ====================================================

        print("\nMembuka kamera...")

        cap = cv2.VideoCapture(
            args.kamera,
            cv2.CAP_V4L2
        )

        cap.set(
            cv2.CAP_PROP_FOURCC,
            cv2.VideoWriter_fourcc(*"MJPG")
        )

        cap.set(cv2.CAP_PROP_FRAME_WIDTH, args.lebar)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.tinggi)
        cap.set(cv2.CAP_PROP_FPS, 30)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

        if not cap.isOpened():
            raise RuntimeError("Kamera gagal dibuka.")

        # Buang frame awal
        for _ in range(5):
            cap.read()
            time.sleep(0.05)

        print("Kamera berhasil dibuka.")

        # ====================================================
        # 6. PERSIAPAN LOG CSV
        # ====================================================

        # Menggunakan nama file baru agar format CSV lama
        # tidak tercampur dengan format kolom yang baru.

        nama_log = "dashboard_hasil_adaptif.csv"

        log_file = open(nama_log, "a")

        log_baru = log_file.tell() == 0

        log_writer = csv.writer(log_file)

        if log_baru:

            log_writer.writerow([
                "waktu",
                "model",
                "lux_awal",
                "jumlah_objek",
                "confidence",
                "conf_target",
                "pwm",
                "state",
                "status",
                "inferensi_ms",
                "fps"
            ])

            log_file.flush()

        print("Log CSV:", nama_log)

        # ====================================================
        # 7. VARIABEL PEMANTAUAN
        # ====================================================

        fps = 0.0

        t_prev = time.time()
        t_log = 0.0

        gagal_frame = 0

        # ====================================================
        # 8. SISTEM SIAP
        # ====================================================

        print("\n========================================")
        print(" SISTEM SIAP")
        print("========================================")
        print("Model             :", nama_model)
        print("Confidence deteksi: %.2f" % args.conf)
        print("Target confidence : %.3f" % conf_target)
        print("Dashboard         : http://192.168.1.100:5000")
        print("Tekan Ctrl+C untuk menghentikan program.")
        print("========================================\n")

        # ====================================================
        # 9. LOOP DETEKSI DAN KENDALI ADAPTIF
        # ====================================================

        while True:

            ok, frame = cap.read()

            if not ok or frame is None:

                gagal_frame += 1

                print(
                    "Frame gagal dibaca (%d/10)" % gagal_frame
                )

                if gagal_frame >= 10:

                    raise RuntimeError(
                        "Kamera gagal membaca 10 frame berturut-turut."
                    )

                time.sleep(0.1)

                continue

            gagal_frame = 0

            # ------------------------------------------------
            # PREPROCESSING
            # ------------------------------------------------

            blob, r, left, top = det.preprocess(frame)

            # ------------------------------------------------
            # INFERENSI ONNX
            # ------------------------------------------------

            t0 = time.time()

            keluaran = sess.run(
                None,
                {nama_input: blob}
            )[0]

            ms = (time.time() - t0) * 1000.0

            # ------------------------------------------------
            # POSTPROCESSING
            # ------------------------------------------------

            deteksi = det.postprocess(
                keluaran,
                r,
                left,
                top,
                args.conf,
                frame.shape
            )

            # ------------------------------------------------
            # PERHITUNGAN FPS
            # ------------------------------------------------

            now = time.time()

            fps = (
                0.9 * fps
                + 0.1 / max(now - t_prev, 1e-6)
            )

            t_prev = now

            # ------------------------------------------------
            # KENDALI PENCAHAYAAN ADAPTIF
            # ------------------------------------------------

            info = kontrol_led.proses(deteksi)

            # ------------------------------------------------
            # GAMBAR HASIL DETEKSI
            # ------------------------------------------------

            frame = det.gambar_hasil(
                frame,
                deteksi,
                ms,
                fps,
                args.conf,
                info,
                ""
            )

            # ------------------------------------------------
            # KIRIM FRAME KE DASHBOARD
            # ------------------------------------------------

            sukses, buffer = cv2.imencode(
                ".jpg",
                frame,
                [int(cv2.IMWRITE_JPEG_QUALITY), 80]
            )

            if sukses:

                update_frame(buffer.tobytes())

            # ------------------------------------------------
            # KIRIM DATA KE DASHBOARD
            # ------------------------------------------------

            confidence_aktual = (
                max(d[4] for d in deteksi)
                if deteksi else None
            )

            update_data({

                "model": nama_model,

                "lux": info["lux_awal"],

                "confidence": confidence_aktual,

                "conf_target": info["conf_target"],

                "pwm": info["pwm"],

                "detected": len(deteksi) > 0,

                "object_count": len(deteksi),

                "state": info["state"],

                "status": info["status"],

                "infer_ms": round(ms, 1),

                "fps": round(fps, 1),

                "camera": "ONLINE",

                "updated": datetime.now().strftime("%H:%M:%S")

            })

            # ------------------------------------------------
            # SIMPAN DATA KE CSV
            # ------------------------------------------------

            if now - t_log >= 0.5:

                log_writer.writerow([

                    datetime.now().isoformat(),

                    nama_model,

                    info["lux_awal"],

                    len(deteksi),

                    info["confidence"],

                    info["conf_target"],

                    info["pwm"],

                    info["state"],

                    info["status"],

                    round(ms, 1),

                    round(fps, 1)

                ])

                log_file.flush()

                t_log = now

    except KeyboardInterrupt:

        print("\nProgram dihentikan oleh pengguna.")

    finally:

        # ====================================================
        # 10. PENGHENTIAN SISTEM
        # ====================================================

        print("\nMenghentikan sistem...")

        try:

            if det.bus is not None:

                det.set_pwm(0)

        except Exception as e:

            print("Peringatan PWM:", e)

        if cap is not None:

            cap.release()

        if log_file is not None:

            log_file.close()

        if det.bus is not None:

            det.bus.close()

            det.bus = None

        update_data({

            "camera": "OFFLINE",

            "pwm": 0,

            "state": "IDLE",

            "status": "SISTEM BERHENTI",

            "updated": datetime.now().strftime("%H:%M:%S")

        })

        print("LED dimatikan.")
        print("Kamera dilepaskan.")
        print("Program selesai.")


if __name__ == "__main__":

    main()