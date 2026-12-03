"""
Deteksi palet kayu real-time di Jetson Nano B01 (JetPack 4.6, Python 3.6)
memakai ONNX Runtime + webcam USB. Tidak memerlukan paket ultralytics/torch.

Contoh:
    python3 jetson_deteksi_onnx.py --model skema_a_v3.onnx --kamera 0
    python3 jetson_deteksi_onnx.py --model skema_b_v3.onnx --kamera 0 --lux 3.3 --log hasil.csv
    python3 jetson_deteksi_onnx.py --model skema_a_v3.onnx --headless   (lewat SSH, tanpa layar)

Tombol: q = keluar, + / - = ubah ambang confidence.
"""

import argparse
import csv
import time
from datetime import datetime

import cv2
import numpy as np
import onnxruntime as ort

IMGSZ = 640
IOU_NMS = 0.45
CONF_LED = 0.70       # ambang simulasi pemicu LED (sesuai 3.2.7.2)


# ------------------------------------------------------------
# Pra-pemrosesan: letterbox ke 640x640, BGR->RGB, normalisasi
# ------------------------------------------------------------
def letterbox(img, size=IMGSZ, warna=114):
    h, w = img.shape[:2]
    r = min(size / float(h), size / float(w))
    nh, nw = int(round(h * r)), int(round(w * r))
    resized = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
    pad_h, pad_w = size - nh, size - nw
    top, left = pad_h // 2, pad_w // 2
    out = cv2.copyMakeBorder(resized, top, pad_h - top, left, pad_w - left,
                             cv2.BORDER_CONSTANT, value=(warna, warna, warna))
    return out, r, left, top


def preprocess(frame):
    img, r, left, top = letterbox(frame)
    blob = img[:, :, ::-1].transpose(2, 0, 1)            # BGR->RGB, HWC->CHW
    blob = np.ascontiguousarray(blob, dtype=np.float32) / 255.0
    return blob[None], r, left, top


# ------------------------------------------------------------
# Pasca-pemrosesan: keluaran YOLO11 bentuk (1, 4+nc, 8400)
# ------------------------------------------------------------
def postprocess(output, r, left, top, conf, orig_shape):
    pred = np.squeeze(output)                            # (4+nc, 8400)
    if pred.shape[0] < pred.shape[1]:
        pred = pred.T                                    # (8400, 4+nc)

    skor = pred[:, 4:].max(axis=1)
    keep = skor >= conf
    pred, skor = pred[keep], skor[keep]
    if len(pred) == 0:
        return []

    cx, cy, w, h = pred[:, 0], pred[:, 1], pred[:, 2], pred[:, 3]
    H, W = orig_shape[:2]
    x1 = np.clip((cx - w / 2 - left) / r, 0, W - 1)
    y1 = np.clip((cy - h / 2 - top) / r, 0, H - 1)
    x2 = np.clip((cx + w / 2 - left) / r, 0, W - 1)
    y2 = np.clip((cy + h / 2 - top) / r, 0, H - 1)

    kotak = np.stack([x1, y1, x2 - x1, y2 - y1], axis=1)
    idx = cv2.dnn.NMSBoxes(kotak.tolist(), skor.tolist(), float(conf), IOU_NMS)
    idx = np.array(idx).flatten()

    hasil = []
    for i in idx:
        hasil.append((int(x1[i]), int(y1[i]), int(x2[i]), int(y2[i]), float(skor[i])))
    return hasil


def gambar_hasil(frame, deteksi, ms, fps, conf, lux):
    for (x1, y1, x2, y2, s) in deteksi:
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.putText(frame, "palet_kayu %.2f" % s, (x1, max(y1 - 6, 12)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 0), 2)

    conf_maks = max([d[4] for d in deteksi]) if deteksi else 0.0
    if conf_maks < CONF_LED:
        status, warna = "LED: NYALA (conf rendah)", (0, 165, 255)
    else:
        status, warna = "LED: CUKUP (conf baik)", (0, 200, 0)

    cv2.rectangle(frame, (0, 0), (frame.shape[1], 62), (0, 0, 0), -1)
    cv2.putText(frame, "objek: %d | conf maks: %.2f | infer: %.0f ms | FPS: %.1f" %
                (len(deteksi), conf_maks, ms, fps),
                (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)
    cv2.putText(frame, status + ("  | lux: " + lux if lux else "") +
                "  | conf >= %.2f" % conf,
                (8, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.6, warna, 2)
    return frame, conf_maks


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="path file .onnx")
    ap.add_argument("--kamera", type=int, default=0)
    ap.add_argument("--lebar", type=int, default=1280)
    ap.add_argument("--tinggi", type=int, default=720)
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--lux", type=str, default="", help="label lux sesi (untuk log)")
    ap.add_argument("--log", type=str, default="", help="path CSV pencatatan")
    ap.add_argument("--headless", action="store_true", help="tanpa jendela (lewat SSH)")
    args = ap.parse_args()

    tersedia = ort.get_available_providers()
    print("Provider ONNX Runtime tersedia:", tersedia)
    providers = ["CUDAExecutionProvider", "CPUExecutionProvider"] \
        if "CUDAExecutionProvider" in tersedia else ["CPUExecutionProvider"]
    sess = ort.InferenceSession(args.model, providers=providers)
    print("Provider yang DIPAKAI:", sess.get_providers())
    if "CUDAExecutionProvider" not in sess.get_providers():
        print("PERHATIAN: berjalan di CPU. Pasang wheel onnxruntime-gpu untuk JetPack 4.6.")
    nama_input = sess.get_inputs()[0].name

    # Pemanasan (inisialisasi CUDA memakan waktu pada run pertama)
    sess.run(None, {nama_input: np.zeros((1, 3, IMGSZ, IMGSZ), np.float32)})

    cap = cv2.VideoCapture(args.kamera, cv2.CAP_V4L2)
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))   # lebih ringan bagi CPU Nano
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, args.lebar)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.tinggi)
    if not cap.isOpened():
        print("Gagal membuka kamera indeks", args.kamera, "(cek: ls /dev/video*)")
        return

    log_file, log_w = None, None
    if args.log:
        log_file = open(args.log, "a")
        log_w = csv.writer(log_file)
        if log_file.tell() == 0:
            log_w.writerow(["waktu", "lux_sesi", "model", "conf_ambang",
                            "jumlah_objek", "conf_maks", "inferensi_ms"])

    conf = args.conf
    fps, t_prev, t_cetak, t_log = 0.0, time.time(), 0.0, 0.0

    while True:
        ok, frame = cap.read()
        if not ok:
            print("Gagal membaca frame.")
            break

        blob, r, left, top = preprocess(frame)
        t0 = time.time()
        keluaran = sess.run(None, {nama_input: blob})[0]
        ms = (time.time() - t0) * 1000.0
        deteksi = postprocess(keluaran, r, left, top, conf, frame.shape)

        now = time.time()
        fps = 0.9 * fps + 0.1 * (1.0 / max(now - t_prev, 1e-6))
        t_prev = now

        frame, conf_maks = gambar_hasil(frame, deteksi, ms, fps, conf, args.lux)

        if log_w and now - t_log >= 0.5:
            log_w.writerow([datetime.now().isoformat(), args.lux, args.model, "%.2f" % conf,
                            len(deteksi), "%.4f" % conf_maks, "%.1f" % ms])
            log_file.flush()
            t_log = now

        if args.headless:
            if now - t_cetak >= 1.0:
                print("objek=%d conf_maks=%.2f infer=%.0f ms fps=%.1f" %
                      (len(deteksi), conf_maks, ms, fps))
                t_cetak = now
        else:
            cv2.imshow("Jetson - Deteksi Palet Kayu", frame)
            tombol = cv2.waitKey(1) & 0xFF
            if tombol in (ord("q"), 27):
                break
            elif tombol in (ord("+"), ord("=")):
                conf = min(0.95, conf + 0.05)
            elif tombol in (ord("-"), ord("_")):
                conf = max(0.05, conf - 0.05)

    cap.release()
    if log_file:
        log_file.close()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
