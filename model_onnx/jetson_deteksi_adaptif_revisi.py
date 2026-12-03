import argparse
import csv
import os
import time
from datetime import datetime

import cv2
import numpy as np
import onnxruntime as ort
from smbus import SMBus


# ============================================================
# KONFIGURASI
# ============================================================

IMGSZ = 640
IOU_NMS = 0.45

# Ambang confidence adaptif berdasarkan model.
CONF_LED_SKEMA_A = 0.358
CONF_LED_SKEMA_B = 0.381

# Nilai default untuk menjaga kompatibilitas pemanggilan KendaliAdaptif()
# dari program dashboard. Program dashboard perlu meneruskan conf_target
# sesuai model yang dipilih.
CONF_LED = 0.70

I2C_BUS = 0
BH1750_ADDR = 0x23
PCA9685_ADDR = 0x40

PWM_CHANNEL = 0
PWM_FREQ = 100

PWM_STEP = 25
PWM_INITIAL_LOW = 50
PWM_INITIAL_MID = 25

LUX_THRESHOLD_LOW = 10.0
LUX_THRESHOLD_HIGH = 20.0

FRAME_RESET = 10
INTERVAL_EVALUASI = 1.0
WAKTU_STABIL = 0.4


def tentukan_conf_target(nama_model):
    """Mengembalikan target confidence berdasarkan nama file model."""
    nama = os.path.basename(nama_model).lower()

    if nama.startswith("skema_a"):
        return CONF_LED_SKEMA_A
    elif nama.startswith("skema_b"):
        return CONF_LED_SKEMA_B

    raise ValueError(
        "Model tidak dikenali: %s. Gunakan nama model skema_a atau skema_b."
        % nama
    )


# ============================================================
# INISIALISASI I2C DAN SENSOR
# ============================================================

bus = None


def init_i2c():
    global bus
    bus = SMBus(I2C_BUS)


def baca_bh1750():
    # Continuous high-resolution mode 2
    bus.write_byte(BH1750_ADDR, 0x20)
    time.sleep(0.18)

    data = bus.read_i2c_block_data(BH1750_ADDR, 0x00, 2)
    raw = (data[0] << 8) | data[1]

    return raw / 1.2


# ============================================================
# KENDALI PCA9685
# ============================================================

MODE1 = 0x00
MODE2 = 0x01
PRESCALE = 0xFE

LED0_ON_L = 0x06


def tulis_register(reg, value):
    bus.write_byte_data(PCA9685_ADDR, reg, value)


def baca_register(reg):
    return bus.read_byte_data(PCA9685_ADDR, reg)


def init_pca9685():
    tulis_register(MODE1, 0x10)
    tulis_register(MODE2, 0x04)

    prescale_value = int(25000000 / (4096 * PWM_FREQ) - 1)

    tulis_register(PRESCALE, prescale_value)
    tulis_register(MODE1, 0x20)

    time.sleep(0.01)

    mode1 = baca_register(MODE1)
    tulis_register(MODE1, mode1 | 0xA1)

    time.sleep(0.01)

    set_pwm(0)


def set_pwm(duty):
    """Atur duty cycle channel PCA9685 dengan bit FULL_ON/FULL_OFF yang benar."""
    duty = max(0, min(100, int(duty)))
    reg = LED0_ON_L + 4 * PWM_CHANNEL

    if duty == 0:
        # FULL_OFF berada pada bit 4 register OFF_H.
        values = (0x00, 0x00, 0x00, 0x10)
    elif duty >= 100:
        # FULL_ON berada pada bit 4 register ON_H.
        values = (0x00, 0x10, 0x00, 0x00)
    else:
        count = int(4095 * duty / 100.0)
        values = (0x00, 0x00, count & 0xFF, (count >> 8) & 0x0F)

    for offset, value in enumerate(values):
        bus.write_byte_data(PCA9685_ADDR, reg + offset, value)


# ============================================================
# PRA-PEMROSESAN YOLO
# ============================================================

def letterbox(img, size=IMGSZ, warna=114):
    h, w = img.shape[:2]

    r = min(size / float(h), size / float(w))

    nh = int(round(h * r))
    nw = int(round(w * r))

    resized = cv2.resize(
        img, (nw, nh), interpolation=cv2.INTER_LINEAR
    )

    pad_h = size - nh
    pad_w = size - nw

    top = pad_h // 2
    left = pad_w // 2

    out = cv2.copyMakeBorder(
        resized,
        top,
        pad_h - top,
        left,
        pad_w - left,
        cv2.BORDER_CONSTANT,
        value=(warna, warna, warna)
    )

    return out, r, left, top


def preprocess(frame):
    img, r, left, top = letterbox(frame)

    blob = img[:, :, ::-1].transpose(2, 0, 1)
    blob = np.ascontiguousarray(blob, dtype=np.float32) / 255.0

    return blob[None], r, left, top


# ============================================================
# PASCA-PEMROSESAN YOLO
# ============================================================

def postprocess(output, r, left, top, conf, orig_shape):
    pred = np.squeeze(output)

    if pred.shape[0] < pred.shape[1]:
        pred = pred.T

    skor = pred[:, 4:].max(axis=1)

    keep = skor >= conf
    pred = pred[keep]
    skor = skor[keep]

    if len(pred) == 0:
        return []

    cx, cy, w, h = (
        pred[:, 0],
        pred[:, 1],
        pred[:, 2],
        pred[:, 3]
    )

    H, W = orig_shape[:2]

    x1 = np.clip((cx - w / 2 - left) / r, 0, W - 1)
    y1 = np.clip((cy - h / 2 - top) / r, 0, H - 1)
    x2 = np.clip((cx + w / 2 - left) / r, 0, W - 1)
    y2 = np.clip((cy + h / 2 - top) / r, 0, H - 1)

    kotak = np.stack(
        [x1, y1, x2 - x1, y2 - y1],
        axis=1
    )

    idx = cv2.dnn.NMSBoxes(
        kotak.tolist(),
        skor.tolist(),
        float(conf),
        IOU_NMS
    )

    idx = np.array(idx).flatten()

    hasil = []

    for i in idx:
        hasil.append((
            int(x1[i]),
            int(y1[i]),
            int(x2[i]),
            int(y2[i]),
            float(skor[i])
        ))

    return hasil


# ============================================================
# LOGIKA PENCAHAYAAN ADAPTIF
# ============================================================

class KendaliAdaptif:
    def __init__(self, conf_target=CONF_LED):
        self.conf_target = float(conf_target)

        self.state = "IDLE"
        self.lux_awal = None
        self.lux_terakhir = None
        self.pwm = 0
        self.conf_maks = 0.0
        self.frame_hilang = 0
        self.waktu_evaluasi = 0.0
        self.waktu_baca_lux = 0.0
        self.waktu_mulai_search = 0.0
        self.status = "MENUNGGU OBJEK"

    def reset_siklus(self):
        set_pwm(0)
        self.state = "IDLE"
        self.lux_awal = None
        self.lux_terakhir = None
        self.pwm = 0
        self.conf_maks = 0.0
        self.frame_hilang = 0
        self.waktu_evaluasi = 0.0
        self.waktu_mulai_search = 0.0
        self.status = "MENUNGGU OBJEK"

    def mulai_siklus(self, lux, ada_objek=False):
        self.lux_awal = lux
        self.lux_terakhir = lux
        self.conf_maks = 0.0
        self.frame_hilang = 0
        self.waktu_mulai_search = time.time()

        if lux > LUX_THRESHOLD_HIGH:
            self.pwm = 0
            self.state = "HOLD" if ada_objek else "SEARCH"
            self.status = "CAHAYA MEMADAI"
        elif lux >= LUX_THRESHOLD_LOW:
            self.pwm = PWM_INITIAL_MID
            self.state = "ACTIVE" if ada_objek else "SEARCH"
            self.status = "PENCAHAYAAN AWAL 25%"
        else:
            self.pwm = PWM_INITIAL_LOW
            self.state = "ACTIVE" if ada_objek else "SEARCH"
            self.status = "PENCAHAYAAN AWAL 50%"

        set_pwm(self.pwm)
        if self.pwm > 0:
            time.sleep(WAKTU_STABIL)

        self.waktu_evaluasi = time.time()
        print(
            "\nSIKLUS BARU | Lux awal: %.2f | PWM awal: %d%% | State: %s"
            % (lux, self.pwm, self.state)
        )

    def proses(self, deteksi):
        now = time.time()

        # IDLE: ukur lux secara berkala, tidak menunggu YOLO mendeteksi objek.
        # Ini mencegah kondisi gelap membuat sistem tidak pernah menyalakan LED.
        if self.state == "IDLE":
            if now - self.waktu_baca_lux >= 1.0:
                lux = baca_bh1750()
                self.waktu_baca_lux = time.time()

                if lux <= LUX_THRESHOLD_HIGH:
                    self.mulai_siklus(
                        lux,
                        ada_objek=(len(deteksi) > 0)
                    )
                elif len(deteksi) > 0:
                    self.mulai_siklus(lux, ada_objek=True)

        else:
            if len(deteksi) > 0:
                self.frame_hilang = 0
                self.conf_maks = max(d[4] for d in deteksi)

                if self.state == "SEARCH":
                    self.state = "ACTIVE" if self.pwm > 0 else "HOLD"
                    self.waktu_evaluasi = now
                    self.status = "OBJEK TERDETEKSI - EVALUASI"
            else:
                self.frame_hilang += 1

            # Jika pra-pencahayaan tidak menemukan objek, matikan LED dan coba
            # ukur ulang setelah jeda agar LED tidak terus menyala tanpa objek.
            if (
                self.state == "SEARCH"
                and len(deteksi) == 0
                and now - self.waktu_mulai_search >= 8.0
            ):
                print("SEARCH TIMEOUT | Tidak ada objek, LED dimatikan")
                self.reset_siklus()

            elif (
                self.state != "SEARCH"
                and self.frame_hilang >= FRAME_RESET
            ):
                print("SIKLUS SELESAI | LED MATI")
                self.reset_siklus()

            elif self.state == "ACTIVE" and len(deteksi) > 0:
                if now - self.waktu_evaluasi >= INTERVAL_EVALUASI:
                    if self.conf_maks >= self.conf_target:
                        self.state = "HOLD"
                        self.status = "TARGET CONFIDENCE TERCAPAI"
                        print(
                            "TARGET TERCAPAI | Conf: %.3f | Target: %.3f | PWM: %d%%"
                            % (
                                self.conf_maks,
                                self.conf_target,
                                self.pwm
                            )
                        )
                    elif self.pwm < 100:
                        self.pwm = min(self.pwm + PWM_STEP, 100)
                        set_pwm(self.pwm)
                        time.sleep(WAKTU_STABIL)
                        self.status = "MENINGKATKAN PWM"
                        print(
                            "CONF RENDAH | Conf: %.3f | Target: %.3f | PWM dinaikkan: %d%%"
                            % (
                                self.conf_maks,
                                self.conf_target,
                                self.pwm
                            )
                        )
                    else:
                        self.state = "HOLD"
                        self.status = "PWM MAKSIMUM - TARGET GAGAL"
                        print(
                            "PWM 100%% | Target confidence %.3f belum tercapai"
                            % self.conf_target
                        )

                    self.waktu_evaluasi = time.time()

        return {
            "state": self.state,
            "lux_awal": self.lux_awal,
            "lux_terakhir": self.lux_terakhir,
            "pwm": self.pwm,
            "confidence": self.conf_maks,
            "conf_target": self.conf_target,
            "status": self.status
        }


# ============================================================
# GAMBAR INFORMASI DETEKSI
# ============================================================

def gambar_hasil(frame, deteksi, ms, fps, conf, kontrol, lux_sesi):

    for (x1, y1, x2, y2, s) in deteksi:
        cv2.rectangle(
            frame,
            (x1, y1),
            (x2, y2),
            (0, 255, 0),
            2
        )

        cv2.putText(
            frame,
            "palet_kayu %.2f" % s,
            (x1, max(y1 - 6, 12)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (0, 255, 0),
            2
        )

    cv2.rectangle(
        frame,
        (0, 0),
        (frame.shape[1], 105),
        (0, 0, 0),
        -1
    )

    lux = kontrol["lux_awal"]

    lux_text = (
        "%.2f" % lux if lux is not None else "-"
    )

    baris1 = (
        "Objek: %d | Conf: %.2f | Infer: %.0f ms | FPS: %.1f"
        % (len(deteksi), kontrol["confidence"], ms, fps)
    )

    baris2 = (
        "Lux awal: %s | PWM LED: %d%%"
        % (lux_text, kontrol["pwm"])
    )

    baris3 = (
        "%s | Ambang conf: %.3f"
        % (kontrol["status"], kontrol["conf_target"])
    )

    cv2.putText(
        frame, baris1, (8, 24),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55, (255, 255, 255), 1
    )

    cv2.putText(
        frame, baris2, (8, 53),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55, (0, 255, 255), 1
    )

    cv2.putText(
        frame, baris3, (8, 82),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55, (0, 200, 0), 2
    )

    return frame


# ============================================================
# PROGRAM UTAMA
# ============================================================

def main():

    ap = argparse.ArgumentParser()

    ap.add_argument("--model", required=True)
    ap.add_argument("--kamera", type=int, default=0)

    ap.add_argument("--lebar", type=int, default=640)
    ap.add_argument("--tinggi", type=int, default=480)

    # Ambang penyaringan deteksi YOLO; terpisah dari target confidence LED.
    ap.add_argument("--conf", type=float, default=0.25)

    ap.add_argument("--lux", type=str, default="")
    ap.add_argument("--log", type=str, default="")

    ap.add_argument("--headless", action="store_true")

    args = ap.parse_args()

    # Tentukan target adaptif berdasarkan nama model yang dipilih.
    conf_target = tentukan_conf_target(args.model)
    nama_model = os.path.basename(args.model)

    print("Model digunakan:", nama_model)
    print("Ambang deteksi YOLO (--conf): %.2f" % args.conf)
    print("Target confidence adaptif LED: %.3f" % conf_target)

    init_i2c()

    print("Menginisialisasi BH1750 dan PCA9685...")

    init_pca9685()

    print("PCA9685 siap.")
    print("BH1750 siap.")

    kontrol_led = KendaliAdaptif(conf_target=conf_target)

    tersedia = ort.get_available_providers()

    print("Provider ONNX Runtime:", tersedia)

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

    sess.run(
        None,
        {
            nama_input: np.zeros(
                (1, 3, IMGSZ, IMGSZ),
                np.float32
            )
        }
    )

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

    # Buang beberapa frame awal agar kamera selesai melakukan inisialisasi.
    for _ in range(5):
        cap.read()
        time.sleep(0.05)

    if not cap.isOpened():
        print("Gagal membuka kamera.")
        set_pwm(0)
        return

    log_file = None
    log_w = None

    if args.log:
        log_file = open(args.log, "a")
        log_w = csv.writer(log_file)

        if log_file.tell() == 0:
            log_w.writerow([
                "waktu",
                "model",
                "lux_awal",
                "lux_sesi",
                "jumlah_objek",
                "conf_maks",
                "conf_ambang",
                "pwm_led",
                "state",
                "status",
                "inferensi_ms"
            ])

    conf = args.conf

    fps = 0.0
    t_prev = time.time()
    t_log = 0.0
    t_cetak = 0.0
    gagal_frame = 0

    try:
        while True:
            ok, frame = cap.read()

            if not ok or frame is None:
                gagal_frame += 1
                print(
                    "Frame kamera gagal dibaca (%d/10)." % gagal_frame
                )

                if gagal_frame >= 10:
                    print(
                        "Kamera gagal mengirim 10 frame berturut-turut. "
                        "Program dihentikan."
                    )
                    break

                time.sleep(0.1)
                continue

            gagal_frame = 0

            blob, r, left, top = preprocess(frame)

            t0 = time.time()

            keluaran = sess.run(
                None,
                {nama_input: blob}
            )[0]

            ms = (time.time() - t0) * 1000.0

            deteksi = postprocess(
                keluaran,
                r,
                left,
                top,
                conf,
                frame.shape
            )

            now = time.time()

            fps = (
                0.9 * fps
                + 0.1 * (1.0 / max(now - t_prev, 1e-6))
            )

            t_prev = now

            info = kontrol_led.proses(deteksi)

            frame = gambar_hasil(
                frame,
                deteksi,
                ms,
                fps,
                conf,
                info,
                args.lux
            )

            if log_w and now - t_log >= 0.5:
                log_w.writerow([
                    datetime.now().isoformat(),
                    args.model,
                    info["lux_awal"],
                    args.lux,
                    len(deteksi),
                    "%.4f" % info["confidence"],
                    "%.3f" % info["conf_target"],
                    info["pwm"],
                    info["state"],
                    info["status"],
                    "%.1f" % ms
                ])

                log_file.flush()
                t_log = now

            if args.headless:
                if now - t_cetak >= 1.0:
                    print(
                        "Objek=%d | Conf=%.3f | Target=%.3f | "
                        "Lux awal=%s | PWM=%d%% | %s"
                        % (
                            len(deteksi),
                            info["confidence"],
                            info["conf_target"],
                            info["lux_awal"],
                            info["pwm"],
                            info["status"]
                        )
                    )

                    t_cetak = now

            else:
                cv2.imshow(
                    "Jetson - Deteksi Palet Adaptif",
                    frame
                )

                tombol = cv2.waitKey(1) & 0xFF

                if tombol in (ord("q"), 27):
                    break

                elif tombol in (ord("+"), ord("=")):
                    conf = min(0.95, conf + 0.05)

                elif tombol in (ord("-"), ord("_")):
                    conf = max(0.05, conf - 0.05)

    finally:
        print("\nMenghentikan sistem...")

        try:
            if bus is not None:
                set_pwm(0)
        except Exception as e:
            print(
                "Peringatan: gagal mematikan PWM melalui PCA9685:",
                e
            )

        cap.release()

        if log_file:
            log_file.close()

        cv2.destroyAllWindows()

        if bus is not None:
            bus.close()

        print("LED dimatikan. Program selesai.")


if __name__ == "__main__":
    main()
