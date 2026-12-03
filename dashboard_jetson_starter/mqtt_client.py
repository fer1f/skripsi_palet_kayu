import json
import paho.mqtt.client as mqtt

BROKER = "127.0.0.1"
PORT = 1883
TOPIC = "skripsi/palet/telemetry"

class MQTTPublisher(object):
    def __init__(self, status_callback=None):
        self.client = mqtt.Client(client_id="jetson-palet-publisher")
        self.callback = status_callback
        self.client.on_connect = self._connected
        self.client.on_disconnect = self._disconnected

    def _connected(self, client, userdata, flags, rc):
        if self.callback:
            self.callback("CONNECTED" if rc == 0 else "ERROR")

    def _disconnected(self, client, userdata, rc):
        if self.callback:
            self.callback("DISCONNECTED")

    def start(self):
        try:
            self.client.connect(BROKER, PORT, 30)
            self.client.loop_start()
        except Exception as exc:
            print("MQTT tidak terhubung:", exc)
            if self.callback:
                self.callback("ERROR")

    def publish(self, payload):
        try:
            self.client.publish(TOPIC, json.dumps(payload), qos=0, retain=True)
        except Exception as exc:
            print("MQTT publish gagal:", exc)

    def stop(self):
        try:
            self.client.loop_stop()
            self.client.disconnect()
        except Exception:
            pass
