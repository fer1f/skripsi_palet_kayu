function put(id, value) {
    const element = document.getElementById(id);

    if (element) {
        element.textContent = value;
    }
}

let sedangMemuat = false;

async function refresh() {

    if (sedangMemuat) return;

    sedangMemuat = true;

    try {

        const response = await fetch('/api/status', {
            cache: 'no-store'
        });

        if (!response.ok) {
            throw new Error('Gagal mengambil data dashboard');
        }

        const d = await response.json();

        // INTENSITAS CAHAYA
        put(
            'lux',
            d.lux == null
                ? '--'
                : Number(d.lux).toFixed(2)
        );

        // CONFIDENCE
        put(
            'confidence',
            d.confidence == null
                ? '--'
                : Number(d.confidence).toFixed(2)
        );

        // PWM LED
        put(
            'pwm',
            d.pwm == null
                ? '--'
                : Number(d.pwm).toFixed(0) + '%'
        );

        // JUMLAH OBJEK
        put(
            'objects',
            d.object_count == null
                ? '--'
                : d.object_count
        );

        // STATUS SISTEM
        put('status', d.status || '--');
        put('state', d.state || '--');

        // PERFORMA
        put(
            'infer',
            d.infer_ms == null
                ? '--'
                : Number(d.infer_ms).toFixed(1) + ' ms'
        );

        put(
            'fps',
            d.fps == null
                ? '--'
                : Number(d.fps).toFixed(1)
        );

        // KAMERA
        put('camera', d.camera || '--');

        // WAKTU PEMBARUAN
        put(
            'updated',
            d.updated || '--'
        );

        // INDIKATOR SISTEM
        const aktif = d.camera === 'ONLINE';

        const badge = document.getElementById('systemBadge');

        badge.classList.toggle('offline', !aktif);

        put(
            'systemText',
            aktif ? 'AKTIF' : 'MENUNGGU'
        );

        // INDIKATOR LIVE CAMERA
        const cameraBadge = document.getElementById('cameraBadge');

        cameraBadge.innerHTML = aktif
            ? '<span class="status-dot"></span> LIVE'
            : '<span class="status-dot"></span> OFFLINE';

        if (!aktif) {
            cameraBadge.style.color = '#ff9292';
        } else {
            cameraBadge.style.color = '#75e0a1';
        }

    } catch (error) {

        const badge = document.getElementById('systemBadge');

        badge.classList.add('offline');

        put('systemText', 'OFFLINE');
        put('camera', 'OFFLINE');

        const cameraBadge = document.getElementById('cameraBadge');

        cameraBadge.innerHTML =
            '<span class="status-dot"></span> OFFLINE';

        cameraBadge.style.color = '#ff9292';

    } finally {

        sedangMemuat = false;

    }
}

setInterval(refresh, 1000);

refresh();