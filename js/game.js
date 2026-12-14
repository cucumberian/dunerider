// Game orchestration: renderer, camera, input, tricks/scoring, HUD.
class Game {
    constructor() {
        this.input = { throttle: 0, brake: 0, steer: 0, lean: 0, hop: false };
        this.keys = {};
        this.odometer = 0;
        this.lastHud = 0;
        this.trickTimer = 0;
        this.cameraMode = 0;
        this.cineAng = 0;
        this.camDist = 5.6;
        this.camHeight = 2.6;
        this.freeCam = { pos: new THREE.Vector3(), yaw: 0, pitch: -0.2 };
        this._mp = new THREE.Vector3(); this._mh = new THREE.Vector3(); this._mr = new THREE.Vector3();
        this._mu = new THREE.Vector3(); this._md = new THREE.Vector3();
        this._mc = new THREE.Vector3(); this._m1 = new THREE.Vector3(); this._m2 = new THREE.Vector3();
        this._bindMouse();
    }

    init(onReady) {
        const canvas = document.getElementById('scene');
        this.renderer = new THREE.WebGLRenderer({ canvas, antialias: false, powerPreference: 'high-performance' });
        this.renderer.setPixelRatio(1);
        this.scene = new THREE.Scene();
        this.camera = new THREE.PerspectiveCamera(74, 16 / 9, 0.5, 20000);

        this.sky = new Sky(this.scene);
        this.weather = new Weather(42);
        this.terrain = new Planet(this.scene, 7);
        // world generation is batched so the page stays responsive
        this.terrain.generate(() => {
            this.sand = new SandFX(this.scene, this.terrain);
            this.bike = new Bike(this.scene, this.terrain);
            this._bindInput();
            this._resize();
            window.addEventListener('resize', () => this._resize());
            this.clock = new THREE.Clock();
            this.camPos = this.bike.pos.clone().addScaledVector(this.bike.up, 4);
            this.camLook = this.bike.pos.clone();
            this.shake = 0;
            if (onReady) onReady();
        }, (p) => {
            const el = document.getElementById('genprog');
            if (el) el.textContent = Math.round(p * 100) + '%';
        });
    }

    _resize() {
        const w = Math.max(4, Math.floor(window.innerWidth * CFG.RENDER_SCALE));
        const h = Math.max(3, Math.floor(window.innerHeight * CFG.RENDER_SCALE));
        this.renderer.setSize(w, h, false);
        this.camera.aspect = window.innerWidth / window.innerHeight;
        this.camera.updateProjectionMatrix();
        this.terrain.setSnapRes(w, h);
    }

    _setCamMode(m) {
        this.cameraMode = m;
        if (m === 4) {
            this.freeCam.pos.copy(this.camera.position);
            const e = new THREE.Euler().setFromQuaternion(this.camera.quaternion, 'YXZ');
            this.freeCam.yaw = e.y; this.freeCam.pitch = e.x;
            const c = document.getElementById('scene');
            if (c && c.requestPointerLock) c.requestPointerLock();
        } else if (document.exitPointerLock) {
            document.exitPointerLock();
        }
    }

    _bindMouse() {
        document.addEventListener('pointerlockchange', () => {
            this._locked = document.pointerLockElement === document.getElementById('scene');
        });
        document.addEventListener('mousemove', (e) => {
            if (!this._locked || this.cameraMode !== 4) return;
            this.freeCam.yaw -= e.movementX * 0.0022;
            this.freeCam.pitch = THREE.MathUtils.clamp(
                this.freeCam.pitch - e.movementY * 0.0022, -1.45, 1.45);
        });
    }

    _bindInput() {
        const map = {
            KeyW: 'throttle', ArrowUp: 'throttle',
            KeyS: 'brake', ArrowDown: 'brake',
            KeyA: 'left', ArrowLeft: 'left',
            KeyD: 'right', ArrowRight: 'right',
            ShiftLeft: 'leanBack', ShiftRight: 'leanBack', Space: 'leanFwd', KeyR: 'reset',
            Space: 'hop', Space: 'hop', KeyR: 'reset', KeyC: 'cam', KeyT: 'camNear', KeyY: 'camFar', KeyU: 'camLow', KeyI: 'camHigh',
        };
        window.addEventListener('keydown', (e) => {
            const k = map[e.code];
            if (k) { e.preventDefault(); this.keys[k] = true; }
            if (e.code === 'KeyR' && this.keys.reset) this._respawn();
            if (e.code === 'KeyC' && this.keys.cam) this._setCamMode((this.cameraMode + 1) % 5);
            if (e.code === 'KeyT') this.camDist = Math.max(3, this.camDist - 0.8);
            if (e.code === 'KeyY') this.camDist = Math.min(16, this.camDist + 0.8);
            if (e.code === 'KeyU') this.camHeight = Math.max(1.2, this.camHeight - 0.5);
            if (e.code === 'KeyI') this.camHeight = Math.min(9, this.camHeight + 0.5);
        });
        window.addEventListener('keyup', (e) => {
            const k = map[e.code];
            if (k) this.keys[k] = false;
        });
        window.addEventListener('blur', () => { this.keys = {}; });
    }

    _readInput() {
        const i = this.input, K = this.keys;
        if (this.cameraMode === 4) {
            // free camera: the bike is parked
            i.throttle = 0; i.brake = 0; i.steer = 0; i.lean = 0; i.hop = false;
            return;
        }
        i.throttle = K.throttle ? 1 : 0;
        i.brake = K.brake ? 1 : 0;
        i.steer = (K.right ? 1 : 0) - (K.left ? 1 : 0);   // +1 = right
        const airborne = !this.bike.contacts[0] && !this.bike.contacts[1];
        // Space: hop on the ground, forward-flip in the air
        i.lean = (K.leanBack ? 1 : 0) - ((K.leanFwd && airborne) ? 1 : 0);
        this.bike.setSteerVis(i.steer);
    }

    _respawn() {
        this.bike.place(0, 300, Math.PI);
    }

    // ---- trick feedback (no score, just names) ----
    _processEvents() {
        const b = this.bike;
        while (b.events.length) {
            const ev = b.events.shift();
            if (ev.type === 'crash') {
                this._popup('ПАДЕНИЕ!', true);
                this.shake = 0.6;
                continue;
            }
            if (ev.type === 'land') {
                if (ev.airTime > 0.35) {
                    const flips = Math.floor((Math.abs(ev.rot) + 0.9) / (Math.PI * 2));
                    if (flips > 0) {
                        const nm = ev.rot > 0 ? 'БЭКФЛИП' : 'ФРОНТФЛИП';
                        this._popup((flips > 1 ? ['ДВОЙНОЙ ', 'ТРОЙНОЙ ', 'МЕГА '][Math.min(flips - 2, 2)] : '') + nm + '!');
                    } else {
                        this._popup('ПОЛЁТ ' + ev.airTime.toFixed(1) + 'с');
                    }
                }
            } else if (ev.type === 'wheelie') {
                this._popup('ВИЛЛИ!');
            } else if (ev.type === 'stoppie') {
                this._popup('СТОППИ!');
            }
        }
    }

    _popup(text, bad) {
        const el = document.getElementById('popup');
        el.textContent = text;
        el.className = bad ? 'bad show' : 'show';
        void el.offsetWidth;
        this.trickTimer = 2.2;
    }

    _updateCamera(dt) {
        const b = this.bike;
        const spd = b.vel.length();
        this.shake = Math.max(0, this.shake - dt * 1.4);
        const sh = this.shake + this.weather.stormFactor * 0.12;
        const want = new THREE.Vector3();
        const look = new THREE.Vector3();
        const hd = b.fwdFlat(new THREE.Vector3());
        const up = b.up;

        if (this.cameraMode === 4) {
            // free fly camera
            const f = this.freeCam, K = this.keys;
            const dir = new THREE.Vector3(
                Math.cos(f.pitch) * Math.sin(f.yaw), Math.sin(f.pitch),
                Math.cos(f.pitch) * Math.cos(f.yaw));
            const upR = this.camera.up.copy(f.pos).normalize();
            const right = new THREE.Vector3().crossVectors(dir, upR).normalize();
            const spd = (K.throttle ? 42 : 14) * dt * (K.brake ? 2.4 : 1);
            if (K.throttle) f.pos.addScaledVector(dir, spd);
            if (K.brake) f.pos.addScaledVector(dir, -spd);
            if (K.right) f.pos.addScaledVector(right, spd);
            if (K.left) f.pos.addScaledVector(right, -spd);
            if (K.camHigh) f.pos.addScaledVector(upR, spd);
            if (K.camLow) f.pos.addScaledVector(upR, -spd);
            this.camera.position.copy(f.pos);
            look.copy(f.pos).addScaledVector(dir, 10);
            this.camera.lookAt(look);
            return;
        }
        if (this.cameraMode === 3) {
            // wheel-spoke view: tight over-the-shoulder cam
            want.copy(b.pos).addScaledVector(hd, -0.6).addScaledVector(up, 1.5);
            look.copy(b.pos).addScaledVector(hd, 12).addScaledVector(up, 1.0);
            this.camPos.lerp(want, 1 - Math.exp(-dt * 10));
            this.camLook.lerp(look, 1 - Math.exp(-dt * 10));
        } else if (this.cameraMode === 2) {
            // cinematic: slow orbit around the bike (axis = local up)
            this.cineAng += dt * 0.14;
            const t1 = new THREE.Vector3(1, 0, 0).cross(up).normalize();
            const t2 = new THREE.Vector3().crossVectors(up, t1);
            want.copy(b.pos)
                .addScaledVector(t1, Math.sin(this.cineAng) * 13)
                .addScaledVector(t2, Math.cos(this.cineAng) * 13)
                .addScaledVector(up, 4.5 + Math.sin(this.cineAng * 0.7) * 1.5);
            const minR = this.terrain.radiusAtXYZ(want.x, want.y, want.z) + 1.5;
            if (want.length() < minR) want.setLength(minR);
            look.copy(b.pos).addScaledVector(up, 1.2);
            this.camPos.lerp(want, 1 - Math.exp(-dt * 2.2));
            this.camLook.lerp(look, 1 - Math.exp(-dt * 2.2));
        } else {
            const dist = (this.cameraMode ? 9.5 : this.camDist) + spd * 0.015;
            const height = (this.cameraMode ? 4.2 : this.camHeight) + b.airTime * 0.5;
            want.copy(b.pos).addScaledVector(hd, -dist).addScaledVector(up, height);
            const minR = this.terrain.radiusAtXYZ(want.x, want.y, want.z) + 1.2;
            if (want.length() < minR) want.setLength(minR);
            this.camPos.lerp(want, 1 - Math.exp(-dt * 5));
            look.copy(b.pos).addScaledVector(hd, 4).addScaledVector(up, 0.5);
            this.camLook.lerp(look, 1 - Math.exp(-dt * 7));
        }
        this.camera.position.copy(this.camPos);
        if (sh > 0.001) {
            this.camera.position.addScaledVector(up, (Math.random() - 0.5) * sh);
        }
        this.camera.lookAt(this.camLook);
        // keep camera up aligned with the bike's radial up
        this.camera.up.copy(up);
    }

    _landmarks() {
        const t = this.terrain;
        const p = this.bike.pos.clone().normalize();
        const up = this.bike.up;
        const hd = this.bike.fwdFlat(new THREE.Vector3());
        const items = [
            { n: 'Кратер', d: t.dirBowl },
            { n: 'Солончаки', d: t.dirSalt },
            { n: 'Бадленды', d: t.dirBadland },
            { n: 'Горы', d: t.axisMount },
        ];
        // canyon: nearest point of its great circle
        {
            const n = t.axisCanyon;
            const dp = p.dot(n);
            const target = Math.cos(t.canyonTheta);
            const dir = n.clone().multiplyScalar(Math.sign(dp - target) || 1);
            dir.addScaledVector(p, -dir.dot(p)).normalize();
            items.push({ n: 'Каньон', d: dir });
        }
        const R = t.R;
        for (const it of items) {
            const tan = it.d.clone().addScaledVector(up, -it.d.dot(up));
            const dist = Math.acos(THREE.MathUtils.clamp(p.dot(it.d), -1, 1)) * R;
            const ang = Math.atan2(
                new THREE.Vector3().crossVectors(hd, tan).dot(up),
                hd.dot(tan));
            it.ang = ang * 180 / Math.PI;
            it.dist = dist;
        }
        return items;
    }

    _updateMinimap() {
        const cv = document.getElementById('mini');
        if (!cv) return;
        const ctx2 = cv.getContext('2d');
        const S = 140, HS = 70;
        if (!this._miniImg) this._miniImg = ctx2.createImageData(S, S);
        const img = this._miniImg;
        const t = this.terrain, b = this.bike;
        const p = this._mp.copy(b.pos).normalize();
        const hd = b.fwdFlat(this._mh);
        const right = this._mr.crossVectors(p, hd).normalize();
        const upm = this._mu.crossVectors(right, p).normalize();   // map up on the sphere
        const span = 0.85;   // radians half-span shown
        const d = this._md;
        const data = img.data;
        for (let py = 0; py < S; py++) {
            const bb = (py / S * 2 - 1);
            for (let px = 0; px < S; px++) {
                const aa = (px / S * 2 - 1);
                d.copy(p).addScaledVector(right, aa * span).addScaledVector(upm, -bb * span).normalize();
                const h = t.radiusAtXYZ(d.x, d.y, d.z) - t.R;
                const o = (py * S + px) * 4;
                let r = 214, gg = 164, bb2 = 96;
                const salt = d.dot(t.dirSalt);
                const bd = d.dot(t.dirBadland);
                const mtn = d.dot(t.axisMount);
                if (salt > 0.965) { r = 235; gg = 226; bb2 = 205; }
                else if (bd > 0.95) { const band = Math.floor(h / 16) % 2; r = band ? 158 : 199; gg = band ? 102 : 133; bb2 = band ? 77 : 97; }
                else if (h > 120 || mtn > 0.72) { const s2 = Math.min(1, h / 320); r = 150 - 30 * s2; gg = 130 - 30 * s2; bb2 = 115 - 25 * s2; }
                else if (h < 0) { r = 178; gg = 130; bb2 = 74; }
                const shade = 0.75 + Math.min(0.5, h / 260);
                data[o] = r * shade; data[o + 1] = gg * shade; data[o + 2] = bb2 * shade; data[o + 3] = 235;
            }
        }
        ctx2.putImageData(img, 0, 0);
        // landmark markers (gnomonic-ish projection)
        const marks = [
            [t.dirBowl, '#e8d090', 'К'],
            [t.dirSalt, '#f0ece0', 'С'],
            [t.dirBadland, '#c05830', 'Б'],
            [t.axisMount, '#9a8a78', 'Г'],
        ];
        ctx2.font = 'bold 11px monospace';
        for (const [lm, colr, ch] of marks) {
            const dp = lm.dot(p);
            if (dp < 0.12) continue;
            const ax = lm.dot(right) / dp * (S / 2) / span;
            const ay = -lm.dot(upm) / dp * (S / 2) / span;
            if (Math.abs(ax) > S / 2 - 6 || Math.abs(ay) > S / 2 - 6) continue;
            ctx2.fillStyle = colr;
            ctx2.fillRect(S / 2 + ax - 3, S / 2 + ay - 3, 6, 6);
            ctx2.fillStyle = '#000';
            ctx2.fillText(ch, S / 2 + ax + 4, S / 2 + ay + 5);
        }
        // canyon ring (dashes where visible)
        ctx2.fillStyle = '#7a4a30';
        const n = t.axisCanyon, th = Math.cos(t.canyonTheta);
        for (let k = 0; k < 48; k++) {
            const a = k / 48 * Math.PI * 2;
            const cd = this._mc.copy(n).multiplyScalar(th)
                .addScaledVector(this._m1.crossVectors(n, p).normalize(), Math.sin(th) * Math.cos(a))
                .addScaledVector(this._m2.crossVectors(n, this._m1).normalize(), Math.sin(th) * Math.sin(a))
                .normalize();
            const dp = cd.dot(p);
            if (dp < 0.2) continue;
            const ax = cd.dot(right) / dp * (S / 2) / span;
            const ay = -cd.dot(upm) / dp * (S / 2) / span;
            if (Math.abs(ax) > S / 2 || Math.abs(ay) > S / 2) continue;
            ctx2.fillRect(S / 2 + ax - 1, S / 2 + ay - 1, 3, 3);
        }
        // bike arrow at center (map is heading-up, so it always points up)
        ctx2.fillStyle = '#ff8030';
        ctx2.beginPath();
        ctx2.moveTo(S / 2, S / 2 - 6);
        ctx2.lineTo(S / 2 - 4, S / 2 + 4);
        ctx2.lineTo(S / 2 + 4, S / 2 + 4);
        ctx2.closePath();
        ctx2.fill();
    }

    _updateHud() {
        const b = this.bike, s = this.sky, w = this.weather;
        document.getElementById('speed').textContent = Math.round(b.speedKmh);
        document.getElementById('clock').textContent = s.clockString();
        document.getElementById('wname').textContent = w.name();
        document.getElementById('windv').textContent = Math.round(w.windSpeed * 3.6) + ' км/ч';
        // wind arrow relative to camera heading
        const windAng = Math.atan2(w.wind.x, w.wind.z);
        const camAng = Math.atan2(
            this.camLook.x - this.camera.position.x,
            this.camLook.z - this.camera.position.z);
        document.getElementById('arrow').style.transform =
            'rotate(' + Math.round((windAng - camAng) * 180 / Math.PI) + 'deg)';
        document.getElementById('odo').textContent = (this.odometer / 1000).toFixed(2) + ' км';
        document.getElementById('gear').textContent =
            b.crashed ? '!' : (b.air ? 'AIR ' + b.airTime.toFixed(1) + 'с' :
            (b.wheelieTime > 0.3 ? 'WHEELIE' : ''));
    }

    start() {
        const loop = () => {
            requestAnimationFrame(loop);
            try {
            let dt = Math.min(this.clock.getDelta(), 1 / 25);
            if (dt < 1e-4) dt = 1e-4;   // zero-interval frames break the physics
            this._readInput();
            if (window._drive) { this.input.throttle = 1; this.input.steer = 0; this.input.lean = 0; }
            this.weather.update(dt);
            this.sky.update(dt, this.weather);
            this.bike.update(dt, this.input, this.weather, this.sand);
            this.terrain.update(this.bike.pos, dt,
                this.weather.wind, this.weather.strength());
            this.sand.update(dt, this.weather.wind, this.camera, this.weather.stormFactor);
            this.sky.updateVisuals(this.camera);
            this.bike.setHeadlight(this.sky.nightFactor > 0.5);
            this._updateCamera(dt);
            this._processEvents();
            this.odometer += this.bike.vel.length() * dt;
            if (this.input.hop) this.input.hop = false;
            this.lastHud += dt;
            if (this.lastHud > 0.12) { this.lastHud = 0; this._updateHud(); }
        this.miniTimer = (this.miniTimer || 0) + dt;
        if (this.miniTimer > 0.5) { this.miniTimer = 0; this._updateMinimap(); }
            if (this.trickTimer > 0) {
                this.trickTimer -= dt;
                if (this.trickTimer <= 0) document.getElementById('popup').className = '';
            }
            this.renderer.render(this.scene, this.camera);
            if (!this._statT || performance.now() - this._statT > 2000) {
                this._statT = performance.now();
                console.log('RENDER tris:', this.renderer.info.render.triangles,
                    'calls:', this.renderer.info.render.calls,
                    'chunks:', this.terrain.chunks.size, 'queue:', this.terrain.buildQueue.length,
                    'bikeY:', this.bike.pos.length().toFixed(1));
            }
            } catch (e) {
                if (!this._errLogged) {
                    this._errLogged = true;
                    console.error('LOOP ERROR:', e && (e.stack || e.message || e));
                    const p = document.getElementById('popup');
                    if (p) { p.textContent = 'ОШИБКА: ' + (e && e.message); p.className = 'bad show'; }
                }
            }
        };
        requestAnimationFrame(loop);
    }
}
