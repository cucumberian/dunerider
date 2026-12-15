// Game orchestration: renderer, camera, input, tricks/scoring, HUD.
class Game {
    constructor() {
        this.input = { throttle: 0, brake: 0, steer: 0, lean: 0, hop: false, boost: 0 };
        this.keys = {};
        this.odometer = 0;
        this.lastHud = 0;
        this.trickTimer = 0;
        this.cameraMode = 0;
        this.paused = false;
        this.cineAng = 0;
        this.camDist = 5.6;
        this.camHeight = 2.6;
        this.freeCam = { pos: new THREE.Vector3(), yaw: 0, pitch: -0.2 };
        // free-look rig: hold V (or the right mouse button) and move the mouse
        // to orbit the view around the bike without touching the controls
        this.lookYaw = 0; this.lookPitch = 0; this._rmb = false;
        this.lookMode = false;     // X: sticky direction adjust of the CURRENT camera
        // B toggles the pivot of the free look: false = the rig orbits the
        // bike; true = the camera stays in place and only its aim turns
        // around its own axis (yaw about the local vertical through it).
        this.lookSelf = false;
        this._lookTmp = new THREE.Vector3(); this._lookTmp2 = new THREE.Vector3();
        this._lookAxis = new THREE.Vector3(); this._lookRel = new THREE.Vector3();
        // free camera frame (relative to the planet surface, not world axes)
        this._freeUp = new THREE.Vector3(); this._freeRef = new THREE.Vector3();
        this._freeRight = new THREE.Vector3(); this._freeDir = new THREE.Vector3();
        this._freeH = new THREE.Vector3();
        // camera lock (tripod): hold Z to freeze the camera where it is and aim
        // it with the mouse while the bike rides away
        this._lockOn = false;
        this._lockPos = new THREE.Vector3();
        this._lockUp = new THREE.Vector3();
        this._lookFwd = new THREE.Vector3();
        this._mp = new THREE.Vector3(); this._mh = new THREE.Vector3(); this._mr = new THREE.Vector3();
        this._mu = new THREE.Vector3(); this._md = new THREE.Vector3();
        this.planetarium = false;
        this._pStars = null;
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
        this.terrain = new Planet(this.scene, 7, { N: CFG.PLANET_N });
        // world generation is batched so the page stays responsive
        this.terrain.generate(() => {
            this.sand = new SandFX(this.scene, this.terrain);
            this.bike = new Bike(this.scene, this.terrain);
            // small neural behaviour model of the bike (see js/bikenn.js)
            this.bikeBrain = typeof BikeBrain !== 'undefined' ? new BikeBrain() : null;
            // Dune-fixed (rotating) frame: the bike dynamics get Coriolis and
            // centrifugal terms from the planet's own daily spin.
            this.bike.rotAxis = this.sky.spinAxis;
            this.bike.rotOmega = Math.PI * 2 / CFG.DAY_LENGTH;
            // giant sandworm terraforming the dunes + its spice particles
            this.worm = new Worm(this.scene, this.terrain, this.bike.pos);
            this.terrain.worm = this.worm;          // solid body: the bike rides on it
            // spice grains that land leave a permanent deposit on the sand
            this.spice = new SandFX(this.scene, this.terrain, {
                color: 0xd9a13a, ambient: false,
                onDie: (x, y, z) => {
                    if (x * x + y * y + z * z > 1) this.terrain.addSpiceXYZ(x, y, z, 0.05, 9);
                },
            });
            // sand thrown up when the worm surfaces, dives or erupts
            this.wormSand = new SandFX(this.scene, this.terrain, {
                color: 0xdcb47a, ambient: false,
            });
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
        if (this.sand) this.sand.setScale(h, this.camera.fov);
        if (this.spice) this.spice.setScale(h, this.camera.fov);
        if (this.wormSand) this.wormSand.setScale(h, this.camera.fov);
    }

    _setCamMode(m) {
        if (m === 3 && this.cameraMode !== 3) this._freePrev = this.cameraMode;
        this.cameraMode = m;
        if (m === 4) {
            this.freeCam.pos.copy(this.camera.position);
            // express the current view in the local surface frame
            const upR = this._freeUp.copy(this.freeCam.pos).normalize();
            const dir = this.camera.getWorldDirection(this._freeDir);
            const dp = THREE.MathUtils.clamp(dir.dot(upR), -1, 1);
            this.freeCam.pitch = Math.asin(dp);
            const hd = this._freeH.copy(dir).addScaledVector(upR, -dp);
            const hdR = this.bike ? this.bike.fwdFlat(this._freeRef) : this._freeRef.copy(hd);
            hdR.addScaledVector(upR, -hdR.dot(upR)).normalize();
            const right = this._freeRight.crossVectors(hdR, upR).normalize();
            this.freeCam.yaw = hd.lengthSq() > 1e-6 ? Math.atan2(hd.dot(right), hd.dot(hdR)) : 0;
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
            if (this.cameraMode === 3) {
                if (!this._locked) return;
                this.freeCam.yaw -= e.movementX * 0.0022;
                this.freeCam.pitch = THREE.MathUtils.clamp(
                    this.freeCam.pitch - e.movementY * 0.0022, -1.45, 1.45);
                return;
            }
            // hold V or the right mouse button to look around
            if (!(this.keys.look || this._rmb || this.lookMode || this.keys.camLock)) return;
            this.lookYaw -= e.movementX * 0.005;
            // orbiting the bike allows steep down/up angles now; rotating in
            // place around the camera's own axis uses a symmetric full range
            const pmin = this.lookSelf ? -1.35 : -1.25;
            const pmax = 1.35;
            this.lookPitch = THREE.MathUtils.clamp(this.lookPitch - e.movementY * 0.004, pmin, pmax);
        });
        document.addEventListener('mousedown', (e) => {
            if (e.button === 2) { this._rmb = true; e.preventDefault(); }
        });
        document.addEventListener('mouseup', (e) => { if (e.button === 2) this._rmb = false; });
        document.addEventListener('contextmenu', (e) => {
            if (this._rmb || this.cameraMode === 3) e.preventDefault();
        });
        document.addEventListener('wheel', (e) => {
            // mouse wheel zooms the follow camera
            if (this.cameraMode === 0 || this.cameraMode === 1) {
                this.camDist = THREE.MathUtils.clamp(this.camDist + e.deltaY * 0.012, 2.5, 30);
            }
        }, { passive: true });
    }

    _bindInput() {
        const map = {
            KeyW: 'throttle', ArrowUp: 'throttle',
            KeyS: 'brake', ArrowDown: 'brake',
            KeyA: 'left', ArrowLeft: 'left',
            KeyD: 'right', ArrowRight: 'right',
            ShiftLeft: 'boost', ShiftRight: 'boost', CapsLock: 'leanBack', Space: 'leanFwd', KeyF: 'hop', KeyR: 'reset',
            KeyC: 'cam', KeyT: 'camNear', KeyY: 'camFar', KeyU: 'camLow', KeyI: 'camHigh',
            KeyV: 'look', KeyX: 'lookToggle', KeyG: 'freeCam', KeyZ: 'camLock', KeyB: 'lookPivot',
        };
        window.addEventListener('keydown', (e) => {
            if (e.code === 'Escape') {
                // ESC: settings / controls menu, pauses the world
                this._toggleMenu();
                return;
            }
            if (e.code === 'Tab') {
                e.preventDefault();
                if (!e.repeat) this._togglePlanetarium();
                return;
            }
            if (this.paused) return;
            if (e.code === 'CapsLock') { this.keys.leanBack = e.getModifierState('CapsLock'); }
            const k = map[e.code];
            if (k) { e.preventDefault(); this.keys[k] = true; }
            if (e.code === 'KeyR' && this.keys.reset) this._respawn();
            // C cycles the three ride cameras: behind / further back / cinematic
            if (e.code === 'KeyC' && this.keys.cam) this._setCamMode((this.cameraMode + 1) % 3);
            // X: adjust the direction of the CURRENT camera with the mouse;
            // pressing it again puts the camera back where it was
            if (e.code === 'KeyX' && this.keys.lookToggle) {
                this.lookMode = !this.lookMode;
                if (!this.lookMode) { this.lookYaw = 0; this.lookPitch = 0; }
            }
            // B: switch the look pivot — orbit the bike or turn in place
            if (e.code === 'KeyB' && !e.repeat) {
                this.lookSelf = !this.lookSelf;
                this.lookYaw = 0; this.lookPitch = 0;
                this._popup(this.lookSelf ? 'ОБЗОР: ВОКРУГ СЕБЯ' : 'ОБЗОР: ВОКРУГ БАЙКА');
            }
            // G toggles the observational free camera
            if (e.code === 'KeyG' && this.keys.freeCam) {
                this._setCamMode(this.cameraMode === 3 ? (this._freePrev || 0) : 3);
            }
            if (e.code === 'KeyT') this.camDist = Math.max(3, this.camDist - 0.8);
            if (e.code === 'KeyY') this.camDist = Math.min(16, this.camDist + 0.8);
            if (e.code === 'KeyU') this.camHeight = Math.max(1.2, this.camHeight - 0.5);
            if (e.code === 'KeyI') this.camHeight = Math.min(9, this.camHeight + 0.5);
        });
        window.addEventListener('keyup', (e) => {
            if (e.code === 'CapsLock') this.keys.leanBack = e.getModifierState('CapsLock');
            const k = map[e.code];
            if (k) this.keys[k] = false;
        });
        window.addEventListener('blur', () => { this.keys = {}; });
    }

    _toggleMenu(force) {
        const el = document.getElementById('menu');
        if (!el) return;
        this.paused = force === undefined ? !this.paused : force;
        if (this.paused) {
            el.classList.add('on');
            this.keys = {};                 // no stuck throttle behind the menu
            const mc = document.getElementById('menuclose');
            if (mc) mc.onclick = () => this._toggleMenu(false);
            el.onclick = (ev) => { if (ev.target === el) this._toggleMenu(false); };
        } else {
            el.classList.remove('on');
            if (this.clock) this.clock.getDelta();   // swallow the paused time
        }
    }

    _readInput() {
        const i = this.input, K = this.keys;
        if (this.cameraMode === 3) {
            // free camera: purely observational, does not touch the bike
            i.throttle = 0; i.brake = 0; i.steer = 0; i.lean = 0; i.hop = false; i.boost = 0;
            return;
        }
        i.throttle = K.throttle ? 1 : 0;
        i.brake = K.brake ? 1 : 0;
        i.boost = K.boost ? 1 : 0;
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

        if (this.cameraMode === 3) {
            // Free fly camera in a LOCAL frame: yaw is measured around the
            // radial under the camera, pitch above that horizon, and "forward"
            // starts as the rider's heading. With world axes the controls became
            // nonsense as soon as you flew anywhere else on the sphere.
            const f = this.freeCam, K = this.keys;
            const upR = this._freeUp.copy(f.pos).normalize();
            const hdR = b.fwdFlat(this._freeRef);
            hdR.addScaledVector(upR, -hdR.dot(upR));
            if (hdR.lengthSq() < 1e-5) hdR.copy(this._freeRight.set(1, 0, 0)).addScaledVector(upR, -upR.x);
            hdR.normalize();
            const right = this._freeRight.crossVectors(hdR, upR).normalize();
            const cp = Math.cos(f.pitch), sp = Math.sin(f.pitch);
            const dir = this._freeDir.copy(hdR).multiplyScalar(cp * Math.cos(f.yaw))
                .addScaledVector(right, cp * Math.sin(f.yaw))
                .addScaledVector(upR, sp).normalize();
            const spd2 = (K.throttle ? 42 : 14) * dt * (K.brake ? 2.4 : 1);
            if (K.throttle) f.pos.addScaledVector(dir, spd2);
            if (K.brake) f.pos.addScaledVector(dir, -spd2);
            if (K.right) f.pos.addScaledVector(right, spd2);
            if (K.left) f.pos.addScaledVector(right, -spd2);
            if (K.camHigh) f.pos.addScaledVector(upR, spd2);
            if (K.camLow) f.pos.addScaledVector(upR, -spd2);
            this.camera.position.copy(f.pos);
            this.camera.up.copy(upR);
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
            // mode 0: close chase · mode 1: same rig, further out and higher
            const dist = (this.cameraMode === 1 ? this.camDist + 5.5 : this.camDist) + spd * 0.015;
            const height = (this.cameraMode === 1 ? this.camHeight + 2.0 : this.camHeight) + b.airTime * 0.5;
            want.copy(b.pos).addScaledVector(hd, -dist).addScaledVector(up, height);
            const minR = this.terrain.radiusAtXYZ(want.x, want.y, want.z) + 1.2;
            if (want.length() < minR) want.setLength(minR);
            this.camPos.lerp(want, 1 - Math.exp(-dt * 5));
            look.copy(b.pos).addScaledVector(hd, 4).addScaledVector(up, 0.5);
            this.camLook.lerp(look, 1 - Math.exp(-dt * 7));
        }
        // ---- free look ---------------------------------------------------
        // Hold V (or the right mouse button) and move the mouse: the whole rig
        // orbits the bike, so you can check the terrain, look at the giant or
        // frame a jump without steering the bike. Release and it glides back.
        // ---- camera lock: the rig freezes in place ----------------------
        const lockHeld = !!this.keys.camLock;
        if (lockHeld && !this._lockOn) {
            this._lockOn = true;
            this._lockPos.copy(this.camPos);
            this._lockUp.copy(this.camPos).normalize();
            this.lookYaw = 0; this.lookPitch = 0;
        }
        if (!lockHeld && this._lockOn) {
            this._lockOn = false;
            this.camPos.copy(this._lockPos);   // let the follow rig glide back
        }
        const held = !!(this.keys.look || this._rmb || lockHeld || this.lookMode);
        if (!held) {
            const k = Math.exp(-dt * 3.2);
            this.lookYaw *= k; this.lookPitch *= k;
            if (Math.abs(this.lookYaw) < 1e-3) this.lookYaw = 0;
            if (Math.abs(this.lookPitch) < 1e-3) this.lookPitch = 0;
        }
        const cp = this._lookTmp.copy(this.camPos);
        const cl = this._lookTmp2.copy(this.camLook);
        if (this._lockOn) {
            // tripod: position fixed, the aim follows the bike + mouse offsets
            cp.copy(this._lockPos).lerp(this._lockPos, 1);
            const toB = this._lookRel.copy(b.pos).sub(cp);
            const dist = Math.max(8, toB.length());
            toB.normalize().applyAxisAngle(this._lockUp, this.lookYaw);
            const rightAxL = this._lookAxis.crossVectors(this._lockUp, toB).normalize();
            toB.applyAxisAngle(rightAxL, this.lookPitch);
            cl.copy(cp).addScaledVector(toB, dist);
        } else if (this.lookYaw !== 0 || this.lookPitch !== 0) {
            if (this.lookSelf) {
                // rotate the camera around its OWN axis: its position stays
                // where the chase rig put it, only the aim turns — yaw about
                // the local vertical through the camera, then pitch about the
                // camera's own right vector
                const upAx = this._lookAxis.copy(cp).normalize();
                cl.sub(cp);
                cl.applyAxisAngle(upAx, this.lookYaw);
                const rightAx = this._lookRel.crossVectors(cl, upAx);
                if (rightAx.lengthSq() > 1e-8) {
                    rightAx.normalize();
                    cl.applyAxisAngle(rightAx, this.lookPitch);
                }
                cl.add(cp);
            } else {
                // orbit the whole rig around the bike (wider pitch range now)
                const yawAxis = b.up;
                cp.sub(b.pos).applyAxisAngle(yawAxis, this.lookYaw);
                cl.sub(b.pos).applyAxisAngle(yawAxis, this.lookYaw);
                // pitch axis: the rig's own right vector
                const rightAx = this._lookAxis.crossVectors(yawAxis, cp).normalize();
                cp.applyAxisAngle(rightAx, this.lookPitch);
                cl.applyAxisAngle(rightAx, this.lookPitch);
                cp.add(b.pos); cl.add(b.pos);
                // never let the free look put the camera in the sand
                const minR = this.terrain.radiusAtXYZ(cp.x, cp.y, cp.z) + 1.0;
                if (cp.length() < minR) cp.setLength(minR);
            }
        }
        this.camera.position.copy(cp);
        if (sh > 0.001) {
            this.camera.position.addScaledVector(up, (Math.random() - 0.5) * sh);
        }
        // camera oriented by the radial from the planet's center of mass
        // (must be set BEFORE lookAt)
        this.camera.up.copy(this.camera.position).normalize();
        this.camera.lookAt(cl);
    }

    _togglePlanetarium(force) {
        const cv = document.getElementById('planetarium');
        if (!cv) return;
        this.planetarium = force === undefined ? !this.planetarium : !!force;
        cv.style.display = this.planetarium ? 'block' : 'none';
        if (this.planetarium) this._drawPlanetarium();
    }

    _ptext(ctx, txt, x, y, col, align) {
        ctx.font = 'bold 13px monospace';
        ctx.textAlign = align || 'center';
        ctx.textBaseline = 'middle';
        ctx.lineWidth = 3;
        ctx.strokeStyle = 'rgba(0,0,0,0.85)';
        ctx.strokeText(txt, x, y);
        ctx.fillStyle = col || '#e6ecf8';
        ctx.fillText(txt, x, y);
        ctx.textBaseline = 'alphabetic';
    }

    // Tab: top-down planetarium of the solar system — orbit circles, current
    // planet positions and relative body sizes (plus a size legend).
    _drawPlanetarium() {
        const cv = document.getElementById('planetarium');
        if (!cv) return;
        const ctx = cv.getContext('2d');
        const W = cv.width, H = cv.height;
        const sky = this.sky;
        ctx.setTransform(1, 0, 0, 1, 0, 0);
        ctx.imageSmoothingEnabled = false;
        ctx.fillStyle = '#04060e';
        ctx.fillRect(0, 0, W, H);

        // deterministic starfield
        if (!this._pStars) {
            const nz = new Noise(4242);
            this._pStars = [];
            for (let i = 0; i < 160; i++)
                this._pStars.push([nz._hash(i, 3) * W, nz._hash(i, 9) * H, 0.12 + nz._hash(i, 17) * 0.4]);
        }
        for (const st of this._pStars) {
            ctx.fillStyle = 'rgba(200,215,255,' + st[2].toFixed(2) + ')';
            ctx.fillRect(st[0] | 0, st[1] | 0, 1, 1);
        }

        const cx = W * 0.34, cy = H * 0.54;
        const maxA = 35000;
        const Rmax = Math.min(W * 0.30, H * 0.41);
        const kOrb = Rmax / maxA;
        const kBody = kOrb * 1.6;        // discs in true relative sizes, enlarged vs orbits
        const P = (a, ang) => [cx + Math.cos(ang) * a * kOrb, cy - Math.sin(ang) * a * kOrb];
        const colors = { 'Себан': '#ffb43c', 'Менарис': '#e8d8a8', 'Экстарис': '#9fd8c8',
                         'Вен': '#d8b48a', 'Ревона': '#eaf7ff', 'Арракис': '#d9a13a' };

        // orbit circles
        ctx.lineWidth = 1;
        for (const p of sky.planets) {
            ctx.strokeStyle = p.giant ? 'rgba(216,180,138,0.45)' : 'rgba(150,170,200,0.32)';
            ctx.beginPath(); ctx.arc(cx, cy, p.a * kOrb, 0, Math.PI * 2); ctx.stroke();
        }

        // the Sun (glow + core)
        const sunR = Math.max(3, sky.SUN_RADIUS * kBody);
        const gg = ctx.createRadialGradient(cx, cy, 0, cx, cy, sunR * 8 + 18);
        gg.addColorStop(0, 'rgba(255,244,190,0.95)');
        gg.addColorStop(0.25, 'rgba(255,200,90,0.5)');
        gg.addColorStop(1, 'rgba(255,140,40,0)');
        ctx.fillStyle = gg;
        ctx.beginPath(); ctx.arc(cx, cy, sunR * 8 + 18, 0, Math.PI * 2); ctx.fill();
        ctx.fillStyle = '#fff2b0';
        ctx.beginPath(); ctx.arc(cx, cy, sunR, 0, Math.PI * 2); ctx.fill();

        // bodies: heliocentric angles (giant = yearPhase, planets = pl.ang)
        const list = sky.planets.map(p => ({
            name: p.name, a: p.a, r: p.giant ? 3400 : p.r,
            ang: p.giant ? sky.yearPhase : p.ang, giant: !!p.giant,
        }));
        for (const b of list) {
            const pos = P(b.a, b.ang);
            const rpx = Math.max(3, b.r * kBody);
            ctx.fillStyle = colors[b.name] || '#ccc';
            ctx.strokeStyle = 'rgba(0,0,0,0.65)';
            ctx.lineWidth = 1;
            ctx.beginPath(); ctx.arc(pos[0], pos[1], rpx, 0, Math.PI * 2); ctx.fill(); ctx.stroke();
            const ux = Math.cos(b.ang), uy = -Math.sin(b.ang);
            this._ptext(ctx, b.name, pos[0] + ux * (rpx + 10), pos[1] + uy * (rpx + 10),
                        b.name === 'Вен' ? '#ffd9a8' : '#dfe8ff', ux >= 0 ? 'left' : 'right');
            if (b.giant) {
                // Arrakis / Dune orbits Ven; draw its orbit and current position
                const dOrbR = sky.DUNE_ORBIT * kOrb;
                ctx.save();
                ctx.strokeStyle = 'rgba(217,161,58,0.5)';
                ctx.setLineDash([4, 4]);
                ctx.beginPath(); ctx.arc(pos[0], pos[1], dOrbR, 0, Math.PI * 2); ctx.stroke();
                ctx.restore();
                const dpos = [pos[0] + Math.cos(sky.orbitPhase) * dOrbR,
                              pos[1] - Math.sin(sky.orbitPhase) * dOrbR];
                const dR = Math.max(3, 2600 * kBody);
                ctx.fillStyle = colors['Арракис'];
                ctx.strokeStyle = 'rgba(0,0,0,0.7)';
                ctx.beginPath(); ctx.arc(dpos[0], dpos[1], dR, 0, Math.PI * 2); ctx.fill(); ctx.stroke();
                const dx = Math.cos(sky.orbitPhase), dy = -Math.sin(sky.orbitPhase);
                this._ptext(ctx, 'Арракис (Дюна)', dpos[0] + dx * (dR + 10), dpos[1] + dy * (dR + 10),
                            '#ffe2a8', dx >= 0 ? 'left' : 'right');
            }
        }

        // header
        ctx.textAlign = 'left';
        ctx.font = 'bold 24px monospace';
        ctx.fillStyle = '#ffd070';
        ctx.fillText('ПЛАНЕТАРИЙ · ВИД СВЕРХУ', 24, 38);
        ctx.font = '14px monospace';
        ctx.fillStyle = '#b8c4da';
        ctx.fillText('Солнце в центре · орбиты в линейном масштабе · диски ×1.6', 24, 60);
        ctx.font = 'bold 14px monospace';
        ctx.fillStyle = '#ffe9c8';
        ctx.fillText('TAB — закрыть', 24, H - 22);

        // right panel: body sizes in one common scale
        const px0 = W * 0.70, py0 = 106;
        ctx.fillStyle = 'rgba(18,24,40,0.86)';
        ctx.strokeStyle = '#40506a';
        ctx.lineWidth = 1;
        ctx.fillRect(px0 - 18, py0 - 36, W - px0 - 12, H - py0 - 26);
        ctx.strokeRect(px0 - 18, py0 - 36, W - px0 - 12, H - py0 - 26);
        ctx.textAlign = 'left';
        ctx.font = 'bold 16px monospace';
        ctx.fillStyle = '#ffd070';
        ctx.fillText('РАЗМЕРЫ ТЕЛ', px0, py0 - 10);
        ctx.font = '13px monospace';
        const rows = [
            ['Солнце', 220, '#fff2b0'], ['Себан', 150, colors['Себан']],
            ['Менарис', 210, colors['Менарис']], ['Экстарис', 115, colors['Экстарис']],
            ['Вен', 3400, colors['Вен']], ['Арракис', 2600, colors['Арракис']],
            ['Ревона', 95, colors['Ревона']],
        ];
        const kLeg = 38 / 3400;
        let ry = py0 + 34;
        for (const [nm, rad, col] of rows) {
            const rr = Math.max(2.5, rad * kLeg);
            ctx.fillStyle = col; ctx.strokeStyle = 'rgba(0,0,0,0.7)';
            ctx.beginPath(); ctx.arc(px0 + 44, ry - 4, rr, 0, Math.PI * 2); ctx.fill(); ctx.stroke();
            ctx.fillStyle = '#e6ecf8';
            ctx.fillText(nm + '  r=' + rad, px0 + 94, ry);
            ry += Math.max(28, rr * 2 + 16);
        }
        ctx.fillStyle = '#9fb0c8';
        ctx.font = '12px monospace';
        ctx.fillText('диски в панели — в одном масштабе', px0, H - 54);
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
        const W = cv.width;            // on-screen map size (280)
        const S = 140;                 // terrain sampling resolution (kept low:
                                       // the map is upscaled with nearest filtering)
        if (!this._miniImg) {
            this._miniImg = ctx2.createImageData(S, S);
            this._miniOff = document.createElement('canvas');
            this._miniOff.width = S; this._miniOff.height = S;
            this._miniOffCtx = this._miniOff.getContext('2d');
        }
        const img = this._miniImg, data = img.data;
        const hArr = this._miniH || (this._miniH = new Float32Array(S * S));
        const t = this.terrain, b = this.bike;
        const sky = this.sky;
        // ---- Mercator world map ------------------------------------------
        // Square map of the WHOLE planet: longitude across, Mercator latitude
        // up. The spin axis defines north, so the terminator and the night side
        // are at their real place on the map.
        const spin = sky.spinAxis;
        const e1 = this._mk1 || (this._mk1 = new THREE.Vector3());
        const e2 = this._mk2 || (this._mk2 = new THREE.Vector3());
        const ref = Math.abs(spin.y) < 0.9 ? this._mk3 || (this._mk3 = new THREE.Vector3(0, 1, 0))
                                          : this._mk3 || (this._mk3 = new THREE.Vector3(1, 0, 0));
        e1.crossVectors(ref, spin).normalize();
        e2.crossVectors(spin, e1).normalize();
        const d = this._md;
        const LATMAX = 85 * Math.PI / 180;
        const myMax = Math.log(Math.tan(Math.PI / 4 + LATMAX / 2));
        // global direction to the sun (map day/night); the per-pixel eclipse
        // test below uses the MAIN occluders (giant/planets/giant moons),
        // while the tiny belt-rock shadows are rasterised separately
        const sunDir = sky.sunDirC || sky.sunDir;
        const hasGiantShadow = !!(sky.shadowAtDir && sky._shadowGiant && sky._shadowGiant.length);
        for (let py = 0; py < S; py++) {
            const v = (py / (S - 1)) * 2 - 1;
            const my = -v * myMax;
            const lat = 2 * Math.atan(Math.exp(my)) - Math.PI / 2;
            const cl = Math.cos(lat), sl = Math.sin(lat);
            for (let px = 0; px < S; px++) {
                const lon = ((px / (S - 1)) * 2 - 1) * Math.PI;
                const cs = Math.cos(lon), sn = Math.sin(lon);
                d.set(spin.x * sl + (e1.x * cs + e2.x * sn) * cl,
                      spin.y * sl + (e1.y * cs + e2.y * sn) * cl,
                      spin.z * sl + (e1.z * cs + e2.z * sn) * cl).normalize();
                const o = (py * S + px) * 4;
                const h = t.radiusAtXYZ(d.x, d.y, d.z) - t.R;
                hArr[py * S + px] = h;
                let r = 214, gg = 164, bb2 = 96;
                const salt = d.dot(t.dirSalt), bd = d.dot(t.dirBadland);
                const dunes = Math.max(
                    Math.exp(-Math.pow((Math.abs(d.dot(t.axisDunes1) - 0.45)) / 0.24, 2)),
                    Math.exp(-Math.pow((Math.abs(d.dot(t.axisDunes2) + 0.3)) / 0.22, 2)));
                if (salt > 0.965) { r = 235; gg = 226; bb2 = 205; }
                else if (bd > 0.95) { const band = Math.floor(h / 14) % 2; r = band ? 158 : 199; gg = band ? 102 : 133; bb2 = band ? 77 : 97; }
                else if (h > 110) {
                    // rocky highlands: only where the ground is really high.
                    // The old `mtn > 0.72` painted a huge direction cap gray
                    // even over ordinary sand, so the map disagreed with the
                    // terrain the rider actually sees.
                    const s2 = Math.min(1, (h - 110) / 200);
                    const tk = Math.min(1, 1.5 * s2);
                    r = 214 * (1 - tk) + 150 * tk;
                    gg = 164 * (1 - tk) + 126 * tk;
                    bb2 = 96 * (1 - tk) + 104 * tk;
                }
                else if (h < -2) { r = 200; gg = 152; bb2 = 92; }
                else if (dunes > 0.35) { r = 226; gg = 178; bb2 = 104; }
                // original day/night shading of the whole-planet map: the day
                // side stays bright, the night side is dimmed to 24%
                let shade = 0.78 + Math.min(0.45, h / 260);
                const lit = d.dot(sunDir);
                const dayF = THREE.MathUtils.smoothstep(lit, -0.10, 0.14);
                // eclipses: the giant / planets / moons can cover the sun for
                // this spot on Dune — a dark shadow patch on the day side
                let ecl = 1;
                if (hasGiantShadow && dayF > 0.01) ecl = sky.shadowAtDir(d, sky._shadowGiant);
                shade *= 0.24 + 0.76 * dayF * (0.10 + 0.90 * ecl);
                data[o] = r * shade; data[o + 1] = gg * shade; data[o + 2] = bb2 * shade;
                data[o + 3] = 255;
            }
        }
        // ---- shadow discs of planets / moons / belt rocks on the map -------
        // Each small occluder shadows a disc whose size comes from the true
        // size/distance ratio: project the sun->body ray onto Dune's sphere,
        // add the penumbra (distance to Dune x sun angular radius) and stamp
        // the disc directly into the map pixels (cheap and never misses a
        // small shadow on the sampling grid).
        {
            const bodies = [];
            if (sky._shadowSmall) for (const b of sky._shadowSmall) bodies.push(b);
            if (sky._beltActive) for (const b of sky._beltActive) bodies.push(b);
            if (bodies.length && sky._dunePos) {
                const P = sky._dunePos, Rd = sky.DUNE_R;
                const p2 = P.x * P.x + P.y * P.y + P.z * P.z;
                const r2 = Rd * Rd;
                const sunR = sky.SUN_RADIUS;
                const bv = this._bsV || (this._bsV = new THREE.Vector3());
                const radPx = (S - 1) / (2 * Math.PI);
                for (const B of bodies) {
                    const c = B.c;
                    const cl = Math.sqrt(c.x * c.x + c.y * c.y + c.z * c.z);
                    if (cl < 1e-3) continue;
                    const ix = c.x / cl, iy = c.y / cl, iz = c.z / cl;
                    const b = ix * P.x + iy * P.y + iz * P.z;
                    const disc = b * b - (p2 - r2);
                    if (disc < 0) continue;
                    const t = b - Math.sqrt(disc);
                    if (t <= cl) continue;           // body is not between sun and Dune
                    const Xx = ix * t, Xy = iy * t, Xz = iz * t;
                    bv.set((Xx - P.x) / Rd, (Xy - P.y) / Rd, (Xz - P.z) / Rd)
                        .applyAxisAngle(spin, sky.daySpin || 0);
                    if (bv.dot(sunDir) <= 0.02) continue;
                    const la = Math.asin(THREE.MathUtils.clamp(bv.dot(spin), -1, 1));
                    if (Math.abs(la) >= LATMAX) continue;
                    const lo = Math.atan2(bv.dot(e2), bv.dot(e1));
                    const px0 = Math.round((lo / Math.PI + 1) * 0.5 * (S - 1));
                    const lmy = Math.log(Math.tan(Math.PI / 4 + la / 2)) / myMax;
                    const py0 = Math.round((0.5 - lmy * 0.5) * (S - 1));
                    const pen = (t - cl) * (sunR / cl);
                    const rad = (B.r + pen) / Rd;
                    let rp = Math.ceil(rad * radPx / Math.max(0.25, Math.cos(la)));
                    if (rp < 1) rp = 1; else if (rp > 18) rp = 18;
                    for (let dy = -rp; dy <= rp; dy++) {
                        const qy = py0 + dy;
                        if (qy < 0 || qy >= S) continue;
                        for (let dx = -rp; dx <= rp; dx++) {
                            const d2 = dx * dx + dy * dy;
                            if (d2 > rp * rp + 0.5) continue;
                            let qx = px0 + dx;
                            if (qx < 0) qx += S; else if (qx >= S) qx -= S;
                            const oo = (qy * S + qx) * 4;
                            const f = 0.34 + 0.34 * Math.min(1, Math.sqrt(d2) / rp);
                            data[oo] *= f; data[oo + 1] *= f; data[oo + 2] *= f;
                        }
                    }
                }
            }
        }
        // ---- sun shadows of the relief ------------------------------------
        // march toward the sun using the heights already sampled above (no
        // extra height-field queries): mountains and dunes near the
        // terminator cast dark shadows that read on the map
        const msD = this._msD || (this._msD = new THREE.Vector3());
        const msT = this._msT || (this._msT = new THREE.Vector3());
        const msS = this._msS || (this._msS = new THREE.Vector3());
        const Rpl = t.R;
        const steps = [140, 340, 760];
        for (let py = 0; py < S; py += 4) {
            const v = (py / (S - 1)) * 2 - 1;
            const my = -v * myMax;
            const lat = 2 * Math.atan(Math.exp(my)) - Math.PI / 2;
            const cl = Math.cos(lat), sl = Math.sin(lat);
            for (let px = 0; px < S; px += 4) {
                const idx = py * S + px;
                const lon = ((px / (S - 1)) * 2 - 1) * Math.PI;
                const cs = Math.cos(lon), sn = Math.sin(lon);
                msD.set(spin.x * sl + (e1.x * cs + e2.x * sn) * cl,
                        spin.y * sl + (e1.y * cs + e2.y * sn) * cl,
                        spin.z * sl + (e1.z * cs + e2.z * sn) * cl).normalize();
                const sinEl = msD.dot(sunDir);
                if (sinEl <= 0.03) continue;
                const elev = Math.asin(Math.min(1, sinEl));
                if (elev > 1.0) continue;
                msT.copy(sunDir).addScaledVector(msD, -sinEl);
                const tl = msT.length();
                if (tl < 1e-4) continue;
                msT.multiplyScalar(1 / tl);
                const rLocal = Rpl + hArr[idx];
                let blocked = false;
                for (let k = 0; k < steps.length; k++) {
                    const ang = steps[k] / Rpl;
                    if (ang >= elev * 0.96) break;
                    const ca = Math.cos(ang), sa = Math.sin(ang);
                    msS.copy(msD).multiplyScalar(ca).addScaledVector(msT, sa).normalize();
                    const la = Math.asin(THREE.MathUtils.clamp(msS.dot(spin), -1, 1));
                    if (Math.abs(la) >= LATMAX) continue;
                    const lo = Math.atan2(msS.dot(e2), msS.dot(e1));
                    const sx = Math.round((lo / Math.PI + 1) * 0.5 * (S - 1));
                    const lmy = Math.log(Math.tan(Math.PI / 4 + la / 2)) / myMax;
                    const sy = Math.round((0.5 - lmy * 0.5) * (S - 1));
                    if (sx < 0 || sx >= S || sy < 0 || sy >= S) continue;
                    const hs = hArr[sy * S + sx];
                    const rayR = rLocal * Math.sin(elev) / Math.sin(elev - ang);
                    if (Rpl + hs > rayR) { blocked = true; break; }
                }
                if (blocked) {
                    for (let qy = py; qy < Math.min(S, py + 4); qy++) {
                        for (let qx = px; qx < Math.min(S, px + 4); qx++) {
                            const oo = (qy * S + qx) * 4;
                            data[oo] *= 0.42; data[oo + 1] *= 0.42; data[oo + 2] *= 0.42;
                        }
                    }
                }
            }
        }
        // upscale to the on-screen canvas with nearest filtering (pixel look)
        this._miniOffCtx.putImageData(img, 0, 0);
        ctx2.imageSmoothingEnabled = false;
        ctx2.drawImage(this._miniOff, 0, 0, W, W);
        // ---- overlays (in on-screen pixels) --------------------------------
        const px2 = [0, 0];
        const toMap = (dir, out) => {
            const la = Math.asin(THREE.MathUtils.clamp(dir.dot(spin), -1, 1));
            if (Math.abs(la) > LATMAX) return false;
            const lmy = Math.log(Math.tan(Math.PI / 4 + la / 2)) / myMax;
            const lo = Math.atan2(dir.dot(e2), dir.dot(e1));
            out[0] = (lo / Math.PI + 1) * 0.5 * (W - 1);
            out[1] = (0.5 - lmy * 0.5) * (W - 1);
            return true;
        };
        // landmarks: colour-coded dots only (no letter labels)
        const marks = [
            [t.dirBowl, '#e8d090'],
            [t.dirSalt, '#f0ece0'],
            [t.dirBadland, '#c05830'],
            [t.axisMount, '#9a8a78'],
        ];
        for (const [lm, colr] of marks) {
            if (!toMap(lm, px2)) continue;
            ctx2.fillStyle = colr;
            ctx2.fillRect(px2[0] - 3, px2[1] - 3, 6, 6);
        }
        // bike marker, rotated by the heading relative to north
        const p = this._mp.copy(b.pos).normalize();
        if (toMap(p, px2)) {
            const fwd = b.fwdFlat(this._mh);
            const east = this._mr.crossVectors(spin, p).normalize();
            const north = this._mu.crossVectors(p, east).normalize();
            const ang = Math.atan2(fwd.dot(east), fwd.dot(north));
            ctx2.save();
            ctx2.translate(px2[0], px2[1]);
            ctx2.rotate(ang);
            // dark halo + white body: readable on the bright day side too
            ctx2.beginPath();
            ctx2.moveTo(0, -10);
            ctx2.lineTo(-6.5, 6.5);
            ctx2.lineTo(6.5, 6.5);
            ctx2.closePath();
            ctx2.lineWidth = 3;
            ctx2.strokeStyle = '#1a0d02';
            ctx2.stroke();
            ctx2.fillStyle = '#fff3b0';
            ctx2.fill();
            ctx2.lineWidth = 1;
            ctx2.restore();
        }
        // sandworm icon: a chain of body dots along its trail + a head with a
        // dark maw and a light outline, easy to tell apart from the rider
        if (this.worm) {
            const tr = this.worm.trail || [];
            const nDots = Math.min(tr.length - 1, 11);
            for (let k = nDots; k >= 1; k--) {
                if (!toMap(tr[k].d, px2)) continue;
                const rr = 4.2 - k * 0.25;
                ctx2.fillStyle = '#1a0806';
                ctx2.beginPath(); ctx2.arc(px2[0], px2[1], rr + 1.4, 0, Math.PI * 2); ctx2.fill();
                ctx2.fillStyle = (k % 2) ? '#c0391c' : '#8a2412';
                ctx2.beginPath(); ctx2.arc(px2[0], px2[1], rr, 0, Math.PI * 2); ctx2.fill();
            }
            if (toMap(this.worm.dir, px2)) {
                ctx2.fillStyle = '#e8481f';
                ctx2.strokeStyle = '#1a0806';
                ctx2.lineWidth = 2.5;
                ctx2.beginPath(); ctx2.arc(px2[0], px2[1], 6.5, 0, Math.PI * 2); ctx2.fill(); ctx2.stroke();
                ctx2.lineWidth = 1;
                ctx2.fillStyle = '#ffd24a';   // maw
                ctx2.beginPath(); ctx2.arc(px2[0], px2[1], 2.8, 0, Math.PI * 2); ctx2.fill();
                ctx2.fillStyle = '#3a0e06';
                ctx2.beginPath(); ctx2.arc(px2[0], px2[1], 1.4, 0, Math.PI * 2); ctx2.fill();
            }
        }
        // ---- time + weather, drawn ON the map --------------------------------
        ctx2.font = 'bold 16px monospace';
        ctx2.fillStyle = 'rgba(0,0,0,0.55)';
        ctx2.fillRect(4, 4, W - 8, 24);
        ctx2.fillStyle = '#ffe9c8';
        ctx2.fillText('⏱ ' + sky.clockString(), 10, 21);
        const wname = this.weather.name();
        ctx2.textAlign = 'right';
        ctx2.fillStyle = this.weather.state === 'STORM' ? '#ffb060' : '#ffe9c8';
        ctx2.fillText(wname, W - 10, 21);
        ctx2.textAlign = 'left';
        // ---- wind on the map: arrow (bearing from north) + speed -----------
        {
            const wl = this.weather.windLocal || this.weather.wind;
            const east = (this._wE || (this._wE = new THREE.Vector3())).crossVectors(spin, p).normalize();
            const north = (this._wN || (this._wN = new THREE.Vector3())).crossVectors(p, east).normalize();
            const wang = Math.atan2(wl.dot(east), wl.dot(north));
            ctx2.fillStyle = 'rgba(0,0,0,0.55)';
            ctx2.fillRect(4, W - 26, W - 8, 22);
            ctx2.save();
            ctx2.translate(24, W - 15);
            ctx2.rotate(wang);
            ctx2.fillStyle = '#9fe0ff';
            ctx2.beginPath();
            ctx2.moveTo(0, -9);
            ctx2.lineTo(-5, 6);
            ctx2.lineTo(0, 3);
            ctx2.lineTo(5, 6);
            ctx2.closePath();
            ctx2.fill();
            ctx2.restore();
            ctx2.font = 'bold 15px monospace';
            ctx2.fillStyle = '#ffe9c8';
            ctx2.fillText('ветер ' + Math.round(this.weather.windSpeed * 3.6) + ' км/ч', 42, W - 9);
        }
    }

    _updateHud() {
        const b = this.bike, s = this.sky, w = this.weather;
        document.getElementById('speed').textContent = Math.round(b.speedKmh);
        document.getElementById('odo').textContent = (this.odometer / 1000).toFixed(2) + ' км';
        const bf = document.getElementById('boostfill');
        if (bf) {
            const f = THREE.MathUtils.clamp(b.boostFuel === undefined ? 1 : b.boostFuel, 0, 1);
            bf.style.width = Math.round(f * 100) + '%';
            bf.style.background = b.boosting ? '#ffe27a' : (f < 0.25 ? '#a04a20' : '#ffb040');
        }
        document.getElementById('gear').textContent =
            b.crashed ? '!' : (b.air ? 'AIR ' + b.airTime.toFixed(1) + 'с' :
            (b.wheelieTime > 0.3 ? 'WHEELIE' : ''));
    }

    start() {
        const loop = () => {
            requestAnimationFrame(loop);
            try {
            if (this.paused) {
                this.renderer.render(this.scene, this.camera);
                return;
            }
            let dt = Math.min(this.clock.getDelta(), 1 / 25);
            if (dt < 1e-4) dt = 1e-4;   // zero-interval frames break the physics
            this._readInput();
            if (window._nnDrive && this.bikeBrain) {
                // neural behaviour model drives: it predicts each candidate
                // control ~0.4 s ahead and picks the safest fast one
                const c = this.bikeBrain.control(this.bike, this.terrain, dt);
                this.input.throttle = c.throttle; this.input.brake = c.brake;
                this.input.steer = c.steer; this.input.lean = c.lean;
                this.input.boost = c.boost; this.input.hop = false;
                this.bike.setSteerVis(c.steer);
            } else if (window._drive) { this.input.throttle = 1; this.input.steer = 0; this.input.lean = 0; }
            this.weather.update(dt);
            this._sunUp = this._sunUp || new THREE.Vector3();
            this._sunUp.copy(this.bike.pos).normalize();
            // the wind is a tangent field on the sphere, sampled under the rider
            this.weather.windAt(this._sunUp, this.weather.windLocal);
            this.sky.update(dt, this.weather, this._sunUp);
            this.bike.update(dt, this.input, this.weather, this.sand);
            this.terrain.update(this.bike.pos, dt,
                this.weather.windLocal, this.weather.strength());
            this.sand.update(dt, this.weather.windLocal, this.camera, this.weather.stormFactor);
            if (this.worm) this.worm.update(dt, this.bike.pos, this.weather.windLocal, this.spice, this.wormSand);
            if (this.spice) this.spice.update(dt, this.weather.windLocal, this.camera, this.weather.stormFactor);
            if (this.wormSand) this.wormSand.update(dt, this.weather.windLocal, this.camera, this.weather.stormFactor);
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
            if (this.planetarium) this._drawPlanetarium();
            this.renderer.render(this.scene, this.camera);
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
