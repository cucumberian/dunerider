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
        this._lookFwd = new THREE.Vector3();
        this._mp = new THREE.Vector3(); this._mh = new THREE.Vector3(); this._mr = new THREE.Vector3();
        this._mu = new THREE.Vector3(); this._md = new THREE.Vector3();
        this.planetarium = false;
        this._pStars = null;
        this._planHits = [];
        this._planHover = null;
        this.planView = { zoom: 1, panX: 0, panY: 0 };
        this._planDrag = null;
        this._bindMouse();
    }

    init(onReady) {
        const canvas = document.getElementById('scene');
        this.renderer = new THREE.WebGLRenderer({ canvas, antialias: false, powerPreference: 'high-performance' });
        this.renderer.setPixelRatio(1);
        this.scene = new THREE.Scene();
        this.sky = new Sky(this.scene);
        // far plane covers the stars and the outermost planet; the sky shell
        // itself stays behind the ~1 km terrain shell in the depth buffer
        this.camera = new THREE.PerspectiveCamera(74, 16 / 9, 0.5, this.sky.SKY_FAR);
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
            // giant sand rays: buried in the sand, emerge with pouring sand,
            // then glide slowly around the planet with slow wing beats
            this.raySand = new SandFX(this.scene, this.terrain, {
                color: 0xe3c08a, ambient: false,
                onDie: (x, y, z) => { if (this.sandRays) this.sandRays.depositSand(x, y, z); },
            });
            this.rayMist = new SandFX(this.scene, this.terrain, {
                color: 0xe9d5ac, ambient: false, mist: true, opacity: 0.28,
            });
            this.sandRays = typeof SandRayHerd !== 'undefined'
                ? new SandRayHerd(this.scene, this.terrain, this.raySand, this.bike.pos,
                    this.bike.fwdFlat(new THREE.Vector3()), this.rayMist)
                : null;
            // solid structures (sand rays etc.) register generically as
            // support surfaces for the bike — no ray-specific bike code
            if (this.sandRays) {
                if (!this.terrain.supports) this.terrain.supports = [];
                this.terrain.supports.push(this.sandRays);
            }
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
        if (this.raySand) this.raySand.setScale(h, this.camera.fov);
        if (this.rayMist) this.rayMist.setScale(h, this.camera.fov);
    }

    _setCamMode(m) {
        this.cameraMode = m;
    }

    _bindMouse() {
        document.addEventListener('mousemove', (e) => {
            // hold V or the right mouse button to look around
            if (!(this.keys.look || this._rmb || this.lookMode)) return;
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
            if (this._rmb) e.preventDefault();
        });
        document.addEventListener('wheel', (e) => {
            // mouse wheel zooms the follow camera
            if (this.cameraMode === 0 || this.cameraMode === 1) {
                this.camDist = THREE.MathUtils.clamp(this.camDist + e.deltaY * 0.012, 2.5, 30);
            }
        }, { passive: true });
        // planetarium: hover dossiers, wheel zoom, drag panning
        const pcv = document.getElementById('planetarium');
        if (pcv) {
            const toCanvas = (e) => {
                const r = pcv.getBoundingClientRect();
                return [(e.clientX - r.left) * pcv.width / r.width,
                        (e.clientY - r.top) * pcv.height / r.height];
            };
            pcv.addEventListener('mousemove', (e) => {
                if (!this.planetarium || this._planDrag) return;
                const [x, y] = toCanvas(e);
                let hit = null, best = 1e9;
                for (const h of this._planHits) {
                    const dd = Math.hypot(x - h.x, y - h.y);
                    const lim = Math.max(h.r + 8, 15);
                    if (dd < lim && dd < best) { best = dd; hit = h.key; }
                }
                if (hit !== this._planHover) { this._planHover = hit; this._drawPlanetarium(); }
            });
            pcv.addEventListener('mouseleave', () => {
                if (!this._planDrag && this._planHover) {
                    this._planHover = null; this._drawPlanetarium();
                }
            });
            pcv.addEventListener('mousedown', (e) => {
                if (!this.planetarium || e.button !== 0) return;
                const r = pcv.getBoundingClientRect();
                this._planDrag = {
                    x: e.clientX, y: e.clientY,
                    panX: this.planView.panX, panY: this.planView.panY,
                    sx: pcv.width / r.width, sy: pcv.height / r.height,
                };
                pcv.style.cursor = 'grabbing';
                e.preventDefault();
            });
            window.addEventListener('mousemove', (e) => {
                const d = this._planDrag;
                if (!d || !this.planetarium) return;
                this.planView.panX = d.panX + (e.clientX - d.x) * d.sx;
                this.planView.panY = d.panY + (e.clientY - d.y) * d.sy;
                this._drawPlanetarium();
            });
            window.addEventListener('mouseup', () => {
                if (this._planDrag) { this._planDrag = null; pcv.style.cursor = 'grab'; }
            });
            pcv.addEventListener('wheel', (e) => {
                if (!this.planetarium) return;
                e.preventDefault();
                const [mx, my] = toCanvas(e);
                const L = this._planLayout(pcv.width, pcv.height);
                const v = this.planView;
                const nz = THREE.MathUtils.clamp(v.zoom * Math.exp(-e.deltaY * 0.0012), 0.55, 9);
                const bx = L.cx0 + (mx - v.panX - L.cx0) / v.zoom;
                const by = L.cy0 + (my - v.panY - L.cy0) / v.zoom;
                v.panX = mx - L.cx0 - (bx - L.cx0) * nz;
                v.panY = my - L.cy0 - (by - L.cy0) * nz;
                v.zoom = nz;
                this._drawPlanetarium();
            }, { passive: false });
            pcv.addEventListener('dblclick', () => {
                if (!this.planetarium) return;
                this.planView.zoom = 1; this.planView.panX = 0; this.planView.panY = 0;
                this._drawPlanetarium();
            });
        }
        window.addEventListener('resize', () => {
            if (this.planetarium) { this._resizePlanetarium(); this._drawPlanetarium(); }
        });
    }

    _bindInput() {
        const map = {
            KeyW: 'throttle', ArrowUp: 'throttle',
            KeyS: 'brake', ArrowDown: 'brake',
            KeyA: 'left', ArrowLeft: 'left',
            KeyD: 'right', ArrowRight: 'right',
            ShiftLeft: 'boost', ShiftRight: 'boost', CapsLock: 'leanBack', Space: 'leanFwd', KeyF: 'hop', KeyR: 'reset',
            KeyC: 'cam',
            KeyV: 'look', KeyX: 'lookToggle', KeyB: 'lookPivot',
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
        i.throttle = K.throttle ? 1 : 0;
        i.brake = K.brake ? 1 : 0;
        i.boost = K.boost ? 1 : 0;
        i.steer = (K.right ? 1 : 0) - (K.left ? 1 : 0);   // +1 = right
        const airborne = !this.bike.contacts[0] && !this.bike.contacts[1];
        // Space: weight forward (front-flip in the air); F: jump.
        i.lean = (K.leanBack ? 1 : 0) - ((K.leanFwd && airborne) ? 1 : 0);
        // Edge-detect F so one press = one hop (holding F must not auto-hop
        // again on every landing).
        const hopNow = !!K.hop;
        i.hop = hopNow && !this._hopPrev;
        this._hopPrev = hopNow;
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
        // chase camera follows the rider, not just the chassis centre: it
        // rolls with the bike's lean and shifts with the rider's body
        // (Q/E lateral hang-off and back/forward weight shift). This is what
        // makes the horizon/rotation match the leaned bike.
        const sideC = this._camSide || (this._camSide = new THREE.Vector3());
        sideC.crossVectors(up, hd).normalize();
        const camFox = this._camFox || (this._camFox = new THREE.Vector3());
        camFox.copy(sideC).multiplyScalar((b.riderSide || 0) * 0.18)
            .addScaledVector(hd, -(b._wsVis || 0) * 0.26);
        const camUp = this._camUp || (this._camUp = new THREE.Vector3());
        const leanVis = (b.lean || 0) * 0.6;
        camUp.copy(up).multiplyScalar(Math.cos(leanVis))
            .addScaledVector(sideC, Math.sin(leanVis)).normalize();
        const riderPos = this._camRider || (this._camRider = new THREE.Vector3());
        riderPos.copy(b.pos).add(camFox);

        if (this.cameraMode === 2) {
            // cinematic: slow orbit around the rider (axis = local up)
            this.cineAng += dt * 0.14;
            const t1 = new THREE.Vector3(1, 0, 0).cross(up).normalize();
            const t2 = new THREE.Vector3().crossVectors(up, t1);
            want.copy(riderPos)
                .addScaledVector(t1, Math.sin(this.cineAng) * 13)
                .addScaledVector(t2, Math.cos(this.cineAng) * 13)
                .addScaledVector(up, 4.5 + Math.sin(this.cineAng * 0.7) * 1.5);
            if (!b.inCave) {
                const minR = this.terrain.radiusAtXYZ(want.x, want.y, want.z) + 1.5;
                if (want.length() < minR) want.setLength(minR);
            }
            look.copy(riderPos).addScaledVector(up, 1.2);
            this.camPos.lerp(want, 1 - Math.exp(-dt * 2.2));
            this.camLook.lerp(look, 1 - Math.exp(-dt * 2.2));
        } else {
            // mode 0: close chase · mode 1: same rig, further out and higher
            const dist = (this.cameraMode === 1 ? this.camDist + 5.5 : this.camDist) + spd * 0.015;
            const height = (this.cameraMode === 1 ? this.camHeight + 2.0 : this.camHeight) + b.airTime * 0.5;
            want.copy(riderPos).addScaledVector(hd, -dist).addScaledVector(up, height);
            if (!b.inCave) {
                const minR = this.terrain.radiusAtXYZ(want.x, want.y, want.z) + 1.2;
                if (want.length() < minR) want.setLength(minR);
            }
            this.camPos.lerp(want, 1 - Math.exp(-dt * 5));
            look.copy(riderPos).addScaledVector(hd, 4).addScaledVector(up, 0.5);
            this.camLook.lerp(look, 1 - Math.exp(-dt * 7));
        }
        // ---- free look ---------------------------------------------------
        // Hold V (or the right mouse button) and move the mouse: the whole rig
        // orbits the bike, so you can check the terrain, look at the giant or
        // frame a jump without steering the bike. Release and it glides back.
        const held = !!(this.keys.look || this._rmb || this.lookMode);
        if (!held) {
            const k = Math.exp(-dt * 3.2);
            this.lookYaw *= k; this.lookPitch *= k;
            if (Math.abs(this.lookYaw) < 1e-3) this.lookYaw = 0;
            if (Math.abs(this.lookPitch) < 1e-3) this.lookPitch = 0;
        }
        const cp = this._lookTmp.copy(this.camPos);
        const cl = this._lookTmp2.copy(this.camLook);
        if (this.lookYaw !== 0 || this.lookPitch !== 0) {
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
                if (!b.inCave) {
                    const minR = this.terrain.radiusAtXYZ(cp.x, cp.y, cp.z) + 1.0;
                    if (cp.length() < minR) cp.setLength(minR);
                }
            }
        }
        // ---- cave camera: boom collision + slightly wider FOV ----------------
        // The old clamp projected the camera onto the NEAREST SDF wall; in a
        // bend / loop / branch that could be another tunnel or the far side of
        // rock, and the view went black. Instead shorten the boom from the
        // rider along the line of sight until it clears the wall.
        if (b.inCave && this.terrain.caves) {
            const caves = this.terrain.caves;
            const piv = this._camPivot || (this._camPivot = new THREE.Vector3());
            piv.copy(b.pos).addScaledVector(camUp, 0.9);
            const qObj = this._camCQ || (this._camCQ = {});
            let qp = caves.query(piv, qObj);
            if (qp.air < 0.25) { piv.copy(b.pos); qp = caves.query(piv, qObj); }
            const minAir = Math.min(1.1, Math.max(0.45, qp.air * 0.55));
            const dx = cp.x - piv.x, dy = cp.y - piv.y, dz = cp.z - piv.z;
            const len = Math.hypot(dx, dy, dz);
            if (len > 0.2) {
                const steps = Math.max(4, Math.min(14, Math.ceil(len / 0.7)));
                const samp = this._camSamp || (this._camSamp = new THREE.Vector3());
                let good = 0, bad = 1;
                for (let s = 1; s <= steps; s++) {
                    const t = s / steps;
                    samp.set(piv.x + dx * t, piv.y + dy * t, piv.z + dz * t);
                    if (caves.query(samp, qObj).air < minAir) { bad = t; break; }
                    good = t;
                }
                if (good < 1) {
                    for (let it = 0; it < 4; it++) {
                        const t = (good + bad) * 0.5;
                        samp.set(piv.x + dx * t, piv.y + dy * t, piv.z + dz * t);
                        if (caves.query(samp, qObj).air >= minAir) good = t; else bad = t;
                    }
                    const tUse = Math.max(good, 0.12);
                    cp.set(piv.x + dx * tUse, piv.y + dy * tUse, piv.z + dz * tUse);
                }
            }
        }
        // widen the lens a little inside tunnels so the walls do not fill the frame
        const caveK = (b.inCave && this.terrain.caves) ? 1 : 0;
        this._caveFovK = (this._caveFovK || 0) + (caveK - (this._caveFovK || 0)) * (1 - Math.exp(-dt * 6));
        const wantFov = 74 + 12 * this._caveFovK;
        if (Math.abs(this.camera.fov - wantFov) > 0.05) {
            this.camera.fov = wantFov;
            this.camera.updateProjectionMatrix();
        }
        this.camera.position.copy(cp);
        if (sh > 0.001) {
            this.camera.position.addScaledVector(up, (Math.random() - 0.5) * sh);
        }
        // Camera up: chase/cinematic rigs follow the bike's lean
        // (rider hang-off included). Must be set BEFORE lookAt.
        this.camera.up.copy(camUp);
        this.camera.lookAt(cl);
    }

    _resizePlanetarium() {
        const cv = document.getElementById('planetarium');
        if (!cv) return;
        const w = Math.max(320, Math.floor(window.innerWidth));
        const h = Math.max(240, Math.floor(window.innerHeight));
        if (cv.width !== w || cv.height !== h) {
            cv.width = w; cv.height = h;
            this._pStars = null;             // regenerate star positions for new size
        }
    }

    _togglePlanetarium(force) {
        const cv = document.getElementById('planetarium');
        if (!cv) return;
        this.planetarium = force === undefined ? !this.planetarium : !!force;
        this._planHover = null;
        this._planDrag = null;
        cv.style.display = this.planetarium ? 'block' : 'none';
        if (this.planetarium) {
            this._resizePlanetarium();
            this.planView.zoom = 1; this.planView.panX = 0; this.planView.panY = 0;
            cv.style.cursor = 'grab';
            this._drawPlanetarium();
        }
    }

    _ptext(ctx, txt, x, y, col, align, size) {
        ctx.font = 'bold ' + (size || 13) + 'px monospace';
        ctx.textAlign = align || 'center';
        ctx.textBaseline = 'middle';
        ctx.lineWidth = 3;
        ctx.strokeStyle = 'rgba(0,0,0,0.85)';
        ctx.strokeText(txt, x, y);
        ctx.fillStyle = col || '#e6ecf8';
        ctx.fillText(txt, x, y);
        ctx.textBaseline = 'alphabetic';
    }

    _pwrap(ctx, text, x, y, maxW, lineH, col, yMax) {
        ctx.textAlign = 'left';
        ctx.textBaseline = 'alphabetic';
        ctx.fillStyle = col || '#e6ecf8';
        const words = String(text).split(' ');
        let line = '';
        for (const w of words) {
            const test = line ? line + ' ' + w : w;
            if (line && ctx.measureText(test).width > maxW) {
                ctx.fillText(line, x, y); y += lineH;
                if (yMax && y > yMax) return y;
                line = w;
            } else line = test;
        }
        if (line) { ctx.fillText(line, x, y); y += lineH; }
        return y;
    }

    _planetariumInfo(key) {
        const sky = this.sky;
        const dE1 = sky.GS_ORBIT * Math.cos(sky.yearPhase) + sky.DUNE_ORBIT * Math.cos(sky.orbitPhase);
        const dE2 = sky.GS_ORBIT * Math.sin(sky.yearPhase) + sky.DUNE_ORBIT * Math.sin(sky.orbitPhase);
        const fmtT = (sec) => sec >= 3600 ? (sec / 3600).toFixed(1) + ' ч' : (sec / 60).toFixed(1) + ' мин';
        if (key === 'sun') {
            return {
                name: 'Канопус (Альфа Киля)',
                type: 'Жёлто-белый сверхгигант F0, центр системы',
                fields: [
                    ['РАДИУС / ДИАМЕТР', sky.SUN_RADIUS + ' / ' + (sky.SUN_RADIUS * 2) + ' ед. (в модели)'],
                    ['РАССТОЯНИЕ ДО ДЮНЫ', sky._duneDist.toFixed(0) + ' ед.'],
                    ['ПЕРИОД', '— (неподвижен относительно звёзд)'],
                    ['ТЕМПЕРАТУРА', '≈ 7400 K / 5500 °C (поверхность)'],
                    ['СОСТАВ', 'Водород ~74%, гелий ~25%, металлы ~1%.'],
                ],
                desc: 'Канопус (Альфа Киля) — ярчайшая звезда созвездия Киля и вторая по яркости на ночном небе. Настоящий сверхгигант поглотил бы систему Дюны, поэтому его радиус в модели условно уменьшен; газовый гигант Вен обращается вокруг Канопуса.',
            };
        }
        if (key === 'dune') {
            return {
                name: 'Арракис (Дюна)',
                type: 'Пустынный мир, спутник Вена',
                fields: [
                    ['РАДИУС / ДИАМЕТР', sky.DUNE_R + ' / ' + (sky.DUNE_R * 2) + ' ед.'],
                    ['ОРБИТА', 'вокруг Вена, ' + sky.DUNE_ORBIT + ' ед.'],
                    ['ПЕРИОД', fmtT(sky.T_DUNE)],
                    ['РАССТОЯНИЕ ДО СОЛНЦА', sky._duneDist.toFixed(0) + ' ед.'],
                    ['ТЕМПЕРАТУРА', '+58 °C днём / −20 °C ночью'],
                    ['АТМОСФЕРА', 'N₂ 78%, O₂ 21%, Ar и CO₂ 1%, следы пряности.'],
                    ['ЛУНЫ', 'Креллн (пятна — мышь-кенгуру) и Арвон (рельеф кулака).'],
                ],
                desc: 'Единственный во Вселенной источник Пряности. Игрок находится здесь; орбита Дюны лежит в одной плоскости с лунами и поясом астероидов Вена.',
            };
        }
        if (key.startsWith('vn')) {
            const m = sky.moons[+key.slice(2)];
            if (!m) return null;
            const per = 2 * Math.PI / m.sp;
            const d2 = sky.DUNE_ORBIT * sky.DUNE_ORBIT + m.orb * m.orb
                - 2 * sky.DUNE_ORBIT * m.orb * Math.cos(m.ang - sky.orbitPhase);
            return {
                name: m.name,
                type: 'Луна Вена, размером с Дюну',
                fields: [
                    ['РАДИУС / ДИАМЕТР', m.r + ' / ' + (m.r * 2) + ' ед.'],
                    ['ОРБИТА ВОКРУГ ВЕНА', m.orb + ' ед.'],
                    ['ПЕРИОД', fmtT(per)],
                    ['РАССТОЯНИЕ ДО ДЮНЫ', Math.sqrt(Math.max(0, d2)).toFixed(0) + ' ед.'],
                    ['ТЕМПЕРАТУРА', '−170 °C'],
                    ['АТМОСФЕРА', 'Нет (каменисто-ледяная кора).'],
                ],
                desc: 'Спутник газового гиганта Вена; по размеру сравним с Дюной. Обращается в экваториальной плоскости Вена, в одной плоскости с поясом астероидов.',
            };
        }
        if (key.startsWith('dm')) {
            const i = +key.slice(2);
            const m = sky.duneMoons[i];
            if (!m) return null;
            const per = 2 * Math.PI / m.sp;
            return {
                name: m.name,
                type: i === 0 ? 'Первая луна Арракиса' : 'Вторая луна Арракиса',
                fields: [
                    ['РАДИУС / ДИАМЕТР', m.r + ' / ' + (m.r * 2) + ' ед.'],
                    ['ОРБИТА ВОКРУГ ДЮНЫ', m.orb + ' ед.'],
                    ['ПЕРИОД', fmtT(per)],
                    ['ТЕМПЕРАТУРА', '−90 °C (затмения Веном)'],
                    ['АТМОСФЕРА', 'Нет.'],
                ],
                desc: i === 0
                    ? 'Креллн: тёмные пятна на поверхности складываются в силуэт пустынной мыши-кенгуру (Муад’Диб).'
                    : 'Арвон: рельеф поверхности образует рисунок человеческого кулака.',
            };
        }
        const pl = sky.planets.find(p => p.name === key);
        if (!pl) return null;
        const giant = pl.giant;
        const r = pl.r;
        const ang = giant ? sky.yearPhase : pl.ang;
        const qx = pl.a * Math.cos(ang), qy = pl.a * Math.sin(ang);
        const distDune = Math.hypot(qx - dE1, qy - dE2);
        const per = 2 * Math.PI / pl.sp;
        const LORE = {
            'Себан': {
                type: 'Раскалённая планета внутреннего кольца',
                temp: '+480 °C днём / +320 °C ночью',
                atm: 'Разреженная: CO₂ 70%, пары металлов 25%, SO₂ 5%.',
                desc: 'Непригодна для жизни: базальтовая кора и океаны магмы на дневной стороне.',
            },
            'Менарис': {
                type: 'Планета с плотной углекислотной атмосферой',
                temp: '+190 °C (парниковый эффект)',
                atm: 'CO₂ 96%, N₂ 3%, SO₂ 1%; давление ≈ 40 атм, облака серной кислоты.',
                desc: 'Плотная жёлтая дымка полностью скрывает поверхность.',
            },
            'Экстарис': {
                type: 'Небольшой газовый гигант внешнего кольца',
                temp: '−145 °C (верх облаков)',
                atm: 'H₂ 89%, He 10%, CH₄ и NH₃ 1%.',
                desc: 'Бирюзовые полосы облаков; вокруг — тонкое кольцо.',
            },
            'Вен': {
                type: 'Огромный газовый гигант',
                temp: '−170 °C (верх облаков)',
                atm: 'H₂ 90%, He 9%, CH₄ и NH₃ 1%.',
                desc: 'Огромный газовый гигант: в 10 раз больше Дюны. Вокруг Вена обращаются Арракис (Дюна), четыре луны размером с Дюну и пояс астероидов.',
            },
            'Ревона': {
                type: 'Маленькая ледяная планета на окраине системы',
                temp: '−225 °C',
                atm: 'Разреженная: N₂ 60%, CH₄ 35%, CO 5%.',
                desc: 'Крайняя планета системы; поверхность — водяной и метановый лёд.',
            },
        };
        const lo = LORE[pl.name] || {};
        return {
            name: pl.name,
            type: lo.type || 'Планета',
            fields: [
                ['РАДИУС / ДИАМЕТР', r + ' / ' + (r * 2) + ' ед.'],
                ['ОРБИТА ОТ СОЛНЦА', pl.a + ' ед.'],
                ['РАССТОЯНИЕ ДО ДЮНЫ', distDune.toFixed(0) + ' ед.'],
                ['ПЕРИОД ОБРАЩЕНИЯ', fmtT(per)],
                ['ТЕМПЕРАТУРА', lo.temp || '—'],
                ['АТМОСФЕРА', lo.atm || '—'],
            ],
            desc: lo.desc || '',
        };
    }

    _planLayout(W, H) {
        const panelW = Math.min(340, Math.max(250, W * 0.27));
        const px0 = W - panelW - 32;
        const cx0 = (px0 - 16) * 0.5;
        const cy0 = H * 0.54;
        const Rmax = Math.max(70, Math.min((px0 - 16) * 0.42, H * 0.40));
        return { panelW, px0, cx0, cy0, Rmax };
    }

    // Tab: full-screen top-down planetarium — orbit circles, live positions,
    // true relative sizes, hover dossiers, wheel zoom and drag panning.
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
        this._planHits = [];
        const hits = this._planHits;
        const hover = this._planHover;

        // deterministic starfield (rebuilt for the current canvas size)
        if (!this._pStars || this._pStarsW !== W || this._pStarsH !== H) {
            const nz = new Noise(4242);
            this._pStars = [];
            for (let i = 0; i < 220; i++)
                this._pStars.push([nz._hash(i, 3) * W, nz._hash(i, 9) * H, 0.10 + nz._hash(i, 17) * 0.42]);
            this._pStarsW = W; this._pStarsH = H;
        }
        for (const st of this._pStars) {
            ctx.fillStyle = 'rgba(200,215,255,' + st[2].toFixed(2) + ')';
            ctx.fillRect(st[0] | 0, st[1] | 0, 1, 1);
        }

        const L = this._planLayout(W, H);
        const v = this.planView;
        const cx = L.cx0 + v.panX, cy = L.cy0 + v.panY;
        const maxA = Math.max(...sky.planets.map(p => p.a));
        const zoom = v.zoom;
        const kOrb = (L.Rmax / maxA) * zoom;
        const kBody = kOrb;            // true relative body sizes
        const P = (a, ang) => [cx + Math.cos(ang) * a * kOrb, cy - Math.sin(ang) * a * kOrb];
        const giantP = sky.planets.find(p => p.giant);
        const giantPos = giantP ? P(giantP.a, sky.yearPhase) : null;
        const colors = { 'Себан': '#ffb43c', 'Менарис': '#e8d8a8', 'Экстарис': '#9fd8c8',
                         'Вен': '#d8b48a', 'Ревона': '#eaf7ff', 'Арракис': '#d9a13a' };

        // orbit circles
        ctx.lineWidth = 1;
        for (const p of sky.planets) {
            ctx.strokeStyle = p.giant ? 'rgba(216,180,138,0.45)' : 'rgba(150,170,200,0.34)';
            ctx.beginPath(); ctx.arc(cx, cy, p.a * kOrb, 0, Math.PI * 2); ctx.stroke();
        }

        // asteroid belt of Ven: translucent annulus + live rock positions
        if (giantPos && sky.beltRings && sky.beltRings.length) {
            if (!this._beltRange) {
                let mn = 1e9, mx = 0;
                for (const br of sky.beltRings) for (const rk of br.rocks) {
                    const rr = Math.hypot(rk.x, rk.z);
                    if (rr - rk.r < mn) mn = rr - rk.r;
                    if (rr + rk.r > mx) mx = rr + rk.r;
                }
                this._beltRange = { mn, mx };
            }
            const R1 = this._beltRange.mn * kOrb, R2 = this._beltRange.mx * kOrb;
            ctx.save();
            ctx.beginPath();
            ctx.arc(giantPos[0], giantPos[1], R2, 0, Math.PI * 2);
            ctx.arc(giantPos[0], giantPos[1], R1, 0, Math.PI * 2, true);
            ctx.closePath();
            ctx.fillStyle = 'rgba(170,160,140,0.13)';
            ctx.fill('evenodd');
            ctx.strokeStyle = 'rgba(170,160,140,0.32)';
            ctx.lineWidth = 1;
            ctx.beginPath(); ctx.arc(giantPos[0], giantPos[1], R1, 0, Math.PI * 2); ctx.stroke();
            ctx.beginPath(); ctx.arc(giantPos[0], giantPos[1], R2, 0, Math.PI * 2); ctx.stroke();
            ctx.fillStyle = 'rgba(210,195,165,0.8)';
            for (const br of sky.beltRings) {
                const th = br.pts.rotation.y, ct = Math.cos(th), st = Math.sin(th);
                for (const rk of br.rocks) {
                    const xr = rk.x * ct + rk.z * st;
                    const zr = -rk.x * st + rk.z * ct;
                    const sz = Math.max(1, Math.min(3, rk.r * kOrb * 2));
                    ctx.fillRect(giantPos[0] + xr * kOrb - sz / 2, giantPos[1] + zr * kOrb - sz / 2, sz, sz);
                }
            }
            ctx.restore();
            if (zoom >= 0.9) {
                ctx.font = '11px monospace';
                ctx.fillStyle = 'rgba(190,180,160,0.85)';
                ctx.textAlign = 'left';
                ctx.fillText('пояс астероидов', giantPos[0] + R2 * 0.72, giantPos[1] + R2 * 0.72);
            }
        }

        // Canopus: glow + core
        const sunR = Math.max(3, sky.SUN_RADIUS * kBody);
        // compact halo: it must not swallow the inner orbits on the map
        const haloR = sunR * 2.0 + 10;
        const gg = ctx.createRadialGradient(cx, cy, 0, cx, cy, haloR);
        gg.addColorStop(0, 'rgba(255,252,235,0.94)');
        gg.addColorStop(0.35, 'rgba(255,238,185,0.42)');
        gg.addColorStop(1, 'rgba(255,190,90,0)');
        ctx.fillStyle = gg;
        ctx.beginPath(); ctx.arc(cx, cy, haloR, 0, Math.PI * 2); ctx.fill();
        ctx.fillStyle = '#fffbe8';
        ctx.beginPath(); ctx.arc(cx, cy, sunR, 0, Math.PI * 2); ctx.fill();
        hits.push({ key: 'sun', x: cx, y: cy, r: Math.max(sunR, 8) });
        if (hover === 'sun') {
            ctx.strokeStyle = '#ffe27a'; ctx.lineWidth = 2;
            ctx.beginPath(); ctx.arc(cx, cy, sunR + 8, 0, Math.PI * 2); ctx.stroke();
        }

        // bodies: heliocentric angles (giant = yearPhase, planets = pl.ang)
        const list = sky.planets.map(p => ({
            name: p.name, a: p.a, r: p.r,
            ang: p.giant ? sky.yearPhase : p.ang, giant: !!p.giant,
        }));
        let dunePos = null;
        for (const b of list) {
            const pos = P(b.a, b.ang);
            const rpx = Math.max(3, b.r * kBody);
            ctx.fillStyle = colors[b.name] || '#ccc';
            ctx.strokeStyle = 'rgba(0,0,0,0.65)';
            ctx.lineWidth = 1;
            ctx.beginPath(); ctx.arc(pos[0], pos[1], rpx, 0, Math.PI * 2); ctx.fill(); ctx.stroke();
            hits.push({ key: b.name, x: pos[0], y: pos[1], r: Math.max(rpx, 6) });
            if (hover === b.name) {
                ctx.strokeStyle = '#ffe27a'; ctx.lineWidth = 2;
                ctx.beginPath(); ctx.arc(pos[0], pos[1], rpx + 7, 0, Math.PI * 2); ctx.stroke();
            }
            const ux = Math.cos(b.ang), uy = -Math.sin(b.ang);
            this._ptext(ctx, b.name, pos[0] + ux * (rpx + 10), pos[1] + uy * (rpx + 10),
                        b.name === 'Вен' ? '#ffd9a8' : '#dfe8ff', ux >= 0 ? 'left' : 'right');
            if (b.giant) {
                // Arrakis / Dune orbits Ven
                const dOrbR = sky.DUNE_ORBIT * kOrb;
                ctx.save();
                ctx.strokeStyle = 'rgba(217,161,58,0.55)';
                ctx.setLineDash([4, 4]);
                ctx.beginPath(); ctx.arc(pos[0], pos[1], dOrbR, 0, Math.PI * 2); ctx.stroke();
                ctx.restore();
                const dpos = [pos[0] + Math.cos(sky.orbitPhase) * dOrbR,
                              pos[1] - Math.sin(sky.orbitPhase) * dOrbR];
                dunePos = dpos;
                const dR = Math.max(3, sky.DUNE_R * kBody);
                ctx.fillStyle = colors['Арракис'];
                ctx.strokeStyle = 'rgba(0,0,0,0.7)';
                ctx.beginPath(); ctx.arc(dpos[0], dpos[1], dR, 0, Math.PI * 2); ctx.fill(); ctx.stroke();
                hits.push({ key: 'dune', x: dpos[0], y: dpos[1], r: Math.max(dR, 6) });
                if (hover === 'dune') {
                    ctx.strokeStyle = '#ffe27a'; ctx.lineWidth = 2;
                    ctx.beginPath(); ctx.arc(dpos[0], dpos[1], dR + 7, 0, Math.PI * 2); ctx.stroke();
                }
                const dx = Math.cos(sky.orbitPhase), dy = -Math.sin(sky.orbitPhase);
                this._ptext(ctx, 'Арракис (Дюна)', dpos[0] + dx * (dR + 10), dpos[1] + dy * (dR + 10),
                            '#ffe2a8', dx >= 0 ? 'left' : 'right');
            }
        }

        // moons of Ven (4) — orbits, discs, labels at zoom
        if (giantPos) {
            for (let i = 0; i < sky.moons.length; i++) {
                const m = sky.moons[i];
                const orbR = m.orb * kOrb;
                ctx.strokeStyle = 'rgba(190,170,140,0.30)';
                ctx.setLineDash([3, 3]);
                ctx.beginPath(); ctx.arc(giantPos[0], giantPos[1], orbR, 0, Math.PI * 2); ctx.stroke();
                ctx.setLineDash([]);
                const mp = [giantPos[0] + Math.cos(m.ang) * orbR, giantPos[1] - Math.sin(m.ang) * orbR];
                const rr = Math.max(2.0, m.r * kBody);
                ctx.fillStyle = ['#d8c8a8', '#b8a890', '#c8b090', '#a89878'][i % 4];
                ctx.strokeStyle = 'rgba(0,0,0,0.65)';
                ctx.lineWidth = 1;
                ctx.beginPath(); ctx.arc(mp[0], mp[1], rr, 0, Math.PI * 2); ctx.fill(); ctx.stroke();
                hits.push({ key: 'vn' + i, x: mp[0], y: mp[1], r: Math.max(rr, 5) });
                if (hover === 'vn' + i) {
                    ctx.strokeStyle = '#ffe27a'; ctx.lineWidth = 2;
                    ctx.beginPath(); ctx.arc(mp[0], mp[1], rr + 5, 0, Math.PI * 2); ctx.stroke();
                }
                if (zoom >= 1.3) {
                    this._ptext(ctx, m.name, mp[0], mp[1] - rr - 8, '#e6d8bc', 'center', 11);
                }
            }
        }
        // moons of Dune: Krelln and Arvon
        if (dunePos) {
            for (let i = 0; i < sky.duneMoons.length; i++) {
                const m = sky.duneMoons[i];
                const orbR = m.orb * kOrb;
                ctx.strokeStyle = 'rgba(210,180,110,0.38)';
                ctx.setLineDash([2, 3]);
                ctx.beginPath(); ctx.arc(dunePos[0], dunePos[1], orbR, 0, Math.PI * 2); ctx.stroke();
                ctx.setLineDash([]);
                const mp = [dunePos[0] + Math.cos(m.ang) * orbR, dunePos[1] - Math.sin(m.ang) * orbR];
                const rr = Math.max(1.8, m.r * kBody);
                ctx.fillStyle = i === 0 ? '#c4b8a4' : '#b6aa96';
                ctx.strokeStyle = 'rgba(0,0,0,0.65)';
                ctx.lineWidth = 1;
                ctx.beginPath(); ctx.arc(mp[0], mp[1], rr, 0, Math.PI * 2); ctx.fill(); ctx.stroke();
                hits.push({ key: 'dm' + i, x: mp[0], y: mp[1], r: Math.max(rr, 5) });
                if (hover === 'dm' + i) {
                    ctx.strokeStyle = '#ffe27a'; ctx.lineWidth = 2;
                    ctx.beginPath(); ctx.arc(mp[0], mp[1], rr + 4, 0, Math.PI * 2); ctx.stroke();
                }
                if (zoom >= 1.8) {
                    this._ptext(ctx, m.name, mp[0], mp[1] - rr - 8, '#e6d8bc', 'center', 11);
                }
            }
        }

        // header
        ctx.textAlign = 'left';
        const tSize = Math.min(26, Math.max(18, W * 0.021));
        ctx.font = 'bold ' + tSize.toFixed(0) + 'px monospace';
        ctx.fillStyle = '#ffd070';
        ctx.fillText('ПЛАНЕТАРИЙ — СИСТЕМА КАНОПУСА', 24, 38);
        ctx.font = '14px monospace';
        ctx.fillStyle = '#b8c4da';
        ctx.fillText('вид сверху, диски в истинном масштабе, колесо — зум, ЛКМ — панорама', 24, 60);
        ctx.fillText('двойной клик — сброс, TAB — закрыть', 24, 78);

        // right panel: hovered body dossier, or the size legend
        const px0 = L.px0, panelW = L.panelW, py0 = Math.max(132, 110 + tSize);
        ctx.fillStyle = 'rgba(18,24,40,0.90)';
        ctx.strokeStyle = '#40506a';
        ctx.lineWidth = 1;
        ctx.fillRect(px0 - 16, py0 - 36, panelW + 16, H - py0 - 22);
        ctx.strokeRect(px0 - 16, py0 - 36, panelW + 16, H - py0 - 22);
        ctx.textAlign = 'left';
        const info = hover ? this._planetariumInfo(hover) : null;
        const wrapW = panelW - 14;
        if (info) {
            ctx.font = 'bold 16px monospace';
            ctx.fillStyle = '#ffd070';
            ctx.fillText(info.name.toUpperCase(), px0, py0 - 10);
            let y = py0 + 14;
            ctx.font = '13px monospace';
            y = this._pwrap(ctx, info.type, px0, y, wrapW, 16, '#ffd9a8', H - 30) + 8;
            for (const [label, val] of info.fields) {
                if (y > H - 46) break;
                ctx.font = '11px monospace';
                ctx.fillStyle = '#8fa4c4';
                ctx.fillText(label, px0, y);
                y += 15;
                ctx.font = '13px monospace';
                y = this._pwrap(ctx, val, px0 + 6, y, wrapW - 6, 16, '#e6ecf8', H - 30) + 5;
            }
            if (y < H - 70) {
                ctx.font = 'bold 11px monospace';
                ctx.fillStyle = '#ffd070';
                ctx.fillText('ОСОБЕННОСТИ', px0, y + 4);
                y += 19;
                ctx.font = '13px monospace';
                this._pwrap(ctx, info.desc, px0, y, wrapW, 16, '#c8d4e8', H - 30);
            }
        } else {
            ctx.font = 'bold 16px monospace';
            ctx.fillStyle = '#ffd070';
            ctx.fillText('РАЗМЕРЫ ТЕЛ', px0, py0 - 10);
            const rows = [['Канопус', sky.SUN_RADIUS, '#fff4c4']];
            for (const nm of ['Себан', 'Менарис', 'Экстарис', 'Вен']) {
                const p = sky.planets.find(q => q.name === nm);
                if (p) rows.push([nm, p.r, colors[nm]]);
            }
            rows.push(['Арракис', sky.DUNE_R, colors['Арракис']]);
            const rv = sky.planets.find(q => q.name === 'Ревона');
            if (rv) rows.push(['Ревона', rv.r, colors['Ревона']]);
            ctx.font = '13px monospace';
            const kLeg = 36 / sky.GIANT_R;
            const discX = px0 + 36;
            const textX = px0 + 84;
            let ry = py0 + 34;
            let prevRr = null;
            for (const [nm, rad, col] of rows) {
                const rr = Math.max(2.5, rad * kLeg);
                // baseline sits 4 px below the disc centre; keep centres apart
                // by both disc radii so a larger body never overlaps the row above.
                if (prevRr !== null) ry += Math.max(22, prevRr + rr + 16);
                ctx.fillStyle = col; ctx.strokeStyle = 'rgba(0,0,0,0.7)';
                ctx.beginPath(); ctx.arc(discX, ry - 4, rr, 0, Math.PI * 2); ctx.fill(); ctx.stroke();
                ctx.fillStyle = '#e6ecf8';
                ctx.fillText(nm + '  r=' + rad, textX, ry);
                prevRr = rr;
            }
            // keep the notes right under the legend instead of glued to the
            // bottom of the screen, where they drifted away from the list
            const fy = Math.min(ry + 26, H - 88);
            ctx.fillStyle = '#9fb0c8';
            ctx.font = '12px monospace';
            ctx.fillText('луны Вена: r 1900–2600', px0, fy);
            ctx.fillText('луны Дюны: r 180–225', px0, fy + 16);
            ctx.fillText('диски в панели — один масштаб', px0, fy + 32);
            ctx.fillText('наведите на тело на карте', px0, fy + 48);
        }
        ctx.fillStyle = '#9fb0c8';
        ctx.font = '13px monospace';
        ctx.fillText('зум ×' + zoom.toFixed(1), 24, H - 24);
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
        // sand ray icons: manta silhouette (dim while it travels under the sand)
        if (this.sandRays && this.sandRays.rays) {
            for (const ray of this.sandRays.rays) {
                if (!toMap(ray.dir, px2)) continue;
                const eastR = new THREE.Vector3().crossVectors(spin, ray.dir).normalize();
                const northR = new THREE.Vector3().crossVectors(ray.dir, eastR).normalize();
                const angR = Math.atan2(ray.heading.dot(eastR), ray.heading.dot(northR));
                ctx2.save();
                ctx2.translate(px2[0], px2[1]);
                ctx2.rotate(angR);
                ctx2.globalAlpha = ray.state === 'buried' ? 0.38 : 1;
                ctx2.lineJoin = 'round';
                ctx2.beginPath();
                ctx2.moveTo(0, -9.0);
                ctx2.quadraticCurveTo(3.4, -3.0, 11.0, 2.2);
                ctx2.lineTo(10.2, 4.3);
                ctx2.quadraticCurveTo(5.0, 3.1, 2.1, 2.5);
                ctx2.lineTo(1.6, 6.0);
                ctx2.lineTo(0.7, 12.8);
                ctx2.lineTo(0, 10.8);
                ctx2.lineTo(-0.7, 12.8);
                ctx2.lineTo(-1.6, 6.0);
                ctx2.lineTo(-2.1, 2.5);
                ctx2.quadraticCurveTo(-5.0, 3.1, -10.2, 4.3);
                ctx2.lineTo(-11.0, 2.2);
                ctx2.quadraticCurveTo(-3.4, -3.0, 0, -9.0);
                ctx2.closePath();
                ctx2.lineWidth = 2.8;
                ctx2.strokeStyle = '#1a0d02';
                ctx2.stroke();
                ctx2.fillStyle = ray.state === 'emerging' ? '#ffe3a4' : (ray.state === 'stirring' ? '#ead39a' : (ray.state === 'flying' ? '#e8b56a' : '#c79a5e'));
                ctx2.fill();
                ctx2.fillStyle = 'rgba(70,38,12,0.8)';
                ctx2.beginPath(); ctx2.ellipse(0, -1.2, 1.3, 3.0, 0, 0, Math.PI * 2); ctx2.fill();
                ctx2.restore();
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
            if (this.sandRays) this.sandRays.update(dt, this.bike.pos, this.camera);
            if (this.raySand) this.raySand.update(dt, this.weather.windLocal, this.camera, this.weather.stormFactor);
            if (this.rayMist) this.rayMist.update(dt, this.weather.windLocal, this.camera, this.weather.stormFactor);
            if (this.spice) this.spice.update(dt, this.weather.windLocal, this.camera, this.weather.stormFactor);
            if (this.wormSand) this.wormSand.update(dt, this.weather.windLocal, this.camera, this.weather.stormFactor);
            this.sky.updateVisuals(this.camera);
            this.bike.setHeadlight(Math.max(this.sky.nightFactor, this.bike.inCave ? 1 : 0));
            this._updateCamera(dt);
            this._processEvents();
            this.odometer += (this.bike.speedKmh / 3.6) * dt;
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
