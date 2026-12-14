// Motocross bike: spring suspension on deformable sand, traction, wheelies,
// flips in the air, crashes. Simplified rigid body with 2 suspension wheels.
const WORLD_UP = new THREE.Vector3(0, 1, 0);

function normAngle(a) {
    while (a > Math.PI) a -= Math.PI * 2;
    while (a < -Math.PI) a += Math.PI * 2;
    return a;
}

class Bike {
    constructor(scene, terrain) {
        this.terrain = terrain;
        this.pos = new THREE.Vector3(0, 3, 300);
        this.vel = new THREE.Vector3();
        this.pitch = 0; this.roll = 0;
        this.pitchRate = 0; this.yawRate = 0;
        this.up = new THREE.Vector3(0, 1, 0);
        this.contacts = [false, false];     // front, rear
        this.lens = [CFG.SUS_REST, CFG.SUS_REST];
        this.prevLens = [CFG.SUS_REST, CFG.SUS_REST];
        this.springF = 0;
        this.groundTime = 0;
        this.sink = 0;
        // tricks
        this.air = false; this.airTime = 0; this.rotAcc = 0;
        this.wheelieTime = 0; this.wheelieAwarded = false;
        this.stoppieTime = 0;
        // crash
        this.crashed = false; this.crashTimer = 0;
        this.events = [];
        this.speedKmh = 0;
        this._gp = 0;                 // smoothed target pitch (kills voxel-step noise)
        this._tv = new THREE.Vector3();
        this._tv2 = new THREE.Vector3();
        this._slopeF = 0;
        this._lastRight = new THREE.Vector3(1, 0, 0);
        this._lastFwd = new THREE.Vector3(0, 0, 1);
        this.stuckTime = 0;
        this.groundSm = [0, 0];       // stair-smoothed ground under each wheel
        this.wheelGy = [0, 0];
        this._gndSm = 0;              // smoothed ground under the bike center
        this._tmp = { n: new THREE.Vector3(), n0: new THREE.Vector3(), w: new THREE.Vector3(), right: new THREE.Vector3(), fwd: new THREE.Vector3(),
                      fwdP: new THREE.Vector3(), off: new THREE.Vector3(), w: new THREE.Vector3(),
                      velH: new THREE.Vector3(), side: new THREE.Vector3() };
        this._buildMesh(scene);
    }

    _buildMesh(scene) {
        const g = this.group = new THREE.Group();
        const bodyMat = new THREE.MeshLambertMaterial({ color: 0xd06820 });
        const darkMat = new THREE.MeshLambertMaterial({ color: 0x2a2a30 });
        const tireMat = new THREE.MeshLambertMaterial({ color: 0x1c1c20 });
        const skinMat = new THREE.MeshLambertMaterial({ color: 0xc8a078 });
        const suitMat = new THREE.MeshLambertMaterial({ color: 0x8a7a52 });

        const box = (w, h, d, mat, x, y, z, rx = 0) => {
            const m = new THREE.Mesh(new THREE.BoxGeometry(w, h, d), mat);
            m.position.set(x, y, z); m.rotation.x = rx;
            g.add(m); return m;
        };
        // frame: forward is +z
        this.frame = box(0.34, 0.36, CFG.WHEELBASE * 0.92, bodyMat, 0, 0.12, 0);
        box(0.5, 0.4, 0.62, bodyMat, 0, 0.4, 0.2);             // tank
        box(0.44, 0.18, 0.75, darkMat, 0, 0.48, -0.5);         // seat
        box(0.12, 0.62, 0.12, darkMat, 0, 0.55, CFG.WHEELBASE / 2 - 0.15, 0.35);  // fork
        this.bar = box(0.74, 0.1, 0.1, darkMat, 0, 0.88, CFG.WHEELBASE / 2 - 0.2);
        box(0.11, 0.52, 0.11, darkMat, 0, 0.5, -CFG.WHEELBASE / 2 + 0.15, -0.3);  // shock
        // wheels
        const wg = new THREE.CylinderGeometry(CFG.WHEEL_R, CFG.WHEEL_R, 0.22, 10);
        this.wheelF = new THREE.Mesh(wg, tireMat);
        this.wheelF.rotation.z = Math.PI / 2;
        this.wheelF.position.set(0, -CFG.SUS_REST, CFG.WHEELBASE / 2);
        g.add(this.wheelF);
        this.wheelR = new THREE.Mesh(new THREE.CylinderGeometry(CFG.WHEEL_R * 1.08, CFG.WHEEL_R * 1.08, 0.26, 10), tireMat);
        this.wheelR.rotation.z = Math.PI / 2;
        this.wheelR.position.set(0, -CFG.SUS_REST, -CFG.WHEELBASE / 2);
        g.add(this.wheelR);
        // rider
        this.rider = new THREE.Group();
        const torso = new THREE.Mesh(new THREE.BoxGeometry(0.34, 0.52, 0.24), suitMat);
        torso.position.set(0, 0.88, -0.15); torso.rotation.x = 0.35;
        const head = new THREE.Mesh(new THREE.SphereGeometry(0.17, 6, 5), skinMat);
        head.position.set(0, 1.3, 0.05);
        const armL = new THREE.Mesh(new THREE.BoxGeometry(0.09, 0.5, 0.09), suitMat);
        armL.position.set(-0.24, 0.82, 0.42); armL.rotation.x = 0.9;
        const armR = armL.clone(); armR.position.x = 0.24;
        const legL = new THREE.Mesh(new THREE.BoxGeometry(0.12, 0.45, 0.14), suitMat);
        legL.position.set(-0.22, 0.45, -0.35); legL.rotation.x = -0.7;
        const legR = legL.clone(); legR.position.x = 0.22;
        this.riderLegL = legL; this.riderLegR = legR;
        this.rider.add(torso, head, armL, armR, legL, legR);
        this.riderTorso = torso;
        g.add(this.rider);
        // headlight (night)
        this.light = new THREE.SpotLight(0xffeecc, 0, 60, 0.5, 0.5, 1.2);
        this.light.position.set(0, 0.75, 0.9);
        g.add(this.light);
        this.lightTarget = new THREE.Object3D();
        this.lightTarget.position.set(0, 0, 25);
        g.add(this.lightTarget);
        this.light.target = this.lightTarget;
        scene.add(g);
        this.wheelRot = 0;
        const hd = new THREE.Vector3(1, 0, 0).cross(this.terrain.spawnDir).normalize();
        this.place(this.terrain.spawnDir, hd);
    }

    // put the bike on the ground at a spot (spawn / respawn)
    place(dir, heading) {
        const r = this.terrain.radiusAt(dir) + CFG.WHEEL_R + CFG.SUS_REST + 0.3;
        this.pos.copy(dir).multiplyScalar(r);
        this.vel.set(0, 0, 0);
        this.up.copy(dir).normalize();
        this.heading = heading
            ? heading.clone().addScaledVector(dir, -heading.dot(dir)).normalize()
            : new THREE.Vector3(1, 0, 0).cross(dir).normalize();
        this.pitch = 0; this.roll = 0;
        this.pitchRate = 0; this.yawRate = 0;
        this.crashed = false; this.crashTimer = 0;
        this.air = false; this.airTime = 0; this.rotAcc = 0;
        this.wheelieTime = 0; this.stoppieTime = 0; this.wheelieAwarded = false;
        this.groundTime = 0.3;
        for (let i = 0; i < 2; i++) {
            const s = i === 0 ? 1 : -1;
            const wd = this._tv.copy(dir).addScaledVector(this.heading, CFG.WHEELBASE / 2 * s).normalize();
            this.groundSm[i] = this.terrain.radiusAt(wd);
            this.wheelGy[i] = this.groundSm[i];
        }
        this._gndSm = this.terrain.radiusAt(dir);
        this.lens[0] = this.lens[1] = CFG.SUS_REST;
        this.prevLens[0] = this.prevLens[1] = CFG.SUS_REST;
    }

    setHeadlight(on) { this.light.intensity = on ? 2.2 : 0; }

    fwdFlat(out) { return out.copy(this.heading); }

    _step(h, input, weather, sandFX, t) {
        const T = this._tmp, terrain = this.terrain;
        // true Newtonian gravity of the planet: g = G0 * (R / r)^2.
        // Escape velocity ~ sqrt(2*g*R) ≈ 650 km/h — unreachable, so the
        // bike physically cannot leave; air density thins exponentially.
        const rNow = this.pos.length();
        const gEff = CFG.G * (terrain.R / rNow) * (terrain.R / rNow);
        const altNow = rNow - terrain.radiusAtXYZ(this.pos.x, this.pos.y, this.pos.z);
        this.vel.addScaledVector(this.up, -gEff * h);
        const airRho = Math.exp(-Math.max(0, altNow) / 300);
        if (airRho < 1) {
            const vh = this.vel.length();
            const drag = 0.0015 * (1 - airRho) * vh * vh;
            if (vh > 0.1) this.vel.addScaledVector(this.vel, -drag * h / vh);
        }

        const fwdFlat = this.fwdFlat(T.fwd);
        const right = T.right.copy(this.up).cross(fwdFlat);
        if (right.lengthSq() < 0.09) {
            right.copy(this._lastRight.lengthSq() > 0.5 ? this._lastRight
                       : T.n0.set(1, 0, 0).cross(this.up));
        }
        right.normalize();
        this._lastRight.copy(right);
        const fwd = T.fwd.copy(right).cross(this.up).normalize();
        this._lastFwd.copy(fwd);
        const fwdP = T.fwdP.copy(fwd).multiplyScalar(Math.cos(this.pitch))
            .addScaledVector(this.up, Math.sin(this.pitch));

        // slope authority: how well this terrain can be climbed (freeride:
        // everything is rideable, steep rock just slows you down)
        terrain.normalAtXYZ(this.pos.x, this.pos.y, this.pos.z, T.n0);
        const slopeAuth = THREE.MathUtils.clamp(T.n0.y * 1.7, 0.18, 1);

        // suspension raycasts
        this.prevLens[0] = this.lens[0]; this.prevLens[1] = this.lens[1];
        this.springF = 0;
        let contacts = 0;
        for (let i = 0; i < 2; i++) {
            const sgn = i === 0 ? 1 : -1;   // 0=front, 1=rear
            const wdir = T.w.copy(this.pos).addScaledVector(fwdFlat, CFG.WHEELBASE / 2 * sgn).normalize();
            const gyRaw = terrain.radiusAt(wdir);
            const rise = gyRaw - this.groundSm[i];
            if (rise > 0) {
                const climb = Math.max(2.5, Math.hypot(this.vel.x, this.vel.z)) * slopeAuth;
                this.groundSm[i] += Math.min(rise, climb * h);
            } else {
                this.groundSm[i] = gyRaw;
            }
            const gy = this.groundSm[i];
            this.wheelGy[i] = gy;
            let len = this.pos.dot(wdir) - gy - CFG.WHEEL_R;
            len = THREE.MathUtils.clamp(len, 0, CFG.SUS_MAX);
            this.lens[i] = len;
            const comp = CFG.SUS_REST - len;
            // sticky contact: hysteresis stops flicker on block edges
            const contact = comp > 0.002 || (this.contacts[i] && comp > -0.05);
            this.contacts[i] = contact;
            if (contact) {
                contacts++;
                const cv = (this.prevLens[i] - len) / h;
                let f = CFG.SUS_K * comp + CFG.SUS_C * cv;
                f = THREE.MathUtils.clamp(f, 0, 3800);
                this.springF += f;
                // pitch torque from suspension forces
                this.pitchRate += (i === 1 ? f : -f) * (CFG.WHEELBASE / 2) / 150 * h * 0.8;
                // record contact point for FX
                T.w.copy(wdir).multiplyScalar(gy + CFG.WHEEL_R * 0.4);
                if (i === 1) this._rearContact = T.w.clone();
                else this._frontContact = T.w.clone();
            }
        }
        const anyContact = contacts > 0;
        if (anyContact) this.groundTime = 0.3; else this.groundTime -= h;

        // stance: surface normal built from REAL heights under 4 probe points
        // (front/rear along heading, left/right across) — voxel steps included
        if (contacts === 2 && this.vel.dot(this.up) < 1) {
            const rad = T.n0.copy(this.pos).normalize();
            const pr = this._tv.copy(rad);
            const sF = terrain.radiusAt(this._tv2.copy(pr).addScaledVector(fwdFlat, 1.2).normalize());
            const sB = terrain.radiusAt(this._tv2.copy(pr).addScaledVector(fwdFlat, -1.2).normalize());
            const rgt = T.right;
            const sR = terrain.radiusAt(this._tv2.copy(pr).addScaledVector(rgt, 0.8).normalize());
            const sL = terrain.radiusAt(this._tv2.copy(pr).addScaledVector(rgt, -0.8).normalize());
            const slopeF = (sF - sB) / 2.4, slopeR = (sR - sL) / 1.6;
            this._slopeF += ((Math.abs(slopeF) > Math.abs(this._slopeF) ? slopeF : this._slopeF * 0.9) - this._slopeF) * 0.5;
            T.n.copy(rad).addScaledVector(fwdFlat, -slopeF).addScaledVector(rgt, -slopeR).normalize();
            this._upT = this._upT || new THREE.Vector3().copy(this.up);
            this._upT.lerp(T.n, Math.min(1, 4 * h)).normalize();
            this.up.lerp(this._upT, Math.min(1, 6 * h)).normalize();
        } else if (contacts === 0 && !this.crashed && this.vel.dot(this.up) > -3) {
            // in flight the bike gently levels out toward the planet radial
            T.n0.copy(this.pos).normalize();
            this.up.lerp(T.n0, Math.min(1, 1.6 * h)).normalize();
        }

        // slope along heading (from smoothed wheel heights), low-passed so
        // voxel steps don't jerk the pitch target around
        const gpRaw = Math.atan2(this.wheelGy[0] - this.wheelGy[1], CFG.WHEELBASE);
        this._gp += (gpRaw - this._gp) * Math.min(1, 6 * h);
        const groundPitch = this._gp;

        if (this.crashed) {
            this.crashTimer -= h;
            this.vel.multiplyScalar(Math.max(0, 1 - 3 * h));
            this.roll += ((Math.sin(this.crashTimer * 9) * 0.5 + 0.9) - this.roll) * 4 * h;
            this.pitch += (groundPitch - this.pitch) * 3 * h;
            if (this.crashTimer <= 0) {
                this.crashed = false; this.roll = 0;
                this.pitch = groundPitch; this.pitchRate = 0;
                // right the bike: stance normal from the surface under it
                terrain.normalAtXYZ(this.pos.x, this.pos.y, this.pos.z, T.n);
                this.up.copy(T.n);
                this._upT = this._upT || new THREE.Vector3();
                this._upT.copy(T.n);
                // reposition cleanly on the ground so the bike can't stay buried
                const pd2 = this._tv.copy(this.pos).normalize();
                const gy2 = terrain.radiusAt(pd2);
                const alt2 = this.pos.length();
                const minR = gy2 + CFG.WHEEL_R + CFG.SUS_REST;
                if (alt2 < minR) this.pos.multiplyScalar(minR / alt2);
                this._gndSm = gy2;
                for (let w2 = 0; w2 < 2; w2++) {
                    const s2 = w2 === 0 ? 1 : -1;
                    const wd2 = this._tv.copy(pd2).addScaledVector(fwdFlat, CFG.WHEELBASE / 2 * s2).normalize();
                    this.groundSm[w2] = terrain.radiusAt(wd2);
                    this.wheelGy[w2] = this.groundSm[w2];
                }
                const vr2 = this.vel.dot(this.up);
                if (vr2 < 0) this.vel.addScaledVector(this.up, -vr2);
            }
        } else {
            // pitch control
            const lean = input.lean;
            if (anyContact) {
                this.pitchRate += (groundPitch - this.pitch) * 6 * h;
                this.pitchRate -= this.pitchRate * 4 * h;
                this.pitchRate += lean * 4.2 * h;
                // keep wheelies/stoppies within sane bounds
                const lim = this.contacts[1] ? 1.25 : -0.55;
                if (this.pitch > lim && lean > 0 && this.contacts[1]) this.pitchRate -= 6 * h;
                if (this.pitch < lim && lean < 0 && this.contacts[0]) this.pitchRate += 6 * h;
            } else {
                this.pitchRate += lean * 3.8 * h;
                this.rotAcc += this.pitchRate * h;
                // landing assist: level out gently when descending near the ground
                const alt = this.pos.length()
                    - terrain.radiusAtXYZ(this.pos.x, this.pos.y, this.pos.z)
                    - CFG.WHEEL_R - CFG.SUS_MAX;
                if (alt < 3 && this.vel.dot(this.up) < 0) {
                    this.pitchRate += (this._gp - this.pitch) * 3 * h;
                }
            }
            this.pitch += this.pitchRate * h;
            this.pitch = THREE.MathUtils.clamp(this.pitch, -1.1, 2.9);

            // steering
            const speed = this.vel.length();
            const dirF = this.vel.dot(fwdFlat) >= 0 ? 1 : -1;
            const steerAuth = anyContact ? (this.contacts[1] && !this.contacts[0] ? 0.55 : 1) : 0.35;
            const targetYawRate = -input.steer * 2.1 * Math.min(1, speed / 7) * steerAuth * dirF /
                (1 + speed * 0.015);
            this.yawRate += (targetYawRate - this.yawRate) * Math.min(1, 6 * h);
            this.heading.applyAxisAngle(this.up, this.yawRate * h).normalize();
            const rollTarget = input.steer * (0.28 + speed * 0.006);
            this.roll += (rollTarget - this.roll) * Math.min(1, 5 * h);

            // engine + brake
            const grip = weather.gripMul() * (this.sink > 0.5 ? 0.7 : 1);
            const n = T.n; terrain.normalAtXYZ(this.pos.x, this.pos.y, this.pos.z, n);
            const climb = THREE.MathUtils.clamp(1 - Math.abs(this._slopeF) * 1.1, 0.3, 1);
            if (this.contacts[1] && input.throttle > 0 && this.vel.dot(fwdFlat) < CFG.TOP_SPEED) {
                let drive = CFG.ENGINE_ACC * input.throttle * grip * climb;
                if (this.pitch > 0.5) drive *= 0.45;    // wheelie: less drive
                this.vel.addScaledVector(fwdP, drive * h);
            }
            const velH = T.velH.copy(this.vel).addScaledVector(this.up, -this.vel.dot(this.up));
            const vLen = velH.length();
            if (input.brake > 0 && anyContact) {
                const dec = Math.min(CFG.BRAKE_ACC * input.brake * h, vLen);
                if (vLen > 0.01) this.vel.addScaledVector(velH.normalize(), -dec);
            }
            // drag: aero + rolling + sinking into soft sand
            if (vLen > 0.02) {
                const dragA = 0.0029 * vLen * vLen + (anyContact ? CFG.SAND_DRAG * this.sink * (0.4 + weather.stormFactor) : 0);
                const dec = Math.min(dragA * h, vLen);
                this.vel.addScaledVector(velH.normalize(), -dec);
            }
            // lateral grip (drift when braking into a turn)
            const side = T.side.copy(this.up).cross(fwd).normalize();
            let latG = CFG.LAT_GRIP * weather.gripMul();
            if (input.brake > 0.4 && Math.abs(input.steer) > 0.3) latG *= 0.3;
            if (!this.contacts[1]) latG *= 0.55;
            const vSide = this.vel.dot(side);
            this._drift = vSide / Math.max(1, this.vel.length());
            this.vel.addScaledVector(side, -vSide * Math.min(1, latG * h));

            // storm wind pushes the bike along the local surface
            const wd2 = weather.wind.x * this.up.x + weather.wind.y * this.up.y + weather.wind.z * this.up.z;
            const wk = weather.stormFactor * 0.05 * h;
            this.vel.x += (weather.wind.x - this.up.x * wd2) * wk;
            this.vel.y += (weather.wind.y - this.up.y * wd2) * wk;
            this.vel.z += (weather.wind.z - this.up.z * wd2) * wk;

            // hop
            if (input.hop && this.groundTime > 0) {
                this.vel.addScaledVector(this.up, 4.4);
                this.groundTime = 0;
                input.hop = false;
            }
        }

        // normal force from suspension
        this.vel.addScaledVector(this.up, (this.springF / CFG.MASS) * h);

        // integrate
        this.pos.addScaledVector(this.vel, h);

        // ground following: climb rate limited by slope steepness
        const pd = this._tv.copy(this.pos).normalize();
        const gRaw = terrain.radiusAt(pd);
        const alt = this.pos.length();
        const rise = gRaw - this._gndSm;
        if (rise > 0) {
            const climb = Math.max(2.5, Math.hypot(this.vel.x, this.vel.z)) * slopeAuth;
            this._gndSm += Math.min(rise, climb * h);
        } else {
            this._gndSm = gRaw;
        }
        if (alt < this._gndSm + 0.22) {
            this.pos.multiplyScalar((this._gndSm + 0.22) / alt);
            const vr = this.vel.dot(this.up);
            if (vr < 0) this.vel.addScaledVector(this.up, -vr * 1.12);
            // sand absorbs: bounce energy capped (no trampoline launches)
            const vr2 = this.vel.dot(this.up);
            if (vr2 > 9) this.vel.addScaledVector(this.up, -(vr2 - 9));
        }

        // sink factor for drag / spray
        let sinkAcc = 0, cnt = 0;
        for (let i = 0; i < 2; i++) if (this.contacts[i]) { sinkAcc += (CFG.SUS_REST - this.lens[i]) / CFG.SUS_REST; cnt++; }
        this.sink += ((cnt ? sinkAcc / cnt : 0) - this.sink) * Math.min(1, 10 * h);

        // sand spray from wheels
        if (sandFX && !this.crashed) {
            const spd = this.vel.length();
            for (let i = 0; i < 2; i++) {
                if (!this.contacts[i]) continue;
                const cp = i === 1 ? this._rearContact : this._frontContact;
                if (!cp) continue;
                const intensity = this.sink * spd * (i === 1 ? (0.5 + input.throttle) : 0.4);
                const n = Math.min(22, Math.floor(intensity * 2.2));
                if (n > 0) sandFX.wheel(cp.x, cp.y, cp.z, this.vel.x, this.vel.z, n);
            }
            // carving tracks into the sand
            if (spd > 2) {
                const depth = Math.min(1.1, 0.2 + this.sink * 1.4) * Math.min(1, spd / 14);
                for (let i = 0; i < 2; i++) {
                    if (!this.contacts[i]) continue;
                    const cp = i === 1 ? this._rearContact : this._frontContact;
                    if (cp) terrain.carveXYZ(cp.x, cp.y, cp.z, depth);
                }
            }
        }

        // stuck rescue: buried or pinned against a slope with throttle applied
        if (!this.crashed && anyContact && input.throttle > 0 && this.vel.length() < 0.8) {
            this.stuckTime += h;
            if (this.stuckTime > 2) {
                this.stuckTime = 0;
                this.pos.addScaledVector(this.up, 1.6);
                this._gndSm = terrain.radiusAtXYZ(this.pos.x, this.pos.y, this.pos.z);
                this.vel.copy(fwdFlat).multiplyScalar(2);
                this.pitch = groundPitch; this.roll = 0; this.pitchRate = 0;
            }
        } else {
            this.stuckTime = 0;
        }

        // trick bookkeeping: grounded means groundTime > 0 (hysteresis,
        // so momentary contact flicker doesn't count as landing)
        if (this.groundTime <= 0) {
            if (!this.air) { this.air = true; this.airTime = 0; this.rotAcc = 0; }
            this.airTime += h;
        } else if (this.air) {
            this.air = false;
            // harsh landing check: only after a real jump, not voxel bumps
            const mismatch = Math.abs(normAngle(this.pitch - groundPitch));
            if (this.airTime > 0.5 && mismatch > 1.15 && this.vel.length() > 9) {
                this.crashed = true; this.crashTimer = 1.4;
                this.vel.multiplyScalar(0.25);
                this.events.push({ type: 'crash' });
            } else {
                if (!this.crashed && this.airTime > 0.3)
                    this.events.push({ type: 'land', airTime: this.airTime, rot: this.rotAcc });
                this.pitchRate = 0;
            }
            this.rotAcc = 0;
        }
        // wheelies / stoppies
        if (!this.crashed && anyContact) {
            if (this.contacts[1] && !this.contacts[0] && this.pitch > 0.15 && this.vel.length() > 4) {
                this.wheelieTime += h;
                if (this.wheelieTime > 1.2 && !this.wheelieAwarded) {
                    this.wheelieAwarded = true;
                    this.events.push({ type: 'wheelie', time: this.wheelieTime });
                }
            } else if (this.contacts[0] && !this.contacts[1] && this.pitch < -0.12) {
                this.stoppieTime += h;
                if (this.stoppieTime > 1.0 && !this.wheelieAwarded) {
                    this.wheelieAwarded = true;
                    this.events.push({ type: 'stoppie', time: this.stoppieTime });
                }
            } else {
                this.wheelieTime = 0; this.stoppieTime = 0; this.wheelieAwarded = false;
            }
        }
    }

    update(dt, input, weather, sandFX) {
        const sub = 3, h = dt / sub;
        for (let s = 0; s < sub; s++) this._step(h, input, weather, sandFX);
        this.speedKmh = this.vel.length() * 3.6;
        this._updateMesh(dt);
    }

    _updateMesh(dt) {
        const T = this._tmp;
        const fwdFlat = this.fwdFlat(T.fwd);
        const right = T.right.copy(this.up).cross(fwdFlat);
        if (right.lengthSq() < 0.09) right.copy(this._lastRight);
        right.normalize();
        this._lastRight.copy(right);
        const fwdP = T.fwd.copy(right).cross(this.up).normalize()
            .multiplyScalar(Math.cos(this.pitch)).addScaledVector(this.up, Math.sin(this.pitch));
        const m = new THREE.Matrix4().makeBasis(right, this.up, fwdP);
        this.group.quaternion.setFromRotationMatrix(m);
        this.group.position.copy(this.pos);
        this.group.rotateZ(this.roll * 0.6);
        // suspension visuals
        this.wheelF.position.y = -this.lens[0];
        this.wheelR.position.y = -this.lens[1];
        const spd = this.vel.length();
        this.wheelRot += spd / CFG.WHEEL_R * dt * (this.contacts[1] ? 1 : 0.6);
        this.wheelF.rotation.x = this.wheelRot;
        this.wheelR.rotation.x = this.wheelRot;
        const st = this._steerVis || 0;
        this.bar.rotation.y = -st * 0.4;
        // rider actively balances: leans into the turn smoothly
        const leanTarget = st * Math.min(0.5, 0.2 + this.vel.length() * 0.002);
        this._riderLean = (this._riderLean || 0) + (leanTarget - (this._riderLean || 0)) * Math.min(1, 4 * dt);
        this.rider.rotation.z = this._riderLean - this.roll * 0.1;
        this.riderTorso.rotation.x = 0.35 - (this.air ? 0.5 : 0) + this.pitch * 0.2;
        this.riderTorso.rotation.y = st * 0.35;
        this.riderLegL.rotation.x = -0.7 + Math.abs(this._drift || 0) * 1.1;
        this.riderLegR.rotation.x = -0.7;
    }

    setSteerVis(s) { this._steerVis = s; }
}
