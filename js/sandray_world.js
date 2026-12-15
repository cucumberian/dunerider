// Giant sand rays living in the Dune world. Each one starts buried under the
// sand, claws its way out while sand pours off its body/wings, then glides
// slowly over the planet with slow wing beats. They are drawn on the minimap.
const srClamp = (x, a, b) => Math.max(a, Math.min(b, x));
const srLerp = (a, b, t) => a + (b - a) * t;
const smooth = (a, b, x) => { const t = srClamp((x - a) / (b - a), 0, 1); return t * t * (3 - 2 * t); };
const SANDRAY_DEFS = [
    { off: 0.105, az: 0.0, delay: 1.0, scale: 16.8, alt: 72, speed: 10.5, flyDur: 150, primary: true },
    { off: 0.46,  az: 2.3, delay: 20.0, scale: 14.4, alt: 82, speed: 9.0, flyDur: 190, primary: false },
    { off: 0.78,  az: -2.0, delay: 50.0, scale: 12.8, alt: 90, speed: 8.0, flyDur: 220, primary: false },
];

class SandRayHerd {
    constructor(scene, terrain, sandFX, startPos, startFwd, mistFX) {
        this.scene = scene;
        this.terrain = terrain;
        this.sand = sandFX || null;
        this.mist = mistFX || null;
        this.rays = [];
        this._deposits = [];
        this._time = 0;
        this.STIR_DUR = 30.0;   // seconds of rising sand-mist before takeoff
        this._axis = new THREE.Vector3();
        this._sandP = new THREE.Vector3();
        this._up = new THREE.Vector3();
        this._fwd = new THREE.Vector3();
        this._bikeDir = new THREE.Vector3();
        this._hit = { radius: 0, nx: 0, ny: 0, nz: 0 };
        this._selRay = null;
        const startDir = startPos ? startPos.clone().normalize() : terrain.spawnDir.clone();
        // tangent basis around the spawn direction: forward = rider heading
        let fwd = startFwd ? startFwd.clone() : new THREE.Vector3(1, 0, 0).cross(startDir);
        fwd.addScaledVector(startDir, -fwd.dot(startDir));
        if (fwd.lengthSq() < 1e-5) fwd.crossVectors(startDir, new THREE.Vector3(0, 1, 0));
        fwd.normalize();
        const right = new THREE.Vector3().crossVectors(fwd, startDir).normalize();
        for (let i = 0; i < SANDRAY_DEFS.length; i++) {
            const d = SANDRAY_DEFS[i];
            const ray = SandRayProcedural.create({ scale: d.scale });
            ray.group.visible = false;
            scene.add(ray.group);
            const dir = startDir.clone().multiplyScalar(Math.cos(d.off))
                .addScaledVector(fwd, Math.cos(d.az) * Math.sin(d.off))
                .addScaledVector(right, Math.sin(d.az) * Math.sin(d.off)).normalize();
            let h;
            if (d.primary) {
                h = startDir.clone().addScaledVector(dir, -dir.dot(startDir));
                if (h.lengthSq() < 1e-5) h.copy(fwd);
            } else {
                h = new THREE.Vector3().crossVectors(dir, startDir);
                if (h.lengthSq() < 1e-5) h.copy(fwd);
            }
            h.normalize();
            const r = {
                ray, dir, heading: h,
                state: 'buried', stateT: 0, timer: d.delay,
                alt: -d.scale * 3.0, cruiseAlt: d.alt, speed: d.speed, scale: d.scale,
                flyDur: d.flyDur, flyTimer: d.flyDur, residual: 0, moveSpeed: 0,
                primary: !!d.primary, phase: i * 1.73 + 0.4, rng: SandRayHerd._rng(1000 + i * 77),
                animAcc: Math.random() * 0.05, emitAcc: 0, pitch: 0, roll: 0,
                groundR: terrain.radiusAt(dir), emergeSite: dir.clone(),
                carriedSand: 0, sandRadius: 0,
                groundRef: terrain.radiusAt(dir), avgG: terrain.radiusAt(dir), maxG: terrain.radiusAt(dir),
                groundTimer: i * 0.07,
                _z: new THREE.Vector3(), _y: new THREE.Vector3(), _x: new THREE.Vector3(),
                _m: new THREE.Matrix4(), _q: new THREE.Quaternion(), _q2: new THREE.Quaternion(),
                _e: new THREE.Euler(0, 0, 0, 'XYZ'),
                prevPos: new THREE.Vector3(), vel: new THREE.Vector3(),
            };
            this.rays.push(r);
        }
    }

    static _rng(seed) {
        let a = seed | 0;
        return function () {
            a = (a + 0x6D2B79F5) | 0;
            let t = Math.imul(a ^ (a >>> 15), 1 | a);
            t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
            return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
        };
    }

    update(dt, bikePos, camera) {
        this._time += dt;
        if (bikePos) this._bikeDir.copy(bikePos).normalize();
        for (const r of this.rays) this._updateRay(r, dt, camera);
        // grains that landed: apply a few per frame to the deformable sand
        if (this._deposits.length && this.terrain.addSandXYZ) {
            let n = Math.min(18, Math.max(1, Math.floor(this._deposits.length / 3)));
            let off = 0;
            for (; n > 0 && off + 3 <= this._deposits.length; n--, off += 3) {
                const q = this._deposits;
                this.terrain.addSandXYZ(q[off], q[off + 1], q[off + 2], 0.022, 6.5);
            }
            this._deposits.splice(0, off);
        }
    }

    // ---- solid body support for the bike -----------------------------------
    // Rays act as movable radial height fields: the top skin of the highest
    // visible ray below the query height refR is solid ground for the bike.
    _supportSelect(dir, refR, baseR, wantNormal, outN) {
        let bestR = -1, bestRay = null, bnx = 0, bny = 0, bnz = 1;
        for (const r of this.rays) {
            if (!r.ray.group.visible) continue;
            if (r.ray.hitTop(dir, refR, this._hit, wantNormal)) {
                const rr = this._hit.radius;
                if (rr > baseR + 0.02 && rr <= refR + 0.85 && rr > bestR) {
                    bestR = rr; bestRay = r;
                    if (wantNormal) { bnx = this._hit.nx; bny = this._hit.ny; bnz = this._hit.nz; }
                }
            }
        }
        if (bestR > 0 && wantNormal && outN) outN.set(bnx, bny, bnz);
        this._selRay = bestRay;
        return bestR;
    }
    supportRadius(dir, refR, baseR) {
        if (!this.rays.length) return baseR;
        const rr = this._supportSelect(dir, refR, baseR, false, null);
        return rr > 0 ? rr : baseR;
    }
    supportNormal(dir, refR, baseR, out) {
        if (!this.rays.length) return false;
        return this._supportSelect(dir, refR, baseR, true, out) > 0;
    }
    supportPlatformVel(dir, refR, baseR, out) {
        if (!this.rays.length) return false;
        if (this._supportSelect(dir, refR, baseR, false, null) <= 0) return false;
        if (!this._selRay) return false;
        out.copy(this._selRay.vel);
        return true;
    }

    // a grain of sand from a ray has landed: queue a small deposit
    depositSand(x, y, z) {
        if (this._deposits.length >= 360) return;
        this._deposits.push(x, y, z);
    }

    // point `dist` metres ahead along the tangent heading from `dir`
    _aheadOf(dir, heading, dist, out) {
        const a = dist / this.terrain.R;
        const o = out || new THREE.Vector3();
        o.copy(dir).multiplyScalar(Math.cos(a)).addScaledVector(heading, Math.sin(a)).normalize();
        return o;
    }

    // small take-off pit; the scooped sand is pushed forward in the takeoff
    // direction instead of being blasted out as a big ring around the hole
    _carveTakeoffCrater(r) {
        const dir = r.emergeSite;
        if (!dir) return;
        const S = r.scale;
        const RAD = S * 1.05, DEPTH = S * 0.065;
        const Q0 = 0.78;
        this.terrain.deformSand(dir, RAD, (ox, oy, oz, ang) => {
            const q = ang / RAD;
            if (q < Q0) { const u = q / Q0; return -DEPTH * (1 - u * u); }
            const v = (q - Q0) / (1 - Q0);
            return DEPTH * 0.10 * Math.cos(v * Math.PI * 0.5);
        });
        // forward ridge: sand moves ahead along the flight path
        const RM = S * 1.05, HM = S * 0.050;
        const fwdDir = this._aheadOf(dir, r.heading, RAD * 1.25, this._fwdDirTmp ||
            (this._fwdDirTmp = new THREE.Vector3()));
        this.terrain.deformSand(fwdDir, RM, (ox, oy, oz, ang) => {
            const u = 1 - ang / RM;
            return HM * u * u;
        });
        // volume accounting (m^3): bowl minus the part already dropped ahead.
        // The remainder is carried through the flight and dropped at landing.
        // net volume = bowl minus the small raised rim (0.0241 * πR²D)
        const bowlVol = Math.PI * RAD * RAD * DEPTH * (Q0 * Q0 * 0.5 - 0.0241);
        const fwdVol = Math.PI * RM * RM * HM / 6;
        r.carriedSand = Math.max(0, bowlVol - fwdVol);
        r.sandRadius = RAD;
    }

    // it buries itself at the landing spot and drops the sand it carried:
    // a low mound just AHEAD of the burying body along its landing course
    _addLandingMound(r) {
        const S = r.scale;
        const RM = S * 1.20;
        const vol = (r.carriedSand && r.carriedSand > 1)
            ? r.carriedSand
            : Math.PI * RM * RM * (S * 0.050) / 6;
        const H = Math.min(S * 0.085, 6 * vol / (Math.PI * RM * RM));
        const fwdDir = this._aheadOf(r.dir, r.heading, S * 1.20, this._fwdDirTmp ||
            (this._fwdDirTmp = new THREE.Vector3()));
        this.terrain.deformSand(fwdDir, RM, (ox, oy, oz, ang) => {
            const u = 1 - ang / RM;
            return H * u * u;
        });
        r.carriedSand = 0;
    }

    _updateRay(r, dt, camera) {
        if (r.state === 'buried') {
            r.timer -= dt;
            // scuttle under the sand toward a new spot (mesh stays hidden)
            if (r.timer > 0.15) {
                const us = r.speed * 0.55;
                this._advanceDir(r, us * dt);
                this._wander(r, dt, 0.022);
            }
            // occasional puffs of sand above the hidden body
            r.underAcc = (r.underAcc || 0) + dt;
            if (r.underAcc > 0.55) {
                r.underAcc = 0;
                if (this.sand && camera) {
                    const gy = this.terrain.radiusAt(r.dir);
                    this._sandP.copy(r.dir).multiplyScalar(gy + 0.45);
                    if (camera.position.distanceTo(this._sandP) < 1100) {
                        this.sand.burst(this._sandP.x, this._sandP.y, this._sandP.z,
                            r.dir.x, r.dir.y, r.dir.z, 7, 4.8, 1.4, 1.7);
                    }
                }
            }
            if (r.timer <= 0) {
                r.state = 'stirring'; r.stateT = 0;
                r.stirPulse = 0; r.emitAcc = 0;
                r.ray.group.visible = false;
            }
            return;
        }
        if (r.state === 'stirring') {
            r.stateT += dt;
            const t = Math.min(1, r.stateT / this.STIR_DUR);
            this._emitMist(r, dt, t, camera);
            // occasional heavier sand bursts from the buried body, growing
            r.stirPulse -= dt;
            if (r.stirPulse <= 0) {
                r.stirPulse = 1.6 - 0.9 * t;
                if (this.sand && camera) {
                    const gy = this.terrain.radiusAt(r.dir);
                    this._sandP.copy(r.dir).multiplyScalar(gy + 0.6);
                    if (camera.position.distanceTo(this._sandP) < 1100) {
                        this.sand.burst(this._sandP.x, this._sandP.y, this._sandP.z,
                            r.dir.x, r.dir.y, r.dir.z, Math.round(8 + 34 * t), 5 + 10 * t, 1.8, 1.6 + 2.2 * t);
                    }
                }
            }
            if (t >= 1) this._startEmergence(r, camera);
            return;
        }
        if (r.state === 'emerging') {
            r.stateT += dt;
            const DUR = 11.5, t = Math.min(1, r.stateT / DUR);
            const spd = r.speed * 0.55 * smooth(0.45, 1.0, t);
            r.moveSpeed = spd;
            if (spd > 0.01) this._advanceDir(r, spd * dt);
            this._wander(r, dt, 0.010);
            r.alt = srLerp(-r.scale * 3.0, r.cruiseAlt, smooth(0.08, 0.94, t));
            r.pitch = srLerp(0.30, 0.03, smooth(0.15, 0.90, t));
            r.prevPos.copy(r.ray.group.position);
            this._applyTransform(r);
            r.vel.copy(r.ray.group.position).sub(r.prevPos).divideScalar(Math.max(dt, 1e-3));
            this._updateAnimation(r, dt, camera);
            this._emitSand(r, dt, 1.0, camera, 0.030, 6);
            if (t >= 1) {
                r.state = 'flying'; r.stateT = 0; r.flyTimer = r.flyDur;
                r.alt = r.cruiseAlt;
                r.groundRef = this.terrain.radiusAt(r.dir);
                r.avgG = r.groundRef; r.maxG = r.groundRef;
                r.groundTimer = 0;
                this._carveTakeoffCrater(r);
            }
            return;
        }
        if (r.state === 'flying') {
            r.stateT += dt; r.flyTimer -= dt;
            r.moveSpeed = r.speed * (0.86 + 0.14 * Math.sin(this._time * 0.05 + r.phase));
            this._advanceDir(r, r.moveSpeed * dt);
            this._wander(r, dt, 0.011);
            r.groundTimer -= dt;
            if (r.groundTimer <= 0) {
                const gs = this._sampleGround(r);
                r.avgG = gs.avg;
                r.maxG = gs.max;
                r.groundTimer = 0.25;
            }
            // follow a slow average of the terrain under the whole wing span,
            // never the exact local height (so dunes/ridges do not jerk it)
            r.groundRef += (r.avgG - r.groundRef) * Math.min(1, 0.30 * dt);
            const want = r.cruiseAlt + 4.0 * Math.sin(this._time * 0.22 + r.phase);
            r.alt += (want - r.alt) * Math.min(1, 1.5 * dt);
            r.pitch = 0.025 * Math.sin(this._time * 0.35 + r.phase);
            r.prevPos.copy(r.ray.group.position);
            this._applyTransform(r);
            r.vel.copy(r.ray.group.position).sub(r.prevPos).divideScalar(Math.max(dt, 1e-3));
            this._updateAnimation(r, dt, camera);
            if (r.residual > 0) {
                r.residual -= dt;
                this._emitSand(r, dt, Math.max(0, r.residual / 5.5), camera, 0.060, 4);
            }
            if (r.flyTimer <= 0) {
                r.state = 'landing'; r.stateT = 0;
                // continue from the actual smoothed position, no height jump
                r.alt = r.ray.group.position.length() - r.groundRef;
                if (r.alt < r.cruiseAlt * 0.5) r.alt = r.cruiseAlt * 0.5;
                r.startAlt = r.alt;
            }
            return;
        }
        if (r.state === 'landing') {
            r.stateT += dt;
            const DUR = 9.5, t = Math.min(1, r.stateT / DUR);
            r.moveSpeed = r.speed * 0.5 * (1 - smooth(0.0, 0.7, t));
            if (r.moveSpeed > 0.01) this._advanceDir(r, r.moveSpeed * dt);
            this._wander(r, dt, 0.006);
            const gNow = this.terrain.radiusAt(r.dir);
            r.groundRef += (gNow - r.groundRef) * Math.min(1, 0.8 * dt);
            r.alt = srLerp(r.startAlt, -r.scale * 3.0, smooth(0.08, 0.96, t));
            r.pitch = srLerp(0.03, -0.22, smooth(0.2, 0.8, t));
            r.prevPos.copy(r.ray.group.position);
            this._applyTransform(r);
            r.vel.copy(r.ray.group.position).sub(r.prevPos).divideScalar(Math.max(dt, 1e-3));
            this._updateAnimation(r, dt, camera);
            // no sand cascade while landing/burying: sand only pours off the
            // ray when it climbs out and while it carries residual grains
            if (t >= 1) {
                r.ray.group.visible = false;
                r.state = 'buried'; r.stateT = 0;
                r.alt = -r.scale * 3.0;
                r.moveSpeed = 0;
                r.timer = r.primary ? (11 + 8 * r.rng()) : (16 + 18 * r.rng());
                r.underAcc = 0;
                this._addLandingMound(r);
            }
            return;
        }
    }

    // Averaged ground under the wide wing footprint, plus its highest peak.
    // The flight path follows the slow average, not every dune; the peak value
    // is only a safety floor so wings never clip a mountain.
    _sampleGround(r) {
        const T = this.terrain, R = T.R, dir = r.dir;
        const rad = Math.min(R * 0.16, r.scale * 4.0);
        const ang = rad / R;
        if (!this._g1) {
            this._g1 = new THREE.Vector3(); this._g2 = new THREE.Vector3(); this._gd = new THREE.Vector3();
        }
        const t1 = this._g1.set(0, 1, 0).cross(dir);
        if (t1.lengthSq() < 1e-6) t1.set(1, 0, 0).cross(dir);
        t1.normalize();
        const t2 = this._g2.crossVectors(dir, t1).normalize();
        const d = this._gd;
        const c0 = T.radiusAt(dir);
        let sum = c0 * 0.28, mx = c0;
        const rings = [[0.55, 0.34], [1.0, 0.38]];
        for (let ri = 0; ri < rings.length; ri++) {
            const a = ang * rings[ri][0], w = rings[ri][1] / 6;
            const ca = Math.cos(a), sa = Math.sin(a);
            for (let k = 0; k < 6; k++) {
                const th = k * Math.PI / 3 + ri * 0.52;
                d.copy(dir).multiplyScalar(ca)
                    .addScaledVector(t1, Math.cos(th) * sa)
                    .addScaledVector(t2, Math.sin(th) * sa).normalize();
                const rr = T.radiusAt(d);
                sum += rr * w;
                if (rr > mx) mx = rr;
            }
        }
        return { avg: sum, max: mx };
    }

    // rising sand-mist cloud over the buried ray during the 30 s pre-takeoff
    _emitMist(r, dt, t, camera) {
        if (!this.mist) return;
        if (camera && camera.position.distanceTo(r.ray.group.position) > 1600) {
            // still allow while buried: group position may be stale, use dir
        }
        const gy0 = this.terrain.radiusAt(r.dir);
        if (camera) {
            this._sandP.copy(r.dir).multiplyScalar(gy0 + 2);
            if (camera.position.distanceTo(this._sandP) > 1500) return;
        }
        r.mistAcc = (r.mistAcc || 0) + dt;
        if (r.mistAcc < 0.055) return;
        r.mistAcc = 0;
        const ramp = smooth(0.0, 0.55, t);
        const count = Math.max(1, Math.round((1 + 9 * ramp) * (0.8 + 0.3 * Math.sin(this._time * 0.7))));
        const dir = r.dir;
        if (!this._g1) {
            this._g1 = new THREE.Vector3(); this._g2 = new THREE.Vector3(); this._gd = new THREE.Vector3();
        }
        const t1 = this._g1.set(0, 1, 0).cross(dir);
        if (t1.lengthSq() < 1e-6) t1.set(1, 0, 0).cross(dir);
        t1.normalize();
        const t2 = this._g2.crossVectors(dir, t1).normalize();
        const R = this.terrain.R;
        const rad = r.scale * (0.7 + 1.9 * smooth(0.05, 0.8, t));
        for (let k = 0; k < count; k++) {
            const th = Math.random() * Math.PI * 2;
            const rr = Math.sqrt(Math.random()) * rad;
            const ang = rr / R;
            const d = this._gd.copy(dir).multiplyScalar(Math.cos(ang))
                .addScaledVector(t1, Math.cos(th) * Math.sin(ang))
                .addScaledVector(t2, Math.sin(th) * Math.sin(ang)).normalize();
            const gy = this.terrain.radiusAt(d);
            const h = 0.4 + Math.random() * (1.6 + 2.4 * t);
            const px = d.x * (gy + h), py = d.y * (gy + h), pz = d.z * (gy + h);
            const upv = 1.6 + Math.random() * (2.2 + 2.6 * t);
            const sp = 0.8 + Math.random() * 1.6;
            this.mist.spawn(
                px, py, pz,
                dir.x * upv + (Math.random() - 0.5) * sp + t1.x * (Math.random() - 0.5) * sp,
                dir.y * upv + (Math.random() - 0.5) * sp + t1.y * (Math.random() - 0.5) * sp,
                dir.z * upv + (Math.random() - 0.5) * sp + t1.z * (Math.random() - 0.5) * sp,
                5.0 + Math.random() * 4.0,
                1.4 + Math.random() * 3.2
            );
        }
    }

    _startEmergence(r, camera) {
        r.state = 'emerging'; r.stateT = 0;
        r.emergeSite.copy(r.dir);
        r.alt = -r.scale * 3.0;
        r.ray.group.visible = true;
        r.animAcc = 1;
        r.emitAcc = 0;
        r.phaseT = 0;
        this._applyTransform(r);
        r.prevPos.copy(r.ray.group.position);
        r.vel.set(0, 0, 0);
        r.ray.update(this._time * 0.48 + r.phase);
        const gy = this.terrain.radiusAt(r.dir);
        if (this.sand && camera && camera.position.distanceTo(r.ray.group.position) < 1200) {
            this.sand.burst(r.dir.x * (gy + 0.8), r.dir.y * (gy + 0.8), r.dir.z * (gy + 0.8),
                r.dir.x, r.dir.y, r.dir.z, 160, 20, 2.8, 3.2);
        }
    }

    _placeBuried(r) {
        const rng = r.rng;
        let bd = this._bikeDir;
        if (bd.lengthSq() < 1e-6) bd = this.terrain.spawnDir;
        const off = r.primary ? (0.095 + 0.05 * rng()) : (0.42 + 0.95 * rng());
        const az = r.primary ? (rng() * Math.PI * 2) : (rng() * Math.PI * 2);
        let t1 = new THREE.Vector3().crossVectors(bd, new THREE.Vector3(0, 1, 0));
        if (t1.lengthSq() < 1e-5) t1.crossVectors(bd, new THREE.Vector3(1, 0, 0));
        t1.normalize();
        const t2 = new THREE.Vector3().crossVectors(bd, t1).normalize();
        r.dir.copy(bd).multiplyScalar(Math.cos(off))
            .addScaledVector(t1, Math.cos(az) * Math.sin(off))
            .addScaledVector(t2, Math.sin(az) * Math.sin(off)).normalize();
        let h = bd.clone().addScaledVector(r.dir, -bd.dot(r.dir));
        if (h.lengthSq() < 1e-5) h.copy(t1);
        h.normalize();
        if (!r.primary && rng() < 0.5) h.negate();
        r.heading.copy(h);
        r.alt = -r.scale * 3.0;
        r.moveSpeed = 0;
        r.timer = r.primary ? (3.5 + 2.0 * rng()) : (16 + 22 * rng());
        r.ray.group.visible = false;
    }

    _advanceDir(r, dist) {
        const ang = dist / this.terrain.R;
        if (ang <= 0) return;
        this._axis.crossVectors(r.dir, r.heading);
        if (this._axis.lengthSq() < 1e-8) return;
        this._axis.normalize();
        r.dir.applyAxisAngle(this._axis, ang).normalize();
        r.heading.applyAxisAngle(this._axis, ang).normalize();
        r.heading.addScaledVector(r.dir, -r.heading.dot(r.dir));
        if (r.heading.lengthSq() < 1e-8) r.heading.crossVectors(r.dir, this._axis).normalize();
        r.heading.normalize();
    }

    _wander(r, dt, maxTurn) {
        const turn = maxTurn * Math.sin(this._time * 0.045 + r.phase * 2.3) * dt;
        r.heading.applyAxisAngle(r.dir, turn).normalize();
    }

    _applyTransform(r) {
        const g = r.ray.group;
        let baseR;
        if (r.state === 'flying') {
            // average-follow path, with a hard clearance floor over peaks
            baseR = Math.max(r.groundRef + r.alt, r.maxG + r.scale * 1.20);
        } else if (r.state === 'landing') {
            baseR = r.groundRef + r.alt;
        } else {
            baseR = this.terrain.radiusAt(r.dir) + r.alt;
        }
        r.groundR = baseR;
        g.position.copy(r.dir).multiplyScalar(baseR);
        const z = r._z.copy(r.dir);
        const y = r._y.copy(r.heading).addScaledVector(z, -r.heading.dot(z));
        if (y.lengthSq() < 1e-8) y.crossVectors(z, new THREE.Vector3(1, 0, 0));
        y.normalize();
        const x = r._x.crossVectors(y, z).normalize();
        r._m.makeBasis(x, y, z);
        r._q.setFromRotationMatrix(r._m);
        if (r.pitch || r.roll) {
            r._e.set(r.pitch, r.roll, 0);
            r._q2.setFromEuler(r._e);
            r._q.multiply(r._q2);
        }
        g.quaternion.copy(r._q);
        g.updateMatrixWorld(true);
    }

    _updateAnimation(r, dt, camera) {
        let dist = 0;
        if (camera) dist = camera.position.distanceTo(r.ray.group.position);
        if (dist > 1200 && r.state !== 'emerging') return;
        const rate = dist < 420 ? 20 : (dist < 850 ? 12 : 7);
        r.animAcc += dt;
        if (r.animAcc < 1 / rate) return;
        r.animAcc = 0;
        r.ray.update(this._time * 0.48 + r.phase);
    }

    _emitSand(r, dt, strength, camera, interval, count) {
        if (!this.sand) return;
        if (camera && camera.position.distanceTo(r.ray.group.position) > 1100) return;
        r.emitAcc += dt;
        if (r.emitAcc < interval) return;
        r.emitAcc = 0;
        const n = Math.max(1, Math.round(count * strength));
        const g = r.ray.group;
        const up = r.dir, fwd = r.heading;
        const spd = r.moveSpeed || 0;
        for (let k = 0; k < n; k++) {
            const side = Math.random() < 0.5 ? 1 : -1;
            const mode = Math.random();
            let lx, ly, lz;
            if (mode < 0.58) {
                const u = 0.16 + Math.random() * 0.78;
                lx = side * (0.75 + u * 4.2);
                ly = srLerp(-1.2, 0.9, Math.random()) - u * 0.45;
                lz = -0.16 - Math.random() * 0.16;
            } else if (mode < 0.82) {
                lx = (Math.random() - 0.5) * 1.6;
                ly = (Math.random() - 0.5) * 3.0;
                lz = -0.22 - Math.random() * 0.25;
            } else {
                lx = (Math.random() - 0.5) * 0.2;
                ly = -1.5 - Math.random() * 3.4;
                lz = 0.04;
            }
            const p = this._sandP.set(lx, ly, lz).applyMatrix4(g.matrixWorld);
            const fall = (strength > 0.5 ? 8.0 : 12.0) + Math.random() * 15.0;
            const spread = 3.0 + Math.random() * 5.0;
            const fwdKick = spd * 0.85 + (strength > 0.5 ? 2.0 : 0.0);
            this.sand.spawn(
                p.x, p.y, p.z,
                fwd.x * fwdKick - up.x * fall + (Math.random() - 0.5) * spread,
                fwd.y * fwdKick - up.y * fall + (Math.random() - 0.5) * spread,
                fwd.z * fwdKick - up.z * fall + (Math.random() - 0.5) * spread,
                2.4 + Math.random() * 2.2,
                1.8 + Math.random() * 3.6
            );
        }
    }
}
