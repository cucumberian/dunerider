// Giant sandworm (Shai-Hulud): a long, flexible, multi-segment body that
// follows its own trail over the dunes. It travels from waypoint to waypoint,
// spending most of the time DEEP under the sand (only a travelling hump shows),
// sometimes SHALLOW (a ridge + furrow) and sometimes ON the surface, where the
// whole 200+ m body is visible undulating over the terrain. Every so often it
// blows spice: it rises out of the sand along its own trail, a mound grows, a
// crater opens and a plume of spice flies up. Sand is deformed through
// Planet.deformSand (the world really changes); the worm is marked on the map.
// world position of a trail point at a given segment radius / lift
function worm_segPos(dirVec, rk, worm) {
    const gy = worm.terrain.radiusAt(dirVec);
    const rad = gy + rk * 0.42 - worm.depth + (worm.eruptLift || 0);
    return dirVec.clone().multiplyScalar(rad);
}

class Worm {
    constructor(scene, terrain, startDir) {
        this.terrain = terrain;
        this.R = terrain.R;
        // spawn ~1 km away from the rider, in a random direction (never on top
        // of the player)
        if (startDir) {
            const away = new THREE.Vector3(Math.random() - 0.5, Math.random() - 0.5,
                                           Math.random() - 0.5).cross(startDir);
            if (away.lengthSq() < 1e-6) away.set(1, 0, 0).cross(startDir);
            away.normalize();
            const off = 0.36 + Math.random() * 0.22;   // 0.36..0.58 rad = 0.9..1.5 km
            this.dir = startDir.clone().applyAxisAngle(away, off).normalize();
        } else {
            this.dir = terrain.spawnDir.clone()
                .addScaledVector(new THREE.Vector3(0.3, 0.1, -0.2), 0.26).normalize();
        }
        const t1 = new THREE.Vector3(1, 0, 0).cross(this.dir);
        this.heading = (t1.lengthSq() < 1e-4 ? new THREE.Vector3(0, 0, 1) : t1).normalize();
        this.side = new THREE.Vector3();

        // body: many segments following the trail (head = trail[0])
        this.segCount = 24;
        this.spacing = 11;        // metres between trail points
        this.radius = 17;         // head radius, m (~34 m thick, 260 m long)
        this.depth = 14;          // metres below the sand surface (0 = on it)
        this.depthT = 14;
        this.mode = 'deep';       // 'deep' | 'shallow' | 'surface'
        this.surfaceBlend = 0;
        this.speed = 15;
        this.waypoint = null;
        this.legTimer = 0;
        this.eruptTimer = 24;
        this.eruptT = -1;
        this.eruptLift = 0;         // metres the head is raised during a blow
        this.eruptDir = new THREE.Vector3();
        this.eruptBaseDepth = 0;

        // trail: points behind the head along -heading
        this.trail = [];
        const axis0 = new THREE.Vector3().crossVectors(this.dir, this.heading).normalize();
        for (let k = 0; k < this.segCount; k++) {
            const ang = (k * this.spacing) / this.R;
            this.trail.push({
                d: this.dir.clone().applyAxisAngle(axis0, -ang).normalize(),
                depth: this.depth,
            });
        }
        this._lastPush = this.dir.clone();
        this._v = new THREE.Vector3();
        this._v2 = new THREE.Vector3();
        this._v3 = new THREE.Vector3();
        this._m = new THREE.Matrix4();
        this._q = new THREE.Quaternion();
        this._buildBody(scene);
        this._pickWaypoint(null);
    }

    _segRadius(k) {
        // taper from the head (full radius) to the tail (~40%)
        const f = k / (this.segCount - 1);
        return this.radius * (1 - 0.6 * f * f);
    }

    _buildBody(scene) {
        const geo = new THREE.SphereGeometry(1, 10, 8);
        this.segGroups = [];
        this.segMeshes = [];
        const matA = new THREE.MeshLambertMaterial({ color: 0xb08c62 });
        const matB = new THREE.MeshLambertMaterial({ color: 0x9a7a54 });
        const mawMat = new THREE.MeshBasicMaterial({ color: 0x241410 });
        const toothMat = new THREE.MeshLambertMaterial({ color: 0xe6dcc0 });
        for (let k = 0; k < this.segCount; k++) {
            const g = new THREE.Group();
            const r = this._segRadius(k);
            const m = new THREE.Mesh(geo, (k % 2) ? matB : matA);
            m.scale.setScalar(r);
            g.add(m);
            if (k === 0) {
                // maw: dark disc + ring of teeth at the front (local +Z = forward)
                const maw = new THREE.Mesh(new THREE.CircleGeometry(r * 0.70, 12), mawMat);
                maw.position.z = r * 0.74;
                g.add(maw);
                for (let i = 0; i < 9; i++) {
                    const a = i / 9 * Math.PI * 2;
                    const th = new THREE.Mesh(new THREE.ConeGeometry(r * 0.115, r * 0.5, 5), toothMat);
                    th.position.set(Math.cos(a) * r * 0.48, Math.sin(a) * r * 0.48, r * 0.80);
                    th.rotation.x = Math.PI / 2;
                    g.add(th);
                }
            }
            g.traverse(o => { o.frustumCulled = false; });
            scene.add(g);
            this.segGroups.push(g);
        }
    }

    _basis() {
        this.heading.addScaledVector(this.dir, -this.heading.dot(this.dir));
        if (this.heading.lengthSq() < 1e-6) {
            const t = this._v.set(1, 0, 0).cross(this.dir);
            if (t.lengthSq() < 1e-6) t.set(0, 0, 1);
            this.heading.copy(t);
        }
        this.heading.normalize();
        this.side.crossVectors(this.dir, this.heading).normalize();
    }

    _pickWaypoint(bikeDir) {
        const R = this.R;
        let az = (Math.random() * 2 - 1) * 1.1;
        if (bikeDir) {
            const d = Math.acos(THREE.MathUtils.clamp(bikeDir.dot(this.dir), -1, 1)) * R;
            const to = this._v2.copy(bikeDir).addScaledVector(this.dir, -bikeDir.dot(this.dir));
            if (to.lengthSq() > 1e-8) {
                to.normalize();
                const bearing = Math.atan2(to.dot(this.side), to.dot(this.heading));
                if (d > 1500) az = THREE.MathUtils.clamp(bearing, -1.2, 1.2);
                else if (d < 340) az = THREE.MathUtils.clamp(bearing > 0 ? bearing - 2.2 : bearing + 2.2, -2.2, 2.2);
            }
        }
        const turn = this.heading.clone().applyAxisAngle(this.dir, az).normalize();
        const dist = 220 + Math.random() * 420;
        const axis = new THREE.Vector3().crossVectors(this.dir, turn).normalize();
        this.waypoint = this.dir.clone().applyAxisAngle(axis, dist / R).normalize();
        const r = Math.random();
        if (r < 0.55) { this.mode = 'deep'; this.depthT = 12 + Math.random() * 8; }
        else if (r < 0.8) { this.mode = 'shallow'; this.depthT = 5 + Math.random() * 3; }
        else { this.mode = 'surface'; this.depthT = 0; }
        this.legTimer = 0;
    }

    // push a new head point every `spacing` metres of travel; in between the
    // head segment simply follows the head
    _pushTrail() {
        const moved = Math.acos(THREE.MathUtils.clamp(this.dir.dot(this._lastPush), -1, 1)) * this.R;
        if (moved >= this.spacing) {
            this.trail.unshift({ d: this.dir.clone(), depth: this.depth });
            while (this.trail.length > this.segCount) this.trail.pop();
            this._lastPush.copy(this.dir);
        }
        this.trail[0].d.copy(this.dir);
        this.trail[0].depth = this.depth;
    }

    update(dt, bikePos, wind, spiceFX) {
        if (dt <= 0) return;
        const R = this.R;
        this._basis();
        const bikeDir = this._bikeDir || (this._bikeDir = new THREE.Vector3());
        bikeDir.copy(bikePos).normalize();

        if (this.eruptT >= 0) {
            this._updateEruption(dt, wind, spiceFX);
            this._placeBody();
            return;
        }
        this.eruptTimer -= dt;
        if (this.eruptTimer <= 0) {
            this.eruptT = 0;
            this.eruptDir.copy(this.dir);
            this.eruptBaseDepth = this.depth;
            this.speed = 0;
            this._placeBody();
            return;
        }

        // steer to the waypoint
        this.legTimer += dt;
        const wp = this.waypoint;
        const toWp = this._v.copy(wp).addScaledVector(this.dir, -wp.dot(this.dir));
        if (toWp.lengthSq() > 1e-8) {
            toWp.normalize();
            const bearing = Math.atan2(toWp.dot(this.side), toWp.dot(this.heading));
            this.heading.applyAxisAngle(this.dir, THREE.MathUtils.clamp(bearing, -1, 1) * 0.9 * dt);
        }

        // depth / surface transition
        this.depth += (this.depthT - this.depth) * Math.min(1, 0.5 * dt);
        this.surfaceBlend = THREE.MathUtils.clamp(1 - this.depth / 10, 0, 1);
        this.speed += ((this.mode === 'surface' ? 11 : 15) - this.speed) * Math.min(1, 1.2 * dt);

        // advance along the heading on the sphere
        const step = this.speed * dt;
        const axis = this._axis || (this._axis = new THREE.Vector3());
        axis.crossVectors(this.dir, this.heading).normalize();
        const a = step / R;
        this.dir.applyAxisAngle(axis, a).normalize();
        this.heading.applyAxisAngle(axis, a).normalize();
        this._pushTrail();

        const distWp = Math.acos(THREE.MathUtils.clamp(this.dir.dot(wp), -1, 1)) * R;
        if (distWp < 25 || this.legTimer > 90) this._pickWaypoint(bikeDir);

        // ---- deform the sand (different trace per mode) ----------------------
        const sb = this.surfaceBlend;
        const hd = this.heading, sd = this.side, Rw = this.radius;
        const k = step / (2.6 * Rw);
        // deep: a travelling hump only · shallow: hump + growing dip ·
        // surface: a real trench (center goes BELOW the old surface) + berms
        const ridgeA = 4.2 - 2.8 * sb;       // travelling hump over the body
        const furrowD = 5.2 * sb;            // trench once it is near the surface
        const bermA = 4.0 * sb;
        const wakeA = 1.8 - 0.8 * sb;        // sand settling back behind it
        this.terrain.deformSand(this.dir, 2.2 * Rw, (ox, oy, oz, ang) => {
            const along = ox * hd.x + oy * hd.y + oz * hd.z;
            const lat = ox * sd.x + oy * sd.y + oz * sd.z;
            const al = Math.abs(lat);
            const q = al / Rw;
            const fade = Math.exp(-(along * along) / (1.3 * Rw * 1.3 * Rw));
            let dh = ridgeA * Math.exp(-(q * q) / 1.6);
            // wake: a shallow depression trailing ~1.2 body radii behind the
            // hump, so even fully buried the worm visibly churns the surface
            dh -= wakeA * Math.exp(-(q * q) / 1.5)
                * Math.exp(-Math.pow((along + 1.15 * Rw) / (0.8 * Rw), 2));
            if (sb > 0.02) {
                if (q < 0.62) dh -= furrowD * (1 - (q / 0.62) * (q / 0.62));
                else if (q < 1.6) dh += bermA * Math.exp(-Math.pow((q - 1.0) / 0.34, 2));
            }
            return dh * fade * k;
        });

        this._placeBody();
    }

    // place every segment on its trail point, at the local surface height minus
    // its burial depth; the terrain itself hides the buried part, so the worm
    // slides in and out of the sand along its trail at the right angle
    _placeBody() {
        const R = this.R;
        let anyVisible = false;
        for (let k = 0; k < this.segCount; k++) {
            const tr = this.trail[k];
            if (!tr) { this.segGroups[k].visible = false; continue; }
            const g = this.segGroups[k];
            const rk = this._segRadius(k);
            const gy = this.terrain.radiusAt(tr.d);
            // depth > 0 buries it; during an eruption the front of the body is
            // raised in an ARCH (head highest, decaying over ~7 segments) so the
            // head stays connected to the body instead of flying off it
            const archK = 7;
            const lift = this.eruptLift > 0 && k < archK
                ? this.eruptLift * Math.pow(1 - k / archK, 1.35) : 0;
            const rad = gy + rk * 0.42 - tr.depth + lift;
            if (tr.depth > rk * 2.6) { g.visible = false; continue; }
            g.visible = true;
            anyVisible = true;
            g.position.copy(tr.d).multiplyScalar(rad);
            // head faces forward along the trail (maw toward +Z)
            const fwd = this._v3.copy(this.trail[Math.max(0, k - 1)].d)
                .sub(tr.d);   // from this point toward the one ahead of it
            if (fwd.lengthSq() < 1e-10) fwd.copy(this.heading);
            fwd.normalize();
            const right = this._v.copy(tr.d).cross(fwd).normalize();
            const up2 = this._v2.crossVectors(fwd, right).normalize();
            this._m.makeBasis(right, up2, fwd);
            g.quaternion.setFromRotationMatrix(this._m);
            // gentle breathing/undulation along the body
            const w = Math.sin(performance.now() * 0.0016 - k * 0.55) * 0.28;
            g.position.addScaledVector(up2, w * (rk * 0.25));
        }
        this._anyVisible = anyVisible;
    }

    // head (mouth) world position for FX
    headPos(out) {
        const tr = this.trail[0];
        const rk = this._segRadius(0);
        const rad = this.terrain.radiusAt(tr.d) + rk * 0.42 - tr.depth + this.eruptLift;
        return out.copy(tr.d).multiplyScalar(rad);
    }

    _updateEruption(dt, wind, spiceFX) {
        this.eruptT += dt;
        const T = this.eruptT, dur = 7.0;
        const d = this.eruptDir;
        const Rm = 72;
        const gy = this.terrain.radiusAt(d);
        const base = this.eruptBaseDepth;

        // ---- the worm rises out of the sand along its trail ----------------
        // head depth goes negative (above the ground), the rest of the trail
        // keeps its depth -> a smooth curve emerging from the sand
        const rise = T < 3.4 ? Math.min(1, T / 1.1)
            : Math.max(0, 1 - (T - 3.4) / (dur - 3.4));
        const liftTop = this.radius * 3.6;               // ~60 m out of the sand
        this.eruptLift = liftTop * rise;
        this.trail[0].d.copy(d);
        this.trail[0].depth = base;

        // mound growth (first 3.2 s)
        if (T < 3.2) {
            const k = dt / 3.2;
            this.terrain.deformSand(d, Rm * 1.3, (ox, oy, oz, ang) => {
                const q = ang / Rm;
                if (q > 1.2) return 0;
                return 26 * Math.exp(-q * q * 1.6) * k;
            });
        }
        // crater on top (3..5 s)
        if (T > 3.0 && T < 5.0) {
            const k = dt / 2.0;
            this.terrain.deformSand(d, Rm * 0.55, (ox, oy, oz, ang) => {
                const q = ang / (Rm * 0.45);
                if (q > 1) return 0;
                return -14 * (1 - q * q) * k;
            });
        }
        // spice plume out of the mouth
        if (T > 0.4 && T < 5.2 && spiceFX) {
            const up = 1 - Math.abs((T - 2.6) / 2.8);
            const n = Math.max(2, Math.round(24 * up * dt * 12));
            const hp = this.headPos(this._v3);
            // mouth direction: from the next segment to the head (vertical
            // while it is raised out of the sand)
            const fwd = this._v.copy(worm_segPos(this.trail[0].d, 0, this))
                .sub(worm_segPos(this.trail[1].d, this._segRadius(1), this)).normalize();
            spiceFX.burst(hp.x, hp.y, hp.z, fwd.x, fwd.y, fwd.z, n, 26 + 16 * up, 2.8, 2.6);
        }

        if (T >= dur) {
            this.eruptT = -1;
            this.eruptLift = 0;
            this.eruptTimer = 22 + Math.random() * 22;
            this.dir.copy(d);
            this.depth = base;
            this.trail[0].depth = base;
            this.heading.applyAxisAngle(this.dir, Math.PI * (0.6 + Math.random() * 0.8)).normalize();
            this.speed = 15;
            this._pickWaypoint(null);
        }
    }
}
