// Giant sandworm (Shai-Hulud): burrows under the sand and terraforms the
// surface — it ploughs a furrow with raised berms where it passes, grows a
// mound when it turns up, and every so often blows a spice eruption with a
// crater on top. Everything is done by editing the planet's height field
// through Planet.deformSand, so the terrain system rebuilds the chunks and the
// bike really rides over the new humps (and gets launched by them).
class Worm {
    constructor(scene, terrain, startDir) {
        this.terrain = terrain;
        this.R = terrain.R;
        this.dir = (startDir ? startDir.clone() : terrain.spawnDir.clone())
            .addScaledVector(new THREE.Vector3(0.3, 0.1, -0.2), 0.22).normalize();
        // heading: a tangent direction
        const t1 = new THREE.Vector3(1, 0, 0).cross(this.dir);
        this.heading = (t1.lengthSq() < 1e-4 ? new THREE.Vector3(0, 0, 1) : t1).normalize();
        this.side = new THREE.Vector3();
        this.radius = 15;          // body radius, m
        this.speed = 17;           // cruising speed over the sand, m/s
        this.turn = 0;
        this.wander = 0;
        this.eruptTimer = 14;      // seconds until the next spice blow
        this.eruptT = -1;          // >= 0 while erupting
        this.eruptDir = new THREE.Vector3();
        this.eruptTime = 0;
        this._buildBody(scene);
    }

    _buildBody(scene) {
        const g = this.body = new THREE.Group();
        const skin = new THREE.MeshLambertMaterial({ color: 0xb5926a });
        const skinDk = new THREE.MeshLambertMaterial({ color: 0x8d6f4e });
        const maw = new THREE.MeshLambertMaterial({ color: 0x2a1a12 });
        const tooth = new THREE.MeshLambertMaterial({ color: 0xe6dcc0 });
        // trunk
        const trunk = new THREE.Mesh(new THREE.CylinderGeometry(13, 16, 90, 14), skin);
        trunk.position.y = 0;
        g.add(trunk);
        // segment rings
        for (let k = 0; k < 6; k++) {
            const ring = new THREE.Mesh(new THREE.TorusGeometry(13.6 + k * 0.35, 2.3, 6, 14), skinDk);
            ring.rotation.x = Math.PI / 2;
            ring.position.y = 32 - k * 11;
            g.add(ring);
        }
        // maw + teeth
        const m = new THREE.Mesh(new THREE.CylinderGeometry(11.5, 9.5, 6, 14), maw);
        m.position.y = 46;
        g.add(m);
        for (let k = 0; k < 10; k++) {
            const a = k / 10 * Math.PI * 2;
            const th = new THREE.Mesh(new THREE.ConeGeometry(1.6, 6, 5), tooth);
            th.position.set(Math.cos(a) * 9.2, 49, Math.sin(a) * 9.2);
            th.rotation.z = -Math.cos(a) * 0.35;
            th.rotation.x = Math.sin(a) * 0.35;
            g.add(th);
        }
        g.traverse(o => { o.frustumCulled = false; });
        g.visible = false;
        scene.add(g);
    }

    // tangent basis at the worm: heading (forward) and side (left/right)
    _basis() {
        this.heading.addScaledVector(this.dir, -this.heading.dot(this.dir));
        if (this.heading.lengthSq() < 1e-6) {
            const t = new THREE.Vector3(1, 0, 0).cross(this.dir);
            if (t.lengthSq() < 1e-6) t.set(0, 0, 1);
            this.heading.copy(t);
        }
        this.heading.normalize();
        this.side.crossVectors(this.dir, this.heading).normalize();
    }

    update(dt, bikePos, wind, spiceFX) {
        if (dt <= 0) return;
        const R = this.R;
        this._basis();
        const bikeDir = this._bikeDir || (this._bikeDir = new THREE.Vector3());
        bikeDir.copy(bikePos).normalize();

        // ---- steering: stay in the rider's neighbourhood, wander otherwise
        const toBike = this._toBike || (this._toBike = new THREE.Vector3());
        toBike.copy(bikeDir).addScaledVector(this.dir, -bikeDir.dot(this.dir));
        const dist = Math.acos(THREE.MathUtils.clamp(bikeDir.dot(this.dir), -1, 1)) * R;
        let steer = 0;
        if (dist > 1400) steer = 0.55;             // far away: come closer
        else if (dist < 320) steer = -0.7;         // too close: turn away
        this.wander += dt * 0.35;
        steer += Math.sin(this.wander * 1.3) * 0.22 + Math.sin(this.wander * 0.47 + 1.7) * 0.18;
        if (Math.abs(steer) > 1e-3 && toBike.lengthSq() > 1e-6) {
            toBike.normalize();
            // rotate heading around the local up (dir) toward the bike
            const ang = Math.atan2(toBike.dot(this.side), toBike.dot(this.heading));
            const turnRate = THREE.MathUtils.clamp(ang, -1, 1) * steer * 0.55;
            this.heading.applyAxisAngle(this.dir, turnRate * dt);
        }

        // ---- erupting? the worm surfaces and blows spice -------------------
        if (this.eruptT >= 0) {
            this._updateEruption(dt, wind, spiceFX);
            return;
        }
        this.eruptTimer -= dt;
        if (this.eruptTimer <= 0) {
            // start a spice blow: stop and build a mound here
            this.eruptT = 0;
            this.eruptDir.copy(this.dir);
            this.eruptTime = 6.5;
            this.speed = 0;
            return;
        }

        // ---- cruise: plough a furrow with berms -----------------------------
        this.speed += (17 - this.speed) * Math.min(1, 1.5 * dt);
        const step = this.speed * dt;
        // parallel transport: rotate dir along the heading, then the heading
        // along the same rotation (so the worm follows a great circle)
        const axis = this._axis || (this._axis = new THREE.Vector3());
        axis.crossVectors(this.dir, this.heading).normalize();
        const a = step / R;
        this.dir.applyAxisAngle(axis, a).normalize();
        this.heading.applyAxisAngle(axis, a).normalize();

        const hd = this.heading, sd = this.side;
        const Rw = this.radius;
        // normalise the accumulation: a cell passes under the head for ~2.6R
        const k = step / (2.6 * Rw);
        const depth = 3.6, berm = 3.1;
        this.terrain.deformSand(this.dir, 2.0 * Rw, (ox, oy, oz, ang) => {
            const along = ox * hd.x + oy * hd.y + oz * hd.z;
            const lat = ox * sd.x + oy * sd.y + oz * sd.z;
            const al = Math.abs(lat);
            const q = al / Rw;
            const fade = Math.exp(-(along * along) / (1.3 * Rw * 1.3 * Rw));
            let dh = 0;
            if (q < 0.62) dh -= depth * (1 - (q / 0.62) * (q / 0.62));        // furrow
            else if (q < 1.6) dh += berm * Math.exp(-Math.pow((q - 1.0) / 0.34, 2)); // berms
            return dh * fade * k;
        });
    }

    _updateEruption(dt, wind, spiceFX) {
        this.eruptT += dt;
        const T = this.eruptT, dur = 6.5;
        const d = this.eruptDir, R = this.R;
        const Rm = 70;                  // mound radius
        const gy = this.terrain.radiusAt(d);
        // ---- mound growth (first 2.2 s) -------------------------------------
        if (T < 3.2) {
            const k = dt / 3.2;         // total +height over the phase
            this.terrain.deformSand(d, Rm * 1.3, (ox, oy, oz, ang) => {
                const q = ang / Rm;
                if (q > 1.2) return 0;
                const dome = Math.exp(-q * q * 1.6);
                return 26 * dome * k;
            });
        }
        // ---- crater on top (after 3 s) --------------------------------------
        if (T > 3.0 && T < 5.0) {
            const k = dt / 2.0;
            this.terrain.deformSand(d, Rm * 0.55, (ox, oy, oz, ang) => {
                const q = ang / (Rm * 0.45);
                if (q > 1) return 0;
                return -14 * (1 - q * q) * k;
            });
        }
        // ---- spice blows out of the mouth -----------------------------------
        if (T > 0.4 && T < 4.8 && spiceFX) {
            const up = 1 - Math.abs((T - 2.4) / 2.6);
            const n = Math.max(2, Math.round(26 * up * dt * 12));
            const topY = gy + Math.min(24, T * 14);
            spiceFX.burst(d.x * topY, d.y * topY, d.z * topY,
                d.x, d.y, d.z, n, 26 + 16 * up, 2.6, 2.4);
        }
        // ---- worm body rises out of the sand --------------------------------
        const rise = T < 3.5 ? Math.min(1, T / 1.2)
            : Math.max(0, 1 - (T - 3.5) / (dur - 3.5));
        const sway = Math.sin(T * 2.1) * 0.12;
        const out = this._out || (this._out = new THREE.Vector3());
        out.copy(d).applyAxisAngle(this.side, sway * rise).normalize();
        const lift = gy - 42 + rise * 46;        // trunk centre height
        this.body.visible = rise > 0.02;
        this.body.position.copy(out).multiplyScalar(lift);
        this.body.quaternion.setFromUnitVectors(new THREE.Vector3(0, 1, 0), out);
        this.body.rotation.y += dt * 0.25;

        // finish
        if (T >= dur) {
            this.eruptT = -1;
            this.eruptTimer = 20 + Math.random() * 22;
            this.dir.copy(d);
            this.heading.applyAxisAngle(this.dir, Math.PI * (0.6 + Math.random() * 0.8)).normalize();
            this.body.visible = false;
            this.speed = 17;
        }
    }
}
