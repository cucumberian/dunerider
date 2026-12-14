// Giant sandworm (Shai-Hulud): travels from waypoint to waypoint, burrowing
// DEEP under the sand, SHALLOW (a travelling ridge) or crawling ON the surface
// (body visible, wide trench). Each mode deforms the sand differently through
// Planet.deformSand — the terrain system rebuilds the chunks, so the bike rides
// over the fresh humps and gets launched by them. Every so often it blows
// spice: a mound, a crater and an eruption plume. Its position is drawn on the
// minimap (see game.js).
class Worm {
    constructor(scene, terrain, startDir) {
        this.terrain = terrain;
        this.R = terrain.R;
        this.dir = (startDir ? startDir.clone() : terrain.spawnDir.clone())
            .addScaledVector(new THREE.Vector3(0.3, 0.1, -0.2), 0.24).normalize();
        const t1 = new THREE.Vector3(1, 0, 0).cross(this.dir);
        this.heading = (t1.lengthSq() < 1e-4 ? new THREE.Vector3(0, 0, 1) : t1).normalize();
        this.side = new THREE.Vector3();
        this.radius = 13;          // body radius, m
        this.speed = 16;           // cruise speed over the sand, m/s
        this.depth = 14;           // metres below the sand surface (0 = on it)
        this.depthT = 14;
        this.mode = 'deep';        // 'deep' | 'shallow' | 'surface'
        this.surfaceBlend = 0;     // 0 = fully buried, 1 = crawling on the sand
        this.waypoint = null;
        this.legTimer = 0;
        this.eruptTimer = 24;
        this.eruptT = -1;
        this.eruptDir = new THREE.Vector3();
        this._v = new THREE.Vector3();
        this._v2 = new THREE.Vector3();
        this._m = new THREE.Matrix4();
        this._buildBody(scene);
        this._pickWaypoint(null);
    }

    _buildBody(scene) {
        const g = this.body = new THREE.Group();
        const skin = new THREE.MeshLambertMaterial({ color: 0xb5926a });
        const skinDk = new THREE.MeshLambertMaterial({ color: 0x8d6f4e });
        const maw = new THREE.MeshLambertMaterial({ color: 0x2a1a12 });
        const tooth = new THREE.MeshLambertMaterial({ color: 0xe6dcc0 });
        const trunk = new THREE.Mesh(new THREE.CylinderGeometry(12, 14.5, 80, 14), skin);
        trunk.position.y = -4;
        g.add(trunk);
        for (let k = 0; k < 6; k++) {
            const ring = new THREE.Mesh(new THREE.TorusGeometry(12.8 + k * 0.3, 2.2, 6, 14), skinDk);
            ring.rotation.x = Math.PI / 2;
            ring.position.y = 30 - k * 11;
            g.add(ring);
        }
        const m = new THREE.Mesh(new THREE.CylinderGeometry(10.5, 8.5, 6, 14), maw);
        m.position.y = 40;
        g.add(m);
        for (let k = 0; k < 10; k++) {
            const a = k / 10 * Math.PI * 2;
            const th = new THREE.Mesh(new THREE.ConeGeometry(1.5, 5.5, 5), tooth);
            th.position.set(Math.cos(a) * 8.4, 43, Math.sin(a) * 8.4);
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
            const t = this._v.set(1, 0, 0).cross(this.dir);
            if (t.lengthSq() < 1e-6) t.set(0, 0, 1);
            this.heading.copy(t);
        }
        this.heading.normalize();
        this.side.crossVectors(this.dir, this.heading).normalize();
    }

    // next leg: a point 200..600 m away, mode chosen for that leg; steers toward
    // the rider when far, away when too close, otherwise mostly random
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
        const dist = 200 + Math.random() * 420;
        const a = dist / R;
        // waypoint on the great circle along `turn`
        const axis = new THREE.Vector3().crossVectors(this.dir, turn).normalize();
        this.waypoint = this.dir.clone().applyAxisAngle(axis, a).normalize();
        // mode for this leg
        const r = Math.random();
        if (r < 0.58) { this.mode = 'deep'; this.depthT = 11 + Math.random() * 7; }
        else if (r < 0.84) { this.mode = 'shallow'; this.depthT = 4 + Math.random() * 2.5; }
        else { this.mode = 'surface'; this.depthT = 0; }
        this.legTimer = 0;
    }

    update(dt, bikePos, wind, spiceFX) {
        if (dt <= 0) return;
        const R = this.R;
        this._basis();
        const bikeDir = this._bikeDir || (this._bikeDir = new THREE.Vector3());
        bikeDir.copy(bikePos).normalize();

        // ---- erupting? surface, blow spice, then keep going ------------------
        if (this.eruptT >= 0) {
            this._updateEruption(dt, wind, spiceFX);
            return;
        }
        this.eruptTimer -= dt;
        if (this.eruptTimer <= 0) {
            this.eruptT = 0;
            this.eruptDir.copy(this.dir);
            this.speed = 0;
            return;
        }

        // ---- steer to the waypoint ------------------------------------------
        this.legTimer += dt;
        const wp = this.waypoint;
        const toWp = this._v.copy(wp).addScaledVector(this.dir, -wp.dot(this.dir));
        if (toWp.lengthSq() < 1e-8) { this._pickWaypoint(bikeDir); return; }
        toWp.normalize();
        const bearing = Math.atan2(toWp.dot(this.side), toWp.dot(this.heading));
        this.heading.applyAxisAngle(this.dir, THREE.MathUtils.clamp(bearing, -1, 1) * 0.9 * dt);

        // depth / state transitions
        this.depth += (this.depthT - this.depth) * Math.min(1, 0.55 * dt);
        this.surfaceBlend = THREE.MathUtils.clamp(1 - this.depth / 9, 0, 1);
        this.speed += ((this.mode === 'surface' ? 12 : 16) - this.speed) * Math.min(1, 1.2 * dt);

        // ---- move along the heading (great circle = parallel transport) ------
        const step = this.speed * dt;
        const axis = this._axis || (this._axis = new THREE.Vector3());
        axis.crossVectors(this.dir, this.heading).normalize();
        const a = step / R;
        this.dir.applyAxisAngle(axis, a).normalize();
        this.heading.applyAxisAngle(axis, a).normalize();

        // reached the waypoint (or spent too long on this leg) -> next leg
        const distWp = Math.acos(THREE.MathUtils.clamp(this.dir.dot(wp), -1, 1)) * R;
        if (distWp < 25 || this.legTimer > 90) this._pickWaypoint(bikeDir);

        // ---- deform the sand: different trace per mode -----------------------
        // deep    : a soft travelling hump over the worm, no scar
        // shallow : a sharper ridge + furrow + berms (the sand boils as it passes)
        // surface : the body is visible and ploughs a wide trench with berms
        const sb = this.surfaceBlend;
        const hd = this.heading, sd = this.side, Rw = this.radius;
        const k = step / (2.6 * Rw);
        const ridgeA = 1.5 + 3.6 * sb;
        const furrowD = 3.6 * sb;
        const bermA = 3.0 * sb;
        this.terrain.deformSand(this.dir, 2.1 * Rw, (ox, oy, oz, ang) => {
            const along = ox * hd.x + oy * hd.y + oz * hd.z;
            const lat = ox * sd.x + oy * sd.y + oz * sd.z;
            const al = Math.abs(lat);
            const q = al / Rw;
            const fade = Math.exp(-(along * along) / (1.3 * Rw * 1.3 * Rw));
            let dh = ridgeA * Math.exp(-(q * q) / 1.6);
            if (sb > 0.02) {
                if (q < 0.62) dh -= furrowD * (1 - (q / 0.62) * (q / 0.62));
                else if (q < 1.6) dh += bermA * Math.exp(-Math.pow((q - 1.0) / 0.34, 2));
            }
            return dh * fade * k;
        });

        // ---- body mesh: visible only when it crawls on the surface -----------
        if (sb > 0.55) {
            const gy = this.terrain.radiusAt(this.dir);
            this.body.visible = true;
            // trunk axis (local Y) along the heading, mouth (local +Y) forward,
            // local Z = surface normal -> the body lies half submerged
            this._m.makeBasis(sd, hd, this.dir);
            this.body.quaternion.setFromRotationMatrix(this._m);
            this.body.position.copy(this.dir).multiplyScalar(gy - 2)
                .addScaledVector(hd, -22);
            this.body.rotateY(Math.sin(this.legTimer * 1.7) * 0.06);  // tiny slither
        } else {
            this.body.visible = false;
        }
    }

    _updateEruption(dt, wind, spiceFX) {
        this.eruptT += dt;
        const T = this.eruptT, dur = 6.5;
        const d = this.eruptDir, R = this.R;
        const Rm = 70;
        const gy = this.terrain.radiusAt(d);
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
        if (T > 0.4 && T < 4.8 && spiceFX) {
            const up = 1 - Math.abs((T - 2.4) / 2.6);
            const n = Math.max(2, Math.round(24 * up * dt * 12));
            const topY = gy + Math.min(24, T * 14);
            spiceFX.burst(d.x * topY, d.y * topY, d.z * topY, d.x, d.y, d.z, n, 26 + 16 * up, 2.6, 2.4);
        }
        // worm rises straight up out of the sand — barely any sway: it is a
        // 30 m tube lifting out of the ground, not a flag in the wind
        const rise = T < 3.5 ? Math.min(1, T / 1.2)
            : Math.max(0, 1 - (T - 3.5) / (dur - 3.5));
        const lift = gy - 44 + rise * 48;
        this.body.visible = rise > 0.02;
        this.body.position.copy(d).multiplyScalar(lift);
        this.body.quaternion.setFromUnitVectors(new THREE.Vector3(0, 1, 0), d);
        this.body.rotateY(T * 0.15);          // slow, steady bore twist only

        if (T >= dur) {
            this.eruptT = -1;
            this.eruptTimer = 22 + Math.random() * 22;
            this.dir.copy(d);
            this.heading.applyAxisAngle(this.dir, Math.PI * (0.6 + Math.random() * 0.8)).normalize();
            this.body.visible = false;
            this.speed = 16;
            this._pickWaypoint(null);
        }
    }
}
