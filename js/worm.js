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
    const gy = worm.terrain.baseRadiusAt(dirVec);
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
        this.spacing = 16;        // metres between trail points
        this.radius = 30;         // head radius, m (~60 m thick, ~380 m long)
        this.depth = this.radius * 1.9;   // metres below the sand (0 = on it)
        this.depthT = this.radius * 1.9;
        this.mode = 'deep';       // 'deep' | 'shallow' | 'surface'
        this.surfaceBlend = 0;
        this.speed = 15;
        this.waypoint = null;
        this.legTimer = 0;
        this.maxTurn = 0.14;      // rad/s: a 380 m worm makes wide arcs, no U-turns
        this.eruptTimer = 45;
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
        this._segRad = new Array(this.segCount).fill(-1e9);
        this._segRadii = new Array(this.segCount).fill(0);
        this._center = this.dir.clone();
        this._cosRange = 0;
        this.visibleBody = false;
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
        // ONE continuous body: a tube mesh rebuilt from the trail every frame
        // (rings around the trail spline, shared vertices -> smooth surface,
        // no separate ball joints). Vertex colours darken alternate rings for
        // the segmented look.
        const N = this.segCount, RG = 8;
        this._RG = RG;
        this._vCount = N * RG + 1;                // + head cap centre
        const pos = new Float32Array(this._vCount * 3);
        const col = new Float32Array(this._vCount * 3);
        const idx = [];
        for (let k = 0; k < N - 1; k++) {
            for (let j = 0; j < RG; j++) {
                const a = k * RG + j, b = k * RG + ((j + 1) % RG);
                const c = (k + 1) * RG + j, d = (k + 1) * RG + ((j + 1) % RG);
                idx.push(a, c, b, b, c, d);
            }
        }
        const headC = N * RG;
        for (let j = 0; j < RG; j++) idx.push(headC, (j + 1) % RG, j);
        const g = new THREE.BufferGeometry();
        g.setAttribute('position', new THREE.BufferAttribute(pos, 3));
        g.setAttribute('color', new THREE.BufferAttribute(col, 3));
        g.setIndex(idx);
        // pixel-art leather texture (nearest filter, chunky facets): ring bands
        // + speckle, no smooth gradient
        const tc = document.createElement('canvas');
        tc.width = 32; tc.height = 32;
        const tcx = tc.getContext('2d');
        const timg = tcx.createImageData(32, 32);
        const tnz = new Noise(4321);
        for (let y = 0; y < 32; y++) {
            for (let x = 0; x < 32; x++) {
                const band = (y % 8 < 2) ? 0.62 : 1.0;         // dark ring seams
                const grain = 0.82 + tnz.n2(x * 0.9, y * 0.9) * 0.34;
                const v = band * grain;
                const o = (y * 32 + x) * 4;
                timg.data[o] = Math.min(255, 190 * v);
                timg.data[o + 1] = Math.min(255, 152 * v);
                timg.data[o + 2] = Math.min(255, 108 * v);
                timg.data[o + 3] = 255;
            }
        }
        tcx.putImageData(timg, 0, 0);
        const tex = new THREE.CanvasTexture(tc);
        tex.magFilter = tex.minFilter = THREE.NearestFilter;
        tex.wrapS = tex.wrapT = THREE.RepeatWrapping;
        // UVs: u around the ring (1 wrap), v along the body (4 texture repeats)
        const uvs = new Float32Array(this._vCount * 2);
        for (let k = 0; k < N; k++) {
            for (let j = 0; j < RG; j++) {
                const o = (k * RG + j) * 2;
                uvs[o] = j / RG; uvs[o + 1] = (k / (N - 1)) * 4;
            }
        }
        g.setAttribute('uv', new THREE.BufferAttribute(uvs, 2));
        const mat = new THREE.MeshLambertMaterial({ map: tex, side: THREE.DoubleSide });
        this.bodyMesh = new THREE.Mesh(g, mat);
        this.bodyMesh.frustumCulled = false;
        scene.add(this.bodyMesh);

        // ---- maw: circular mouth with concentric rings of crystal teeth and
        // three petal flaps that open when the worm breaks the surface -------
        // Local frame: z = 0 is the RIM PLANE (front face of the head), +z is
        // forward. The throat recesses into the head (-z); nothing sticks out
        // in front of the nose ring (the old layout put the ring past the cap).
        const mawMat = new THREE.MeshBasicMaterial({ color: 0x1a0e0a });
        const throatMat = new THREE.MeshLambertMaterial({ color: 0x3a2018 });
        const toothMat = new THREE.MeshLambertMaterial({ color: 0xe8dcc2 });
        const lipMat = new THREE.MeshLambertMaterial({ color: 0x8a6a48 });
        const R0 = this.radius;
        this.mawGroup = new THREE.Group();
        // throat funnel going back inside the head
        const throat = new THREE.Mesh(new THREE.CylinderGeometry(R0 * 0.86, R0 * 0.30, R0 * 0.7, 14, 1, true), throatMat);
        throat.rotation.x = -Math.PI / 2;
        throat.position.z = -R0 * 0.34;
        this.mawGroup.add(throat);
        const disc = new THREE.Mesh(new THREE.CircleGeometry(R0 * 0.34, 14), mawMat);
        disc.position.z = -R0 * 0.68;
        this.mawGroup.add(disc);
        // two concentric rings of teeth at the rim, tips pointing inward/forward
        const addTeeth = (count, ringR, len, thick, phase) => {
            for (let i = 0; i < count; i++) {
                const a = (i / count) * Math.PI * 2 + phase;
                const th = new THREE.Mesh(new THREE.ConeGeometry(thick, len, 5), toothMat);
                th.position.set(Math.cos(a) * ringR, Math.sin(a) * ringR, -R0 * 0.10);
                th.rotation.x = Math.PI / 2;
                th.rotateOnWorldAxis(new THREE.Vector3(-Math.sin(a), Math.cos(a), 0), 0.45);
                th.rotateOnWorldAxis(new THREE.Vector3(Math.cos(a), Math.sin(a), 0), -0.20);
                this.mawGroup.add(th);
            }
        };
        addTeeth(14, R0 * 0.76, R0 * 0.42, R0 * 0.085, 0);
        addTeeth(10, R0 * 0.46, R0 * 0.34, R0 * 0.070, 0.4);
        // lips: the raised rim ring itself (z = 0)
        const lip = new THREE.Mesh(new THREE.TorusGeometry(R0 * 0.88, R0 * 0.11, 6, 16), lipMat);
        lip.position.z = 0;
        this.mawGroup.add(lip);
        // three petal flaps (open while erupting)
        this._petals = [];
        for (let i = 0; i < 3; i++) {
            const a = i / 3 * Math.PI * 2 + Math.PI / 6;
            const pivot = new THREE.Group();
            pivot.position.set(Math.cos(a) * R0 * 0.88, Math.sin(a) * R0 * 0.88, 0);
            const petal = new THREE.Mesh(new THREE.ConeGeometry(R0 * 0.52, R0 * 0.9, 4), lipMat);
            petal.rotation.x = Math.PI / 2;
            petal.position.z = R0 * 0.30;
            petal.scale.set(1, 1, 0.35);
            pivot.add(petal);
            // pivot axis: tangent around the mouth
            pivot.userData.axis = new THREE.Vector3(-Math.sin(a), Math.cos(a), 0);
            pivot.userData.radial = new THREE.Vector3(Math.cos(a), Math.sin(a), 0);
            this.mawGroup.add(pivot);
            this._petals.push(pivot);
        }
        this.mawGroup.traverse(o => { o.frustumCulled = false; });
        scene.add(this.mawGroup);
        this._mawOpen = 0;
        // scratch frames
        this._pts = [];
        for (let k = 0; k < N; k++) this._pts.push(new THREE.Vector3());
        this._tan = new THREE.Vector3();
        this._sideV = new THREE.Vector3();
        this._upV = new THREE.Vector3();
        this._hSide = new THREE.Vector3();
        this._hUp = new THREE.Vector3();
        this._hTan = new THREE.Vector3();
        const cA = new THREE.Color(0xb08c62), cB = new THREE.Color(0x8f7150);
        this._cA = cA; this._cB = cB;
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
                else if (d < 340) az = THREE.MathUtils.clamp(bearing > 0 ? bearing - 1.2 : bearing + 1.2, -1.2, 1.2);
            }
        }
        const turn = this.heading.clone().applyAxisAngle(this.dir, az).normalize();
        const dist = 220 + Math.random() * 420;
        const axis = new THREE.Vector3().crossVectors(this.dir, turn).normalize();
        this.waypoint = this.dir.clone().applyAxisAngle(axis, dist / R).normalize();
        const r = Math.random();
        const rd = this.radius;
        if (r < 0.55) { this.mode = 'deep'; this.depthT = rd * (1.7 + Math.random() * 0.7); }
        else if (r < 0.8) { this.mode = 'shallow'; this.depthT = rd * (0.55 + Math.random() * 0.25); }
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
        this._lastDt = dt;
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
            // a giant worm cannot pivot on the spot: cap the yaw rate
            const want = THREE.MathUtils.clamp(bearing, -1, 1) * 0.9;
            const turn = THREE.MathUtils.clamp(want, -this.maxTurn, this.maxTurn);
            this.heading.applyAxisAngle(this.dir, turn * dt);
        }

        // depth / surface transition
        this.depth += (this.depthT - this.depth) * Math.min(1, 0.5 * dt);
        this.surfaceBlend = THREE.MathUtils.clamp(1 - this.depth / (this.radius * 1.1), 0, 1);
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
        if (distWp < 30 || this.legTimer > 140) this._pickWaypoint(bikeDir);

        // ---- deform the sand (different trace per mode) ----------------------
        const sb = this.surfaceBlend;
        const hd = this.heading, sd = this.side, Rw = this.radius;
        const k = step / (2.6 * Rw);
        // deep: a travelling hump only · shallow: hump + growing dip ·
        // surface: a real trench (center goes BELOW the old surface) + berms
        // big, readable wake: a 5-7 m trench with 4-5 m berms where it crawls
        // near the surface, and a broad 3.5 m hump + 2 m ditch even when it is
        // fully buried, so you can always see WHERE it went
        const ridgeA = 3.6 - 2.2 * sb;       // travelling hump over the body
        const furrowD = 6.4 * sb;            // trench once it is near the surface
        const bermA = 4.6 * sb;
        const wakeA = 2.0 - 0.6 * sb;        // sand settling back behind it
        this.terrain.deformSand(this.dir, 2.9 * Rw, (ox, oy, oz, ang) => {
            const along = ox * hd.x + oy * hd.y + oz * hd.z;
            const lat = ox * sd.x + oy * sd.y + oz * sd.z;
            const al = Math.abs(lat);
            const q = al / Rw;
            const fade = Math.exp(-(along * along) / (1.3 * Rw * 1.3 * Rw));
            let dh = ridgeA * Math.exp(-(q * q) / 1.6);
            // wake: a shallow depression trailing ~1.2 body radii behind the
            // hump, so even fully buried the worm visibly churns the surface
            dh -= wakeA * Math.exp(-(q * q) / 2.2)
                * Math.exp(-Math.pow((along + 1.05 * Rw) / (0.9 * Rw), 2));
            if (sb > 0.02) {
                if (q < 0.70) dh -= furrowD * (1 - (q / 0.70) * (q / 0.70));
                else if (q < 1.8) dh += bermA * Math.exp(-Math.pow((q - 1.15) / 0.40, 2));
            }
            return dh * fade * k;
        });

        this._placeBody();
    }

    // rebuild the tube from the trail: ring k sits at trail[k] lifted by its
    // depth/lift, tangent from its neighbours -> a smooth flexible body that
    // slides out of the sand along its own path
    _placeBody() {
        const N = this.segCount, RG = this._RG;
        const geo = this.bodyMesh.geometry;
        const pos = geo.attributes.position.array;
        const col = geo.attributes.color.array;
        const pts = this._pts;
        let anyVisible = false;
        const archK = 7;
        for (let k = 0; k < N; k++) {
            const tr = this.trail[k];
            const rk = this._segRadius(k);
            const gy = this.terrain.baseRadiusAt(tr.d);   // bare sand, not itself
            const lift = this.eruptLift > 0 && k < archK
                ? this.eruptLift * Math.pow(1 - k / archK, 1.35) : 0;
            const radNoLift = gy + rk * 0.42 - tr.depth;
            const rad = radNoLift + lift;
            // above ground when the centre is less than ~1.25 radii deep
            if (tr.depth < rk * 1.25 || k < 8) anyVisible = true;
            pts[k].copy(tr.d).multiplyScalar(rad);
            // COLLISION surface: the eruption lift is VISUAL only (it used to
            // teleport a bike near the head 60+ m into the air), and the body
            // top is rate-limited so a passing segment cannot slam the bike up
            if (this._segRad[k] < -1e8) this._segRad[k] = radNoLift;
            const dtC = this._lastDt || 1 / 60;
            const dR = radNoLift - this._segRad[k];
            this._segRad[k] += Math.max(-10 * dtC, Math.min(3.5 * dtC, dR));
            this._segRadii[k] = rk;
        }
        this.bodyMesh.visible = anyVisible;
        this.mawGroup.visible = anyVisible;
        this.visibleBody = true;          // collision is on whenever segments exist
        for (let k = 0; k < N; k++) {
            const rk = this._segRadius(k);
            const p = pts[k];
            // tangent from its neighbours along the trail
            const prev = pts[Math.max(0, k - 1)];
            const next = pts[Math.min(N - 1, k + 1)];
            const tan = this._tan.copy(k === 0 ? p : prev).sub(k === 0 ? next : next);
            if (k === 0) tan.copy(p).sub(next); else if (k === N - 1) tan.copy(prev).sub(p);
            if (tan.lengthSq() < 1e-10) tan.set(0, 0, 1);
            tan.normalize();
            // frame around the tangent (up = local radial)
            const upv = this._upV.copy(p).normalize();
            upv.addScaledVector(tan, -upv.dot(tan));
            if (upv.lengthSq() < 1e-6) upv.set(1, 0, 0).addScaledVector(tan, -tan.x);
            upv.normalize();
            const sidev = this._sideV.crossVectors(tan, upv).normalize();
            if (k === 0) {
                // remember the HEAD ring frame: the maw is aligned with it, so it
                // can never flip relative to the first body segment
                this._hTan.copy(tan);
                this._hUp.copy(upv);
                this._hSide.crossVectors(upv, tan).normalize();
            }
            // breathing undulation along the body
            const w = Math.sin(performance.now() * 0.0016 - k * 0.55) * 0.16;
            const cc = (k % 2) ? this._cB : this._cA;
            // ring wrinkles (fat ring, pinched groove) along the whole body
            const wrinkle = 1 + 0.055 * Math.sin(k * 2.35);
            for (let j = 0; j < RG; j++) {
                const a = (j / RG) * Math.PI * 2;
                const ca = Math.cos(a), sa = Math.sin(a);
                const o = (k * RG + j) * 3;
                const speck = 0.88 + 0.24 * Math.abs(Math.sin(k * 12.9898 + j * 78.233));
                const rr = rk * wrinkle * speck * (1 + w * Math.sin(a * 2 + k * 0.4));
                pos[o] = p.x + (sidev.x * ca + upv.x * sa) * rr;
                pos[o + 1] = p.y + (sidev.y * ca + upv.y * sa) * rr;
                pos[o + 2] = p.z + (sidev.z * ca + upv.z * sa) * rr;

            }
        }
        // bounding cap (for the cheap early-out in Planet._rawRadius)
        this._center.copy(pts[Math.floor(N / 2)]).normalize();
        {
            const halfArc = (N * this.spacing * 0.5 + this.radius * 2.2) / this.R;
            this._cosRange = Math.cos(Math.min(Math.PI, halfArc));
        }
        // head cap vertex (slightly in front of the first ring)
        const hc = N * RG * 3;
        const t0 = this._tan.copy(pts[0]).sub(pts[1]);
        if (t0.lengthSq() < 1e-10) t0.set(0, 0, 1);
        t0.normalize();
        const hcap = this._v3.copy(pts[0]).addScaledVector(t0, this._segRadius(0) * 0.04);
        pos[hc] = hcap.x; pos[hc + 1] = hcap.y; pos[hc + 2] = hcap.z;

        geo.attributes.position.needsUpdate = true;
        geo.computeVertexNormals();
        // maw: petals open as the worm rises out of the sand
        const openT = this.eruptLift > 0 ? Math.min(1, this.eruptLift / (this.radius * 1.2)) : 0.15;
        this._mawOpen += (openT - this._mawOpen) * 0.15;
        if (this._petals) {
            for (let i = 0; i < this._petals.length; i++) {
                const pv = this._petals[i];
                const radA = pv.userData.radial;
                const ang = this._mawOpen * 0.95;
                // rotate the petal outward around the tangent axis
                pv.quaternion.setFromAxisAngle(pv.userData.axis, -ang);
            }
        }
        // maw rim sits just in front of the head's front ring
        this.mawGroup.position.copy(hcap).addScaledVector(t0, this._segRadius(0) * 0.03);
        this._m.makeBasis(this._hSide, this._hUp, this._hTan);
        this.mawGroup.quaternion.setFromRotationMatrix(this._m);
    }

    // head (mouth) world position for FX
    headPos(out) {
        const tr = this.trail[0];
        const rk = this._segRadius(0);
        const rad = this.terrain.baseRadiusAt(tr.d) + rk * 0.42 - tr.depth + this.eruptLift;
        return out.copy(tr.d).multiplyScalar(rad);
    }

    _updateEruption(dt, wind, spiceFX) {
        this.eruptT += dt;
        const T = this.eruptT, dur = 7.0;
        const d = this.eruptDir;
        const Rm = this.radius * 3.6;
        const gy = this.terrain.baseRadiusAt(d);
        const base = this.eruptBaseDepth;

        // ---- the worm rises out of the sand along its trail ----------------
        // head depth goes negative (above the ground), the rest of the trail
        // keeps its depth -> a smooth curve emerging from the sand
        const rise = T < 3.4 ? Math.min(1, T / 1.1)
            : Math.max(0, 1 - (T - 3.4) / (dur - 3.4));
        const liftTop = this.radius * 2.6;
        this.eruptLift = liftTop * rise;
        this.trail[0].d.copy(d);
        this.trail[0].depth = base;

        // spice that rains down stays on the sand (deposited as a tint field)
        if (T > 1.2 && T < 5.0) {
            this._spiceAcc = (this._spiceAcc || 0) + dt;
            if (this._spiceAcc > 0.25) {
                this._spiceAcc = 0;
                this.terrain.addSpice(d, Rm * 0.9, 0.10);
            }
        }
        // mound growth (first 3.2 s)
        if (T < 3.2) {
            const k = dt / 3.2;
            this.terrain.deformSand(d, Rm * 1.3, (ox, oy, oz, ang) => {
                const q = ang / Rm;
                if (q > 1.2) return 0;
                return 17 * Math.exp(-q * q * 1.6) * k;
            });
        }
        // crater on top (3..5 s)
        if (T > 3.0 && T < 5.0) {
            const k = dt / 2.0;
            this.terrain.deformSand(d, Rm * 0.55, (ox, oy, oz, ang) => {
                const q = ang / (Rm * 0.45);
                if (q > 1) return 0;
                return -9 * (1 - q * q) * k;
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
            this.eruptTimer = 55 + Math.random() * 50;
            this.dir.copy(d);
            this.depth = base;
            this.trail[0].depth = base;
            // keep the current heading — the steering will curve it gradually
            this.speed = 15;
            this._pickWaypoint(null);
        }
    }
}
