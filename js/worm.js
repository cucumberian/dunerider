// Giant sandworm (Shai-Hulud): a long, flexible, multi-segment body that
// follows its own trail over the dunes. It travels from waypoint to waypoint,
// spending most of the time DEEP under the sand (only a travelling hump shows),
// sometimes SHALLOW (a ridge + furrow) and sometimes ON the surface, where the
// whole 200+ m body is visible undulating over the terrain. Every so often it
// blows spice: it rises out of the sand along its own trail, a mound grows, a
// crater opens and a plume of spice flies up. Sand is deformed through
// Planet.deformSand (the world really changes); the worm is marked on the map.
// How high the body axis rides above the smoothed sand when depth = 0.
// (0.14 = mostly buried; the old 0.42 looked like the worm was flying after
// the body was scaled up to radius 52 m.)
const WORM_LIFT = 0.14;
const WORM_SURF = 1 + WORM_LIFT;

// world position of a trail point at a given segment radius / lift
function worm_segPos(dirVec, rk, worm) {
    const gy = worm._smoothBase(dirVec);
    const rad = gy + rk * WORM_LIFT - worm.depth + (worm.eruptLift || 0);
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

        // body: many segments following the trail (head = trail[0]).
        // Shai-Hulud is HUGE: ~104 m across the mouth and ~700 m long, so a
        // spice harvester disappears down the throat in one gulp.
        this.segCount = 28;
        this.spacing = 24;        // metres between trail points
        this.radius = 52;         // head radius, m (~104 m thick, ~720 m long)
        this.depth = this.radius * 1.9;   // metres below the sand (0 = on it)
        this.depthT = this.radius * 1.9;
        this.mode = 'deep';       // 'deep' | 'shallow' | 'surface'
        this.surfaceBlend = 0;
        this.speed = 19.5;
        this.waypoint = null;
        this.legTimer = 0;
        this.maxTurn = 0.085;     // rad/s: a 700 m worm makes very wide arcs, no U-turns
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
            const td = this.dir.clone().applyAxisAngle(axis0, -ang).normalize();
            const rk0 = this._segRadius(k);
            const sGy = this._smoothBase(td);
            this.trail.push({
                d: td,
                depth: this.depth,
                // smoothed sand level under this point (see _smoothBase):
                // the body ignores small hills instead of draping over them
                sGy,
                // collision surface radius of this trail point; lives on the
                // point, not on an array index (indices shift when the head
                // advances, which made stale heights float the bike)
                cRad: sGy + rk0 * WORM_LIFT - this.depth,
            });
        }
        this._segRadii = new Array(this.segCount).fill(0);
        this._center = this.dir.clone();
        this._cosRange = 0;
        this.visibleBody = false;
        this._lastPush = this.dir.clone();
        this._nearSurface = this.depth < this.radius * WORM_SURF;
        this._prevDepth = this.depth;
        this._sandAcc = 0;
        this._sp1 = new THREE.Vector3();
        this._sp2 = new THREE.Vector3();
        this._spd = new THREE.Vector3();
        this._spo = new THREE.Vector3();
        this._v = new THREE.Vector3();
        this._v2 = new THREE.Vector3();
        this._v3 = new THREE.Vector3();
        this._m = new THREE.Matrix4();
        this._q = new THREE.Quaternion();
        this._buildBody(scene);
        this._pickWaypoint(null);
    }

    // Smoothed sand height for the worm's body: a tiny fixed-weight spatial
    // filter (hand-tuned, no training) over a disc of ~1.8 body radii.
    // 1 centre sample + two 8-sample rings:
    //   centre 20% · ring 0.78R (23 m) 45% · ring 1.8R (54 m) 35%.
    // Small hills / dunes / rocks (wavelength < ~100 m) average away, while
    // big dunes and mountains still come through, so the worm ploughs
    // straight through little bumps instead of crawling over every one.
    _smoothBase(dir) {
        const R = this.R, rad = this.radius;
        const t1 = this._sm1 || (this._sm1 = new THREE.Vector3());
        const t2 = this._sm2 || (this._sm2 = new THREE.Vector3());
        const d = this._smd || (this._smd = new THREE.Vector3());
        t1.set(1, 0, 0).cross(dir);
        if (t1.lengthSq() < 1e-6) t1.set(0, 0, 1).cross(dir);
        t1.normalize();
        t2.crossVectors(dir, t1).normalize();
        let sum = this.terrain.baseRadiusAt(dir) * 0.28;
        // keep the filter footprint near the original (tuned at radius 30):
        // scaling it with the 52 m worm made it bridge dunes and float in
        // valleys. 30 m / 62 m caps keep the big body hugging the terrain.
        const rings = [[Math.min(0.78 * rad, 30), 0.40], [Math.min(1.8 * rad, 62), 0.32]];
        for (let r = 0; r < rings.length; r++) {
            const ang = rings[r][0] / R;
            const ca = Math.cos(ang), sa = Math.sin(ang);
            const w = rings[r][1] / 8;
            for (let i = 0; i < 8; i++) {
                const a = (i + r * 0.5) * Math.PI / 4;
                const ux = t1.x * Math.cos(a) + t2.x * Math.sin(a);
                const uy = t1.y * Math.cos(a) + t2.y * Math.sin(a);
                const uz = t1.z * Math.cos(a) + t2.z * Math.sin(a);
                d.set(dir.x * ca + ux * sa, dir.y * ca + uy * sa,
                      dir.z * ca + uz * sa).normalize();
                sum += this.terrain.baseRadiusAt(d) * w;
            }
        }
        return sum;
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
        const N = this.segCount, RG = 8, TEX = 6;   // long articulated tail taper rings
        this._TEX = TEX;
        this._RG = RG;
        this._vCount = N * RG + 2 + TEX * RG;     // + head cap + tail tip + tail taper rings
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
        // tail: two shrinking rings beyond the last body ring + a tip vertex.
        // Without this the tube ended in a flat, open-looking stump.
        const tailC = N * RG + 1, extBase = N * RG + 2, tb = (N - 1) * RG;
        for (let e = 0; e < TEX; e++) {
            const eb = extBase + e * RG, pb = e === 0 ? tb : extBase + (e - 1) * RG;
            for (let j = 0; j < RG; j++) {
                const a = pb + j, b = pb + ((j + 1) % RG);
                const c = eb + j, d = eb + ((j + 1) % RG);
                idx.push(a, c, b, b, c, d);
            }
        }
        const lastTailB = extBase + (TEX - 1) * RG;
        for (let j = 0; j < RG; j++) idx.push(tailC, lastTailB + j, lastTailB + ((j + 1) % RG));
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
        for (let e = 0; e < TEX; e++) {
            for (let j = 0; j < RG; j++) {
                const o = (extBase + e * RG + j) * 2;
                uvs[o] = j / RG; uvs[o + 1] = 4 + 0.55 * (e + 1);
            }
        }
        uvs[tailC * 2] = 0.5; uvs[tailC * 2 + 1] = 4 + 0.55 * (TEX + 1);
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
        const dist = 360 + Math.random() * 420;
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
            const gy = this._smoothBase(this.dir);
            this.trail.unshift({
                d: this.dir.clone(), depth: this.depth, sGy: gy,
                cRad: gy + this._segRadius(0) * WORM_LIFT - this.depth,
            });
            while (this.trail.length > this.segCount) this.trail.pop();
            this._lastPush.copy(this.dir);
        }
        this.trail[0].d.copy(this.dir);
        this.trail[0].depth = this.depth;
        this.trail[0].sGy = this._smoothBase(this.dir);
    }

    update(dt, bikePos, wind, spiceFX, sandFX) {
        if (dt <= 0) return;
        this._lastDt = dt;
        const R = this.R;
        this._basis();
        const bikeDir = this._bikeDir || (this._bikeDir = new THREE.Vector3());
        bikeDir.copy(bikePos).normalize();

        if (this.eruptT >= 0) {
            this._updateEruption(dt, wind, spiceFX, sandFX);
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
        const depthPrev = this._prevDepth;
        this.depth += (this.depthT - this.depth) * Math.min(1, 0.5 * dt);
        this.surfaceBlend = THREE.MathUtils.clamp(1 - this.depth / (this.radius * WORM_SURF), 0, 1);
        this.speed += ((this.mode === 'surface' ? 14.3 : 19.5) - this.speed) * Math.min(1, 1.2 * dt);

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
        // A ploughed track in EVERY mode: even fully buried the worm leaves a
        // real furrow with banks (a shallow groove + low ridges), and near the
        // surface it deepens into a proper open trench. The colour band is
        // only a helper — the relief itself has to read on the terrain mesh.
        const sz = Math.sqrt(Rw / 30);     // relief scales with the bigger body
        const ridgeA = (1.2 - 0.8 * sb) * sz;   // small travelling hump over the body
        const furrowD = (7.0 + 4.0 * sb) * sz;  // buried ~6-8 m, open up to ~12 m
        const bermA = (3.8 + 3.2 * sb) * sz;    // buried ~4-5 m banks, open ~7-9 m
        const wakeA = (2.8 - 0.8 * sb) * sz;    // sand settling back behind it
        // while it dives or breaks the surface the worm shoves sand aside:
        // extra banks along the whole transition and a collapsing centre
        const rising = this.depth < depthPrev;
        const dDiff = this.depthT - this.depth;
        const transK = Math.abs(dDiff) > 1.5
            ? THREE.MathUtils.clamp(1 - Math.abs(this.depth - 0.9 * Rw) / (0.75 * Rw), 0, 1)
              * THREE.MathUtils.clamp(Math.abs(dDiff) / (0.5 * Rw), 0, 1)
            : 0;
        this.terrain.deformSand(this.dir, 3.0 * Rw, (ox, oy, oz, ang) => {
            const along = ox * hd.x + oy * hd.y + oz * hd.z;
            const lat = ox * sd.x + oy * sd.y + oz * sd.z;
            const al = Math.abs(lat);
            const q = al / Rw;
            const fade = Math.exp(-(along * along) / (1.3 * Rw * 1.3 * Rw));
            let dh = ridgeA * Math.exp(-(q * q) / 1.6);
            // wake: a depression trailing ~1 body radius behind the hump, so
            // even fully buried the worm visibly churns the surface
            dh -= wakeA * Math.exp(-(q * q) / 1.8)
                * Math.exp(-Math.pow((along + 1.0 * Rw) / (0.85 * Rw), 2));
            // furrow + raised banks in every mode (narrow enough to survive
            // the coarse LOD ring around the rider)
            if (q < 0.60) dh -= furrowD * (1 - (q / 0.60) * (q / 0.60));
            else if (q < 1.75) dh += bermA * Math.exp(-Math.pow((q - 1.02) / 0.36, 2));
            if (transK > 0.02) {
                const qr = ang / Rw;
                dh += transK * 4.2 * sz * Math.exp(-Math.pow((qr - 1.08) / 0.42, 2));
                if (!rising) dh -= transK * 3.0 * sz * Math.exp(-(qr * qr) / 0.5);
            }
            return dh * fade * k;
        });
        // permanent churned-sand band under/behind the worm (never decays).
        // During a dive/surfacing it is broader — the disturbed swath is wider.
        this.terrain.addTrail(this.dir, (1.35 + 0.55 * transK) * Rw,
            step / (1.6 * Rw) * (1 + transK));

        // ---- surfacing / diving events -------------------------------------
        // The body breaks the surface at depth ~1.25R: on the way up it pushes
        // a raised collar of sand out of the way, on the way down it leaves a
        // collapsing pit with a rim. Both get a bigger dark patch and a spray
        // of sand particles, so entry/exit holes stay readable on the surface.
        const nearS = this.depth < Rw * WORM_SURF;
        const emerging = nearS && !this._nearSurface;
        const diving = !nearS && this._nearSurface;
        this._nearSurface = nearS;
        this._prevDepth = this.depth;
        if (emerging || diving) {
            this.terrain.deformSand(this.dir, 2.3 * Rw, (ox, oy, oz, ang) => {
                const qr = ang / Rw;
                if (qr > 2.3) return 0;
                if (emerging) {
                    // sand shoved outward: raised ring + a shallow centre
                    return 8.0 * sz * Math.exp(-Math.pow((qr - 1.05) / 0.40, 2))
                         - 2.5 * sz * Math.exp(-(qr * qr) / 0.35);
                }
                // burrowing: collapsing pit surrounded by a pushed-up rim
                return -7.0 * sz * Math.exp(-(qr * qr) / 0.42)
                     + 5.0 * sz * Math.exp(-Math.pow((qr - 1.08) / 0.42, 2));
            });
            this.terrain.addTrail(this.dir, 1.9 * Rw, 1.0);
            this._sandSpray(sandFX, this.dir, emerging ? 240 : 200,
                emerging ? 15 : 11, wind);
        }
        // sand trickling/spraying off the body during the whole transition
        if (transK > 0.03 && sandFX) {
            this._sandAcc = (this._sandAcc || 0) + dt * 90 * transK;
            let guard = 24;
            while (this._sandAcc >= 1 && guard-- > 0) {
                this._sandAcc -= 1;
                this._sandSpray(sandFX, this.dir, 1, 7 + 8 * transK, wind);
            }
        }

        this._placeBody();
        // live worm-bored caves: the planet is mined as the worm advances
        if (this.terrain.caves) this.terrain.caves.wormDig(this);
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
            const gy = tr.sGy;   // smoothed bare sand (ignores small hills)
            const lift = this.eruptLift > 0 && k < archK
                ? this.eruptLift * Math.pow(1 - k / archK, 1.35) : 0;
            const radNoLift = gy + rk * WORM_LIFT - tr.depth;
            const rad = radNoLift + lift;
            // above ground when the centre is less than ~1.25 radii deep
            if (tr.depth < rk * 1.25 || k < 8) anyVisible = true;
            pts[k].copy(tr.d).multiplyScalar(rad);
            // COLLISION surface: the eruption lift is VISUAL only (it used to
            // teleport a bike near the head 60+ m into the air). Everything
            // else follows the rendered body exactly, stored on the trail
            // point itself so it can never migrate to a neighbour when the
            // trail shifts forward.
            tr.cRad = radNoLift;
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
        // tail: two tapering rings + a tip vertex along the body tangent.
        // NOTE: use _v/_upV/_sideV, NOT _v3 — hcap is an alias of _v3 and is
        // still needed below for the maw position.
        const tailR = this._segRadius(N - 1);
        const t1 = this._v.copy(pts[N - 1]).sub(pts[N - 2]);
        if (t1.lengthSq() < 1e-10) t1.copy(t0);
        t1.normalize();
        const tailUp = this._upV.copy(pts[N - 1]).normalize();
        tailUp.addScaledVector(t1, -tailUp.dot(t1));
        if (tailUp.lengthSq() < 1e-6) tailUp.set(1, 0, 0).addScaledVector(t1, -t1.x);
        tailUp.normalize();
        const tailSide = this._sideV.crossVectors(t1, tailUp).normalize();
        // long tapering, articulated tail: 6 extra rings + tip, ~7.7 tail
        // radii past the last body segment, with a travelling sway so it
        // visibly lashes behind the worm instead of sitting as a stiff stub.
        const EXT_D = [0.8, 1.8, 2.9, 4.1, 5.4, 6.8];
        const EXT_R = [0.88, 0.74, 0.60, 0.47, 0.34, 0.22];
        const TEX = EXT_D.length, tNow = performance.now() * 0.0012;
        for (let e = 0; e < TEX; e++) {
            const eb = (N * RG + 2 + e * RG) * 3;
            const dist = tailR * EXT_D[e], rr0 = tailR * EXT_R[e];
            const f = e / (TEX - 1);
            const sway = Math.sin(tNow * 1.6 - e * 0.9) * 0.14 * dist * f;
            const lift = Math.cos(tNow * 1.25 - e * 0.8) * 0.06 * dist * f;
            const cx = pts[N - 1].x + t1.x * dist + tailSide.x * sway + tailUp.x * lift;
            const cy = pts[N - 1].y + t1.y * dist + tailSide.y * sway + tailUp.y * lift;
            const cz = pts[N - 1].z + t1.z * dist + tailSide.z * sway + tailUp.z * lift;
            const wr = 1 + 0.045 * Math.sin(tNow * 1.8 - e * 1.7);
            for (let j = 0; j < RG; j++) {
                const a = (j / RG) * Math.PI * 2;
                const ca = Math.cos(a), sa = Math.sin(a);
                const speck = 0.9 + 0.2 * Math.abs(Math.sin((N + e) * 12.9898 + j * 78.233 + tNow * 0.7));
                const rr = rr0 * wr * speck;
                const o = eb + j * 3;
                pos[o] = cx + (tailSide.x * ca + tailUp.x * sa) * rr;
                pos[o + 1] = cy + (tailSide.y * ca + tailUp.y * sa) * rr;
                pos[o + 2] = cz + (tailSide.z * ca + tailUp.z * sa) * rr;
            }
        }
        const tc = (N * RG + 1) * 3;
        const tlen = tailR * 7.7;
        const tipSway = Math.sin(tNow * 1.6 - TEX * 0.9) * 0.14 * tlen;
        const tipLift = Math.cos(tNow * 1.25 - TEX * 0.8) * 0.06 * tlen;
        pos[tc] = pts[N - 1].x + t1.x * tlen + tailSide.x * tipSway + tailUp.x * tipLift;
        pos[tc + 1] = pts[N - 1].y + t1.y * tlen + tailSide.y * tipSway + tailUp.y * tipLift;
        pos[tc + 2] = pts[N - 1].z + t1.z * tlen + tailSide.z * tipSway + tailUp.z * tipLift;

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
        const rad = tr.sGy + rk * WORM_LIFT - tr.depth + this.eruptLift;
        return out.copy(tr.d).multiplyScalar(rad);
    }

    // throw sand particles around a point on the surface: a ring of grains
    // pushed outward and up (used when surfacing / diving / erupting)
    _sandSpray(sandFX, centerDir, count, power, wind) {
        if (!sandFX || count <= 0) return;
        const R = this.R;
        const t1 = this._sp1.set(1, 0, 0).cross(centerDir);
        if (t1.lengthSq() < 1e-6) t1.set(0, 0, 1).cross(centerDir);
        t1.normalize();
        const t2 = this._sp2.crossVectors(centerDir, t1).normalize();
        const d = this._spd, out = this._spo;
        const wx = wind ? wind.x * 0.25 : 0, wy = wind ? wind.y * 0.25 : 0, wz = wind ? wind.z * 0.25 : 0;
        for (let k = 0; k < count; k++) {
            const a = Math.random() * Math.PI * 2;
            const ca = Math.cos(a), sa = Math.sin(a);
            const tx = t1.x * ca + t2.x * sa;
            const ty = t1.y * ca + t2.y * sa;
            const tz = t1.z * ca + t2.z * sa;
            const rM = this.radius * (0.3 + Math.random() * 1.2);
            const sn = Math.sin(rM / R), cs = Math.cos(rM / R);
            d.set(centerDir.x * cs + tx * sn,
                  centerDir.y * cs + ty * sn,
                  centerDir.z * cs + tz * sn).normalize();
            const rad = this.terrain.baseRadiusAt(d) + 0.4;
            // tangent at d pointing away from the worm's centre
            const idot = tx * d.x + ty * d.y + tz * d.z;
            out.set(tx - d.x * idot, ty - d.y * idot, tz - d.z * idot);
            if (out.lengthSq() < 1e-8) out.copy(d);
            out.normalize();
            const sp = power * (0.3 + Math.random() * 0.9);
            const up = power * (0.45 + Math.random() * 0.8);
            sandFX.spawn(
                d.x * rad, d.y * rad, d.z * rad,
                out.x * sp + d.x * up + wx,
                out.y * sp + d.y * up + wy,
                out.z * sp + d.z * up + wz,
                0.9 + Math.random() * 1.3,
                0.5 + Math.random() * 1.0
            );
        }
    }

    _updateEruption(dt, wind, spiceFX, sandFX) {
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
        const esz = Math.sqrt(this.radius / 30);
        if (T < 3.2) {
            const k = dt / 3.2;
            this.terrain.deformSand(d, Rm * 1.3, (ox, oy, oz, ang) => {
                const q = ang / Rm;
                if (q > 1.2) return 0;
                return 17 * esz * Math.exp(-q * q * 1.6) * k;
            });
        }
        // crater on top (3..5 s)
        if (T > 3.0 && T < 5.0) {
            const k = dt / 2.0;
            this.terrain.deformSand(d, Rm * 0.55, (ox, oy, oz, ang) => {
                const q = ang / (Rm * 0.45);
                if (q > 1) return 0;
                return -9 * esz * (1 - q * q) * k;
            });
        }
        // sand thrown off the hole while it rises (first 1.6 s) and dives
        // back (last part), plus a broad churned patch around the blow
        if (sandFX) {
            if (T < 3.2) this.terrain.addTrail(d, 2.3 * this.radius, dt * 0.6);
            const sprayK = T < 1.6 ? 1 : (T > 4.6 ? 0.8 : 0.12);
            this._sandAcc = (this._sandAcc || 0) + dt * 130 * sprayK;
            let guard = 24;
            while (this._sandAcc >= 1 && guard-- > 0) {
                this._sandAcc -= 1;
                this._sandSpray(sandFX, d, 1, 9 + 9 * sprayK, wind);
            }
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
            this._prevDepth = base;
            this._nearSurface = base < this.radius * WORM_SURF;
            this.trail[0].depth = base;
            // keep the current heading — the steering will curve it gradually
            this.speed = 19.5;
            this._pickWaypoint(null);
        }
    }
}
