// Voxel mini-planet: cube-sphere heightfield with radial voxel columns.
// The whole world is a sphere — gravity points to the center.
class Planet {
    constructor(scene, seed, opts) {
        this.scene = scene;
        this.noise = new Noise(seed);
        this.R = 2600;                    // planet radius, meters
        this.N = (opts && opts.N) || 1024; // grid cells per cube face
        this.CCELLS = 32;                 // cells per chunk side
        this.heights = [];                // per-face radial offsets
        this.delta = [];                  // per-face deformable sand
        this.spiceF = null;               // per-face spice deposits (0..1)
        this.trailF = null;               // per-face worm trail (churned sand 0..1)
        this.chunks = new Map();
        this.frame = 0;
        // face axes: [axis, uAxis, vAxis]
        this.faces = [
            { a: new THREE.Vector3(0, 0, 1),  u: new THREE.Vector3(1, 0, 0),  v: new THREE.Vector3(0, 1, 0) },
            { a: new THREE.Vector3(0, 0, -1), u: new THREE.Vector3(-1, 0, 0), v: new THREE.Vector3(0, 1, 0) },
            { a: new THREE.Vector3(1, 0, 0),  u: new THREE.Vector3(0, 0, -1), v: new THREE.Vector3(0, 1, 0) },
            { a: new THREE.Vector3(-1, 0, 0), u: new THREE.Vector3(0, 0, 1),  v: new THREE.Vector3(0, 1, 0) },
            { a: new THREE.Vector3(0, 1, 0),  u: new THREE.Vector3(1, 0, 0),  v: new THREE.Vector3(0, 0, -1) },
            { a: new THREE.Vector3(0, -1, 0), u: new THREE.Vector3(1, 0, 0),  v: new THREE.Vector3(0, 0, 1) },
        ];
        for (let f = 0; f < 6; f++) {
            this.heights.push(new Float32Array(this.N * this.N));
            this.delta.push(new Float32Array(this.N * this.N));
        }
        this.spawnDir = new THREE.Vector3(0.25, 0.5, 0.83).normalize();
        // scratch vectors (shared, no per-frame allocation)
        this._tv = new THREE.Vector3(); this._t1 = new THREE.Vector3(); this._t2 = new THREE.Vector3();
        this._ta = new THREE.Vector3(); this._tb = new THREE.Vector3(); this._tc = new THREE.Vector3();
        this._bd = new THREE.Vector3(); this._cv = new THREE.Vector3();
        this._va = new THREE.Vector3(); this._vb = new THREE.Vector3();
        this._vc = new THREE.Vector3(); this._vd = new THREE.Vector3();
        this._wa = new THREE.Vector3(); this._wb = new THREE.Vector3();
        this._wc = new THREE.Vector3(); this._wd = new THREE.Vector3();
        this._vn = new THREE.Vector3(); this._wo = new THREE.Vector3();
        this._p0 = new THREE.Vector3(); this._p1 = new THREE.Vector3(); this._p2 = new THREE.Vector3();
        this._gu = new THREE.Vector3(); this._gv = new THREE.Vector3();
        this.buildQueue = [];
        this.maintAge = 0;
        this.hMin = 0; this.hMax = 0;
        this._snapRes = new THREE.Vector2(640, 360);
        const normMid = (x, y, z) => {
            const l = Math.hypot(x, y, z) || 1;
            return [x / l, y / l, z / l];
        };
        this._normMid = normMid;
        this.material = this._makeMaterial();
        this.rockMaterial = this._makeRockMaterial();
        this._makeFeatureDirs();
    }

    _norm(v) { return v.clone().normalize(); }

    // landmark directions spread over the sphere
    _makeFeatureDirs() {
        const nz = new Noise(31337);
        const pick = (i, s) => new THREE.Vector3(
            nz._hash(i, s) * 2 - 1, nz._hash(i, s + 50) * 2 - 1, nz._hash(i, s + 99) * 2 - 1).normalize();
        this.axisDunes1 = new THREE.Vector3(0.3, 0.25, 0.92).normalize();
        this.axisDunes2 = new THREE.Vector3(-0.7, 0.2, 0.4).normalize();
        this.axisMount = new THREE.Vector3(-0.25, 0.88, 0.3).normalize();
        this.axisCanyon = new THREE.Vector3(0.9, 0.35, -0.2).normalize();
        this.canyonTheta = 1.05;
        this.dirBowl = pick(1, 10);
        this.dirSalt = new THREE.Vector3(0.8, -0.1, 0.55).normalize();
        this.dirBadland = new THREE.Vector3(-0.75, -0.2, -0.5).normalize();
        // whoops line + kickers near spawn, along a local tangent arc
        const t1 = new THREE.Vector3(1, 0, 0).cross(this.spawnDir).normalize();
        this.whoopsDirs = [];
        for (let i = 0; i < 11; i++) {
            const a = (i - 5) * 0.0055;
            this.whoopsDirs.push(this.spawnDir.clone().applyAxisAngle(t1, a).normalize());
        }
        this.kickerA = this.spawnDir.clone().applyAxisAngle(t1, -0.075).normalize();
        this.kickerB = this.spawnDir.clone().applyAxisAngle(t1, 0.075).normalize();
        // ---- barchans (crescent dunes) ----------------------------------
        // Prevailing wind of the dune seas: tangent to the first belt. Every
        // barchan shares it, which is what makes a dune field look like a dune
        // field instead of a pile of random bumps.
        this.duneWind = new THREE.Vector3(1, 0, 0).cross(this.axisDunes1).normalize();
        this.duneSide = new THREE.Vector3().crossVectors(this.axisDunes1, this.duneWind).normalize();
        this.barchans = [];
        const nb = new Noise(90210);
        for (let i = 0; i < 26; i++) {
            // scatter inside the two dune belts only
            const inFirst = i % 2 === 0;
            const beltAxis = inFirst ? this.axisDunes1 : this.axisDunes2;
            const target = inFirst ? 0.45 : -0.3;
            const spread = inFirst ? 0.15 : 0.13;
            let dir = null;
            for (let k = 0; k < 12 && !dir; k++) {
                const c = new THREE.Vector3(nb._hash(i, k * 3 + 1) * 2 - 1,
                                            nb._hash(i, k * 3 + 2) * 2 - 1,
                                            nb._hash(i, k * 3 + 3) * 2 - 1).normalize();
                if (Math.abs(c.dot(beltAxis) - target) < spread) dir = c;
            }
            if (!dir) continue;
            if (dir.dot(this.spawnDir) > 0.985) continue;   // keep the spawn pan clear
            const S = 34 + nb._hash(i, 71) * 62;            // 34..96 m half-size
            const A = 7 + nb._hash(i, 72) * 22;             // 7..29 m tall
            this.barchans.push({
                p: dir, S, A, cosR: Math.cos((3.1 * S) / this.R),
                u0: dir.dot(this.duneWind) * this.R,
                v0: dir.dot(this.duneSide) * this.R,
            });
        }
    }

    // ---------- sampling ----------
    _faceOf(dir) {
        const ax = Math.abs(dir.x), ay = Math.abs(dir.y), az = Math.abs(dir.z);
        if (az >= ax && az >= ay) return dir.z > 0 ? 0 : 1;
        if (ax >= ay) return dir.x > 0 ? 2 : 3;
        return dir.y > 0 ? 4 : 5;
    }

    _faceUV(dir, f) {
        const F = this.faces[f];
        const d = dir.dot(F.a);
        return [dir.dot(F.u) / d, dir.dot(F.v) / d];
    }

    _cellDir(f, i, j, out) {
        const F = this.faces[f];
        const fu = (i / (this.N - 1)) * 2 - 1, fv = (j / (this.N - 1)) * 2 - 1;
        return out.copy(F.a).addScaledVector(F.u, fu).addScaledVector(F.v, fv).normalize();
    }

    _rawRadius(dir) {
        const f = this._faceOf(dir);
        const [fu, fv] = this._faceUV(dir, f);
        const gx = Math.min(this.N - 2, Math.max(0, Math.floor((fu * 0.5 + 0.5) * (this.N - 1))));
        const gy = Math.min(this.N - 2, Math.max(0, Math.floor((fv * 0.5 + 0.5) * (this.N - 1))));
        const tx = (fu * 0.5 + 0.5) * (this.N - 1) - gx, ty = (fv * 0.5 + 0.5) * (this.N - 1) - gy;
        const H = this.heights[f], k = gy * this.N + gx, NN = this.N;
        const h00 = H[k], h10 = H[k + 1], h01 = H[k + NN], h11 = H[k + NN + 1];
        const h = (h00 * (1 - tx) + h10 * tx) * (1 - ty) + (h01 * (1 - tx) + h11 * tx) * ty;
        const D = this.delta[f];
        const d00 = D[k], d10 = D[k + 1], d01 = D[k + NN], d11 = D[k + NN + 1];
        const dd = (d00 * (1 - tx) + d10 * tx) * (1 - ty) + (d01 * (1 - tx) + d11 * tx) * ty;
        let rOut = this.R + h + dd;
        // the sandworm body is SOLID: its tube is added to the ground field, so
        // the wheels roll on it (and the stance normal follows its surface)
        // NOTE: the worm itself must query the bare sand via baseRadiusAt(),
        // otherwise it would climb on its own body every frame.
        const w = this._withWorm === false ? null : this.worm;
        if (w && w.trail && w.visibleBody && dir.dot(w._center) > w._cosRange) {
            const R = this.R;
            for (let k = 0; k < w.segCount; k++) {
                const tr = w.trail[k];
                const rk = w._segRadii[k];
                if (!(rk > 0) || tr.cRad === undefined) continue;
                // proper spherical cap: distance along the surface from the
                // segment axis decides HOW MUCH of the tube sticks out here.
                // (The old c<0.99 branch treated every direction within ~370 m
                // of the segment as its exact centre and raised the ground to
                // the full body top — an invisible 40 m plateau around the
                // whole worm that lifted the bike into the air.)
                const c = Math.min(1, Math.max(-1, dir.x * tr.d.x + dir.y * tr.d.y + dir.z * tr.d.z));
                const lat = Math.acos(c) * R;
                if (lat >= rk) continue;
                const top = tr.cRad + Math.sqrt(rk * rk - lat * lat);
                if (top > rOut) rOut = top;
            }
        }
        return rOut;
    }

    // ---- spice deposits --------------------------------------------------
    // Spice blown out by the worm lands and STAYS on the sand: it is stored in
    // a per-face scalar field that tints the terrain mesh (and survives the
    // chunk rebuilds).
    _ensureSpice() {
        if (!this.spiceF) {
            this.spiceF = [];
            for (let f = 0; f < 6; f++) this.spiceF.push(new Float32Array(this.N * this.N));
        }
    }
    spiceAt(dir) {
        if (!this.spiceF) return 0;
        const f = this._faceOf(dir);
        const [fu, fv] = this._faceUV(dir, f);
        const N = this.N;
        const gx = Math.min(N - 1, Math.max(0, Math.round((fu * 0.5 + 0.5) * (N - 1))));
        const gy = Math.min(N - 1, Math.max(0, Math.round((fv * 0.5 + 0.5) * (N - 1))));
        return this.spiceF[f][gy * N + gx];
    }
    addSpice(centerDir, radiusM, amount) {
        this._ensureSpice();
        const f = this._faceOf(centerDir);
        const [fu, fv] = this._faceUV(centerDir, f);
        const N = this.N, S = this.spiceF[f];
        const cellArc = (this.R * Math.PI / 2) / (N - 1);
        const cx = (fu * 0.5 + 0.5) * (N - 1), cy = (fv * 0.5 + 0.5) * (N - 1);
        const cells = Math.ceil(radiusM / cellArc) + 1;
        const i0 = Math.max(0, Math.floor(cx - cells)), i1 = Math.min(N - 1, Math.ceil(cx + cells));
        const j0 = Math.max(0, Math.floor(cy - cells)), j1 = Math.min(N - 1, Math.ceil(cy + cells));
        for (let j = j0; j <= j1; j++) {
            for (let i = i0; i <= i1; i++) {
                const dc = this._cellDir(f, i, j, this._tc);
                const ang = Math.acos(THREE.MathUtils.clamp(dc.dot(centerDir), -1, 1)) * this.R;
                if (ang > radiusM) continue;
                const w = 1 - (ang / radiusM) * (ang / radiusM);
                const k = j * N + i;
                S[k] = Math.min(1, S[k] + amount * w);
            }
        }
        const NC = this.N / this.CCELLS;
        const ca = Math.max(0, Math.floor(i0 / this.CCELLS)), cb = Math.min(NC - 1, Math.floor(i1 / this.CCELLS));
        const da = Math.max(0, Math.floor(j0 / this.CCELLS)), db = Math.min(NC - 1, Math.floor(j1 / this.CCELLS));
        for (let cj = da; cj <= db; cj++) {
            for (let ci = ca; ci <= cb; ci++) {
                const ch = this.chunks.get(this._chunkKey(f, ci, cj));
                if (ch) ch.dirty = true;
            }
        }
    }
    addSpiceXYZ(x, y, z, amount, radiusM) {
        const d = this._tv.set(x, y, z);
        if (d.lengthSq() < 1e-6) return;
        this.addSpice(this._cs || (this._cs = new THREE.Vector3()), d.normalize(), radiusM, amount);
    }

    // Add a little sand where grains land (ray sand, etc.) into the deformable
    // delta field. Marks the touched chunks dirty so the terrain mesh follows.
    addSandXYZ(x, y, z, amount, radiusM) {
        const d = this._tv.set(x, y, z);
        if (d.lengthSq() < 1e-6) return;
        d.normalize();
        const f = this._faceOf(d);
        const [fu, fv] = this._faceUV(d, f);
        const N = this.N, D = this.delta[f];
        const cellArc = (this.R * Math.PI / 2) / (N - 1);
        const cx = (fu * 0.5 + 0.5) * (N - 1), cy = (fv * 0.5 + 0.5) * (N - 1);
        const cells = Math.max(1, Math.ceil(radiusM / cellArc) + 1);
        const i0 = Math.max(0, Math.floor(cx - cells)), i1 = Math.min(N - 1, Math.ceil(cx + cells));
        const j0 = Math.max(0, Math.floor(cy - cells)), j1 = Math.min(N - 1, Math.ceil(cy + cells));
        let touched = false;
        for (let j = j0; j <= j1; j++) {
            for (let i = i0; i <= i1; i++) {
                const dc = this._cellDir(f, i, j, this._tc);
                const ang = Math.acos(THREE.MathUtils.clamp(dc.dot(d), -1, 1)) * this.R;
                if (ang >= radiusM) continue;
                const q = 1 - ang / radiusM;
                const k = j * N + i;
                D[k] = THREE.MathUtils.clamp(D[k] + amount * q * q, -4, 4);
                touched = true;
            }
        }
        if (touched) {
            const NC = N / this.CCELLS;
            const ca = Math.max(0, Math.floor(i0 / this.CCELLS)), cb = Math.min(NC - 1, Math.floor(i1 / this.CCELLS));
            const da = Math.max(0, Math.floor(j0 / this.CCELLS)), db = Math.min(NC - 1, Math.floor(j1 / this.CCELLS));
            for (let cj = da; cj <= db; cj++) {
                for (let ci = ca; ci <= cb; ci++) {
                    const ch = this.chunks.get(this._chunkKey(f, ci, cj));
                    if (ch) ch.dirty = true;
                }
            }
        }
    }

    // ---- worm trail: permanent "churned sand" band ----------------------
    // The height deformation alone can vanish against big dunes and at
    // distance LOD, so the worm also darkens the sand it ploughs through.
    // This field never decays: after Shai-Hulud has passed you can still
    // read its route.
    _ensureTrail() {
        if (!this.trailF) {
            this.trailF = [];
            for (let f = 0; f < 6; f++) this.trailF.push(new Float32Array(this.N * this.N));
        }
    }
    trailAt(dir) {
        if (!this.trailF) return 0;
        const f = this._faceOf(dir);
        const [fu, fv] = this._faceUV(dir, f);
        const N = this.N;
        const gx = Math.min(N - 1, Math.max(0, Math.round((fu * 0.5 + 0.5) * (N - 1))));
        const gy = Math.min(N - 1, Math.max(0, Math.round((fv * 0.5 + 0.5) * (N - 1))));
        return this.trailF[f][gy * N + gx];
    }
    addTrail(centerDir, radiusM, amount) {
        this._ensureTrail();
        const f = this._faceOf(centerDir);
        const [fu, fv] = this._faceUV(centerDir, f);
        const N = this.N, S = this.trailF[f];
        const cellArc = (this.R * Math.PI / 2) / (N - 1);
        const cx = (fu * 0.5 + 0.5) * (N - 1), cy = (fv * 0.5 + 0.5) * (N - 1);
        const cells = Math.ceil(radiusM / cellArc) + 1;
        const i0 = Math.max(0, Math.floor(cx - cells)), i1 = Math.min(N - 1, Math.ceil(cx + cells));
        const j0 = Math.max(0, Math.floor(cy - cells)), j1 = Math.min(N - 1, Math.ceil(cy + cells));
        for (let j = j0; j <= j1; j++) {
            for (let i = i0; i <= i1; i++) {
                const dc = this._cellDir(f, i, j, this._tc);
                const ang = Math.acos(THREE.MathUtils.clamp(dc.dot(centerDir), -1, 1)) * this.R;
                if (ang >= radiusM) continue;
                const q = ang / radiusM;
                const k = j * N + i;
                // flat-topped band with a soft edge so the track reads as a
                // wide furrow, not a thin line that LOD can drop
                S[k] = Math.min(1, S[k] + amount * (1 - q * q * q));
            }
        }
        const NC = this.N / this.CCELLS;
        const ca = Math.max(0, Math.floor(i0 / this.CCELLS)), cb = Math.min(NC - 1, Math.floor(i1 / this.CCELLS));
        const da = Math.max(0, Math.floor(j0 / this.CCELLS)), db = Math.min(NC - 1, Math.floor(j1 / this.CCELLS));
        for (let cj = da; cj <= db; cj++) {
            for (let ci = ca; ci <= cb; ci++) {
                const ch = this.chunks.get(this._chunkKey(f, ci, cj));
                if (ch) ch.dirty = true;
            }
        }
    }

    radiusAtXYZ(x, y, z) { return this._rawRadius(this._tv.set(x, y, z).normalize()); }
    // bare sand height, ignoring the worm's own solid body
    baseRadiusAt(dir) {
        const w = this.worm;
        this._withWorm = false;
        const r = this._rawRadius(dir);
        this._withWorm = undefined;
        void w;
        return r;
    }

    _rawRadiusDir(px, py, pz) {
        // bare sand: the worm's solid tube belongs to the PHYSICS field (the
        // worm draws its own body); baking it into the chunk mesh left frozen
        // worm-shaped lumps floating where it had been
        const prev = this._withWorm;
        this._withWorm = false;
        const r = this._rawRadius(this._tv.set(px, py, pz));
        this._withWorm = prev;
        return r;
    }
    radiusAt(dir) { return this._rawRadius(dir); }

    _quant(h, vs) { return Math.round(h / vs) * vs; }

    normalAtXYZ(x, y, z, out) {
        const d = this._tv.set(x, y, z).normalize();
        return this.normalAt(d, out);
    }

    normalAt(dir, out) {
        const e = 0.004;   // ~10 m arc
        const t1 = this._t1.set(0, 1, 0).cross(dir).normalize();
        const t2 = this._t2.copy(dir).cross(t1).normalize();
        const r0 = this._rawRadius(dir);
        const r1 = this._rawRadius(this._ta.copy(dir).applyAxisAngle(t1, e).normalize());
        const r2 = this._rawRadius(this._tb.copy(dir).applyAxisAngle(t2, e).normalize());
        const s1 = (r1 - r0) / (e * this.R), s2 = (r2 - r0) / (e * this.R);
        return out.copy(dir).addScaledVector(t1, -s1).addScaledVector(t2, -s2).normalize();
    }

    // ---------- world generation ----------
    _makeFeatures() {
        const nz = new Noise(777);
        // extra crater + second bowl
        this.dirBowl2 = new THREE.Vector3(nz._hash(5, 3) * 2 - 1, nz._hash(5, 7) * 2 - 1,
                                          nz._hash(5, 11) * 2 - 1).normalize();
        // ---- scattered craters: sand bowls + rocky impact craters ---------
        // Deterministic from the seed. Kept clear of spawn, the two big bowls,
        // the salt flat, badlands, mountain, canyon ring and each other.
        this.craters = [];
        const nzc = new Noise(9091);
        const avoid = [this.spawnDir, this.dirBowl, this.dirBowl2, this.dirSalt,
                       this.dirBadland, this.axisMount, this.axisCanyon];
        const addCrater = (i, rock) => {
            for (let attempt = 0; attempt < 48; attempt++) {
                const sd = i * 31 + attempt * 7;
                const d = new THREE.Vector3(nzc._hash(sd, 3) * 2 - 1,
                                            nzc._hash(sd, 7) * 2 - 1,
                                            nzc._hash(sd, 11) * 2 - 1);
                if (d.lengthSq() < 1e-4) continue;
                d.normalize();
                let ok = true;
                for (const a of avoid) {
                    if (Math.acos(THREE.MathUtils.clamp(d.dot(a), -1, 1)) < 0.30) { ok = false; break; }
                }
                if (ok) {
                    const dc = Math.acos(THREE.MathUtils.clamp(d.dot(this.axisCanyon), -1, 1));
                    if (Math.abs(dc - this.canyonTheta) < 0.14) ok = false;
                }
                if (ok) {
                    for (const c of this.craters) {
                        if (Math.acos(THREE.MathUtils.clamp(d.dot(c.d), -1, 1)) < 0.28) { ok = false; break; }
                    }
                }
                if (!ok) continue;
                const r1 = nzc._hash(sd + 1, 21), r2 = nzc._hash(sd + 2, 22),
                      r3 = nzc._hash(sd + 3, 23), r4 = nzc._hash(sd + 4, 24);
                const radiusM = rock ? 65 + r1 * 75 : 95 + r1 * 115;
                const ang = radiusM / this.R;
                const depth = rock ? 26 + r2 * 26 : 19 + r2 * 25;
                const rim = rock ? 15 + r3 * 17 : 6 + r3 * 9;
                // rock craters sometimes have a central rebound peak
                const peak = rock && r4 > 0.3 ? 7 + r4 * 17 : 0;
                this.craters.push({ d, ang, cosA: Math.cos(ang), depth, rim, peak,
                                    rock, seed: sd });
                return;
            }
        };
        for (let i = 0; i < 4; i++) addCrater(100 + i, false);   // sand craters
        for (let i = 0; i < 5; i++) addCrater(200 + i, true);    // rock craters
        return true;
    }

    _cellHeight(dir) {
        const N = this.noise, p = dir;
        let h = N.fbm3(p.x * 2.2, p.y * 2.2, p.z * 2.2, 3) * 24
              + (N.fbm3(p.x * 7, p.y * 7, p.z * 7, 2) - 0.5) * 6;
        // mid-scale relief EVERYWHERE: rolling sand sheets, hardpan swells and
        // rubble. Without this the space between the dune belts is a flat plate
        // and the dunes look pasted onto it.
        h += (N.fbm3(p.x * 26 + 7, p.y * 26 - 4, p.z * 26 + 2, 2) - 0.5) * 15;
        h += (N.n3(p.x * 72 - 3, p.y * 72 + 8, p.z * 72) - 0.5) * 6.0;
        h += (N.n3(p.x * 190 + 6, p.y * 190, p.z * 190 - 5) - 0.5) * 1.4;
        // desert ripple texture: two scales of waviness
        h += (N.fbm3(p.x * 16 + 3, p.y * 16, p.z * 16 - 5, 2) - 0.5) * 2.4;
        h += (N.fbm3(p.x * 48, p.y * 48 + 7, p.z * 48, 2) - 0.5) * 0.7;
        // MICRO RELIEF the mesh can actually carry: ~10 m wind ripples with a
        // noise-modulated amplitude, on top of the shader-scale grain. These
        // read as real sand waves in silhouette and in the lighting.
        if (this.duneWind) {
            const amp = 0.10 + 0.20 * N.fbm3(p.x * 9 + 2, p.y * 9, p.z * 9 - 3, 2);
            h += Math.sin(p.dot(this.duneWind) * this.R * 0.62) * amp;
        }

        // ---- dune seas ---------------------------------------------------
        // Two great-circle belts of sand. Inside them the surface is a real
        // dune FIELD: trains of asymmetric transverse dunes (long windward
        // slope, sharp crest, steep lee face) with meandering crest lines, plus
        // a dense barchan field on top. The old "ridged fbm * 40" produced
        // rolling hills — that is why the planet read as smooth desert.
        const d1 = p.dot(this.axisDunes1), d2 = p.dot(this.axisDunes2);
        const belt1 = Math.exp(-Math.pow((Math.abs(d1 - 0.45)) / 0.24, 2));
        const belt2 = Math.exp(-Math.pow((Math.abs(d2 + 0.3)) / 0.22, 2));
        const belt = Math.min(1, belt1 + belt2 * 0.8);
        if (belt > 0.02 && this.duneWind) {
            const Rr = this.R;
            // Crest lines are never straight: warp both coordinates with low
            // frequency noise so the ridges curve and meander.
            const wx = N.n3(p.x * 2.7 + 1, p.y * 2.7, p.z * 2.7 - 5) - 0.5;
            const wy = N.n3(p.x * 4.3 - 2, p.y * 4.3 + 4, p.z * 4.3) - 0.5;
            const u = p.dot(this.duneWind) * Rr + wx * 175;
            const v = (p.x * this.duneSide.x + p.y * this.duneSide.y + p.z * this.duneSide.z) * Rr + wy * 190;
            const shape = N.fbm3(p.x * 2.2 + 4, p.y * 2.2 + 3, p.z * 2.2 - 2, 2);
            const wl = 46 + shape * 80;                 // crest spacing 46..126 m
            const phase = u / wl;
            const band = Math.floor(phase);
            const fr = phase - band;
            // EVERY dune gets its own height (hash per band, varied along the
            // ridge) — identical repeating waves are what made the field look
            // synthetic. Some bands are barely there (interdune sand).
            const bandH = N._hash(band * 13 + 7, Math.floor(v / 150));
            const amp = belt * (9 + 30 * (1 - shape)) * (0.35 + 1.05 * bandH * bandH);
            // asymmetric section: long windward, sharp crest, steep lee face
            const pw = 0.62 + 0.18 * (N.n3(p.x * 5.1 + 1, p.y * 5.1 + 2, p.z * 5.1 - 3) - 0.5) * 2;
            const prof = fr < pw
                ? Math.pow(fr / pw, 1.45)
                : Math.pow(1 - (fr - pw) / (1 - pw), 0.8);
            h += amp * prof;
            // superimposed smaller dunes riding on the backs of the big ones
            const ph2 = (u * 0.58 - v * 0.44 + wx * 220) / 29;
            const fr2 = ph2 - Math.floor(ph2);
            h += belt * 1.1 * (fr2 < 0.68 ? fr2 / 0.68 : 1 - (fr2 - 0.68) / 0.32);
            // sand hummocks / sheets the mesh can carry
            h += belt * (N.n3(p.x * 58 + 5, p.y * 58, p.z * 58 - 3) - 0.5) * 2.6;
            h += belt * (N.n3(p.x * 150 - 2, p.y * 150, p.z * 150 + 9) - 0.5) * 1.0;
            // ---- barchans on a hash grid: O(3x3) per cell --------------------
            const G = 300;
            const iu0 = Math.floor(u / G), iv0 = Math.floor(v / G);
            const nz = this.noise;
            for (let a = -1; a <= 1; a++) {
                const cu = iu0 + a;
                for (let b = -1; b <= 1; b++) {
                    const cv = iv0 + b;
                    if (nz._hash(cu * 7 + 1000, cv * 13 + 17) > 0.5) continue;
                    const S = 45 + 85 * nz._hash(cu * 3 + 5, cv * 5 + 900);
                    const A = (9 + 26 * nz._hash(cu * 11 + 3, cv * 2 + 71)) * belt;
                    const du = u - (cu + 0.2 + 0.6 * nz._hash(cu * 17 + 1, cv * 19 + 4)) * G;
                    const dv = v - (cv + 0.2 + 0.6 * nz._hash(cu * 23 + 6, cv * 29 + 8)) * G;
                    if (Math.abs(du) > 3.0 * S || Math.abs(dv) > 2.4 * S) continue;
                    const across = dv / (1.05 * S);
                    const sig = du < 0 ? 1.9 * S : 0.5 * S;
                    h += A * Math.exp(-(du * du) / (sig * sig) - across * across);
                    h += A * 0.45 * Math.exp(-Math.pow((Math.abs(dv) - 1.15 * S) / (0.45 * S), 2)
                                             - Math.pow((du - 0.35 * S) / (1.1 * S), 2));
                }
            }
        }
        // ---- rock outcrops / cliffs ---------------------------------------
        // Sparse, sharp rock bodies that break through the sand: sandstone
        // towers, dykes and small mesas 20-90 m tall. Built from thresholded
        // noise (pow(<0.75) => near-vertical flanks) so they read as cliffs
        // rather than hills, and they live in the HEIGHT FIELD, which means the
        // bike really runs into them instead of passing through a decoration.
        {
            const rock = N.fbm3(p.x * 17 + 3, p.y * 17, p.z * 17 - 8, 3);
            const rt = rock - 0.685;          // ~5% of the planet: sparse cliffs
            if (rt > 0) {
                const plateau = Math.min(1, rt * 7);          // flat-ish top
                h += Math.pow(rt, 0.72) * 145 * (0.55 + 0.45 * plateau);
                // rough rock detail on the formation itself
                h += (N.fbm3(p.x * 75 + 4, p.y * 75, p.z * 75 - 2, 2) - 0.5) * 7 * plateau;
                h += (N.fbm3(p.x * 190, p.y * 190 + 6, p.z * 190, 1) - 0.5) * 1.6 * plateau;
            }
        }
        // mountain cap
        const m = THREE.MathUtils.smoothstep(p.dot(this.axisMount), 0.5, 0.85);
        if (m > 0) {
            h += Math.pow(N.fbm3(p.x * 5 + 9, p.y * 5 - 3, p.z * 5 + 1, 4), 2.4) * 300 * m;
            h += Math.pow(N.fbm3(p.x * 13, p.y * 13, p.z * 13, 2), 3) * 60 * m;
        }
        // canyon along a great-circle arc
        {
            const dc = Math.acos(THREE.MathUtils.clamp(p.dot(this.axisCanyon), -1, 1));
            const ang = Math.abs(dc - this.canyonTheta);
            if (ang < 0.05) {
                const f = Math.exp(-Math.pow(ang / 0.022, 2));
                h -= 95 * f;
                // cap the cut depth: keep it MONOTONE. The old `2 + (2 - h)*0.2`
                // flipped sign on deep cuts, so the canyon floor became a +15 m
                // ridge — an invisible wall in the middle of the canyon that no
                // rider could see or climb.
                if (h < 2) h = 2 - (2 - h) * 0.42;
            }
        }
        // craters
        for (const b of [this.dirBowl, this.dirBowl2]) {
            const db = Math.acos(THREE.MathUtils.clamp(p.dot(b), -1, 1));
            if (db < 0.34) {
                const t = db / 0.34;
                const rim = Math.exp(-Math.pow((t - 0.8) / 0.14, 2)) * 16;
                const inn = t < 0.7 ? Math.pow(1 - t / 0.7, 2) * 42 : 0;
                h += rim - inn;
            }
        }
        // scattered sand and rock craters (see _makeFeatures)
        if (this.craters) {
            for (let ci = 0; ci < this.craters.length; ci++) {
                const c = this.craters[ci];
                const dot = p.x * c.d.x + p.y * c.d.y + p.z * c.d.z;
                if (dot <= c.cosA) continue;                 // cheap reject
                const t = Math.acos(THREE.MathUtils.clamp(dot, -1, 1)) / c.ang;
                if (t >= 1) continue;
                if (c.rock) {
                    // sharp rocky rim, steep bowl, debris roughness, rebound peak
                    const rim = Math.exp(-Math.pow((t - 0.78) / 0.13, 2)) * c.rim;
                    const bowl = t < 0.7 ? Math.pow(1 - (t / 0.7) * (t / 0.7), 0.85) * c.depth : 0;
                    const edge = Math.max(0, 1 - t * t);
                    const rough = (N.fbm3(p.x * 110 + c.seed, p.y * 110 - c.seed,
                                          p.z * 110 + 5, 2) - 0.5) * (4 + c.depth * 0.16) * edge;
                    const peak = c.peak ? c.peak * Math.exp(-(t / 0.16) * (t / 0.16)) : 0;
                    h += rim - bowl + rough + peak;
                } else {
                    // soft sand bowl with a low wind-rounded sand rim
                    const rim = Math.exp(-Math.pow((t - 0.82) / 0.17, 2)) * c.rim;
                    const bowl = t < 0.72 ? Math.pow(1 - (t / 0.72) * (t / 0.72), 1.4) * c.depth : 0;
                    const drift = (N.fbm3(p.x * 34 + c.seed, p.y * 34, p.z * 34 - 3, 2) - 0.5)
                        * 2.2 * Math.max(0, 1 - t * t);
                    h += rim - bowl + drift;
                }
            }
        }
        // salt flats: pressed flat, pale
        this._saltT = Math.acos(THREE.MathUtils.clamp(p.dot(this.dirSalt), -1, 1)) / 0.26;
        if (this._saltT < 1) {
            const f = 1 - this._saltT * this._saltT;
            h = h * (1 - f * 0.92) + 1.2 * f * 0.92;
        }
        // badlands: stepped mesa terraces. Terracing has to stay CONTINUOUS:
        // Math.round() on the height dropped a full 16 m wall wherever the
        // blend weight was non-zero (a cliff you cannot see coming). A soft
        // sawtooth keeps the plateaus but makes every riser a steep slope.
        const dbd = Math.acos(THREE.MathUtils.clamp(p.dot(this.dirBadland), -1, 1)) / 0.3;
        if (dbd < 1) {
            const f = 1 - dbd * dbd;
            const step = 14;
            const q = h / step, fl = Math.floor(q), fr = q - fl;
            const terr = (fl + THREE.MathUtils.smoothstep(fr, 0.45, 0.95)) * step;
            h = h * (1 - f * 0.7) + terr * f * 0.7;
        }
        // spawn pan
        const dsp = Math.acos(THREE.MathUtils.clamp(p.dot(this.spawnDir), -1, 1)) / 0.11;
        if (dsp < 1) {
            const f = 1 - dsp * dsp;
            h = h * (1 - f * 0.85) + 1.4 * f * 0.85;
        }
        // whoops rhythm section
        for (let i = 0; i < this.whoopsDirs.length; i++) {
            const dw = Math.acos(THREE.MathUtils.clamp(p.dot(this.whoopsDirs[i]), -1, 1)) / 0.008;
            if (dw < 1) h += 2.6 * Math.pow(Math.cos(dw * Math.PI * 0.5), 2);
        }
        // facing kickers
        for (const k of [this.kickerA, this.kickerB]) {
            const dk = Math.acos(THREE.MathUtils.clamp(p.dot(k), -1, 1)) / 0.011;
            if (dk < 1) h += 9 * Math.pow(1 - dk, 2);
        }
        return h;
    }

    _finalizeWorld() {
        // ---- stone inclusions ---------------------------------------------
        // Two populations, both scattered over the whole planet (not only next
        // to the landmarks): boulders that really deform the sand under them,
        // and small stones that just sit on the surface. A dune sea is never
        // clean sand, and the small stuff is what gives the ground scale.
        const nz = new Noise(4242);
        this.rockSpots = [];
        const addRock = (i, big) => {
            const dir = new THREE.Vector3(nz._hash(i, 21) * 2 - 1, nz._hash(i, 22) * 2 - 1,
                                          nz._hash(i, 23) * 2 - 1).normalize();
            const dsp = Math.acos(THREE.MathUtils.clamp(dir.dot(this.spawnDir), -1, 1));
            if (dsp < (big ? 0.06 : 0.025)) return;             // keep the spawn pan rideable
            const size = big ? 1.6 + Math.pow(nz._hash(i, 24), 2.2) * 21
                             : 0.12 + Math.pow(nz._hash(i, 24), 3) * 0.85;
            const r = this._rawRadius(dir);
            if (big) {
                // stamp a bump into the heights around the rock
                const f = this._faceOf(dir);
                const [fu, fv] = this._faceUV(dir, f);
                const cx = (fu * 0.5 + 0.5) * (this.N - 1), cy = (fv * 0.5 + 0.5) * (this.N - 1);
                const rad = size * 1.6 / (this.R * (Math.PI / 2) / this.N) * 0.5;
                const H = this.heights[f];
                const i0 = Math.max(0, Math.floor(cx - rad)), i1 = Math.min(this.N - 1, Math.ceil(cx + rad));
                const j0 = Math.max(0, Math.floor(cy - rad)), j1 = Math.min(this.N - 1, Math.ceil(cy + rad));
                for (let j = j0; j <= j1; j++) for (let ii = i0; ii <= i1; ii++) {
                    const dcell = this._cellDir(f, ii, j, this._tc);
                    const ang = Math.acos(THREE.MathUtils.clamp(dcell.dot(dir), -1, 1)) * this.R;
                    if (ang < size * 1.3) {
                        const w = Math.cos((ang / (size * 1.3)) * Math.PI * 0.5);
                        const k = j * this.N + ii;
                        H[k] = Math.max(H[k], r - this.R - 0.4 + size * 0.75 * Math.pow(w, 1.5));
                    }
                }
            }
            this.rockSpots.push({ dir: dir.clone(), r, size, big });
        };
        for (let i = 0; i < 420; i++) addRock(i, true);
        for (let i = 1000; i < 2100; i++) addRock(i, false);
        // global relief range for chunk bounding spheres
        let hMin = Infinity, hMax = -Infinity;
        for (const H of this.heights) {
            for (let k = 0; k < H.length; k++) {
                const h = H[k];
                if (h < hMin) hMin = h;
                if (h > hMax) hMax = h;
            }
        }
        this.hMin = isFinite(hMin) ? hMin : 0;
        this.hMax = isFinite(hMax) ? hMax : 0;
        this._buildRocks();
        // worm-bored caves (optional module: caves.js)
        if (typeof Caves !== 'undefined' && !this.caves) {
            this.caves = new Caves(this);
            this.caves.carveHeights(this);
            let cMin = Infinity, cMax = -Infinity;
            for (const H of this.heights) {
                for (let k = 0; k < H.length; k++) {
                    const h = H[k];
                    if (h < cMin) cMin = h;
                    if (h > cMax) cMax = h;
                }
            }
            this.hMin = isFinite(cMin) ? cMin : this.hMin;
            this.hMax = isFinite(cMax) ? cMax : this.hMax;
            this.caves.buildMeshes(this.scene);
        }
    }

    _buildRocks() {
        const N = this.noise;
        const parts = [];
        let totalV = 0;
        for (const s of this.rockSpots) {
            const g = new THREE.IcosahedronGeometry(s.size, s.big ? 1 : 0);
            const p = g.attributes.position;
            for (let i = 0; i < p.count; i++) {
                const f = 0.75 + N.n2(p.getX(i) * 2 + s.r, p.getZ(i) * 2 + s.size) * 0.5;
                p.setXYZ(i, p.getX(i) * f, p.getY(i) * f * 0.8, p.getZ(i) * f);
            }
            g.computeVertexNormals();
            parts.push({ g, s });
            totalV += p.count;
        }
        const pos = new Float32Array(totalV * 3), nor = new Float32Array(totalV * 3), col = new Float32Array(totalV * 3);
        const idx = new Uint32Array(parts.reduce((a, pt) => a + (pt.g.index ? pt.g.index.count : pt.g.attributes.position.count), 0));
        const m4 = new THREE.Matrix4(), nm3 = new THREE.Matrix3(), v = new THREE.Vector3();
        let vo = 0, io = 0;
        for (const { g, s } of parts) {
            const p = g.attributes.position, n = g.attributes.normal;
            const up = this._tv.copy(s.dir);
            const t1 = this._t1.set(0, 1, 0).cross(up).normalize();
            // right-handed basis (determinant +1): with (up x t1) the matrix was
            // a mirror, which flipped the triangle winding and every rock was
            // drawn inside-out
            m4.makeBasis(t1, up, this._t2.copy(t1).cross(up).normalize());
            m4.setPosition(t1.clone().multiplyScalar(0).addScaledVector(up, s.r + s.size * 0.1));
            nm3.getNormalMatrix(m4);
            // stone colour: darker basalt for the pebbles, dusty sandstone for
            // the boulders — a dune field always has both
            const shade = 0.7 + N._hash(s.r * 3, s.size * 5) * 0.5;
            const warm = s.big ? 1 : 0.82;
            for (let i = 0; i < p.count; i++) {
                v.fromBufferAttribute(p, i).applyMatrix4(m4);
                pos[vo * 3] = v.x; pos[vo * 3 + 1] = v.y; pos[vo * 3 + 2] = v.z;
                v.fromBufferAttribute(n, i).applyMatrix3(nm3).normalize();
                nor[vo * 3] = v.x; nor[vo * 3 + 1] = v.y; nor[vo * 3 + 2] = v.z;
                col[vo * 3] = 0.55 * shade * warm;
                col[vo * 3 + 1] = 0.47 * shade * warm;
                col[vo * 3 + 2] = 0.42 * shade * warm;
                vo++;
            }
            if (g.index) {
                const gi = g.index.array;
                for (let i = 0; i < gi.length; i++) idx[io + i] = gi[i] + (vo - p.count);
                io += gi.length;
            } else {
                for (let i = 0; i < p.count; i++) idx[io + i] = (vo - p.count) + i;
                io += p.count;
            }
            g.dispose();
        }
        const merged = new THREE.BufferGeometry();
        merged.setAttribute('position', new THREE.BufferAttribute(pos, 3));
        merged.setAttribute('normal', new THREE.BufferAttribute(nor, 3));
        merged.setAttribute('color', new THREE.BufferAttribute(col, 3));
        merged.setIndex(new THREE.BufferAttribute(idx, 1));
        this.rockMaterial.vertexColors = true;
        this.scene.add(new THREE.Mesh(merged, this.rockMaterial));
    }

    generateSync() {
        this._makeFeatures();
        for (let f = 0; f < 6; f++) {
            for (let j = 0; j < this.N; j++) {
                for (let i = 0; i < this.N; i++) {
                    this._cellDir(f, i, j, this._tc);
                    this.heights[f][j * this.N + i] = this._cellHeight(this._tc);
                }
            }
        }
        this._finalizeWorld();
    }

    generate(onDone, onProgress) {
        this._makeFeatures();
        let f = 0, j = 0;
        const total = 6 * this.N;
        const step = () => {
            const t0 = performance.now();
            while (f < 6 && performance.now() - t0 < 28) {
                const face = f;
                while (j < this.N && performance.now() - t0 < 28) {
                    for (let i = 0; i < this.N; i++) {
                        this._cellDir(face, i, j, this._tc);
                        this.heights[face][j * this.N + i] = this._cellHeight(this._tc);
                    }
                    j++;
                }
                if (j >= this.N) { f++; j = 0; }
            }
            if (onProgress) onProgress((f * this.N + j) / total);
            if (f < 6) setTimeout(step, 0);
            else { this._finalizeWorld(); if (onDone) onDone(); }
        };
        setTimeout(step, 0);
    }

    // ---------- rendering ----------
    _makeMaterial() {
        const c = document.createElement('canvas');
        c.width = c.height = 64;
        const ctx = c.getContext('2d');
        const img = ctx.createImageData(64, 64);
        const nz = new Noise(1234);
        for (let p = 0; p < 64 * 64; p++) {
            const x = p % 64, y = (p / 64) | 0;
            // wind streaks: noise stretched along one axis, plus grain
            const streak = nz.n2(x * 0.5, y * 0.07) * 26;
            const grain = nz.n2(x * 1.9 + 11, y * 1.9 + 7) * 26;
            const speck = nz.n2(x * 4.3, y * 4.3) > 0.82 ? -22 : 0;
            const v = 196 + streak + grain + speck;
            img.data[p * 4] = v; img.data[p * 4 + 1] = v * 0.9;
            img.data[p * 4 + 2] = v * 0.72; img.data[p * 4 + 3] = 255;
        }
        ctx.putImageData(img, 0, 0);
        const tex = new THREE.CanvasTexture(c);
        tex.magFilter = tex.minFilter = THREE.NearestFilter;
        tex.wrapS = tex.wrapT = THREE.RepeatWrapping;
        const mat = new THREE.MeshLambertMaterial({ map: tex, vertexColors: true });
        this._ps1ify(mat);
        return mat;
    }

    _makeRockMaterial() {
        const mat = new THREE.MeshLambertMaterial({ color: 0x8a7568 });
        this._ps1ify(mat);
        return mat;
    }

    _ps1ify(mat) {
        mat.onBeforeCompile = (sh) => {
            sh.uniforms.uRipWind = { value: this.duneWind ? this.duneWind.clone() : new THREE.Vector3(1, 0, 0) };
            sh.vertexShader = sh.vertexShader.replace('void main() {',
                'uniform vec2 uSnapRes;\n varying vec3 vWPos;\n void main() {'
            ).replace('#include <project_vertex>',
                `#include <project_vertex>
                 {
                     // PS1 vertex snapping must happen in SCREEN pixels: snap
                     // NDC after the perspective divide, not clip xy (which is
                     // scaled by w and collapsed grazing triangles after a
                     // window resize, leaving holes in the terrain).
                     if (abs(gl_Position.w) > 1e-5) {
                         vec2 grid = 0.5 * uSnapRes / ` + Math.max(0.001, CFG.SNAP).toFixed(6) + `;
                         vec2 ndc = gl_Position.xy / gl_Position.w;
                         ndc = floor(ndc * grid + 0.5) / grid;
                         gl_Position.xy = ndc * gl_Position.w;
                     }
                 }`
            ).replace('#include <worldpos_vertex>',
                '#include <worldpos_vertex>\n                 vWPos = (modelMatrix * vec4(transformed, 1.0)).xyz;'
            );
            // ---- sand ripple shading ------------------------------------
            // Ripples are 10-40 cm features: no vertex grid can carry them, so
            // they are added as a normal perturbation in the fragment shader.
            // Two octaves of ridges perpendicular to the prevailing wind, faded
            // out with distance so they never alias at the horizon.
            sh.fragmentShader = sh.fragmentShader.replace('void main() {',
                'varying vec3 vWPos;\n uniform vec3 uRipWind;\n void main() {'
            ).replace('#include <normal_fragment_begin>',
                `#include <normal_fragment_begin>
                 {
                     vec3 wn = normalize(vWPos);
                     vec3 wd = uRipWind - wn * dot(uRipWind, wn);
                     float wl = length(wd);
                     if (wl > 0.001) {
                         wd /= wl;
                         vec3 ridge = cross(wn, wd);
                         float arc = dot(wn, uRipWind) * 2600.0;   // metres along the wind
                         float fade = 1.0 - smoothstep(45.0, 300.0, length(vViewPosition));
                         // three wind-aligned ripple trains: 4.6 m / 1.9 m / 0.8 m,
                         // each phase-modulated by the coarser one so the crests
                         // are not laser-straight
                         float a1 = cos(arc * 1.36 + sin(arc * 0.23) * 1.8);
                         float a2 = cos(arc * 3.30 + a1 * 0.55 + 1.3);
                         float a3 = cos(arc * 7.90 + a2 * 0.45);
                         float a4 = cos(arc * 17.0 + a3 * 0.50);
                         // crest height breaks up along the ridge line
                         float br = 0.62 + 0.38 * sin(arc * 0.31 + dot(vWPos, vec3(0.31, 0.17, 0.23)) * 0.6);
                         float amp = (a1 * 0.42 + a2 * 0.20 + a3 * 0.09 + a4 * 0.04) * br;
                         // irregular hummock-scale relief (3-9 m) + fine grain,
                         // so up close the sand is rough in every direction and
                         // not a single set of stripes
                         float h1 = sin(vWPos.x * 1.31 + vWPos.y * 0.7) * sin(vWPos.z * 1.17 + vWPos.x * 0.5);
                         float h2 = sin(vWPos.x * 2.53 - vWPos.z * 2.11) * sin(vWPos.y * 1.9 + vWPos.z * 0.8);
                         float grain = sin(vWPos.x * 6.1 + vWPos.z * 4.7) * sin(vWPos.y * 5.3 + vWPos.x * 3.1);
                         normal = normalize(normal - wd * fade * amp
                                            - ridge * fade * a3 * 0.06
                                            - wd * fade * (h1 * 0.20 + h2 * 0.10 + grain * 0.05)
                                            - ridge * fade * grain * 0.05);
                     }
                 }`
            );
            sh.uniforms.uSnapRes = { value: this._snapRes };
            mat.userData.shader = sh;
        };
    }

    setSnapRes(w, h) {
        // shared Vector2: uniforms compiled later read it too, and earlier
        // shader instances already point at the same object
        this._snapRes.set(w, h);
    }

    // tiers: [columns per chunk side, radial voxel size]
    _tiers = [
        { cols: 48, vs: 0.25 },   // near: fine blocks around the bike
        { cols: 24, vs: 1.0 },    // mid ring
    ];
    _tierDist = [170, 800];

    _chunkKey(f, ci, cj) { return f + ':' + ci + ':' + cj; }

    _makeChunkMesh(chunk, tier) {
        const cols = this._tiers[tier].cols, vs = this._tiers[tier].vs;
        const maxQ = cols * cols * 5;   // tops + worst-case walls, never truncate
        const g = new THREE.BufferGeometry();
        const vc = maxQ * 6;   // non-indexed: 6 verts per quad
        g.setAttribute('position', new THREE.BufferAttribute(new Float32Array(vc * 3), 3));
        g.setAttribute('normal', new THREE.BufferAttribute(new Float32Array(vc * 3), 3));
        g.setAttribute('color', new THREE.BufferAttribute(new Float32Array(vc * 3), 3));
        g.setAttribute('uv', new THREE.BufferAttribute(new Float32Array(vc * 2), 2));
        g.userData = { chunkKey: chunk.key, tier, cols, vs, maxQ };
        const cd = chunk.centerDir;
        // sphere must cover the CHUNK's own extent AND its relief: peaks on
        // the mountain rise well above R+40, and a too-low sphere let the
        // frustum cull a whole chunk while its summit was still on screen
        const chunkArc = (this.CCELLS / this.N) * (Math.PI / 2) * this.R;
        const hMid = (this.hMin + this.hMax) * 0.5;
        const halfDiag = chunkArc * 0.72;
        const radius = Math.hypot(halfDiag, (this.hMax - this.hMin) * 0.5) + 80;
        g.boundingSphere = new THREE.Sphere(cd.clone().multiplyScalar(this.R + hMid), radius);
        return new THREE.Mesh(g, this.material);
    }

    // fill a chunk mesh: radial voxel columns on the face-uv grid.
    // Pure scalar math in the hot loop (no THREE vector ops).
    _fillChunkMesh(mesh) {
        const g = mesh.geometry, u = g.userData;
        const cols = u.cols, vs = u.vs, maxQ = u.maxQ;
        const chunk = this.chunks.get(u.chunkKey);
        const f = chunk.f, NC = this.N / this.CCELLS;
        const u0 = chunk.ci / NC * 2 - 1, v0 = chunk.cj / NC * 2 - 1;
        const stU = ((2 / NC) / cols), stV = stU;
        const F = this.faces[f];
        const ax = F.a.x, ay = F.a.y, az = F.a.z;
        const ux = F.u.x, uy = F.u.y, uz = F.u.z;
        const vx = F.v.x, vy = F.v.y, vz = F.v.z;
        const pos = g.attributes.position.array, nor = g.attributes.normal.array;
        const col = g.attributes.color.array, uv = g.attributes.uv.array;
        // halo is TWO extra corners per side: the outermost corner of the mesh
        // must still have a neighbour on both sides, otherwise its normal is
        // one-sided and every chunk edge shows up as a hard lighting seam.
        // Index i maps to grid coordinate (i - 1), so corners 0..cols are the
        // chunk's own and 0/cols+2 are the halo.
        const W = cols + 3;
        let dX = u.dX, dY = u.dY, dZ = u.dZ;
        if (!dX) {
            dX = u.dX = new Float32Array(W * W);
            dY = u.dY = new Float32Array(W * W);
            dZ = u.dZ = new Float32Array(W * W);
            for (let j = 0; j < W; j++) {
                // corners sit EXACTLY on the chunk bounds u0 .. u0+2/NC for
                // every tier: the old half-cell offset shifted coarse and fine
                // meshes against each other, leaving slivers where the LOD
                // changed from near to mid resolution
                const fv = v0 + (j - 1) * stV;
                const bx = ax + vx * fv, by = ay + vy * fv, bz = az + vz * fv;
                for (let i = 0; i < W; i++) {
                    const fu = u0 + (i - 1) * stU;
                    let px = bx + ux * fu, py = by + uy * fu, pz = bz + uz * fu;
                    const il = 1 / Math.sqrt(px * px + py * py + pz * pz);
                    const k = j * W + i;
                    dX[k] = px * il; dY[k] = py * il; dZ[k] = pz * il;
                }
            }
        }
        // --- continuous surface -------------------------------------------
        // Corner radii, NOT one flat plate per column: every grid corner is
        // shared by the 4 cells around it, so the mesh is a continuous
        // heightfield that matches the field the bike physics samples. The old
        // per-column plates (radius rounded to the voxel size) turned gentle
        // dunes into terraces, and the riser walls between them were the dark
        // "stripes" that covered the whole planet.
        const rad = new Float32Array(W * W);
        for (let k = 0; k < W * W; k++) {
            rad[k] = this._rawRadiusDir(dX[k], dY[k], dZ[k]);
        }
        const cPos = new Float32Array(W * W * 3);
        for (let k = 0; k < W * W; k++) {
            const r = rad[k];
            cPos[k * 3] = dX[k] * r; cPos[k * 3 + 1] = dY[k] * r; cPos[k * 3 + 2] = dZ[k] * r;
        }
        // smooth corner normals from central differences (Gouraud-lit dunes;
        // with radial normals every slope was lit identically = flat looking)
        const cNor = new Float32Array(W * W * 3);
        for (let j = 0; j < W; j++) {
            const j0 = j > 0 ? j - 1 : j, j1 = j < W - 1 ? j + 1 : j;
            for (let i = 0; i < W; i++) {
                const i0 = i > 0 ? i - 1 : i, i1 = i < W - 1 ? i + 1 : i;
                const k = j * W + i;
                const a0 = (j * W + i0) * 3, a1 = (j * W + i1) * 3;
                const b0 = (j0 * W + i) * 3, b1 = (j1 * W + i) * 3;
                const tux = cPos[a1] - cPos[a0], tuy = cPos[a1 + 1] - cPos[a0 + 1], tuz = cPos[a1 + 2] - cPos[a0 + 2];
                const tvx = cPos[b1] - cPos[b0], tvy = cPos[b1 + 1] - cPos[b0 + 1], tvz = cPos[b1 + 2] - cPos[b0 + 2];
                let nx = tuy * tvz - tuz * tvy, ny = tuz * tvx - tux * tvz, nz = tux * tvy - tuy * tvx;
                const nl = Math.sqrt(nx * nx + ny * ny + nz * nz) || 1;
                nx /= nl; ny /= nl; nz /= nl;
                if (nx * dX[k] + ny * dY[k] + nz * dZ[k] < 0) { nx = -nx; ny = -ny; nz = -nz; }
                cNor[k * 3] = nx; cNor[k * 3 + 1] = ny; cNor[k * 3 + 2] = nz;
            }
        }
        const N2 = this.noise;
        const saltCos = Math.cos(0.26);                        // threshold
        const saltX = this.dirSalt.x, saltY = this.dirSalt.y, saltZ = this.dirSalt.z;
        const bdX = this.dirBadland.x, bdY = this.dirBadland.y, bdZ = this.dirBadland.z;
        const texScale = 1 / 8;                                // sand grain repeat
        const cellArc = stU * this.R;
        let vOut = 0;                                          // vertex counter
        // 2 triangles per cell: A B C / C B D (order picked so the face
        // points away from the planet center)
        const put = (k, cr, cg, cb) => {
            const o = vOut * 3, ou = vOut * 2;
            pos[o] = cPos[k * 3]; pos[o + 1] = cPos[k * 3 + 1]; pos[o + 2] = cPos[k * 3 + 2];
            nor[o] = cNor[k * 3]; nor[o + 1] = cNor[k * 3 + 1]; nor[o + 2] = cNor[k * 3 + 2];
            col[o] = cr; col[o + 1] = cg; col[o + 2] = cb;
            uv[ou] = (k % W) * cellArc * texScale; uv[ou + 1] = ((k / W) | 0) * cellArc * texScale;
            vOut++;
        };
        const tri = [0, 0, 0, 0, 0, 0];
        for (let j = 0; j < cols; j++) {
            for (let i = 0; i < cols; i++) {
                const cI = (j + 1) * W + (i + 1);
                const kA = cI, kB = cI + 1, kC = cI + W, kD = cI + W + 1;
                const hR = (rad[kA] + rad[kB] + rad[kC] + rad[kD]) * 0.25 - this.R;
                const sl = Math.max(Math.abs(rad[cI + 1] - rad[cI - 1]),
                                    Math.abs(rad[cI + W] - rad[cI - W])) / (2 * stU * this.R);
                const rocky = Math.min(1, Math.max(0, sl * 1.5 - 0.3 + Math.max(0, hR - 130) * 0.004));
                const jit = 0.9 + N2._hash(i * 3 + chunk.ci * 7, j * 5 + chunk.cj * 11) * 0.18;
                const dsX = dX[cI], dsY = dY[cI], dsZ = dZ[cI];
                // broad sand-age patches + darker troughs: without this the
                // whole desert is one flat orange and reads like a plane
                const tint = N2.n3(dsX * 6.5 + 2, dsY * 6.5, dsZ * 6.5 - 1);
                const trough = Math.min(0.16, Math.max(0, -hR) * 0.004);
                const shade = Math.min(1.1, Math.max(0.42, 0.74 + hR * 0.0022))
                    * jit * (0.88 + tint * 0.24) * (1 - trough);
                let cr = (0.93 - rocky * 0.35) * shade, cg = (0.74 - rocky * 0.24) * shade, cb = 0.47 * shade;
                // spice deposits: saturated orange-red crust on the sand
                if (this.spiceF) {
                    const sp = this.spiceAt(this._spDir ? this._spDir.set(dsX, dsY, dsZ) : (this._spDir = new THREE.Vector3()).set(dsX, dsY, dsZ));
                    if (sp > 0.02) {
                        const spk = Math.min(1, sp);
                        cr = cr * (1 - spk) + 0.92 * spk;
                        cg = cg * (1 - spk) + 0.42 * spk;
                        cb = cb * (1 - spk) + 0.12 * spk;
                    }
                }
                if (dsX * saltX + dsY * saltY + dsZ * saltZ > saltCos) {
                    cr = 0.95 * shade; cg = 0.92 * shade; cb = 0.85 * shade;
                } else if (dsX * bdX + dsY * bdY + dsZ * bdZ > 0.955) {
                    const band = Math.floor(hR / 16) % 2;
                    cr = (band ? 0.62 : 0.78) * shade;
                    cg = (band ? 0.4 : 0.52) * shade;
                    cb = (band ? 0.3 : 0.38) * shade;
                }
                // worm trail: freshly ploughed sand is darker and cooler than
                // the untouched dune, so its route stays readable from afar
                if (this.trailF) {
                    const tdS = this._trDir ? this._trDir.set(dsX, dsY, dsZ)
                                            : (this._trDir = new THREE.Vector3()).set(dsX, dsY, dsZ);
                    const tf = this.trailAt(tdS);
                    if (tf > 0.02) {
                        const tk = Math.min(1, tf) * 0.72;
                        cr = cr * (1 - tk) + 0.50 * shade * tk;
                        cg = cg * (1 - tk) + 0.38 * shade * tk;
                        cb = cb * (1 - tk) + 0.27 * shade * tk;
                    }
                }
                // winding from the corner cross product vs the outward radius
                const e1x = cPos[kB * 3] - cPos[kA * 3], e1y = cPos[kB * 3 + 1] - cPos[kA * 3 + 1],
                      e1z = cPos[kB * 3 + 2] - cPos[kA * 3 + 2];
                const e2x = cPos[kC * 3] - cPos[kA * 3], e2y = cPos[kC * 3 + 1] - cPos[kA * 3 + 1],
                      e2z = cPos[kC * 3 + 2] - cPos[kA * 3 + 2];
                const fx = e1y * e2z - e1z * e2y, fy = e1z * e2x - e1x * e2z, fz = e1x * e2y - e1y * e2x;
                if (fx * dsX + fy * dsY + fz * dsZ < 0) {
                    tri[0] = kA; tri[1] = kC; tri[2] = kB; tri[3] = kC; tri[4] = kD; tri[5] = kB;
                } else {
                    tri[0] = kA; tri[1] = kB; tri[2] = kC; tri[3] = kC; tri[4] = kB; tri[5] = kD;
                }
                if (vOut + 6 > maxQ * 6) break;
                for (let t = 0; t < 6; t++) put(tri[t], cr, cg, cb);
            }
        }
        // ---- skirts ------------------------------------------------------
        // Where a fine chunk meets a coarser one the coarse edge is a straight
        // chord over the fine polyline -> hairline T-junction cracks. A short
        // vertical skirt along every chunk border fills them: through a crack
        // you see the skirt, not the sky.
        const skirtDepth = 4.0;
        const emitSkirt = (k0, k1) => {
            if (vOut + 6 > maxQ * 6) return;
            const ax = cPos[k0 * 3], ay = cPos[k0 * 3 + 1], az = cPos[k0 * 3 + 2];
            const bx = cPos[k1 * 3], by = cPos[k1 * 3 + 1], bz = cPos[k1 * 3 + 2];
            const ra = rad[k0], rb = rad[k1];
            const sa = (ra - skirtDepth) / ra, sb = (rb - skirtDepth) / rb;
            const P = [ax, ay, az, bx, by, bz, bx * sb, by * sb, bz * sb, ax * sa, ay * sa, az * sa];
            const e1x = P[3] - P[0], e1y = P[4] - P[1], e1z = P[5] - P[2];
            const e2x = P[6] - P[0], e2y = P[7] - P[1], e2z = P[8] - P[2];
            let nx = e1y * e2z - e1z * e2y, ny = e1z * e2x - e1x * e2z, nz = e1x * e2y - e1y * e2x;
            const nl = Math.hypot(nx, ny, nz) || 1;
            nx /= nl; ny /= nl; nz /= nl;
            const mx = (P[0] + P[3] + P[6] + P[9]) * 0.25,
                  my = (P[1] + P[4] + P[7] + P[10]) * 0.25,
                  mz = (P[2] + P[5] + P[8] + P[11]) * 0.25;
            const flip = nx * mx + ny * my + nz * mz < 0;
            if (flip) { nx = -nx; ny = -ny; nz = -nz; }
            const ord = flip ? [0, 2, 1, 2, 3, 1] : [0, 1, 2, 2, 1, 3];
            for (let t = 0; t < 6; t++) {
                const sk = ord[t];
                const o = vOut * 3, ou = vOut * 2;
                pos[o] = P[sk * 3]; pos[o + 1] = P[sk * 3 + 1]; pos[o + 2] = P[sk * 3 + 2];
                nor[o] = nx; nor[o + 1] = ny; nor[o + 2] = nz;
                col[o] = 0.60; col[o + 1] = 0.44; col[o + 2] = 0.28;
                uv[ou] = 0; uv[ou + 1] = 0;
                vOut++;
            }
        };
        {
            const b0 = 1, b1 = cols + 1;
            for (let k = 0; k < cols; k++) {
                emitSkirt(b0 * W + (k + 1), b0 * W + (k + 2));
                emitSkirt(b1 * W + (k + 1), b1 * W + (k + 2));
                emitSkirt((k + 1) * W + b0, (k + 2) * W + b0);
                emitSkirt((k + 1) * W + b1, (k + 2) * W + b1);
            }
        }
        const q = vOut / 6;
        // non-indexed geometry: every quad is 6 vertices, so the draw range
        // must count q*6 verts (q*3 silently dropped half of the mesh, which
        // is what made the terrain look like flat stripes with gaps).
        g.setDrawRange(0, q * 6);
        g.attributes.position.needsUpdate = true;
        g.attributes.normal.needsUpdate = true;
        g.attributes.color.needsUpdate = true;
        g.attributes.uv.needsUpdate = true;
    }

    // ---------- chunk streaming ----------
    _tierFor(arc) {
        for (let t = 0; t < this._tierDist.length; t++) {
            if (arc < this._tierDist[t]) return t;
        }
        return -1;
    }

    _ensureChunk(f, ci, cj, bd) {
        const key = this._chunkKey(f, ci, cj);
        let chunk = this.chunks.get(key);
        if (!chunk) {
            const cd = this._cellDir(f, (ci + 0.5) * this.CCELLS, (cj + 0.5) * this.CCELLS, new THREE.Vector3());
            chunk = { key, f, ci, cj, centerDir: cd, tier: -2, mesh: null, dirty: false, age: Math.random() * 0.3 };
            this.chunks.set(key, chunk);
        }
        const arc = Math.acos(THREE.MathUtils.clamp(bd.dot(chunk.centerDir), -1, 1)) * this.R;
        const tier = this._tierFor(arc);
        if (tier !== chunk.tier) {
            if (chunk.mesh) { this.scene.remove(chunk.mesh); chunk.mesh.geometry.dispose(); chunk.mesh = null; }
            chunk.tier = tier;
            if (tier >= 0) {
                this.buildQueue.push({ chunk, tier });
                this.buildQueue.sort((a, b2) => a.tier - b2.tier);   // near first
            }
        }
    }

    update(pos, dt, wind, windStrength) {
        this.frame++;
        // ground track: stream by the surface point under the bike,
        // so terrain stays while airborne
        const bd = this._bd.copy(pos).normalize();
        const NC = this.N / this.CCELLS;
        // The streaming set only changes when the rider crosses into another
        // chunk cell. Re-scanning ~286 chunks every frame cost ~0.25 ms even
        // when nothing changed, so skip it while the cell key is the same.
        const bf = this._faceOf(bd);
        const [bufU, bufV] = this._faceUV(bd, bf);
        const bci = Math.min(NC - 1, Math.max(0, Math.floor((bufU * 0.5 + 0.5) * NC)));
        const bcj = Math.min(NC - 1, Math.max(0, Math.floor((bufV * 0.5 + 0.5) * NC)));
        const streamKey = bf + ':' + bci + ':' + bcj;
        this._streamAge = (this._streamAge || 0) + dt;
        if (streamKey !== this._streamKey || this._streamAge > 0.5) {
            this._streamKey = streamKey;
            this._streamAge = 0;
            const reach = 7;    // chunks each direction (~900 m of arc)
            for (let f = 0; f < 6; f++) {
                if (Math.abs(bd.dot(this.faces[f].a)) < 0.1) continue;
                const uvf = this._faceUV(bd, f);
                const ccx = Math.floor((uvf[0] * 0.5 + 0.5) * NC), ccy = Math.floor((uvf[1] * 0.5 + 0.5) * NC);
                for (let cj = Math.max(0, ccy - reach); cj <= Math.min(NC - 1, ccy + reach); cj++) {
                    for (let ci = Math.max(0, ccx - reach); ci <= Math.min(NC - 1, ccx + reach); ci++) {
                        this._ensureChunk(f, ci, cj, bd);
                    }
                }
            }
            for (const [key, chunk] of this.chunks) {
                const arc = Math.acos(THREE.MathUtils.clamp(bd.dot(chunk.centerDir), -1, 1)) * this.R;
                if (arc > 900) {
                    if (chunk.mesh) { this.scene.remove(chunk.mesh); chunk.mesh.geometry.dispose(); }
                    this.chunks.delete(key);
                }
            }
        }
        for (let made = 0; made < 2 && this.buildQueue.length; made++) {
            const job = this.buildQueue.shift();
            if (job.chunk.tier !== job.tier || !this.chunks.has(job.chunk.key)) continue;
            job.chunk.mesh = this._makeChunkMesh(job.chunk, job.tier);
            this._fillChunkMesh(job.chunk.mesh);
            this.scene.add(job.chunk.mesh);
        }
        // Refresh dirty chunks with a small time budget instead of always
        // refilling 4 chunks per frame (four full 48x48 meshes could spike
        // the frame when the bike/worm deform the sand continuously).
        let refreshed = 0;
        const tStart = performance.now();
        for (const chunk of this.chunks.values()) {
            if (!chunk.dirty || !chunk.mesh || refreshed >= 3) continue;
            if (refreshed > 0 && performance.now() - tStart > 1.8) break;
            chunk.age += dt;
            if (chunk.age < 0.06) continue;
            chunk.age = 0;
            this._fillChunkMesh(chunk.mesh);
            chunk.dirty = false;
            refreshed++;
        }
        this._maintain(bd, dt, wind, windStrength);
    }

    // sand maintenance near the bike (deterministic: only real changes)
    _maintain(bd, dt, wind, windStrength) {
        const NC = this.N / this.CCELLS;
        this.maintAge += dt;
        if (this.maintAge < 0.25) return;
        const work = Math.min(this.maintAge, 0.4);
        this.maintAge = 0;
        const bf = this._faceOf(bd);
        const uvf = this._faceUV(bd, bf);
        const bcx = (uvf[0] * 0.5 + 0.5) * (this.N - 1), bcy = (uvf[1] * 0.5 + 0.5) * (this.N - 1);
        const W = 10;   // cells (~40 m)
        const i0 = Math.max(0, Math.floor(bcx) - W), i1 = Math.min(this.N - 1, Math.ceil(bcx) + W);
        const j0 = Math.max(0, Math.floor(bcy) - W), j1 = Math.min(this.N - 1, Math.ceil(bcy) + W);
        const H = this.heights[bf], D = this.delta[bf];
        let changed = false;
        const decay = Math.exp(-CFG.RELAX_RATE * work);
        for (let j = j0; j <= j1; j++) {
            for (let i = i0; i <= i1; i++) {
                const k = j * this.N + i;
                const d0 = D[k];
                if (d0 === 0) continue;
                const nv = d0 * decay;
                if (Math.abs(nv) < 5e-4) D[k] = 0;
                else if (Math.abs(nv - d0) > 5e-4) { D[k] = nv; changed = true; }
            }
        }
        if (windStrength > 0.4) {
            const gu = this._gu.copy(this.faces[bf].u);
            const gv = this._gv.copy(this.faces[bf].v);
            const wx = wind.x * gu.x + wind.y * gu.y + wind.z * gu.z;
            const wy = wind.x * gv.x + wind.y * gv.y + wind.z * gv.z;
            const wl2 = Math.hypot(wx, wy) || 1;
            const ux = wx / wl2, uz = wy / wl2;
            const st = CFG.WIND_TRANSPORT * windStrength * work;
            for (let j = j0 + 1; j < j1; j += 2) {
                for (let i = i0 + 1; i < i1; i += 2) {
                    const k = j * this.N + i;
                    const hi = Math.min(this.N - 1, i + Math.round(ux * 2));
                    const hj = Math.min(this.N - 1, j + Math.round(uz * 2));
                    const di = Math.max(0, i - Math.round(ux * 2));
                    const dj = Math.max(0, j - Math.round(uz * 2));
                    const slope = (H[hj * this.N + hi] - H[dj * this.N + di]) * 0.5;
                    let dd = -slope * st;
                    if ((dd > 0 && D[k] > 0) || (dd < 0 && D[k] < 0)) dd *= 0.35;
                    const nv = THREE.MathUtils.clamp(D[k] + dd, -CFG.WIND_MAX, CFG.WIND_MAX);
                    if (Math.abs(nv - D[k]) > 5e-4) { D[k] = nv; changed = true; }
                }
            }
        }
        if (changed) {
            const c0x = Math.max(0, Math.floor(i0 / this.CCELLS));
            const c1x = Math.min(NC - 1, Math.ceil(i1 / this.CCELLS));
            const c0y = Math.max(0, Math.floor(j0 / this.CCELLS));
            const c1y = Math.min(NC - 1, Math.ceil(j1 / this.CCELLS));
            for (let cj2 = c0y; cj2 <= c1y; cj2++) {
                for (let ci2 = c0x; ci2 <= c1x; ci2++) {
                    const ch = this.chunks.get(this._chunkKey(bf, ci2, cj2));
                    if (ch) ch.dirty = true;
                }
            }
        }
    }

    // ---------- sand deformation ----------
    carveXYZ(x, y, z, depthMul = 1) {
        const bd = this._cv.set(x, y, z).normalize();
        const f = this._faceOf(bd);
        const uvf = this._faceUV(bd, f);
        const NC = this.N / this.CCELLS;
        const cx = Math.floor((uvf[0] * 0.5 + 0.5) * NC), cy = Math.floor((uvf[1] * 0.5 + 0.5) * NC);
        const cells = Math.max(1, Math.round(CFG.CARVE_R / (this.R * (Math.PI / 2) / this.N)));
        const gx = (uvf[0] * 0.5 + 0.5) * (this.N - 1), gy = (uvf[1] * 0.5 + 0.5) * (this.N - 1);
        const D = this.delta[f];
        const depth = CFG.CARVE_DEPTH * depthMul;
        for (let j = Math.max(0, Math.floor(gy) - cells); j <= Math.min(this.N - 1, Math.ceil(gy) + cells); j++) {
            for (let i = Math.max(0, Math.floor(gx) - cells); i <= Math.min(this.N - 1, Math.ceil(gx) + cells); i++) {
                const dcell = this._cellDir(f, i, j, this._tc);
                const ang = Math.acos(THREE.MathUtils.clamp(dcell.dot(bd), -1, 1)) * this.R;
                if (ang > CFG.CARVE_R * 1.9) continue;
                let w;
                if (ang < CFG.CARVE_R) w = Math.cos((ang / CFG.CARVE_R) * Math.PI * 0.5);
                else w = -0.3 * Math.cos(((ang - CFG.CARVE_R) / CFG.CARVE_R) * Math.PI * 0.5);
                const k = j * this.N + i;
                const target = D[k] - depth * w;
                D[k] = w > 0 ? Math.max(target, -CFG.TRACK_MAX)
                             : Math.min(target, CFG.TRACK_MAX * 0.7);
            }
        }
        const ch = this.chunks.get(this._chunkKey(f, cx, cy));
        if (ch) ch.dirty = true;
    }

    // Deform the sand height field around a direction.
    //   fn(ox, oy, oz, ang) -> dh (metres)      (ox..oz = tangent offset, metres)
    // Returns the number of cells changed. Marks the touched chunks dirty so
    // the meshes rebuild (the worm terraforms the planet live this way).
    deformSand(centerDir, radiusM, fn) {
        const f = this._faceOf(centerDir);
        const [fu, fv] = this._faceUV(centerDir, f);
        const H = this.heights[f];
        const cellArc = (this.R * Math.PI / 2) / (this.N - 1);
        const cx = (fu * 0.5 + 0.5) * (this.N - 1), cy = (fv * 0.5 + 0.5) * (this.N - 1);
        const cells = Math.ceil(radiusM / cellArc) + 1;
        const i0 = Math.max(0, Math.floor(cx - cells)), i1 = Math.min(this.N - 1, Math.ceil(cx + cells));
        const j0 = Math.max(0, Math.floor(cy - cells)), j1 = Math.min(this.N - 1, Math.ceil(cy + cells));
        const R = this.R;
        let changed = 0;
        for (let j = j0; j <= j1; j++) {
            for (let i = i0; i <= i1; i++) {
                const dcell = this._cellDir(f, i, j, this._tc);
                const dot = THREE.MathUtils.clamp(dcell.dot(centerDir), -1, 1);
                const ang = Math.acos(dot) * R;
                if (ang > radiusM) continue;
                const ox = (dcell.x - centerDir.x) * R;
                const oy = (dcell.y - centerDir.y) * R;
                const oz = (dcell.z - centerDir.z) * R;
                const dh = fn(ox, oy, oz, ang);
                if (dh === 0) continue;
                const k = j * this.N + i;
                H[k] = Math.min(420, Math.max(-90, H[k] + dh));
                changed++;
            }
        }
        if (changed) {
            const NC = this.N / this.CCELLS;
            const ca = Math.max(0, Math.floor(i0 / this.CCELLS)), cb = Math.min(NC - 1, Math.floor(i1 / this.CCELLS));
            const da = Math.max(0, Math.floor(j0 / this.CCELLS)), db = Math.min(NC - 1, Math.floor(j1 / this.CCELLS));
            for (let cj = da; cj <= db; cj++) {
                for (let ci = ca; ci <= cb; ci++) {
                    const ch = this.chunks.get(this._chunkKey(f, ci, cj));
                    if (ch) ch.dirty = true;
                }
            }
        }
        return changed;
    }

    spawnPoint(out) {
        const r = this._rawRadius(this.spawnDir) + CFG.WHEEL_R + CFG.SUS_REST + 0.4;
        return out.copy(this.spawnDir).multiplyScalar(r);
    }
}
