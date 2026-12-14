// Voxel mini-planet: cube-sphere heightfield with radial voxel columns.
// The whole world is a sphere — gravity points to the center.
class Planet {
    constructor(scene, seed) {
        this.scene = scene;
        this.noise = new Noise(seed);
        this.R = 2600;                    // planet radius, meters
        this.N = 1024;                    // grid cells per cube face
        this.CCELLS = 32;                 // cells per chunk side
        this.heights = [];                // per-face radial offsets
        this.delta = [];                  // per-face deformable sand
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
        return this.R + h + dd;
    }

    radiusAtXYZ(x, y, z) { return this._rawRadius(this._tv.set(x, y, z).normalize()); }
    radiusAt(dir) { return this._rawRadius(dir); }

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
        return true;
    }

    _cellHeight(dir) {
        const N = this.noise, p = dir;
        let h = N.fbm3(p.x * 2.2, p.y * 2.2, p.z * 2.2, 3) * 24
              + (N.fbm3(p.x * 7, p.y * 7, p.z * 7, 2) - 0.5) * 6;
        // dune seas: ridged noise inside two great-circle belts
        const d1 = p.dot(this.axisDunes1), d2 = p.dot(this.axisDunes2);
        const belt1 = Math.exp(-Math.pow((Math.abs(d1 - 0.45)) / 0.16, 2));
        const belt2 = Math.exp(-Math.pow((Math.abs(d2 + 0.3)) / 0.14, 2));
        const ridge = Math.pow(N.fbm3(p.x * 11 + 4, p.y * 11, p.z * 11 - 2, 3), 2.0);
        h += (belt1 * 40 + belt2 * 24) * ridge;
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
                if (h < 2) h = 2 + (2 - h) * 0.2;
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
        // salt flats: pressed flat, pale
        this._saltT = Math.acos(THREE.MathUtils.clamp(p.dot(this.dirSalt), -1, 1)) / 0.26;
        if (this._saltT < 1) {
            const f = 1 - this._saltT * this._saltT;
            h = h * (1 - f * 0.92) + 1.2 * f * 0.92;
        }
        // badlands: stepped mesa terraces
        const dbd = Math.acos(THREE.MathUtils.clamp(p.dot(this.dirBadland), -1, 1)) / 0.3;
        if (dbd < 1) {
            const f = 1 - dbd * dbd;
            const terr = Math.round(h / 16) * 16;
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
        // a few boulder bumps near interesting places
        const nz = new Noise(4242);
        this.rockSpots = [];
        for (let i = 0; i < 160; i++) {
            const dir = new THREE.Vector3(nz._hash(i, 21) * 2 - 1, nz._hash(i, 22) * 2 - 1,
                                          nz._hash(i, 23) * 2 - 1).normalize();
            const dsp = Math.acos(THREE.MathUtils.clamp(dir.dot(this.spawnDir), -1, 1));
            if (dsp < 0.12) continue;
            const r = this._rawRadius(dir);
            const size = 2.5 + nz._hash(i, 24) * 6;
            // stamp a bump into the heights around the rock
            const f = this._faceOf(dir);
            const [fu, fv] = this._faceUV(dir, f);
            const cx = (fu * 0.5 + 0.5) * (this.N - 1), cy = (fv * 0.5 + 0.5) * (this.N - 1);
            const rad = size * 1.3 / (this.R * (Math.PI / 2) / this.N) * 0.5; // in cells (approx)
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
            this.rockSpots.push({ dir: dir.clone(), r, size });
        }
        this._buildRocks();
    }

    _buildRocks() {
        const N = this.noise;
        const parts = [];
        let totalV = 0;
        for (const s of this.rockSpots) {
            const g = new THREE.IcosahedronGeometry(s.size, 1);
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
            m4.makeBasis(t1, up, this._t2.copy(up).cross(t1).normalize());
            m4.setPosition(t1.clone().multiplyScalar(0).addScaledVector(up, s.r + s.size * 0.1));
            nm3.getNormalMatrix(m4);
            const shade = 0.75 + N._hash(s.r * 3, s.size * 5) * 0.45;
            for (let i = 0; i < p.count; i++) {
                v.fromBufferAttribute(p, i).applyMatrix4(m4);
                pos[vo * 3] = v.x; pos[vo * 3 + 1] = v.y; pos[vo * 3 + 2] = v.z;
                v.fromBufferAttribute(n, i).applyMatrix3(nm3).normalize();
                nor[vo * 3] = v.x; nor[vo * 3 + 1] = v.y; nor[vo * 3 + 2] = v.z;
                col[vo * 3] = 0.55 * shade; col[vo * 3 + 1] = 0.47 * shade; col[vo * 3 + 2] = 0.42 * shade;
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
