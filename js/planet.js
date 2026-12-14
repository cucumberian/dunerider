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

    _rawRadiusDir(px, py, pz) {
        const ax = Math.abs(px), ay = Math.abs(py), az = Math.abs(pz);
        let f, fu, fv;
        if (az >= ax && az >= az >= ay || az >= ax && az >= ay) { f = pz > 0 ? 0 : 1; fu = px / pz * (pz > 0 ? 1 : -1) * (pz > 0 ? 1 : -1); }
        void f;
        return this._rawRadius(this._tv.set(px, py, pz));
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
        return true;
    }

    _cellHeight(dir) {
        const N = this.noise, p = dir;
        let h = N.fbm3(p.x * 2.2, p.y * 2.2, p.z * 2.2, 3) * 24
              + (N.fbm3(p.x * 7, p.y * 7, p.z * 7, 2) - 0.5) * 6;
        // desert ripple texture: two scales of waviness
        h += (N.fbm3(p.x * 16 + 3, p.y * 16, p.z * 16 - 5, 2) - 0.5) * 2.4;
        h += (N.fbm3(p.x * 48, p.y * 48 + 7, p.z * 48, 2) - 0.5) * 0.7;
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

    // ---------- rendering ----------
    _makeMaterial() {
        const c = document.createElement('canvas');
        c.width = c.height = 64;
        const ctx = c.getContext('2d');
        const img = ctx.createImageData(64, 64);
        const nz = new Noise(1234);
        for (let p = 0; p < 64 * 64; p++) {
            const v = 205 + nz.n2(p % 64, (p / 64) | 0) * 50;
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
            sh.vertexShader = sh.vertexShader.replace('void main() {',
                'uniform vec2 uSnapRes;\n                 void main() {'
            ).replace('#include <project_vertex>',
                '#include <project_vertex>\n                 vec2 snap = ' + CFG.SNAP +
                ' * uSnapRes;\n                 gl_Position.xy = floor(gl_Position.xy / snap) * snap;'
            );
            sh.uniforms.uSnapRes = { value: new THREE.Vector2(320, 240) };
            mat.userData.shader = sh;
        };
    }

    setSnapRes(w, h) {
        for (const m of [this.material, this.rockMaterial])
            if (m.userData.shader) m.userData.shader.uniforms.uSnapRes.value.set(w, h);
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
        // sphere must cover the CHUNK's own extent (~128 m), not its distance
        // from the face center — otherwise near-face chunks get culled
        const chunkArc = (this.CCELLS / this.N) * (Math.PI / 2) * this.R;
        g.boundingSphere = new THREE.Sphere(cd.clone().multiplyScalar(this.R + 40),
            chunkArc * 0.9 + 60);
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
        const W = cols + 2;
        let dX = u.dX, dY = u.dY, dZ = u.dZ;
        if (!dX) {
            dX = u.dX = new Float32Array(W * W);
            dY = u.dY = new Float32Array(W * W);
            dZ = u.dZ = new Float32Array(W * W);
            for (let j = 0; j < W; j++) {
                const fv = v0 + (j - 0.5) * stV;
                const bx = ax + vx * fv, by = ay + vy * fv, bz = az + vz * fv;
                for (let i = 0; i < W; i++) {
                    const fu = u0 + (i - 0.5) * stU;
                    let px = bx + ux * fu, py = by + uy * fu, pz = bz + uz * fu;
                    const il = 1 / Math.sqrt(px * px + py * py + pz * pz);
                    const k = j * W + i;
                    dX[k] = px * il; dY[k] = py * il; dZ[k] = pz * il;
                }
            }
        }
        const rad = new Float32Array(W * W);
        for (let k = 0; k < W * W; k++) {
            rad[k] = Math.round(this._rawRadiusDir(dX[k], dY[k], dZ[k]) / vs) * vs;
        }
        const N2 = this.noise;
        const saltCos = this.dirSalt.x * 0 + Math.cos(0.26);   // threshold
        const saltX = this.dirSalt.x, saltY = this.dirSalt.y, saltZ = this.dirSalt.z;
        const bdX = this.dirBadland.x, bdY = this.dirBadland.y, bdZ = this.dirBadland.z;
        let q = 0;
        // emit one quad as 6 scalar verts; winding corrected against refN
        const emit = (ax1, ay1, az1, ax2, ay2, az2, ax3, ay3, az3, ax4, ay4, az4,
                      nx, ny, nz, cr, cg, cb, wf, u1, v1, u2, v2) => {
            if (q >= maxQ) return;
            // winding: cross(B-A, D-C) vs refN computed inline
            const e1x = ax2 - ax1, e1y = ay2 - ay1, e1z = az2 - az1;
            const e2x = ax3 - ax1, e2y = ay3 - ay1, e2z = az3 - az1;
            const cx = e1y * e2z - e1z * e2y, cy = e1z * e2x - e1x * e2z, cz = e1x * e2y - e1y * e2x;
            const flip = cx * nx + cy * ny + cz * nz < 0;
            const o0 = q * 18, ou0 = q * 12;
            // corner order A B C D -> triangles (A,B,C),(C,B,D); if flipped use (A,C,B),(C,D,B)
            const X = [ax1, ax2, ax3, ax4], Y = [ay1, ay2, ay3, ay4], Z = [az1, az2, az3, az4];
            const UU = [u1, u2, u1, u2], VV = [v1, v1, v2, v2];
            const ord = flip ? [0, 2, 1, 2, 3, 1] : [0, 1, 2, 2, 1, 3];
            const cc = wf ? wcol : ccol;
            for (let k = 0; k < 6; k++) {
                const s = ord[k];
                const o = o0 + k * 3, ou = ou0 + k * 2;
                pos[o] = X[s]; pos[o + 1] = Y[s]; pos[o + 2] = Z[s];
                nor[o] = nx; nor[o + 1] = ny; nor[o + 2] = nz;
                col[o] = cc[0]; col[o + 1] = cc[1]; col[o + 2] = cc[2];
                uv[ou] = UU[s]; uv[ou + 1] = VV[s];
            }
            q++;
        };
        let ccol = [0, 0, 0], wcol = [0, 0, 0];
        for (let j = 0; j < cols; j++) {
            for (let i = 0; i < cols; i++) {
                const cI = (j + 1) * W + (i + 1);
                const rT = rad[cI];
                const hR = rT - this.R;
                const sl = Math.max(Math.abs(rad[cI + 1] - rad[cI - 1]),
                                    Math.abs(rad[cI + W] - rad[cI - W])) / (2 * stU * this.R);
                const rocky = Math.min(1, Math.max(0, sl * 1.5 - 0.3 + Math.max(0, hR - 130) * 0.004));
                const jit = 0.9 + N2._hash(i * 3 + chunk.ci * 7, j * 5 + chunk.cj * 11) * 0.18;
                const shade = Math.min(1.06, Math.max(0.45, 0.74 + hR * 0.0022)) * jit;
                let cr = (0.93 - rocky * 0.35) * shade, cg = (0.74 - rocky * 0.24) * shade, cb = 0.47 * shade;
                const dsX = dX[cI], dsY = dY[cI], dsZ = dZ[cI];
                if (dsX * saltX + dsY * saltY + dsZ * saltZ > saltCos) {
                    cr = 0.95 * shade; cg = 0.92 * shade; cb = 0.85 * shade;
                } else if (dsX * bdX + dsY * bdY + dsZ * bdZ > 0.955) {
                    const band = Math.floor(hR / 16) % 2;
                    cr = (band ? 0.62 : 0.78) * shade;
                    cg = (band ? 0.4 : 0.52) * shade;
                    cb = (band ? 0.3 : 0.38) * shade;
                }
                ccol[0] = cr; ccol[1] = cg; ccol[2] = cb;
                wcol[0] = cr * 0.62; wcol[1] = cg * 0.62; wcol[2] = cb * 0.62;
                const nx = dsX, ny = dsY, nz = dsZ;
                // corner positions (halo dirs scaled to rT)
                const at = (ii, jj) => {
                    const k2 = jj * W + ii;
                    const s = rT;
                    return [dX[k2] * s, dY[k2] * s, dZ[k2] * s];
                };
                const A = at(i, j), B = at(i + 1, j), C = at(i, j + 1), D = at(i + 1, j + 1);
                const uA = u0 + i * stU * 2, vA = v0 + j * stV * 2;
                const uB = u0 + (i + 1) * stU * 2, vB = v0 + (j + 1) * stV * 2;
                emit(A[0], A[1], A[2], B[0], B[1], B[2], C[0], C[1], C[2], D[0], D[1], D[2],
                     nx, ny, nz, cr, cg, cb, false, uA, vA, uB, vB);
                // walls to lower neighbours
                const wall = (rN, P, Q, wn) => {
                    if (rN >= rT - 0.01) return;
                    const s = rN / rT;
                    emit(P[0], P[1], P[2], Q[0], Q[1], Q[2],
                         P[0] * s, P[1] * s, P[2] * s, Q[0] * s, Q[1] * s, Q[2] * s,
                         wn[0], wn[1], wn[2], cr, cg, cb, true, uA, vA, uB, vB);
                };
                const wnU = [(dX[cI + 1] + nx) / 2 * 1, 0, 0];
                void wnU;
                const wU = this._normMid(dX[cI + 1] + nx, dY[cI + 1] + ny, dZ[cI + 1] + nz);
                const wL = this._normMid(dX[cI - 1] + nx, dY[cI - 1] + ny, dZ[cI - 1] + nz);
                const wV = this._normMid(dX[cI + W] + nx, dY[cI + W] + ny, dZ[cI + W] + nz);
                const wD = this._normMid(dX[cI - W] + nx, dY[cI - W] + ny, dZ[cI - W] + nz);
                wall(rad[cI + 1], B, D, wU);
                wall(rad[cI - 1], A, C, wL);
                wall(rad[cI + W], C, D, wV);
                wall(rad[cI - W], A, B, wD);
            }
        }
        g.setDrawRange(0, q * 3);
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
        for (let made = 0; made < 2 && this.buildQueue.length; made++) {
            const job = this.buildQueue.shift();
            if (job.chunk.tier !== job.tier || !this.chunks.has(job.chunk.key)) continue;
            job.chunk.mesh = this._makeChunkMesh(job.chunk, job.tier);
            this._fillChunkMesh(job.chunk.mesh);
            this.scene.add(job.chunk.mesh);
        }
        let refreshed = 0;
        for (const chunk of this.chunks.values()) {
            if (!chunk.dirty || !chunk.mesh || refreshed >= 2) continue;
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

    spawnPoint(out) {
        const r = this._rawRadius(this.spawnDir) + CFG.WHEEL_R + CFG.SUS_REST + 0.4;
        return out.copy(this.spawnDir).multiplyScalar(r);
    }
}
