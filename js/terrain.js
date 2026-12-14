// One big handcrafted desert map: heightfield + chunked rendering with LOD.
class Terrain {
    constructor(scene, seed) {
        this.scene = scene;
        this.noise = new Noise(seed);
        this.SIZE = 16000;                // meters per side
        this.HALF = this.SIZE / 2;
        this.GSTEP = 8;                   // global data grid step
        this.GN = this.SIZE / this.GSTEP + 1;   // 2001 verts per side
        this.CHUNK = 80;                  // chunk size in meters
        this.MSIZE = 12;                  // micro-chunk size (fine voxels)
        this.MVS = 0.125;                 // micro voxel edge (fine steps)
        this.micro = new Map();
        this.microQueue = [];
        this.microQueued = new Set();
        this.CRES = 40;                   // full-res verts per chunk side
        this.microSeq = 0;
        this.base = new Float32Array(this.GN * this.GN);
        this.delta = new Float32Array(this.GN * this.GN);  // deformable sand
        this.chunks = [];
        this.frame = 0;
        this.material = this._makeMaterial();
        this.rockMaterial = this._makeRockMaterial();
    }

    // feature tables for the map layout
    _makeFeatures() {
        const N = this.noise;
        const dunes = [];
        for (let i = 0; i < 11; i++) {
            dunes.push({ x: -7000 + i * 1400, z: Math.sin(i * 1.7) * 900,
                         r: 700 + (i % 3) * 160, amp: 90 + (i % 4) * 18, ax: 0, az: -1 });
        }
        for (let i = 0; i < 9; i++) {
            dunes.push({ x: -6200 + i * 1550, z: 4300 + Math.sin(i * 2.3 + 1) * 700,
                         r: 520, amp: 55 + (i % 3) * 15, ax: -1, az: 0 });
        }
        for (let i = 0; i < 26; i++) {
            dunes.push({ x: 3800 + N._hash(i, 7) * 4200, z: -6200 + N._hash(i, 13) * 11000,
                         r: 420, amp: 60 + N._hash(i, 3) * 70, ax: 0, az: -1 });
        }
        const whoops = [];
        for (let i = 0; i < 11; i++) whoops.push({ x: -300 + i * 60, z: 2650, r: 22, amp: 3.2 });
        const kickers = [
            { x: -420, z: 1700, r: 30, amp: 11, ax: 0, az: -1 },
            { x:  420, z: 1700, r: 30, amp: 11, ax: 0, az:  1 },
        ];
        const ridges = [
            { x: -2500, z: -6800, r: 1600, amp: 190, ax: 0, az: -1 },
            { x:  1800, z: -7200, r: 1800, amp: 240, ax: 0, az: -1 },
            { x:  5200, z: -6400, r: 1400, amp: 150, ax: 0, az: -1 },
        ];
        const canyon = { x1: 1500, z1: -9000, x2: 1700, z2: -5000, w: 110, d: 95 };
        const bowl = { x: -4800, z: 4700, r: 1300, rim: 22, depth: 55 };
        const pan = { x: 0, z: 3000, r: 600 };
        const segDir = { x: canyon.x2 - canyon.x1, z: canyon.z2 - canyon.z1 };
        return { dunes, whoops, kickers, ridges, canyon, bowl, pan, segDir,
                 segLen2: segDir.x * segDir.x + segDir.z * segDir.z };
    }

    // height of one data-grid cell
    _cellHeight(x, z, F) {
        const N = this.noise;
        let h = N.fbm(x * 0.0004, z * 0.0004, 3) * 26 + (N.fbm(x * 0.0013, z * 0.0013, 2) - 0.5) * 7;

        const md = Math.hypot((x - 600) / 9500, (z + 7000) / 3300);
        const mask = THREE.MathUtils.clamp(1 - md, 0, 1);
        if (mask > 0) {
            const m = mask * mask * (3 - 2 * mask);
            h += Math.pow(N.fbm(x * 0.0006 + 31, z * 0.0006 - 8, 3), 2.4) * 380 * m;
            for (let ri = 0; ri < F.ridges.length; ri++) {
                const r = F.ridges[ri];
                const dx = x - r.x, dz = z - r.z;
                if (dx > r.r || dx < -r.r || dz > r.r || dz < -r.r) continue;
                const dist = Math.hypot(dx, dz) / r.r;
                if (dist < 1) {
                    const tt = 1 - dist;
                    const sd = (dx * r.ax + dz * r.az) / (Math.hypot(dx, dz) || 1);
                    h += r.amp * tt * tt * tt * (0.75 + 0.55 * sd) * m;
                }
            }
        }
        {
            const c = F.canyon;
            let tt = ((x - c.x1) * F.segDir.x + (z - c.z1) * F.segDir.z) / F.segLen2;
            tt = THREE.MathUtils.clamp(tt, 0, 1);
            const cx = c.x1 + F.segDir.x * tt, cz = c.z1 + F.segDir.z * tt;
            const d = Math.hypot(x - cx, z - cz) / c.w;
            if (d < 1.6) {
                const f = Math.max(0, 1 - d * d * 0.55);
                h -= c.d * f * f;
                if (h < 2) h = 2 + (2 - h) * 0.2;
            }
        }
        for (let di = 0; di < F.dunes.length; di++) {
            const dn = F.dunes[di];
            const dx = x - dn.x;
            if (dx > dn.r || dx < -dn.r) continue;
            const dz = z - dn.z;
            if (dz > dn.r || dz < -dn.r) continue;
            const dist = Math.hypot(dx, dz);
            if (dist < dn.r) {
                const tt = 1 - dist / dn.r;
                const sd = (dx * dn.ax + dz * dn.az) / (dist || 1);
                h += dn.amp * tt * tt * (0.65 + 0.6 * sd);
            }
        }
        {
            const b = F.bowl;
            const dx = x - b.x, dz = z - b.z;
            if (dx > -b.r && dx < b.r && dz > -b.r && dz < b.r) {
                const d = Math.hypot(dx, dz) / b.r;
                if (d < 1) {
                    const rimF = Math.exp(-Math.pow((d - 0.82) / 0.16, 2)) * b.rim;
                    const inF = (d < 0.75) ? (1 - d / 0.75) : 0;
                    h += rimF - b.depth * inF * inF;
                }
            }
        }
        for (let wi = 0; wi < F.whoops.length; wi++) {
            const w = F.whoops[wi];
            const dx = x - w.x, dz = z - w.z;
            if (dx > w.r || dx < -w.r || dz > w.r || dz < -w.r) continue;
            const d = Math.hypot(dx, dz) / w.r;
            if (d < 1) h += w.amp * Math.pow(Math.cos(d * Math.PI * 0.5), 2);
        }
        for (let ki = 0; ki < F.kickers.length; ki++) {
            const kk = F.kickers[ki];
            const dx = x - kk.x, dz = z - kk.z;
            if (dx > kk.r || dx < -kk.r || dz > kk.r || dz < -kk.r) continue;
            const dist = Math.hypot(dx, dz);
            if (dist < kk.r) {
                const tt = 1 - dist / kk.r;
                const sd = (dx * kk.ax + dz * kk.az) / (dist || 1);
                h += kk.amp * tt * tt * (0.6 + 0.7 * sd);
            }
        }
        {
            const p = F.pan;
            const d = Math.hypot(x - p.x, z - p.z) / p.r;
            if (d < 1) {
                const f = 1 - d * d;
                h = h * (1 - f * 0.8) + 1.5 * f * 0.8;
            }
        }
        return h;
    }

    _markCellDirty(gi, gj) {
        const x = -this.HALF + gi * this.GSTEP, z = -this.HALF + gj * this.GSTEP;
        const m = this.micro.get(Math.floor(x / this.MSIZE) + ',' + Math.floor(z / this.MSIZE));
        if (m) m.dirty = true;
    }

    _finalizeWorld() {
        this._placeRockCollisions();
        this._buildChunks();
        this.rocks = this._buildRocks();
    }

    // synchronous generation (tests)
    generateSync() {
        const F = this._makeFeatures();
        const gn = this.GN, gs = this.GSTEP, H = this.HALF;
        for (let gj = 0; gj < gn; gj++) {
            const z = -H + gj * gs;
            for (let gi = 0; gi < gn; gi++) {
                this.base[gj * gn + gi] = this._cellHeight(-H + gi * gs, z, F);
            }
        }
        this._finalizeWorld();
    }

    // batched generation keeping the page responsive, with progress 0..1
    generate(onDone, onProgress) {
        const F = this._makeFeatures();
        const gn = this.GN, gs = this.GSTEP, H = this.HALF;
        let gj = 0;
        const step = () => {
            const t0 = performance.now();
            while (gj < gn && performance.now() - t0 < 28) {
                const z = -H + gj * gs;
                for (let gi = 0; gi < gn; gi++) {
                    this.base[gj * gn + gi] = this._cellHeight(-H + gi * gs, z, F);
                }
                gj++;
            }
            if (onProgress) onProgress(gj / gn);
            if (gj < gn) setTimeout(step, 0);
            else {
                this._finalizeWorld();
                if (onDone) onDone();
            }
        };
        setTimeout(step, 0);
    }

    // boulders become solid bumps in the heightfield so the bike can't drive through
    _placeRockCollisions() {
        const N = this.noise, H = this.HALF, gn = this.GN, gs = this.GSTEP;
        this.rockSpots = [];
        for (let i = 0; i < 300; i++) {
            const x = (N._hash(i, 101) * 2 - 1) * (H - 80);
            const z = (N._hash(i, 202) * 2 - 1) * (H - 80);
            if (Math.hypot(x, z - 3000) < 700) continue;
            const size = 2.5 + N._hash(i, 303) * 6.5;
            const y = this.base[this._gi(x, z)];
            const r = size * 1.25, amp = size * 0.75;
            const i0 = Math.max(0, Math.floor((x - r + H) / gs)), i1 = Math.min(gn - 1, Math.ceil((x + r + H) / gs));
            const j0 = Math.max(0, Math.floor((z - r + H) / gs)), j1 = Math.min(gn - 1, Math.ceil((z + r + H) / gs));
            for (let gj = j0; gj <= j1; gj++) for (let gii = i0; gii <= i1; gii++) {
                const vx = -H + gii * gs, vz = -H + gj * gs;
                const d = Math.hypot(vx - x, vz - z) / r;
                if (d < 1) {
                    const k = gj * gn + gii;
                    this.base[k] = Math.max(this.base[k], y - 0.4 + amp * Math.pow(Math.cos(d * Math.PI * 0.5), 1.5));
                }
            }
            this.rockSpots.push({ x, z, y, size });
        }
    }

    _gi(x, z) {
        const i = Math.round((x + this.HALF) / this.GSTEP);
        const j = Math.round((z + this.HALF) / this.GSTEP);
        return Math.min(this.GN - 1, Math.max(0, j)) * this.GN + Math.min(this.GN - 1, Math.max(0, i));
    }

    // ---------------- runtime sampling ----------------
    // raw (unquantized) height, bilinear on the 2m data grid — fully
    // position-based: independent of bike heading and mesh tiers
    _colAt(fx, fz) {
        const gn = this.GN;
        const i = Math.min(gn - 2, Math.max(0, Math.floor(fx)));
        const j = Math.min(gn - 2, Math.max(0, Math.floor(fz)));
        const tx = Math.min(1, Math.max(0, fx - i)), tz = Math.min(1, Math.max(0, fz - j));
        const k = j * gn + i;
        const h00 = this.base[k] + this.delta[k],       h10 = this.base[k + 1] + this.delta[k + 1];
        const h01 = this.base[k + gn] + this.delta[k + gn], h11 = this.base[k + gn + 1] + this.delta[k + gn + 1];
        return (h00 * (1 - tx) + h10 * tx) * (1 - tz) + (h01 * (1 - tx) + h11 * tx) * tz;
    }

    _quant(h, vs) { return Math.round(h / vs) * vs; }

    _colHq(fx, fz, vs) { return this._quant(this._colAt(fx, fz), vs); }

    // ground height: smooth, fully position-based (visual blocks are just
    // a quantized view of the same field, deviation < half a block)
    height(x, z) {
        const fx = (x + this.HALF) / this.GSTEP, fz = (z + this.HALF) / this.GSTEP;
        if (fx < 0 || fz < 0 || fx > this.GN - 1 || fz > this.GN - 1) return 0;
        return this._colAt(fx, fz);
    }

    // smooth normal from raw heights (no voxel steps in the physics)
    normal(x, z, out) {
        const e = 1.5, H = this.HALF, G = this.GSTEP;
        const hx1 = this._colAt((x - e + H) / G, (z + H) / G);
        const hx2 = this._colAt((x + e + H) / G, (z + H) / G);
        const hz1 = this._colAt((x + H) / G, (z - e + H) / G);
        const hz2 = this._colAt((x + H) / G, (z + e + H) / G);
        return out.set(hx1 - hx2, 2 * e, hz1 - hz2).normalize();
    }

    // ---------------- voxel rendering ----------------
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

    // PS1-style vertex snapping in screen space
    _ps1ify(mat) {
        mat.onBeforeCompile = (sh) => {
            sh.vertexShader = sh.vertexShader.replace('void main() {',
                `uniform vec2 uSnapRes;
                 void main() {`
            ).replace('#include <project_vertex>',
                `#include <project_vertex>
                 vec2 snap = ${CFG.SNAP} * uSnapRes;
                 gl_Position.xy = floor(gl_Position.xy / snap) * snap;`
            );
            sh.uniforms.uSnapRes = { value: new THREE.Vector2(320, 240) };
            mat.userData.shader = sh;
        };
    }

    setSnapRes(w, h) {
        for (const m of [this.material, this.rockMaterial])
            if (m.userData.shader) m.userData.shader.uniforms.uSnapRes.value.set(w, h);
    }

    _buildChunks() {
        const nChunks = this.SIZE / this.CHUNK;
        this.nChunks = nChunks;
        for (let cz = 0; cz < nChunks; cz++) {
            for (let cx = 0; cx < nChunks; cx++) {
                const ch = {
                    cx, cz,
                    x0: cx * this.CHUNK - this.HALF,
                    z0: cz * this.CHUNK - this.HALF,
                    gi0: (cx * this.CHUNK) / this.GSTEP,
                    gj0: (cz * this.CHUNK) / this.GSTEP,
                    dirty: true, age: Math.random() * 0.4,
                };
                ch.base = null;   // 2m voxels, allocated near the bike
                ch.lod = this._makeVoxelMesh(ch.x0, ch.z0, this.CHUNK, 4);
                this.chunks.push(ch);
                this.scene.add(ch.lod);
            }
        }
    }

    _makeVoxelMesh(x0, z0, size, vs) {
        const ncols = Math.round(size / vs);
        const maxQ = ncols * ncols * 3;      // tops + realistic wall budget
        const g = new THREE.BufferGeometry();
        const vc = maxQ * 4;
        g.setAttribute('position', new THREE.BufferAttribute(new Float32Array(vc * 3), 3));
        g.setAttribute('normal', new THREE.BufferAttribute(new Float32Array(vc * 3), 3));
        g.setAttribute('color', new THREE.BufferAttribute(new Float32Array(vc * 3), 3));
        g.setAttribute('uv', new THREE.BufferAttribute(new Float32Array(vc * 2), 2));
        const idx = new Uint32Array(maxQ * 6);
        for (let q = 0; q < maxQ; q++) {
            const b = q * 4, o = q * 6;
            idx[o] = b; idx[o + 1] = b + 1; idx[o + 2] = b + 2;
            idx[o + 3] = b + 2; idx[o + 4] = b + 1; idx[o + 5] = b + 3;
        }
        g.setIndex(new THREE.BufferAttribute(idx, 1));
        g.userData = { vs, ncols, maxQ, x0, z0, size };
        g.boundingSphere = new THREE.Sphere(new THREE.Vector3(0, 60, 0), size * 1.6 + 80);
        const mesh = new THREE.Mesh(g, this.material);
        mesh.position.set(x0 + size / 2, 0, z0 + size / 2);
        mesh.matrixAutoUpdate = false;
        mesh.updateMatrix();
        mesh.visible = false;
        return mesh;
    }

    // rebuild the block mesh of one chunk from quantized column heights
    _refreshVoxel(mesh) {
        const g = mesh.geometry, u = g.userData;
        const vs = u.vs, ncols = u.ncols, maxQ = u.maxQ, gn = this.GN, ch = u;
        const pos = g.attributes.position.array, nor = g.attributes.normal.array;
        const col = g.attributes.color.array, uv = g.attributes.uv.array;
        const half = u.size / 2;
        const N = this.noise;
        let q = 0;
        // CCW quad emitter: BL, BR, TL, TR + outward normal
        const emit = (P, n, c, U) => {
            if (q >= maxQ) return;
            const b = q * 12, bu = q * 8;
            for (let v = 0; v < 4; v++) {
                pos[b + v * 3] = P[v][0]; pos[b + v * 3 + 1] = P[v][1]; pos[b + v * 3 + 2] = P[v][2];
                nor[b + v * 3] = n[0]; nor[b + v * 3 + 1] = n[1]; nor[b + v * 3 + 2] = n[2];
                col[b + v * 3] = c[0]; col[b + v * 3 + 1] = c[1]; col[b + v * 3 + 2] = c[2];
                uv[bu + v * 2] = U[v][0]; uv[bu + v * 2 + 1] = U[v][1];
            }
            q++;
        };
        for (let cj = 0; cj < ncols; cj++) {
            for (let ci = 0; ci < ncols; ci++) {
                const fx = (ch.x0 + ci * vs + vs / 2 + this.HALF) / this.GSTEP;
                const fz = (ch.z0 + cj * vs + vs / 2 + this.HALF) / this.GSTEP;
                const lx = ci * vs - half, lz = cj * vs - half;
                const H = this._colHq(fx, fz, vs);
                const sl = Math.hypot(
                    (this._colAt(fx + 1, fz) - this._colAt(fx - 1, fz)) / 4,
                    (this._colAt(fx, fz + 1) - this._colAt(fx, fz - 1)) / 4);
                const rocky = THREE.MathUtils.clamp(sl * 1.3 - 0.32 + Math.max(0, H - 30) * 0.012, 0, 1);
                const jit = 0.9 + N._hash(Math.round(fx * 2) * 3 + 7, Math.round(fz * 2) * 5 + 3) * 0.18;
                const shade = THREE.MathUtils.clamp(0.74 + H * 0.003, 0.45, 1.05) * jit;
                const c = [
                    (0.93 + rocky * -0.35) * shade,
                    (0.74 + rocky * -0.24) * shade,
                    0.47 * shade,
                ];
                const wx = ch.x0 + ci * vs, wz = ch.z0 + cj * vs;  // column min corner
                const gs2 = vs / this.GSTEP;   // neighbour offset in data-grid units
                // top face (z descending keeps the winding CCW from above)
                emit(
                    [[lx, H, lz + vs], [lx + vs, H, lz + vs], [lx, H, lz], [lx + vs, H, lz]],
                    [0, 1, 0], c,
                    [[wx / vs, (wz + vs) / vs], [(wx + vs) / vs, (wz + vs) / vs],
                     [wx / vs, wz / vs], [(wx + vs) / vs, wz / vs]]
                );
                // side walls where the neighbour column is lower
                const yb = this._colHq(fx + gs2, fz, vs);       // +x neighbour
                if (yb < H - 0.01) emit(
                    [[lx + vs, yb, lz + vs], [lx + vs, yb, lz], [lx + vs, H, lz + vs], [lx + vs, H, lz]],
                    [1, 0, 0], [c[0] * 0.62, c[1] * 0.62, c[2] * 0.62],
                    [[(wz + vs) / vs, yb / vs], [wz / vs, yb / vs], [(wz + vs) / vs, H / vs], [wz / vs, H / vs]]
                );
                const yn = this._colHq(fx - gs2, fz, vs);       // -x neighbour
                if (yn < H - 0.01) emit(
                    [[lx, yn, lz], [lx, yn, lz + vs], [lx, H, lz], [lx, H, lz + vs]],
                    [-1, 0, 0], [c[0] * 0.62, c[1] * 0.62, c[2] * 0.62],
                    [[wz / vs, yn / vs], [(wz + vs) / vs, yn / vs], [wz / vs, H / vs], [(wz + vs) / vs, H / vs]]
                );
                const yp = this._colHq(fx, fz + gs2, vs);       // +z neighbour
                if (yp < H - 0.01) emit(
                    [[lx, yp, lz + vs], [lx + vs, yp, lz + vs], [lx, H, lz + vs], [lx + vs, H, lz + vs]],
                    [0, 0, 1], [c[0] * 0.62, c[1] * 0.62, c[2] * 0.62],
                    [[wx / vs, yp / vs], [(wx + vs) / vs, yp / vs], [wx / vs, H / vs], [(wx + vs) / vs, H / vs]]
                );
                const ym = this._colHq(fx, fz - gs2, vs);       // -z neighbour
                if (ym < H - 0.01) emit(
                    [[lx + vs, ym, lz], [lx, ym, lz], [lx + vs, H, lz], [lx, H, lz]],
                    [0, 0, -1], [c[0] * 0.62, c[1] * 0.62, c[2] * 0.62],
                    [[(wx + vs) / vs, ym / vs], [wx / vs, ym / vs], [(wx + vs) / vs, H / vs], [wx / vs, H / vs]]
                );
            }
        }
        g.setDrawRange(0, q * 6);
        g.attributes.position.needsUpdate = true;
        g.attributes.normal.needsUpdate = true;
        g.attributes.color.needsUpdate = true;
        g.attributes.uv.needsUpdate = true;
    }

    _buildRocks() {
        const N = this.noise;
        const parts = [];
        let totalV = 0, totalI = 0;
        for (const s of this.rockSpots) {
            const g = new THREE.IcosahedronGeometry(s.size, 1);
            const p = g.attributes.position;
            for (let i = 0; i < p.count; i++) {
                const f = 0.75 + N.n2(p.getX(i) * 2 + s.x, p.getZ(i) * 2 + s.z) * 0.5;
                p.setXYZ(i, p.getX(i) * f, p.getY(i) * f * 0.8, p.getZ(i) * f);
            }
            g.computeVertexNormals();
            parts.push({ g, s });
            totalV += p.count;
            totalI += g.index ? g.index.count : p.count;
        }
        const pos = new Float32Array(totalV * 3), nor = new Float32Array(totalV * 3), col = new Float32Array(totalV * 3);
        const idx = new Uint32Array(totalI);
        const m4 = new THREE.Matrix4(), nm3 = new THREE.Matrix3(), v = new THREE.Vector3();
        let vo = 0, io = 0;
        for (const { g, s } of parts) {
            const p = g.attributes.position, n = g.attributes.normal;
            m4.makeRotationY(N._hash(s.x * 3, s.z * 3) * 6.28);
            m4.setPosition(s.x, s.y + s.size * 0.12, s.z);
            nm3.getNormalMatrix(m4);
            const shade = 0.75 + N._hash(s.x, s.z) * 0.45;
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
                // non-indexed geometry: triangles are consecutive verts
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
        const mat = this.rockMaterial;
        mat.vertexColors = true;
        const mesh = new THREE.Mesh(merged, mat);
        this.scene.add(mesh);
        return mesh;
    }

    // ---------------- sand deformation ----------------
    carve(x, z, depthMul = 1) {
        const gn = this.GN, gs = this.GSTEP, H = this.HALF;
        const r = CFG.CARVE_R, depth = CFG.CARVE_DEPTH * depthMul;
        const i0 = Math.max(0, Math.floor((x - r * 2 + H) / gs)), i1 = Math.min(gn - 1, Math.ceil((x + r * 2 + H) / gs));
        const j0 = Math.max(0, Math.floor((z - r * 2 + H) / gs)), j1 = Math.min(gn - 1, Math.ceil((z + r * 2 + H) / gs));
        for (let j = j0; j <= j1; j++) for (let i = i0; i <= i1; i++) {
            const vx = -H + i * gs, vz = -H + j * gs;
            const d = Math.hypot(vx - x, vz - z);
            let w;
            if (d < r) w = Math.cos((d / r) * Math.PI * 0.5);
            else if (d < r * 1.9) w = -0.3 * Math.cos(((d - r) / (r * 0.9)) * Math.PI * 0.5);
            else continue;
            const k = j * gn + i;
            const target = this.delta[k] - depth * w;
            // hollows stop at track depth; side ridges capped lower
            this.delta[k] = w > 0 ? Math.max(target, -CFG.TRACK_MAX)
                                  : Math.min(target, CFG.TRACK_MAX * 0.7);
            const cx = Math.floor((i * gs) / this.CHUNK), cz = Math.floor((j * gs) / this.CHUNK);
            if (cx < this.nChunks && cz < this.nChunks) this.chunks[cz * this.nChunks + cx].dirty = true;
            this._markCellDirty(i, j);
        }
    }

    update(px, pz, dt, wind, windStrength) {
        this.frame++;
        const pcx = Math.floor((px + this.HALF) / this.CHUNK);
        const pcz = Math.floor((pz + this.HALF) / this.CHUNK);
        for (const ch of this.chunks) {
            const d = Math.max(Math.abs(ch.cx - pcx), Math.abs(ch.cz - pcz));
            // lazy tier allocation: 1m blocks under the bike, 2m mid ring
            if (d <= 2 && !ch.base) {
                ch.base = this._makeVoxelMesh(ch.x0, ch.z0, this.CHUNK, 1);
                this._refreshVoxel(ch.base);
                this.scene.add(ch.base);
            } else if (d > 2 && ch.base) {
                this.scene.remove(ch.base);
                ch.base.geometry.dispose();
                ch.base = null;
            }
            if (ch.base) ch.base.visible = d <= 2;
            ch.lod.visible = d > 2 && d <= 6;
        }
        // micro detail grid: fine voxel blocks right around the bike,
        // built gradually (max 2 per frame) to avoid hitches
        const mx = Math.floor(px / this.MSIZE), mz = Math.floor(pz / this.MSIZE);
        const want = [];
        for (let dz = -1; dz <= 1; dz++) {
            for (let dx = -1; dx <= 1; dx++) {
                const key = (mx + dx) + ',' + (mz + dz);
                if (!this.micro.has(key)) want.push({ key, cx: mx + dx, cz: mz + dz });
            }
        }
        if (want.length && this.microQueue.length < 12) {
            for (const w of want) {
                if (!this.microQueued.has(w.key)) {
                    this.microQueued.add(w.key);
                    this.microQueue.push(w);
                }
            }
        }
        for (let made = 0; made < 2 && this.microQueue.length; made++) {
            const w = this.microQueue.shift();
            this.microQueued.delete(w.key);
            if (this.micro.has(w.key) ||
                Math.max(Math.abs(w.cx - mx), Math.abs(w.cz - mz)) > 1) continue;
            const x0 = w.cx * this.MSIZE, z0 = w.cz * this.MSIZE;
            const mesh = this._makeVoxelMesh(x0, z0, this.MSIZE, this.MVS);
            this._refreshVoxel(mesh);
            this.micro.set(w.key, { mesh, cx: w.cx, cz: w.cz, dirty: false, age: 0 });
            this.scene.add(mesh);
        }
        for (const [key, m] of this.micro) {
            if (Math.max(Math.abs(m.cx - mx), Math.abs(m.cz - mz)) > 2) {
                this.scene.remove(m.mesh);
                m.mesh.geometry.dispose();
                this.micro.delete(key);
            }
        }
        for (const m of this.micro.values()) {
            m.age += dt;
            if (!m.dirty && m.age < 0.15) continue;
            m.age = 0;
            if (m.dirty) { this._refreshVoxel(m.mesh); m.dirty = false; }
        }
        // staggered sand maintenance near the bike: the world stays
        // deterministic — cells only change when something actually changes
        for (const ch of this.chunks) {
            if (Math.max(Math.abs(ch.cx - pcx), Math.abs(ch.cz - pcz)) > 2) continue;
            ch.age += dt;
            if (ch.age < 0.25) continue;
            const work = Math.min(ch.age, 0.3);
            ch.age = 0;
            const gn = this.GN, n = this.CHUNK / this.GSTEP + 1;
            let changed = false;
            // tracks slowly settle; tiny residue snaps to exact zero
            const decay = Math.exp(-CFG.RELAX_RATE * work);
            for (let j = 0; j < n; j++) {
                const gj = ch.gj0 + j;
                for (let i = 0; i < n; i++) {
                    const k = gj * gn + ch.gi0 + i;
                    const d0 = this.delta[k];
                    if (d0 === 0) continue;
                    const nv = d0 * decay;
                    if (Math.abs(nv) < 5e-4) this.delta[k] = 0;
                    else if (Math.abs(nv - d0) > 5e-4) {
                        this.delta[k] = nv;
                        changed = true;
                        this._markCellDirty(ch.gi0 + i, gj);
                    } else continue;
                }
            }
            // aeolian transport only in haze/storm winds
            if (windStrength > 0.4) {
                const wl = Math.hypot(wind.x, wind.z) || 1;
                const ux = wind.x / wl, uz = wind.z / wl;
                const st = CFG.WIND_TRANSPORT * windStrength * work;
                for (let j = 1; j < this.CHUNK / this.GSTEP; j += 2) {
                    const gj = ch.gj0 + j;
                    for (let i = 1; i < this.CHUNK / this.GSTEP; i += 2) {
                        const gi = ch.gi0 + i;
                        const k = gj * gn + gi;
                        const hi = Math.min(gn - 1, Math.max(0, gi + Math.round(ux * 2)));
                        const hj = Math.min(gn - 1, Math.max(0, gj + Math.round(uz * 2)));
                        const di = Math.min(gn - 1, Math.max(0, gi - Math.round(ux * 2)));
                        const dj = Math.min(gn - 1, Math.max(0, gj - Math.round(uz * 2)));
                        const hUp = this.base[hj * gn + hi] + this.delta[hj * gn + hi];
                        const hDn = this.base[dj * gn + di] + this.delta[dj * gn + di];
                        const slope = (hUp - hDn) * 0.5;
                        let dd = -slope * st;
                        if ((dd > 0 && this.delta[k] > 0) || (dd < 0 && this.delta[k] < 0)) dd *= 0.35;
                        const nv = THREE.MathUtils.clamp(this.delta[k] + dd, -CFG.WIND_MAX, CFG.WIND_MAX);
                        if (Math.abs(nv - this.delta[k]) > 5e-4) {
                            this.delta[k] = nv;
                            changed = true;
                            this._markCellDirty(gi, gj);
                        }
                    }
                }
            }
            if (changed) {
                if (ch.base) this._refreshVoxel(ch.base);
                this._refreshVoxel(ch.lod);
            }
        }
    }
}
