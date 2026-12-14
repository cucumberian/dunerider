// One big handcrafted desert map: heightfield + chunked rendering with LOD.
class Terrain {
    constructor(scene, seed) {
        this.scene = scene;
        this.noise = new Noise(seed);
        this.SIZE = 1600;                 // meters per side
        this.HALF = this.SIZE / 2;
        this.GSTEP = 2;                   // global grid step
        this.GN = this.SIZE / this.GSTEP + 1;   // 801 verts per side
        this.CHUNK = 80;                  // chunk size in meters
        this.CRES = 40;                   // full-res verts per chunk side
        this.base = new Float32Array(this.GN * this.GN);
        this.delta = new Float32Array(this.GN * this.GN);  // deformable sand
        this.chunks = [];
        this.frame = 0;
        this._generateHeights();
        this.material = this._makeMaterial();
        this.rockMaterial = this._makeRockMaterial();
        this._buildChunks();
        this.rocks = this._buildRocks();
    }

    // ---------------- map design ----------------
    _generateHeights() {
        const N = this.noise, H = this.HALF;
        const gn = this.GN, gs = this.GSTEP;
        const dunes = [];
        // Great Dune Belt: huge asymmetric dunes across the middle
        for (let i = 0; i < 11; i++) {
            const x = -700 + i * 140;
            const z = Math.sin(i * 1.7) * 90;
            dunes.push({ x, z, r: 105 + (i % 3) * 25, amp: 30 + (i % 4) * 6, ax: 0, az: -1 });
        }
        // secondary belt to the south, smaller and staggered
        for (let i = 0; i < 9; i++) {
            const x = -620 + i * 155;
            const z = 430 + Math.sin(i * 2.3 + 1) * 70;
            dunes.push({ x, z, r: 80, amp: 18 + (i % 3) * 5, ax: -1, az: 0 });
        }
        // dune sea in the east
        for (let i = 0; i < 14; i++) {
            const x = 420 + N._hash(i, 7) * 340;
            const z = -620 + N._hash(i, 13) * 1100;
            dunes.push({ x, z, r: 70, amp: 12 + N._hash(i, 3) * 14, ax: 0, az: -1 });
        }
        // whoops line (rhythm section) near spawn
        const whoops = [];
        for (let i = 0; i < 11; i++) whoops.push({ x: -80 + i * 16, z: 265, r: 7.5, amp: 1.7 });
        // facing kicker ramps for gap jumps
        const kickers = [
            { x: -42, z: 170, r: 9, amp: 3.4, ax: 0, az: -1 },
            { x:  42, z: 170, r: 9, amp: 3.4, ax: 0, az:  1 },
        ];
        // mountain ridges (rockshield) in the north
        const ridges = [
            { x: -250, z: -680, r: 200, amp: 62, ax: 0, az: -1 },
            { x:  180, z: -720, r: 230, amp: 78, ax: 0, az: -1 },
            { x:  520, z: -640, r: 170, amp: 48, ax: 0, az: -1 },
        ];
        // canyon pass cutting through the shield
        const canyon = { x1: 150, z1: -900, x2: 170, z2: -500, w: 26, d: 30 };
        // crystal bowl crater
        const bowl = { x: -480, z: 470, r: 140, rim: 7, depth: 16 };
        // spawn pan: flat hard-packed basin
        const pan = { x: 0, z: 300, r: 130 };

        const segDir = { x: canyon.x2 - canyon.x1, z: canyon.z2 - canyon.z1 };
        const segLen2 = segDir.x * segDir.x + segDir.z * segDir.z;

        for (let gj = 0; gj < gn; gj++) {
            const z = -H + gj * gs;
            for (let gi = 0; gi < gn; gi++) {
                const x = -H + gi * gs;
                // gentle rolling base
                let h = N.fbm(x * 0.004, z * 0.004, 4) * 9 + (N.fbm(x * 0.013, z * 0.013, 2) - 0.5) * 2.2;

                // mountain shield: region mask + ridges + rocky noise
                const md = Math.hypot((x - 60) / 950, (z + 700) / 330);
                const mask = THREE.MathUtils.clamp(1 - md, 0, 1);
                if (mask > 0) {
                    const m = mask * mask * (3 - 2 * mask);
                    h += Math.pow(N.fbm(x * 0.006 + 31, z * 0.006 - 8, 4), 2.4) * 120 * m;
                    for (const r of ridges) {
                        const d = Math.hypot(x - r.x, z - r.z) / r.r;
                        if (d < 1) {
                            const t = 1 - d;
                            const sd = ((x - r.x) * r.ax + (z - r.z) * r.az) / (Math.hypot(x - r.x, z - r.z) || 1);
                            h += r.amp * t * t * t * (0.75 + 0.55 * sd) * m;
                        }
                    }
                }
                // canyon floor through the shield
                {
                    let t = ((x - canyon.x1) * segDir.x + (z - canyon.z1) * segDir.z) / segLen2;
                    t = THREE.MathUtils.clamp(t, 0, 1);
                    const cx = canyon.x1 + segDir.x * t, cz = canyon.z1 + segDir.z * t;
                    const d = Math.hypot(x - cx, z - cz) / canyon.w;
                    if (d < 1.6) {
                        const f = Math.max(0, 1 - d * d * 0.55);
                        h -= canyon.d * f * f;
                        if (h < 2) h = 2 + (2 - h) * 0.2;   // keep a rideable floor
                    }
                }
                // giant dunes (asymmetric: steep lee face)
                for (const d of dunes) {
                    const dx = x - d.x, dz = z - d.z;
                    const dist = Math.hypot(dx, dz);
                    if (dist < d.r) {
                        const t = 1 - dist / d.r;
                        const sd = (dx * d.ax + dz * d.az) / (dist || 1);
                        h += d.amp * t * t * (0.65 + 0.6 * sd);
                    }
                }
                // crater bowl with a rim
                {
                    const d = Math.hypot(x - bowl.x, z - bowl.z) / bowl.r;
                    if (d < 1) {
                        const rimF = Math.exp(-Math.pow((d - 0.82) / 0.16, 2)) * bowl.rim;
                        const inF = (d < 0.75) ? (1 - d / 0.75) : 0;
                        h += rimF - bowl.depth * inF * inF;
                    }
                }
                // whoops + kickers
                for (const w of whoops) {
                    const d = Math.hypot(x - w.x, z - w.z) / w.r;
                    if (d < 1) h += w.amp * Math.pow(Math.cos(d * Math.PI * 0.5), 2);
                }
                for (const k of kickers) {
                    const dx = x - k.x, dz = z - k.z;
                    const dist = Math.hypot(dx, dz);
                    if (dist < k.r) {
                        const t = 1 - dist / k.r;
                        const sd = (dx * k.ax + dz * k.az) / (dist || 1);
                        h += k.amp * t * t * (0.6 + 0.7 * sd);
                    }
                }
                // hard-packed flat pan around spawn (also grips better)
                {
                    const d = Math.hypot(x - pan.x, z - pan.z) / pan.r;
                    if (d < 1) {
                        const f = 1 - d * d;
                        h = h * (1 - f * 0.8) + 1.5 * f * 0.8;
                    }
                }
                this.base[gj * gn + gi] = h;
            }
        }
        this._placeRockCollisions();
    }

    // boulders become solid bumps in the heightfield so the bike can't drive through
    _placeRockCollisions() {
        const N = this.noise, H = this.HALF, gn = this.GN, gs = this.GSTEP;
        this.rockSpots = [];
        for (let i = 0; i < 110; i++) {
            const x = (N._hash(i, 101) * 2 - 1) * (H - 60);
            const z = (N._hash(i, 202) * 2 - 1) * (H - 60);
            const y = this.base[this._gi(x, z)];
            // avoid spawn pan and deep mountains
            if (Math.hypot(x, z - 300) < 150) continue;
            const size = 1.6 + N._hash(i, 303) * 4.5;
            // stamp a bump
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
    height(x, z) {
        const fx = (x + this.HALF) / this.GSTEP, fz = (z + this.HALF) / this.GSTEP;
        if (fx < 0 || fz < 0 || fx > this.GN - 1 || fz > this.GN - 1) return 0;
        const i = Math.min(this.GN - 2, fx | 0), j = Math.min(this.GN - 2, fz | 0);
        const tx = fx - i, tz = fz - j, gn = this.GN, k = j * gn + i;
        const h00 = this.base[k] + this.delta[k],       h10 = this.base[k + 1] + this.delta[k + 1];
        const h01 = this.base[k + gn] + this.delta[k + gn], h11 = this.base[k + gn + 1] + this.delta[k + gn + 1];
        return (h00 * (1 - tx) + h10 * tx) * (1 - tz) + (h01 * (1 - tx) + h11 * tx) * tz;
    }

    normal(x, z, out) {
        const e = 1.5;
        out.set(this.height(x - e, z) - this.height(x + e, z), 2 * e,
                this.height(x, z - e) - this.height(x, z + e)).normalize();
        return out;
    }

    // ---------------- rendering ----------------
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
        const nChunks = this.SIZE / this.CHUNK;   // 20x20
        for (let cz = 0; cz < nChunks; cz++) {
            for (let cx = 0; cx < nChunks; cx++) {
                const ch = this._buildChunk(cx, cz);
                this.chunks.push(ch);
                this.scene.add(ch.full);
                this.scene.add(ch.lod);
            }
        }
        this.nChunks = nChunks;
    }

    _buildChunk(cx, cz) {
        const x0 = cx * this.CHUNK - this.HALF, z0 = cz * this.CHUNK - this.HALF;
        const mk = (res) => {
            const n = res + 1, step = this.CHUNK / res;
            const g = new THREE.BufferGeometry();
            const pos = new Float32Array(n * n * 3);
            const nor = new Float32Array(n * n * 3);
            const col = new Float32Array(n * n * 3);
            const uv  = new Float32Array(n * n * 2);
            const idx = [];
            for (let j = 0; j < n; j++) for (let i = 0; i < n; i++) {
                const k = j * n + i;
                pos[k * 3] = i * step; pos[k * 3 + 2] = j * step;
                uv[k * 2] = (x0 + i * step) / 6; uv[k * 2 + 1] = (z0 + j * step) / 6;
            }
            for (let j = 0; j < n - 1; j++) for (let i = 0; i < n - 1; i++) {
                const a = j * n + i, b = a + 1, c = a + n, d = c + 1;
                idx.push(a, c, b, b, c, d);
            }
            g.setAttribute('position', new THREE.BufferAttribute(pos, 3));
            g.setAttribute('normal', new THREE.BufferAttribute(nor, 3));
            g.setAttribute('color', new THREE.BufferAttribute(col, 3));
            g.setAttribute('uv', new THREE.BufferAttribute(uv, 2));
            g.setIndex(idx);
            g.userData = { n, step, gs: step / this.GSTEP };
            return g;
        };
        const full = mk(this.CRES), lod = mk(this.CRES / 2);
        const ch = {
            cx, cz, x0, z0,
            gi0: Math.round((x0 + this.HALF) / this.GSTEP),
            gj0: Math.round((z0 + this.HALF) / this.GSTEP),
            full: null, lod: null, dirty: true, age: Math.random() * 0.4,
        };
        ch.full = this._finishChunkMesh(full, ch, false);
        ch.lod  = this._finishChunkMesh(lod,  ch, true);
        return ch;
    }

    _finishChunkMesh(m, ch, isLod) {
        const mesh = new THREE.Mesh(m, this.material);
        this._refreshChunk(mesh, ch);
        mesh.position.set(ch.x0 + this.CHUNK / 2, 0, ch.z0 + this.CHUNK / 2);
        mesh.matrixAutoUpdate = false;
        mesh.updateMatrix();
        mesh.visible = !isLod;
        mesh.userData.isLod = isLod;
        return mesh;
    }

    _refreshChunk(m, ch) {
        const g = m.geometry, n = g.userData.n, step = g.userData.step;
        const pos = g.attributes.position.array, nor = g.attributes.normal.array, col = g.attributes.color.array;
        const gn = this.GN, gs = g.userData.gs, base = this.base, delta = this.delta;
        for (let j = 0; j < n; j++) {
            const gj = ch.gj0 + j * gs;
            for (let i = 0; i < n; i++) {
                const gi = ch.gi0 + i * gs;
                const k = gj * gn + gi;
                const kk = j * n + i;
                const h = base[k] + delta[k];
                pos[kk * 3 + 1] = h;
                const kl = gj * gn + Math.max(gi - 1, 0), kr = gj * gn + Math.min(gi + 1, gn - 1);
                const kd = Math.max(gj - 1, 0) * gn + gi, ku = Math.min(gj + 1, gn - 1) * gn + gi;
                const hl = base[kl] + delta[kl], hr = base[kr] + delta[kr];
                const hd = base[kd] + delta[kd], hu = base[ku] + delta[ku];
                let nx = (hl - hr) / (2 * this.GSTEP), nz = (hd - hu) / (2 * this.GSTEP);
                const len = Math.sqrt(nx * nx + 1 + nz * nz);
                nx /= len; nz /= len;
                nor[kk * 3] = nx; nor[kk * 3 + 1] = 1 / len; nor[kk * 3 + 2] = nz;
                // sand / rock blending by steepness and altitude
                const rocky = THREE.MathUtils.clamp((1 - 1 / len) * 3.4 - 0.32 + Math.max(0, h - 30) * 0.015, 0, 1);
                const shade = THREE.MathUtils.clamp(0.5 + (1 / len) * 0.52 + h * 0.003, 0.28, 1.05);
                const r = 0.86 + rocky * (0.55 - 0.86), gg = 0.70 + rocky * (0.47 - 0.70), b = 0.47 + rocky * (0.45 - 0.47);
                col[kk * 3] = r * shade; col[kk * 3 + 1] = gg * shade; col[kk * 3 + 2] = b * shade;
            }
        }
        g.attributes.position.needsUpdate = true;
        g.attributes.normal.needsUpdate = true;
        g.attributes.color.needsUpdate = true;
    }

    _buildRocks() {
        const group = new THREE.Group();
        const N = this.noise;
        for (const s of this.rockSpots) {
            const g = new THREE.IcosahedronGeometry(s.size, 1);
            const p = g.attributes.position;
            for (let i = 0; i < p.count; i++) {
                const f = 0.75 + N.n2(p.getX(i) * 2 + s.x, p.getZ(i) * 2 + s.z) * 0.5;
                p.setXYZ(i, p.getX(i) * f, p.getY(i) * f * 0.8, p.getZ(i) * f);
            }
            g.computeVertexNormals();
            const mesh = new THREE.Mesh(g, this.rockMaterial);
            mesh.position.set(s.x, s.y + s.size * 0.12, s.z);
            mesh.rotation.y = N._hash(s.x * 3, s.z * 3) * 6.28;
            group.add(mesh);
        }
        this.scene.add(group);
        return group;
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
            this.delta[k] = THREE.MathUtils.clamp(this.delta[k] - depth * w, -CFG.MAX_DELTA, CFG.MAX_DELTA);
            const cx = Math.floor((i * gs) / this.CHUNK), cz = Math.floor((j * gs) / this.CHUNK);
            if (cx < this.nChunks && cz < this.nChunks) this.chunks[cz * this.nChunks + cx].dirty = true;
        }
    }

    update(px, pz, dt, wind, windStrength) {
        this.frame++;
        // LOD swap by distance to the player's chunk
        const pcx = Math.floor((px + this.HALF) / this.CHUNK);
        const pcz = Math.floor((pz + this.HALF) / this.CHUNK);
        for (const ch of this.chunks) {
            const near = Math.max(Math.abs(ch.cx - pcx), Math.abs(ch.cz - pcz)) <= 2;
            ch.full.visible = near;
            ch.lod.visible = !near;
        }
        // staggered maintenance near the player
        for (const ch of this.chunks) {
            if (Math.max(Math.abs(ch.cx - pcx), Math.abs(ch.cz - pcz)) > 2) continue;
            ch.age += dt;
            if (!ch.dirty && ch.age < 0.12) continue;
            const work = Math.min(ch.age, 0.25);
            ch.age = 0;
            const gn = this.GN, n = this.CRES + 1;
            // sand slowly settles back into ruts
            const decay = Math.exp(-CFG.RELAX_RATE * work);
            for (let j = 0; j < n; j++) {
                const gj = ch.gj0 + j;
                for (let i = 0; i < n; i++) {
                    const k = gj * gn + ch.gi0 + i;
                    if (this.delta[k] !== 0) this.delta[k] *= decay;
                }
            }
            ch.dirty = true;
            // aeolian transport: windward slopes lose sand, lee slopes gain it
            if (windStrength > 0.15) {
                const wl = Math.hypot(wind.x, wind.z) || 1;
                const ux = wind.x / wl, uz = wind.z / wl;
                const st = CFG.WIND_TRANSPORT * windStrength * work;
                for (let j = 1; j < this.CRES; j += 2) {
                    const gj = ch.gj0 + j * 2;
                    for (let i = 1; i < this.CRES; i += 2) {
                        const gi = ch.gi0 + i * 2;
                        const k = gj * gn + gi;
                        const hi = Math.min(gn - 1, Math.max(0, Math.round(gi + ux * 2)));
                        const hj = Math.min(gn - 1, Math.max(0, Math.round(gj + uz * 2)));
                        const di = Math.min(gn - 1, Math.max(0, Math.round(gi - ux * 2)));
                        const dj = Math.min(gn - 1, Math.max(0, Math.round(gj - uz * 2)));
                        const hUp = this.base[hj * gn + hi] + this.delta[hj * gn + hi];
                        const hDn = this.base[dj * gn + di] + this.delta[dj * gn + di];
                        const slope = (hUp - hDn) * 0.5;
                        let dd = -slope * st;
                        if ((dd > 0 && this.delta[k] > 0) || (dd < 0 && this.delta[k] < 0)) dd *= 0.35;
                        const nv = THREE.MathUtils.clamp(this.delta[k] + dd, -CFG.MAX_DELTA, CFG.MAX_DELTA);
                        if (Math.abs(nv - this.delta[k]) > 1e-4) { this.delta[k] = nv; ch.dirty = true; }
                    }
                }
            }
            if (ch.dirty) {
                this._refreshChunk(ch.full, ch);
                this._refreshChunk(ch.lod, ch);
                ch.dirty = false;
            }
        }
    }
}
