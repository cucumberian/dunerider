// Worm-bored caves of Dune: circular tunnels with branching passes and
// vertical loop-the-loop rings, fused into one analytic SDF (union of
// capsules + chambers). The same network drives:
//   - physics: Caves.query(pos) -> signed air distance and inward wall normal
//   - rendering: coarse voxel mesh of every underground void (inward faces)
//   - surface: open entrances get a carved trench/ramp; other "worm surfacings"
//     are closed shallow pits with no passage underneath.
class Caves {
    constructor(planet) {
        this.planet = planet;
        this.R = planet.R;
        this.systems = [];
        this.pits = [];             // { dir, radiusM, depth, open }
        this.openEntrances = [];    // real passages
        this.closedVents = [];      // shallow worm surfacings with NO passage
        this.segments = [];         // SDF capsules
        this.spheres = [];          // SDF chambers
        this._out = { air: -1e9, nx: 0, ny: 1, nz: 0, cx: 0, cy: 0, cz: 0 };
        this._generate();
    }

    // deterministic compact PRNG (same seed => same caves on every run)
    _rng(seed) {
        let s = seed >>> 0;
        return () => {
            s = (Math.imul(s, 1664525) + 1013904223) >>> 0;
            return s / 4294967296;
        };
    }

    _frame(dir) {
        const up = dir.clone().normalize();
        let e1 = new THREE.Vector3(1, 0, 0).cross(up);
        if (e1.lengthSq() < 1e-4) e1 = new THREE.Vector3(0, 0, 1).cross(up);
        e1.normalize();
        const e2 = new THREE.Vector3().crossVectors(up, e1).normalize();
        return { up, e1, e2 };
    }

    // local tangent-plane coordinates (metres u, v) + depth below the local
    // surface (metres, positive underground)
    _local(sys, u, v, depth) {
        const d = new THREE.Vector3().copy(sys.up)
            .addScaledVector(sys.e1, u / this.R)
            .addScaledVector(sys.e2, v / this.R).normalize();
        const surf = this.planet.radiusAt(d);
        return d.multiplyScalar(surf - depth);
    }

    _generate() {
        const R = this.R;
        const pl = this.planet;
        const spawn = pl.spawnDir.clone().normalize();
        const spTan = new THREE.Vector3(1, 0, 0).cross(spawn);
        if (spTan.lengthSq() < 1e-4) spTan.set(0, 0, 1).cross(spawn);
        spTan.normalize();
        // 4 systems: near spawn, under the canyon, at the mountain foot,
        // under the badlands. All anchors are surface directions.
        const canyonP = pl.axisCanyon.clone().multiplyScalar(Math.cos(pl.canyonTheta))
            .addScaledVector(new THREE.Vector3(1, 0, 0).cross(pl.axisCanyon).normalize(),
                             Math.sin(pl.canyonTheta)).normalize();
        const anchors = [
            spawn.clone().applyAxisAngle(spTan, 0.082).normalize(),
            canyonP.clone(),
            pl.axisMount.clone().applyAxisAngle(new THREE.Vector3(1, 0, 0).cross(pl.axisMount).normalize(), 0.55).normalize(),
            pl.dirBadland.clone(),
        ];
        for (let si = 0; si < anchors.length; si++) {
            const sys = { index: si, anchor: anchors[si].clone(), paths: [], spheres: [] };
            Object.assign(sys, this._frame(sys.anchor));
            const rnd = this._rng(9100 + si * 1777);
            const R_T = 8.0 + rnd() * 1.4;          // circular bore radius
            const loopL = 16.5 + rnd() * 3.0;       // vertical loop centre radius
            sys.R_T = R_T; sys.loopL = loopL;
            this._buildSystem(sys, si, R_T, loopL, rnd);
            for (const path of sys.paths) {
                // flatten capsules for the SDF
                const pts = path.pts, rad = path.radii;
                for (let i = 0; i + 1 < pts.length; i++) {
                    const a = pts[i], b = pts[i + 1];
                    const dx = b.x - a.x, dy = b.y - a.y, dz = b.z - a.z;
                    const len2 = dx * dx + dy * dy + dz * dz || 1e-9;
                    const ra = rad[i], rb = rad[i + 1];
                    const seg = { ax: a.x, ay: a.y, az: a.z, dx, dy, dz, len2,
                                  ra, rb, rmax: Math.max(ra, rb) };
                    this.segments.push(seg);
                    path.segs = path.segs || [];
                    path.segs.push(seg);
                }
            }
            for (const sp of sys.spheres) this.spheres.push(sp);
            this.systems.push(sys);
        }
    }

    _addSphere(sys, p, r) {
        const s = { x: p.x, y: p.y, z: p.z, r };
        sys.spheres.push(s);
        return s;
    }

    _buildSystem(sys, si, R_T, loopL, rnd) {
        const pl = this.planet;
        const step = 4;
        const slope0 = 0.34;                    // ~19 deg entrance ramp
        const openLen = (2 * R_T) / slope0;     // trench length until roof closes
        let x = 0, y = 0, th = 0, depth = -R_T, s = 0;
        const openPits = [];
        // --- open entrance trench (carved in the terrain heightfield) -----
        while (true) {
            const P = this._local(sys, x, y, depth);
            const dir = P.clone().normalize();
            const drop = depth + R_T;           // tube bottom below the surface
            if (drop > 0.25) {
                const pit = { dir, radiusM: R_T * 1.5, depth: drop, open: true, sys: si };
                this.pits.push(pit); openPits.push(pit);
            }
            if (s >= openLen - 1e-3) break;
            const adv = Math.min(step, openLen - s);
            x += Math.cos(th) * adv; y += Math.sin(th) * adv;
            depth += slope0 * adv; s += adv;
        }
        const mouth = this._local(sys, x, y, depth);
        const pathPts = [], radii = [], locals = [];
        pathPts.push(mouth); radii.push(R_T); locals.push({ x, y, th, depth });
        this.openEntrances.push({ sys: si, dir: mouth.clone().normalize(), mouth: mouth.clone(), pits: openPits });

        // --- underground descent, levelling out before the loop -----------
        const dLoop = 2 * loopL + R_T + 6.5;    // loop bottom centre depth
        const slopeU = 0.36;
        let k = 0;
        while (depth + slopeU * step < dLoop - 0.01) {
            // gentle horizontal meander (worm doesn't bore a laser line)
            th += Math.sin((k + si * 3) * 0.7) * 0.045 + (rnd() - 0.5) * 0.025;
            x += Math.cos(th) * step; y += Math.sin(th) * step;
            depth += slopeU * step;
            pathPts.push(this._local(sys, x, y, depth)); radii.push(R_T);
            locals.push({ x, y, th, depth });
            k++;
            if (k > 200) break;
        }
        // last sloping step to exactly dLoop, then level out for the loop
        if (depth < dLoop - 0.01) {
            x += Math.cos(th) * step; y += Math.sin(th) * step; depth = dLoop;
            pathPts.push(this._local(sys, x, y, depth)); radii.push(R_T);
            locals.push({ x, y, th, depth });
        }
        const descentCount = pathPts.length;
        for (let j = 0; j < 3; j++) {
            x += Math.cos(th) * step; y += Math.sin(th) * step;
            pathPts.push(this._local(sys, x, y, depth)); radii.push(R_T);
            locals.push({ x, y, th, depth });
        }
        // --- vertical loop-the-loop: ~306 deg ring, enters at the bottom ---
        const idxP = pathPts.length - 1;
        const P = pathPts[idxP].clone();
        const upRad = P.clone().normalize();
        const tang = pathPts[pathPts.length - 1].clone().sub(pathPts[pathPts.length - 2]);
        tang.addScaledVector(upRad, -tang.dot(upRad)).normalize();
        const C = P.clone().addScaledVector(upRad, loopL);
        const arc = Math.PI * 2 * 0.778;        // 280 deg: leaves a gap so the
                                                // loop does not overlap itself
        const NL = 26;
        const loopPts = [P.clone()];
        for (let j = 1; j <= NL; j++) {
            const a = -Math.PI / 2 + arc * j / NL;
            loopPts.push(C.clone().addScaledVector(tang, Math.cos(a) * loopL)
                .addScaledVector(upRad, Math.sin(a) * loopL));
        }
        // the loop must stay underground: if the local roof is too thin, drop
        // the whole ring deeper (keeping it circular) and blend the last
        // approach points into the new bottom
        let loopMin = 1e9;
        for (const lp of loopPts) {
            const d = lp.clone().normalize();
            const cov = this.planet.radiusAt(d) - lp.length() - R_T;
            if (cov < loopMin) loopMin = cov;
        }
        let shift = 0;
        if (loopMin < 5.0) shift = 5.0 - loopMin;
        if (shift > 0) {
            for (let i = 0; i < loopPts.length; i++) loopPts[i].addScaledVector(upRad, -shift);
            pathPts[idxP].copy(loopPts[0]);
            const ws = [0.6, 0.3, 0.12];
            for (let k = 0; k < ws.length; k++) {
                const ii = idxP - 1 - k;
                if (ii > 0) pathPts[ii].addScaledVector(upRad, -shift * ws[k]);
            }
        }
        for (let j = 1; j < loopPts.length; j++) {
            pathPts.push(loopPts[j]); radii.push(R_T);
        }
        // rounded exit chamber at the end of the arc (no extra stub: it would
        // overlap the bottom of the loop)
        const endQ = pathPts[pathPts.length - 1].clone();
        this._addSphere(sys, endQ, R_T + 2.2);
        sys.loop = { P: loopPts[0].clone(), C: C.clone().addScaledVector(upRad, -shift),
                     L: loopL, r: R_T, t: tang.clone(), upRad: upRad.clone(), arc,
                     pts: pathPts.slice(idxP, idxP + NL + 1) };
        sys.paths.push({ pts: pathPts, radii, main: true });

        // --- branching side passages --------------------------------------
        const nBranch = 2 + (si === 0 ? 1 : 0);
        for (let b = 0; b < nBranch; b++) {
            const at = Math.max(3, Math.min(descentCount - 4,
                Math.floor(descentCount * (0.35 + 0.22 * b))));
            const L0 = locals[at];
            const side = (b % 2 ? -1 : 1);
            let bx = L0.x, by = L0.y, bd = L0.depth;
            let bth = L0.th + side * (0.95 + rnd() * 0.35);
            const bpts = [pathPts[at].clone()];
            const brad = [R_T * 0.92];
            const steps = 7 + Math.floor(rnd() * 4);
            for (let j = 0; j < steps; j++) {
                bth += side * 0.045;
                bx += Math.cos(bth) * step; by += Math.sin(bth) * step;
                bd += (0.03 + rnd() * 0.05) * step;
                bpts.push(this._local(sys, bx, by, bd));
                brad.push(R_T * (0.86 + (b === 1 && j === steps - 1 ? 0.6 : 0)));
            }
            const last = bpts[bpts.length - 1];
            this._addSphere(sys, last, b === 1 ? 10.5 : 9.0);
            sys.paths.push({ pts: bpts, radii: brad, branch: true });
        }

        // --- closed "worm surfacings": shallow pits, NO passage attached ---
        for (let v = 0; v < 2; v++) {
            const u = 15 + rnd() * 60;
            const vv = (v ? -1 : 1) * (28 + rnd() * 24);
            const dir = sys.up.clone()
                .addScaledVector(sys.e1, u / this.R).addScaledVector(sys.e2, vv / this.R).normalize();
            const pit = { dir, radiusM: R_T * (0.9 + rnd() * 0.5),
                          depth: 2.6 + rnd() * 2.4, open: false, sys: si };
            this.pits.push(pit);
            this.closedVents.push(pit);
        }
    }

    // Cut the entrance trenches and closed surface pits into the heightfield.
    carveHeights(planet) {
        const drops = new Map();
        const N = planet.N, R = planet.R;
        const cellArc = (R * Math.PI / 2) / (N - 1);
        const tmp = new THREE.Vector3();
        for (const pit of this.pits) {
            const f = planet._faceOf(pit.dir);
            const [fu, fv] = planet._faceUV(pit.dir, f);
            const cx = (fu * 0.5 + 0.5) * (N - 1), cy = (fv * 0.5 + 0.5) * (N - 1);
            const cells = Math.ceil(pit.radiusM / cellArc) + 1;
            const i0 = Math.max(0, Math.floor(cx - cells)), i1 = Math.min(N - 1, Math.ceil(cx + cells));
            const j0 = Math.max(0, Math.floor(cy - cells)), j1 = Math.min(N - 1, Math.ceil(cy + cells));
            for (let j = j0; j <= j1; j++) {
                for (let i = i0; i <= i1; i++) {
                    planet._cellDir(f, i, j, tmp);
                    const ang = Math.acos(THREE.MathUtils.clamp(tmp.dot(pit.dir), -1, 1)) * R;
                    const q = ang / pit.radiusM;
                    if (q >= 1) continue;
                    const w = 1 - THREE.MathUtils.smoothstep(q, 0.45, 1.0);
                    const d = pit.depth * w;
                    if (d <= 0.01) continue;
                    const key = f * (N * N) + j * N + i;
                    const prev = drops.get(key);
                    if (prev === undefined || d > prev) drops.set(key, d);
                }
            }
        }
        for (const [key, d] of drops) {
            const f = Math.floor(key / (N * N));
            const k = key - f * (N * N);
            planet.heights[f][k] -= d;
        }
    }

    // Analytic signed air distance to the cave network:
    //   air > 0  — inside the void (distance to the wall)
    //   air < 0  — inside the rock
    // normal (nx,ny,nz) points away from the wall, into the open tunnel.
    query(p, out) {
        out = out || this._out;
        let best = -1e9, bx = 0, by = 0, bz = 0, bnx = 0, bny = 1, bnz = 0;
        const segs = this.segments;
        for (let i = 0; i < segs.length; i++) {
            const s = segs[i];
            const vx = p.x - s.ax, vy = p.y - s.ay, vz = p.z - s.az;
            let t = (vx * s.dx + vy * s.dy + vz * s.dz) / s.len2;
            if (t < 0) t = 0; else if (t > 1) t = 1;
            const qx = s.ax + s.dx * t, qy = s.ay + s.dy * t, qz = s.az + s.dz * t;
            const ex = p.x - qx, ey = p.y - qy, ez = p.z - qz;
            const d2 = ex * ex + ey * ey + ez * ez;
            const rad = s.ra + (s.rb - s.ra) * t;
            const air = rad - Math.sqrt(d2);
            if (air > best) {
                best = air;
                const d = Math.sqrt(d2);
                if (d > 1e-4) { bnx = -ex / d; bny = -ey / d; bnz = -ez / d; bx = qx; by = qy; bz = qz; }
            }
        }
        const sph = this.spheres;
        for (let i = 0; i < sph.length; i++) {
            const sp = sph[i];
            const ex = p.x - sp.x, ey = p.y - sp.y, ez = p.z - sp.z;
            const d2 = ex * ex + ey * ey + ez * ez;
            const air = sp.r - Math.sqrt(d2);
            if (air > best) {
                best = air;
                const d = Math.sqrt(d2);
                if (d > 1e-4) { bnx = -ex / d; bny = -ey / d; bnz = -ez / d; bx = sp.x; by = sp.y; bz = sp.z; }
            }
        }
        out.air = best; out.nx = bnx; out.ny = bny; out.nz = bnz;
        out.cx = bx; out.cy = by; out.cz = bz;
        return out;
    }

    // Coarse voxel mesh of every underground void (inward-facing walls).
    // Voxel look fits the PS1 terrain; physics stays smooth (query()).
    buildMeshes(scene) {
        const planet = this.planet;
        const VS = 2.0;
        const R = this.R;
        const dir = new THREE.Vector3();
        let seed = 12345;
        const hash = () => {
            seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0;
            return seed / 4294967296;
        };
        for (const sys of this.systems) {
            // world AABB of all capsule volumes in this system
            let mnx = 1e9, mny = 1e9, mnz = 1e9, mxx = -1e9, mxy = -1e9, mxz = -1e9;
            const grow = (p, r) => {
                if (p.x - r < mnx) mnx = p.x - r; if (p.y - r < mny) mny = p.y - r;
                if (p.z - r < mnz) mnz = p.z - r; if (p.x + r > mxx) mxx = p.x + r;
                if (p.y + r > mxy) mxy = p.y + r; if (p.z + r > mxz) mxz = p.z + r;
            };
            for (const path of sys.paths) {
                if (!path.main && !path.branch) continue;
                for (let i = 0; i < path.pts.length; i++) grow(path.pts[i], path.radii[i] + VS);
            }
            for (const sp of sys.spheres) grow(sp, sp.r + VS);
            const nx = Math.ceil((mxx - mnx) / VS) + 1;
            const ny = Math.ceil((mxy - mny) / VS) + 1;
            const nz = Math.ceil((mxz - mnz) / VS) + 1;
            const total = nx * ny * nz;
            if (total > 6000000 || total <= 0) continue;
            const air = new Uint8Array(total);
            const idx = (i, j, k) => (k * ny + j) * nx + i;
            const rasterCap = (ax, ay, az, dx, dy, dz, len2, ra, rb) => {
                const rmax = Math.max(ra, rb);
                const x0 = Math.max(0, Math.floor((Math.min(ax, ax + dx) - rmax - mnx) / VS));
                const x1 = Math.min(nx - 1, Math.ceil((Math.max(ax, ax + dx) + rmax - mnx) / VS));
                const y0 = Math.max(0, Math.floor((Math.min(ay, ay + dy) - rmax - mny) / VS));
                const y1 = Math.min(ny - 1, Math.ceil((Math.max(ay, ay + dy) + rmax - mny) / VS));
                const z0 = Math.max(0, Math.floor((Math.min(az, az + dz) - rmax - mnz) / VS));
                const z1 = Math.min(nz - 1, Math.ceil((Math.max(az, az + dz) + rmax - mnz) / VS));
                for (let k = z0; k <= z1; k++) {
                    const pz = mnz + k * VS;
                    for (let j = y0; j <= y1; j++) {
                        const py = mny + j * VS;
                        for (let i = x0; i <= x1; i++) {
                            const px = mnx + i * VS;
                            const vx = px - ax, vy = py - ay, vz = pz - az;
                            let t = (vx * dx + vy * dy + vz * dz) / (len2 || 1);
                            if (t < 0) t = 0; else if (t > 1) t = 1;
                            const ex = px - (ax + dx * t), ey = py - (ay + dy * t), ez = pz - (az + dz * t);
                            const rad = ra + (rb - ra) * t;
                            if (ex * ex + ey * ey + ez * ez <= rad * rad) air[idx(i, j, k)] = 1;
                        }
                    }
                }
            };
            for (const path of sys.paths) {
                if (!path.main && !path.branch) continue;
                const pts = path.pts, rad = path.radii;
                for (let i = 0; i + 1 < pts.length; i++) {
                    const a = pts[i], b = pts[i + 1];
                    rasterCap(a.x, a.y, a.z, b.x - a.x, b.y - a.y, b.z - a.z,
                              (b.x - a.x) ** 2 + (b.y - a.y) ** 2 + (b.z - a.z) ** 2, rad[i], rad[i + 1]);
                }
            }
            for (const sp of sys.spheres) rasterCap(sp.x, sp.y, sp.z, 0, 0, 0, 1, sp.r, sp.r);

            // underground flag for air cells (needs current carved terrain)
            const under = new Uint8Array(total);
            const surfR = new Float32Array(total);
            for (let k = 0; k < nz; k++) for (let j = 0; j < ny; j++) for (let i = 0; i < nx; i++) {
                const id = idx(i, j, k);
                if (!air[id]) continue;
                const px = mnx + i * VS, py = mny + j * VS, pz = mnz + k * VS;
                const r = Math.hypot(px, py, pz) || 1;
                dir.set(px / r, py / r, pz / r);
                const sR = planet.radiusAt(dir);
                surfR[id] = sR;
                if (r < sR - 0.6) under[id] = 1;
            }

            const pos = [], nor = [], col = [];
            let curSurfR = R;
            const pushQuad = (px, py, pz, nxv, nyv, nzv, ux, uy, uz, vx, vy, vz, h) => {
                // quad centred at (px,py,pz) in plane spanned by u,v; normal n
                const q = [
                    [px - ux * h - vx * h, py - uy * h - vy * h, pz - uz * h - vz * h],
                    [px + ux * h - vx * h, py + uy * h - vy * h, pz + uz * h - vz * h],
                    [px + ux * h + vx * h, py + uy * h + vy * h, pz + uz * h + vz * h],
                    [px - ux * h + vx * h, py - uy * h + vy * h, pz - uz * h + vz * h],
                ];
                // winding so the face normal agrees with (nx,ny,nz)
                const e1x = q[1][0] - q[0][0], e1y = q[1][1] - q[0][1], e1z = q[1][2] - q[0][2];
                const e2x = q[2][0] - q[0][0], e2y = q[2][1] - q[0][1], e2z = q[2][2] - q[0][2];
                const fx = e1y * e2z - e1z * e2y, fy = e1z * e2x - e1x * e2z, fz = e1x * e2y - e1y * e2x;
                const order = (fx * nxv + fy * nyv + fz * nzv >= 0) ? [0, 1, 2, 0, 2, 3] : [0, 2, 1, 0, 3, 2];
                // colour: layered sandstone/basalt + darker with depth
                const rr = Math.hypot(px, py, pz) || 1;
                const dep = Math.max(0, curSurfR - rr);
                const nz1 = Math.sin(px * 0.021 + pz * 0.017 + py * 0.013) * 0.5 + 0.5;
                const mott = 0.86 + 0.24 * hash();
                const depthF = Math.max(0.34, Math.min(0.78, 0.42 + 0.30 * Math.exp(-dep / 55)));
                const band = 0.5 + 0.5 * Math.sin(rr * 0.13 + nz1 * 2.0);
                const cr = (0.62 * (1 - band) + 0.44 * band) * depthF * mott;
                const cg = (0.48 * (1 - band) + 0.36 * band) * depthF * mott;
                const cb = (0.35 * (1 - band) + 0.29 * band) * depthF * mott;
                for (const oi of order) {
                    const pt = q[oi];
                    pos.push(pt[0], pt[1], pt[2]);
                    nor.push(nxv, nyv, nzv);
                    col.push(cr, cg, cb);
                }
            };
            const H = VS * 0.5;
            const dirs = [
                [1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1],
            ];
            for (let k = 0; k < nz; k++) {
                for (let j = 0; j < ny; j++) {
                    for (let i = 0; i < nx; i++) {
                        const id = idx(i, j, k);
                        if (!under[id]) continue;
                        const px = mnx + i * VS, py = mny + j * VS, pz = mnz + k * VS;
                        const sR = surfR[id];
                        curSurfR = sR;
                        for (const d6 of dirs) {
                            const ii = i + d6[0], jj = j + d6[1], kk = k + d6[2];
                            if (ii < 0 || ii >= nx || jj < 0 || jj >= ny || kk < 0 || kk >= nz) continue;
                            if (air[idx(ii, jj, kk)]) continue;
                            // neighbour is solid unless it lies above ground (open trench/sky)
                            const qx = px + d6[0] * VS, qy = py + d6[1] * VS, qz = pz + d6[2] * VS;
                            if (Math.hypot(qx, qy, qz) > sR + 0.2) continue;
                            // face lies on the boundary plane; inward normal = -d6
                            const cx = px + d6[0] * H, cy = py + d6[1] * H, cz = pz + d6[2] * H;
                            const nxv = -d6[0], nyv = -d6[1], nzv = -d6[2];
                            if (d6[0] !== 0) pushQuad(cx, cy, cz, nxv, nyv, nzv, 0, 1, 0, 0, 0, 1, H);
                            else if (d6[1] !== 0) pushQuad(cx, cy, cz, nxv, nyv, nzv, 1, 0, 0, 0, 0, 1, H);
                            else pushQuad(cx, cy, cz, nxv, nyv, nzv, 1, 0, 0, 0, 1, 0, H);
                        }
                    }
                }
            }
            const g = new THREE.BufferGeometry();
            g.setAttribute('position', new THREE.BufferAttribute(new Float32Array(pos), 3));
            g.setAttribute('normal', new THREE.BufferAttribute(new Float32Array(nor), 3));
            g.setAttribute('color', new THREE.BufferAttribute(new Float32Array(col), 3));
            const mat = this._mat || (this._mat = new THREE.MeshLambertMaterial({
                vertexColors: true, side: THREE.DoubleSide, fog: false,
            }));
            const mesh = new THREE.Mesh(g, mat);
            mesh.frustumCulled = false;
            mesh.renderOrder = 1;
            scene.add(mesh);
            sys.mesh = mesh;
        }
    }
}
