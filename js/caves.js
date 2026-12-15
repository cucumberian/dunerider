const CAVE_VOX_BASE = 8192, CAVE_VOX_BIAS = 4096;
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
        this.scene = null;
        this._mat = null;
        this._caveTexObj = null;
        // live worm-bored tunnels: the worm mines capsules along its own
        // underground trajectory; the tunnel grows while you play.
        this.dyn = {
            cap: 1600, step: 4.0, VS: 2.0, CH: 32,
            segs: [], entrances: [], sealed: [],
            dives: 0, openDives: 0, sealedDives: 0,
            prevOpen: false, closedStreak: 0, capped: false,
            mining: false, chain: null,
            field: new Map(), chunks: new Map(), chunkBlocks: new Map(),
            dirty: new Set(), meshCount: 0, totalVerts: 0, totalFaces: 0,
            seed: 0x51a7,
        };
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
            // entrance throat: extend the SDF pipe up the carved trench all
            // the way to the surface (open mouth, rideable in and out)
            if (sys.ramp) {
                const rp = sys.ramp.pts, rr = sys.ramp.radii;
                sys.ramp.segs = [];
                for (let i = 0; i + 1 < rp.length; i++) {
                    const a = rp[i], b = rp[i + 1];
                    const dx = b.x - a.x, dy = b.y - a.y, dz = b.z - a.z;
                    const len2 = dx * dx + dy * dy + dz * dz || 1e-9;
                    const seg = { ax: a.x, ay: a.y, az: a.z, dx, dy, dz, len2,
                                  ra: rr[i], rb: rr[i + 1], rmax: Math.max(rr[i], rr[i + 1]) };
                    seg.openA = true;   // every ramp segment: no backward sphere caps
                    this.segments.push(seg);
                    sys.ramp.segs.push(seg);
                }
            }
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
        const rampPts = [], rampRadii = [];
        // --- open entrance trench (carved in the terrain heightfield) -----
        while (true) {
            const P = this._local(sys, x, y, depth);
            const dir = P.clone().normalize();
            const drop = depth + R_T;           // tube bottom below the surface
            rampPts.push(P); rampRadii.push(R_T);
            if (drop > 0.05) {
                const bs = 0.45;
                const reach = R_T + Math.max(0, depth) / bs + 2;
                const pit = { dir, radiusM: reach, depth: drop, open: true, sys: si,
                              tubeR: R_T, axisDepth: depth, bankSlope: bs };
                this.pits.push(pit); openPits.push(pit);
            }
            if (s >= openLen - 1e-3) break;
            const adv = Math.min(step, openLen - s);
            x += Math.cos(th) * adv; y += Math.sin(th) * adv;
            depth += slope0 * adv; s += adv;
        }
        const mouth = this._local(sys, x, y, depth);
        sys.ramp = { pts: rampPts, radii: rampRadii };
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
        const drops = this._pitDrops(this.pits);
        this._applyDrops(planet, drops, false);
    }

    _pitDrops(pits) {
        const drops = new Map();
        const N = this.planet.N, R = this.planet.R;
        const cellArc = (R * Math.PI / 2) / (N - 1);
        const tmp = new THREE.Vector3();
        for (const pit of pits) {
            const f = this.planet._faceOf(pit.dir);
            const [fu, fv] = this.planet._faceUV(pit.dir, f);
            const cx = (fu * 0.5 + 0.5) * (N - 1), cy = (fv * 0.5 + 0.5) * (N - 1);
            const open = !!pit.tubeR;
            const bs = pit.bankSlope || 0.45;
            const reach = open ? pit.tubeR + Math.max(0, pit.axisDepth) / bs + 2
                               : pit.radiusM;
            const cells = Math.ceil(reach / cellArc) + 1;
            const i0 = Math.max(0, Math.floor(cx - cells)), i1 = Math.min(N - 1, Math.ceil(cx + cells));
            const j0 = Math.max(0, Math.floor(cy - cells)), j1 = Math.min(N - 1, Math.ceil(cy + cells));
            for (let j = j0; j <= j1; j++) {
                for (let i = i0; i <= i1; i++) {
                    this.planet._cellDir(f, i, j, tmp);
                    const ang = Math.acos(THREE.MathUtils.clamp(tmp.dot(pit.dir), -1, 1)) * R;
                    let d;
                    if (open) {
                        // open entrance: floor follows the round tunnel wall
                        // (so surface and SDF meet without a step), outer
                        // banks are a gentle constant ~24 deg slope
                        const Rt = pit.tubeR, ad = pit.axisDepth;
                        if (ang <= Rt) d = ad + Math.sqrt(Math.max(0, Rt * Rt - ang * ang));
                        else d = ad - bs * (ang - Rt);
                    } else {
                        const q = ang / pit.radiusM;
                        if (q >= 1) continue;
                        d = pit.depth * (1 - THREE.MathUtils.smoothstep(q, 0.45, 1.0));
                    }
                    if (d <= 0.01) continue;
                    const key = f * (N * N) + j * N + i;
                    const prev = drops.get(key);
                    if (prev === undefined || d > prev) drops.set(key, d);
                }
            }
        }
        return drops;
    }

    _applyDrops(planet, drops, live) {
        const N = planet.N;
        for (const [key, d] of drops) {
            const f = Math.floor(key / (N * N));
            const k = key - f * (N * N);
            planet.heights[f][k] -= d;
        }
        if (live && planet.chunks && planet.chunks.size) {
            const NC = N / planet.CCELLS;
            for (const key of drops.keys()) {
                const f = Math.floor(key / (N * N));
                const k = key - f * (N * N);
                const j = Math.floor(k / N), i = k - j * N;
                const ch = planet.chunks.get(planet._chunkKey(f,
                    Math.min(NC - 1, Math.floor(i / planet.CCELLS)),
                    Math.min(NC - 1, Math.floor(j / planet.CCELLS))));
                if (ch) ch.dirty = true;
            }
            // keep coarse bounds roughly honest for camera/sky margins
            planet.hMin -= 12; planet.hMax += 4;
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
            // an open throat segment simply stops at its start plane: beyond
            // it there is no rock wall/bowl, so the bike can ride out onto
            // the surface instead of being turned back by a sphere cap
            if (s.openA && t < 0) continue;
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
        // SDF cave volume only binds near/under the ground. If the bike is
        // clearly airborne in open air above the terrain (> 2.5 m), the open
        // tunnel mouth must let it go: otherwise the SDF tube keeps holding
        // it and acts like a bowl. Near the carved trench floor (terrain and
        // tunnel bottom coincide) cave physics still engages for entry.
        if (best > -1.25) {
            const rr = Math.hypot(p.x, p.y, p.z) || 1;
            const qd = this._qDir || (this._qDir = new THREE.Vector3());
            qd.set(p.x / rr, p.y / rr, p.z / rr);
            if (rr > this.planet.radiusAt(qd) + 2.5) best = Math.min(best, -1.3);
        }
        out.air = best; out.nx = bnx; out.ny = bny; out.nz = bnz;
        out.cx = bx; out.cy = by; out.cz = bz;
        return out;
    }

    // Voxel wall colour shared by static and live worm caves:
    // sandstone/basalt bands + depth darkening; the floor (inward normal
    // pointing along planet-up) goes much darker, the ceiling is spice.
    _caveColor(px, py, pz, nx, ny, nz, surfR) {
        const rr = Math.hypot(px, py, pz) || 1;
        const rdx = px / rr, rdy = py / rr, rdz = pz / rr;
        const dep = Math.max(0, surfR - rr);
        const nz1 = Math.sin(px * 0.021 + pz * 0.017 + py * 0.013) * 0.5 + 0.5;
        const band = 0.5 + 0.5 * Math.sin(rr * 0.13 + nz1 * 2.0);
        const depthF = Math.max(0.34, Math.min(0.78, 0.42 + 0.30 * Math.exp(-dep / 55)));
        const mott = 0.86 + 0.24 * Math.abs((Math.sin(px * 12.9898 + py * 78.233 + pz * 37.719) * 43758.5453) % 1);
        let cr = (0.62 * (1 - band) + 0.44 * band) * depthF * mott;
        let cg = (0.48 * (1 - band) + 0.36 * band) * depthF * mott;
        let cb = (0.35 * (1 - band) + 0.29 * band) * depthF * mott;
        const vert = -(nx * rdx + ny * rdy + nz * rdz); // +1 ceiling, -1 floor
        const topK = THREE.MathUtils.smoothstep(vert, 0.05, 0.75);
        const darkK = THREE.MathUtils.smoothstep(-vert, 0.05, 0.75);
        if (topK > 0) {
            cr = cr * (1 - topK) + 0.96 * topK;   // spice ceiling
            cg = cg * (1 - topK) + 0.68 * topK;
            cb = cb * (1 - topK) + 0.24 * topK;
        }
        if (darkK > 0) {
            const k = 1 - 0.68 * darkK;           // dark floor
            cr *= k; cg *= k; cb *= k;
        }
        return [cr, cg, cb];
    }

    // Coarse voxel mesh of every underground void (inward-facing walls).
    // Voxel look fits the PS1 terrain; physics stays smooth (query()).
    buildMeshes(scene) {
        const planet = this.planet, VS = 2.0;
        for (const sys of this.systems) {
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
            const gx0 = Math.floor(mnx / VS) - 2, gx1 = Math.ceil(mxx / VS) + 2;
            const gy0 = Math.floor(mny / VS) - 2, gy1 = Math.ceil(mxy / VS) + 2;
            const gz0 = Math.floor(mnz / VS) - 2, gz1 = Math.ceil(mxz / VS) + 2;
            const nx = gx1 - gx0 + 1, ny = gy1 - gy0 + 1, nz = gz1 - gz0 + 1;
            const total = nx * ny * nz;
            if (total > 8000000 || total <= 0) continue;
            const field = new Float32Array(total).fill(-1e9);
            const raster = (ax, ay, az, dx, dy, dz, len2, ra, rb) => {
                const rmax = Math.max(ra, rb);
                const i0 = Math.max(0, Math.floor((Math.min(ax, ax + dx) - rmax) / VS) - gx0);
                const i1 = Math.min(nx - 1, Math.ceil((Math.max(ax, ax + dx) + rmax) / VS) - gx0);
                const j0 = Math.max(0, Math.floor((Math.min(ay, ay + dy) - rmax) / VS) - gy0);
                const j1 = Math.min(ny - 1, Math.ceil((Math.max(ay, ay + dy) + rmax) / VS) - gy0);
                const k0 = Math.max(0, Math.floor((Math.min(az, az + dz) - rmax) / VS) - gz0);
                const k1 = Math.min(nz - 1, Math.ceil((Math.max(az, az + dz) + rmax) / VS) - gz0);
                for (let k = k0; k <= k1; k++) {
                    const pz = (gz0 + k) * VS;
                    for (let j = j0; j <= j1; j++) {
                        const py = (gy0 + j) * VS;
                        for (let i = i0; i <= i1; i++) {
                            const px = (gx0 + i) * VS;
                            const vx = px - ax, vy = py - ay, vz = pz - az;
                            let t = (vx * dx + vy * dy + vz * dz) / (len2 || 1);
                            if (t < 0) t = 0; else if (t > 1) t = 1;
                            const ex = px - (ax + dx * t), ey = py - (ay + dy * t), ez = pz - (az + dz * t);
                            const rad = ra + (rb - ra) * t;
                            const f = rad - Math.sqrt(ex * ex + ey * ey + ez * ez);
                            const id = (k * ny + j) * nx + i;
                            if (f > field[id]) field[id] = f;
                        }
                    }
                }
            };
            for (const path of sys.paths) {
                if (!path.main && !path.branch) continue;
                const pts = path.pts, rad = path.radii;
                for (let i = 0; i + 1 < pts.length; i++) {
                    const a = pts[i], b = pts[i + 1];
                    raster(a.x, a.y, a.z, b.x - a.x, b.y - a.y, b.z - a.z,
                           (b.x - a.x) ** 2 + (b.y - a.y) ** 2 + (b.z - a.z) ** 2, rad[i], rad[i + 1]);
                }
            }
            if (sys.ramp) {
                const pts = sys.ramp.pts, rad = sys.ramp.radii;
                for (let i = 0; i + 1 < pts.length; i++) {
                    const a = pts[i], b = pts[i + 1];
                    raster(a.x, a.y, a.z, b.x - a.x, b.y - a.y, b.z - a.z,
                           (b.x - a.x) ** 2 + (b.y - a.y) ** 2 + (b.z - a.z) ** 2, rad[i], rad[i + 1]);
                }
            }
            for (const sp of sys.spheres) raster(sp.x, sp.y, sp.z, 0, 0, 0, 1, sp.r, sp.r);
            // clip the cave volume at the planet surface: the entrance stays a
            // carved terrain trench instead of a smooth dome/egg poking out
            {
                const dir = new THREE.Vector3();
                for (let k = 0; k < nz; k++) {
                    const pz = (gz0 + k) * VS;
                    for (let j = 0; j < ny; j++) {
                        const py = (gy0 + j) * VS;
                        for (let i = 0; i < nx; i++) {
                            const id = (k * ny + j) * nx + i;
                            const f = field[id];
                            if (f <= -VS * 2.0) continue;
                            const px = (gx0 + i) * VS;
                            const rr = Math.hypot(px, py, pz) || 1;
                            dir.set(px / rr, py / rr, pz / rr);
                            if (rr > planet.radiusAt(dir) + 0.05) field[id] = -1e9;
                        }
                    }
                }
            }
            const getF = (ix, iy, iz) => {
                const i = ix - gx0, j = iy - gy0, k = iz - gz0;
                if (i < 0 || i >= nx || j < 0 || j >= ny || k < 0 || k >= nz) return -1e9;
                return field[(k * ny + j) * nx + i];
            };
            const md = this._netsBuild(getF, [gx0, gy0, gz0], [nx - 1, ny - 1, nz - 1],
                                       [gx0, gy0, gz0], [nx - 1, ny - 1, nz - 1], VS);
            if (!md.pos.length) continue;
            const col = this._colorVerts(md.pos, md.nor);
            const g = new THREE.BufferGeometry();
            g.setAttribute('position', new THREE.BufferAttribute(md.pos, 3));
            g.setAttribute('normal', new THREE.BufferAttribute(md.nor, 3));
            g.setAttribute('color', new THREE.BufferAttribute(col, 3));
            g.setAttribute('uv', new THREE.BufferAttribute(this._uvVerts(md.pos, md.nor), 2));
            g.setIndex(md.idx);
            g.computeBoundingSphere();
            const mat = this._caveMat();
            const mesh = new THREE.Mesh(g, mat);
            mesh.frustumCulled = false;
            mesh.renderOrder = 1;
            scene.add(mesh);
            sys.mesh = mesh;
        }
        this.scene = scene;
    }

    // Smooth isosurface extraction (surface nets) from a signed voxel field
    // f > 0 = cave air, f < 0 = rock. Every 2x2x2 block crossing zero gets
    // one shared vertex (average of edge crossings) and a smooth normal from
    // the field gradient, so the walls are continuous like the planet mesh
    // instead of cube faces.
    _netsBuild(getF, bmin, bcnt, omin, ocnt, VS) {
        const bx0 = bmin[0], by0 = bmin[1], bz0 = bmin[2];
        const bnx = bcnt[0], bny = bcnt[1], bnz = bcnt[2];
        const totalB = bnx * bny * bnz;
        const pos = [], nor = [];
        if (totalB <= 0) return { pos: new Float32Array(0), nor: new Float32Array(0), idx: [] };
        const vid = new Int32Array(totalB).fill(-1);
        const flags = new Uint8Array(totalB);
        const lid = (x, y, z) => (x - bx0) + (y - by0) * bnx + (z - bz0) * bnx * bny;
        const CORN = [[0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 0], [0, 0, 1], [1, 0, 1], [0, 1, 1], [1, 1, 1]];
        const EDGES = [[0, 1], [2, 3], [4, 5], [6, 7], [0, 2], [1, 3], [4, 6], [5, 7], [0, 4], [1, 5], [2, 6], [3, 7]];
        for (let bk = bz0; bk < bz0 + bnz; bk++) {
            for (let bj = by0; bj < by0 + bny; bj++) {
                for (let bi = bx0; bi < bx0 + bnx; bi++) {
                    const f0 = getF(bi, bj, bk), f1 = getF(bi + 1, bj, bk),
                          f2 = getF(bi, bj + 1, bk), f3 = getF(bi + 1, bj + 1, bk),
                          f4 = getF(bi, bj, bk + 1), f5 = getF(bi + 1, bj, bk + 1),
                          f6 = getF(bi, bj + 1, bk + 1), f7 = getF(bi + 1, bj + 1, bk + 1);
                    const m0 = f0 > 0 ? 1 : 0, m1 = f1 > 0 ? 1 : 0, m2 = f2 > 0 ? 1 : 0, m3 = f3 > 0 ? 1 : 0,
                          m4 = f4 > 0 ? 1 : 0, m5 = f5 > 0 ? 1 : 0, m6 = f6 > 0 ? 1 : 0, m7 = f7 > 0 ? 1 : 0;
                    const mask = m0 | m1 << 1 | m2 << 2 | m3 << 3 | m4 << 4 | m5 << 5 | m6 << 6 | m7 << 7;
                    if (mask === 0 || mask === 255) continue;
                    const id = lid(bi, bj, bk);
                    let fl = 0;
                    if (m0 !== m1) fl |= 1 | (m1 ? 8 : 0);
                    if (m0 !== m2) fl |= 2 | (m2 ? 16 : 0);
                    if (m0 !== m4) fl |= 4 | (m4 ? 32 : 0);
                    flags[id] = fl;
                    const fs = [f0, f1, f2, f3, f4, f5, f6, f7];
                    let ax = 0, ay = 0, az = 0, cnt = 0;
                    for (let e = 0; e < 12; e++) {
                        const ea = EDGES[e][0], eb = EDGES[e][1];
                        const fa = fs[ea], fb = fs[eb];
                        if ((fa > 0) === (fb > 0)) continue;
                        const t = fa / (fa - fb);
                        const ca = CORN[ea], cb = CORN[eb];
                        ax += (bi + ca[0] + (cb[0] - ca[0]) * t) * VS;
                        ay += (bj + ca[1] + (cb[1] - ca[1]) * t) * VS;
                        az += (bk + ca[2] + (cb[2] - ca[2]) * t) * VS;
                        cnt++;
                    }
                    if (!cnt) continue;
                    let gx = (f1 + f3 + f5 + f7) - (f0 + f2 + f4 + f6);
                    let gy = (f2 + f3 + f6 + f7) - (f0 + f1 + f4 + f5);
                    let gz = (f4 + f5 + f6 + f7) - (f0 + f1 + f2 + f3);
                    let gl = Math.sqrt(gx * gx + gy * gy + gz * gz);
                    if (gl < 1e-9) {
                        gx = ax; gy = ay; gz = az;
                        gl = Math.sqrt(gx * gx + gy * gy + gz * gz) || 1;
                    }
                    const vi = pos.length / 3;
                    pos.push(ax / cnt, ay / cnt, az / cnt);
                    nor.push(gx / gl, gy / gl, gz / gl);
                    vid[id] = vi;
                }
            }
        }
        const idx = [];
        const getVid = (x, y, z) => {
            if (x < bx0 || x >= bx0 + bnx || y < by0 || y >= by0 + bny || z < bz0 || z >= bz0 + bnz) return -1;
            return vid[(x - bx0) + (y - by0) * bnx + (z - bz0) * bnx * bny];
        };
        const pushQuad = (a, b, c, d, dx, dy, dz) => {
            if (a < 0 || b < 0 || c < 0 || d < 0) return;
            const ax = pos[a * 3], ay = pos[a * 3 + 1], az = pos[a * 3 + 2];
            const e1x = pos[b * 3] - ax, e1y = pos[b * 3 + 1] - ay, e1z = pos[b * 3 + 2] - az;
            const e2x = pos[c * 3] - ax, e2y = pos[c * 3 + 1] - ay, e2z = pos[c * 3 + 2] - az;
            const nx = e1y * e2z - e1z * e2y, ny = e1z * e2x - e1x * e2z, nz = e1x * e2y - e1y * e2x;
            if (nx * dx + ny * dy + nz * dz < 0) idx.push(a, c, b, a, d, c);
            else idx.push(a, b, c, a, c, d);
        };
        const ox0 = omin[0], oy0 = omin[1], oz0 = omin[2];
        const ocx = ocnt[0], ocy = ocnt[1], ocz = ocnt[2];
        for (let bk = oz0; bk < oz0 + ocz; bk++) {
            for (let bj = oy0; bj < oy0 + ocy; bj++) {
                for (let bi = ox0; bi < ox0 + ocx; bi++) {
                    const fl = flags[lid(bi, bj, bk)];
                    if (!fl) continue;
                    if (fl & 1) {
                        pushQuad(getVid(bi, bj - 1, bk - 1), getVid(bi, bj, bk - 1),
                                 getVid(bi, bj, bk), getVid(bi, bj - 1, bk),
                                 (fl & 8) ? 1 : -1, 0, 0);
                    }
                    if (fl & 2) {
                        pushQuad(getVid(bi - 1, bj, bk - 1), getVid(bi, bj, bk - 1),
                                 getVid(bi, bj, bk), getVid(bi - 1, bj, bk),
                                 0, (fl & 16) ? 1 : -1, 0);
                    }
                    if (fl & 4) {
                        pushQuad(getVid(bi - 1, bj - 1, bk), getVid(bi, bj - 1, bk),
                                 getVid(bi, bj, bk), getVid(bi - 1, bj, bk),
                                 0, 0, (fl & 32) ? 1 : -1);
                    }
                }
            }
        }
        return { pos: new Float32Array(pos), nor: new Float32Array(nor), idx };
    }

    _caveTex() {
        if (this._caveTexObj) return this._caveTexObj;
        const c = document.createElement('canvas');
        c.width = c.height = 32;
        const ctx = c.getContext('2d');
        const img = ctx.createImageData(32, 32);
        let seed = 918273;
        const rnd = () => {
            seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0;
            return seed / 4294967296;
        };
        for (let y = 0; y < 32; y++) {
            for (let x = 0; x < 32; x++) {
                const p = y * 32 + x;
                const r = rnd();
                const tile = Math.sin(Math.floor(y / 4) * 1.7 + Math.floor(x / 4) * 0.9) * 0.5 + 0.5;
                const strata = Math.sin(y * 0.8 + Math.sin(x * 0.35) * 1.5) * 0.5 + 0.5;
                const crack = ((x % 8 === 0 && r < 0.55) || (y % 8 === 0 && r < 0.35)) ? -34 : 0;
                const speck = r > 0.9 ? -26 : (r < 0.08 ? 18 : 0);
                let v = 205 + tile * 18 + strata * 20 + crack + speck + (r - 0.5) * 18;
                v = Math.max(118, Math.min(255, v));
                img.data[p * 4] = v;
                img.data[p * 4 + 1] = v * 0.92;
                img.data[p * 4 + 2] = v * 0.78;
                img.data[p * 4 + 3] = 255;
            }
        }
        ctx.putImageData(img, 0, 0);
        const tex = new THREE.CanvasTexture(c);
        tex.magFilter = tex.minFilter = THREE.NearestFilter;
        tex.wrapS = tex.wrapT = THREE.RepeatWrapping;
        this._caveTexObj = tex;
        return tex;
    }

    _caveMat() {
        if (this._mat) return this._mat;
        const mat = new THREE.MeshLambertMaterial({
            map: this._caveTex(), vertexColors: true,
            side: THREE.DoubleSide, fog: false,
        });
        // PS1 vertex snapping like the planet terrain material
        mat.onBeforeCompile = (sh) => {
            sh.uniforms.uSnapRes = { value: this.planet._snapRes || new THREE.Vector2(640, 360) };
            sh.vertexShader = sh.vertexShader.replace('void main() {',
                'uniform vec2 uSnapRes;\nvoid main() {'
            ).replace('#include <project_vertex>',
                `#include <project_vertex>
                 {
                     if (abs(gl_Position.w) > 1e-5) {
                         vec2 grid = 0.5 * uSnapRes / ` + Math.max(0.001, CFG.SNAP).toFixed(6) + `;
                         vec2 ndc = gl_Position.xy / gl_Position.w;
                         ndc = floor(ndc * grid + 0.5) / grid;
                         gl_Position.xy = ndc * gl_Position.w;
                     }
                 }`
            );
        };
        this._mat = mat;
        return mat;
    }

    _uvVerts(pos, nor) {
        const n = pos.length / 3;
        const uv = new Float32Array(n * 2);
        for (let v = 0; v < n; v++) {
            const x = pos[v * 3], y = pos[v * 3 + 1], z = pos[v * 3 + 2];
            const nx = Math.abs(nor[v * 3]), ny = Math.abs(nor[v * 3 + 1]), nz = Math.abs(nor[v * 3 + 2]);
            let u, w;
            if (nx >= ny && nx >= nz) { u = z; w = y; }
            else if (ny >= nz) { u = x; w = z; }
            else { u = x; w = y; }
            uv[v * 2] = u / 6; uv[v * 2 + 1] = w / 6;
        }
        return uv;
    }

    _colorVerts(pos, nor) {
        const col = new Float32Array(pos.length);
        const dir = new THREE.Vector3();
        for (let v = 0; v < pos.length / 3; v++) {
            const x = pos[v * 3], y = pos[v * 3 + 1], z = pos[v * 3 + 2];
            const rr = Math.hypot(x, y, z) || 1;
            dir.set(x / rr, y / rr, z / rr);
            const surfR = this.planet.radiusAt(dir);
            const cc = this._caveColor(x, y, z, nor[v * 3], nor[v * 3 + 1], nor[v * 3 + 2], surfR);
            col[v * 3] = cc[0]; col[v * 3 + 1] = cc[1]; col[v * 3 + 2] = cc[2];
        }
        return col;
    }

    // ---- live worm-bored tunnels -----------------------------------------
    _dynRnd() {
        const d = this.dyn;
        d.seed = (Math.imul(d.seed, 1664525) + 1013904223) >>> 0;
        return d.seed / 4294967296;
    }

    _dynStartChain() {
        this.dyn.chain = { last: null, r: 0, lastWorm: null, openNext: false };
    }

    _dynEnc(ix, iy, iz) {
        const B = CAVE_VOX_BASE, O = CAVE_VOX_BIAS;
        return (ix + O) + (iy + O) * B + (iz + O) * B * B;
    }

    _dynDecode(key) {
        const B = CAVE_VOX_BASE, O = CAVE_VOX_BIAS;
        const ix = (key % B) - O;
        const t = Math.floor(key / B);
        const iy = (t % B) - O;
        const iz = Math.floor(t / B) - O;
        return [ix, iy, iz];
    }

    // Rasterise one SDF capsule into the live voxel occupancy set (2 m cells)
    // and mark the affected voxel chunks dirty. Geometry is rebuilt from the
    // voxels, exactly like the static cave meshes — no polygon tube.
    _dynRasterCapsule(a, b, ra, rb) {
        const d = this.dyn, VS = d.VS, F = d.field, BAND = VS * 2.5;
        const ax = a.x, ay = a.y, az = a.z;
        const dx = b.x - ax, dy = b.y - ay, dz = b.z - az;
        const len2 = dx * dx + dy * dy + dz * dz || 1e-9;
        const rmax = Math.max(ra, rb);
        const ix0 = Math.floor((Math.min(ax, ax + dx) - rmax) / VS);
        const ix1 = Math.ceil((Math.max(ax, ax + dx) + rmax) / VS);
        const iy0 = Math.floor((Math.min(ay, ay + dy) - rmax) / VS);
        const iy1 = Math.ceil((Math.max(ay, ay + dy) + rmax) / VS);
        const iz0 = Math.floor((Math.min(az, az + dz) - rmax) / VS);
        const iz1 = Math.ceil((Math.max(az, az + dz) + rmax) / VS);
        const keep = -VS * 2.2;
        const near = new Map();
        for (let iz = iz0; iz <= iz1; iz++) {
            const pz = iz * VS;
            for (let iy = iy0; iy <= iy1; iy++) {
                const py = iy * VS;
                for (let ix = ix0; ix <= ix1; ix++) {
                    const px = ix * VS;
                    const vx = px - ax, vy = py - ay, vz = pz - az;
                    let t = (vx * dx + vy * dy + vz * dz) / len2;
                    if (t < 0) t = 0; else if (t > 1) t = 1;
                    const ex = px - (ax + dx * t), ey = py - (ay + dy * t), ez = pz - (az + dz * t);
                    const rad = ra + (rb - ra) * t;
                    const f = rad - Math.sqrt(ex * ex + ey * ey + ez * ez);
                    if (f <= keep) continue;
                    const key = this._dynEnc(ix, iy, iz);
                    const prev = F.get(key);
                    if (prev !== undefined && f <= prev) continue;
                    F.set(key, f);
                    // only samples near the rock/air boundary (old or new)
                    if ((f <= BAND && f > -BAND) ||
                        (prev !== undefined && prev <= BAND && prev > -BAND)) {
                        near.set(key, [ix, iy, iz]);
                    }
                }
            }
        }
        if (near.size) {
            const seenBlocks = new Set();
            for (const p of near.values()) this._dynNearBlocks(p[0], p[1], p[2], seenBlocks);
        }
    }

    // Recompute the 2x2x2 blocks touching one grid sample and update every
    // chunk whose computed block range contains them.
    _dynNearBlocks(ix, iy, iz, seenBlocks) {
        const d = this.dyn, CH = d.CH, F = d.field;
        const getF = (x, y, z) => {
            const v = F.get(this._dynEnc(x, y, z));
            return v === undefined ? -1e9 : v;
        };
        const B = CAVE_VOX_BASE, O = CAVE_VOX_BIAS;
        for (let bi = ix - 1; bi <= ix; bi++) {
            for (let bj = iy - 1; bj <= iy; bj++) {
                for (let bk = iz - 1; bk <= iz; bk++) {
                    const bkey = (bi + O) + (bj + O) * B + (bk + O) * B * B;
                    if (seenBlocks.has(bkey)) continue;
                    seenBlocks.add(bkey);
                    const f0 = getF(bi, bj, bk), f1 = getF(bi + 1, bj, bk),
                          f2 = getF(bi, bj + 1, bk), f3 = getF(bi + 1, bj + 1, bk),
                          f4 = getF(bi, bj, bk + 1), f5 = getF(bi + 1, bj, bk + 1),
                          f6 = getF(bi, bj + 1, bk + 1), f7 = getF(bi + 1, bj + 1, bk + 1);
                    const m0 = f0 > 0 ? 1 : 0, m1 = f1 > 0 ? 1 : 0, m2 = f2 > 0 ? 1 : 0, m3 = f3 > 0 ? 1 : 0,
                          m4 = f4 > 0 ? 1 : 0, m5 = f5 > 0 ? 1 : 0, m6 = f6 > 0 ? 1 : 0, m7 = f7 > 0 ? 1 : 0;
                    const mask = m0 | m1 << 1 | m2 << 2 | m3 << 3 | m4 << 4 | m5 << 5 | m6 << 6 | m7 << 7;
                    const mixed = mask !== 0 && mask !== 255;
                    let fl = 0;
                    if (mixed) {
                        if (m0 !== m1) fl |= 1 | (m1 ? 8 : 0);
                        if (m0 !== m2) fl |= 2 | (m2 ? 16 : 0);
                        if (m0 !== m4) fl |= 4 | (m4 ? 32 : 0);
                    }
                    const cxs = [Math.floor(bi / CH), Math.floor((bi + 1) / CH)];
                    const cys = [Math.floor(bj / CH), Math.floor((bj + 1) / CH)];
                    const czs = [Math.floor(bk / CH), Math.floor((bk + 1) / CH)];
                    for (let a1 = 0; a1 < 2; a1++) for (let b1 = 0; b1 < 2; b1++) for (let c1 = 0; c1 < 2; c1++) {
                        const ck = cxs[a1] + ',' + cys[b1] + ',' + czs[c1];
                        let cm = d.chunkBlocks.get(ck);
                        if (mixed) {
                            if (!cm) { cm = new Map(); d.chunkBlocks.set(ck, cm); }
                            cm.set(bkey, fl);
                        } else if (cm) {
                            cm.delete(bkey);
                        }
                        d.dirty.add(ck);
                    }
                }
            }
        }
    }

    _dynAddPoint(p, r, tangentHint, newChain) {
        const d = this.dyn;
        if (!d.chain || newChain) this._dynStartChain();
        const ch = d.chain;
        if (ch.last && !newChain) {
            const a = ch.last;
            const dx = p.x - a.x, dy = p.y - a.y, dz = p.z - a.z;
            const len2 = dx * dx + dy * dy + dz * dz;
            if (len2 > 1e-6 && d.segs.length < d.cap) {
                const seg = { ax: a.x, ay: a.y, az: a.z, dx, dy, dz, len2,
                              ra: ch.r, rb: r, rmax: Math.max(ch.r, r) };
                if (ch.openNext) { seg.openA = true; ch.openNext = false; }
                this.segments.push(seg);
                d.segs.push(seg);
                this._dynRasterCapsule(a, p, ch.r, r);
            }
        }
        ch.last = p.clone(); ch.r = r;
    }

    // Rebuild one live voxel chunk from its active surface blocks only.
    _dynBuildChunk(ck) {
        const d = this.dyn, VS = d.VS, CH = d.CH, F = d.field;
        const cc = ck.split(',');
        const cx = parseInt(cc[0], 10), cy = parseInt(cc[1], 10), cz = parseInt(cc[2], 10);
        const x0 = cx * CH, y0 = cy * CH, z0 = cz * CH;
        let rec = d.chunks.get(ck);
        if (!rec) { rec = { mesh: null, faces: 0, verts: 0 }; d.chunks.set(ck, rec); }
        const cm = d.chunkBlocks.get(ck);
        if (!cm || cm.size === 0) {
            if (rec.mesh) rec.mesh.visible = false;
            rec.faces = 0; rec.verts = 0;
            return;
        }
        const planet = this.planet, clipCache = new Map(), cdir = new THREE.Vector3();
        const getF = (ix, iy, iz) => {
            const k = this._dynEnc(ix, iy, iz);
            if (clipCache.has(k)) return clipCache.get(k);
            let v = F.get(k);
            if (v === undefined) v = -1e9;
            else if (v > -VS * 2.0) {
                const px = ix * VS, py = iy * VS, pz = iz * VS;
                const rr = Math.hypot(px, py, pz) || 1;
                cdir.set(px / rr, py / rr, pz / rr);
                if (rr > planet.radiusAt(cdir) + 0.05) v = -1e9;
            }
            clipCache.set(k, v);
            return v;
        };
        const pos = [], nor = [], vids = new Map();
        const CORN = [[0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 0], [0, 0, 1], [1, 0, 1], [0, 1, 1], [1, 1, 1]];
        const EDGES = [[0, 1], [2, 3], [4, 5], [6, 7], [0, 2], [1, 3], [4, 6], [5, 7], [0, 4], [1, 5], [2, 6], [3, 7]];
        for (const [bkey, fl] of cm) {
            const [bi, bj, bk] = this._dynDecode(bkey);
            const fs = [getF(bi, bj, bk), getF(bi + 1, bj, bk), getF(bi, bj + 1, bk), getF(bi + 1, bj + 1, bk),
                        getF(bi, bj, bk + 1), getF(bi + 1, bj, bk + 1), getF(bi, bj + 1, bk + 1), getF(bi + 1, bj + 1, bk + 1)];
            let ax = 0, ay = 0, az = 0, cnt = 0;
            for (let e = 0; e < 12; e++) {
                const ea = EDGES[e][0], eb = EDGES[e][1];
                const fa = fs[ea], fb = fs[eb];
                if ((fa > 0) === (fb > 0)) continue;
                const t = fa / (fa - fb);
                const ca = CORN[ea], cb = CORN[eb];
                ax += (bi + ca[0] + (cb[0] - ca[0]) * t) * VS;
                ay += (bj + ca[1] + (cb[1] - ca[1]) * t) * VS;
                az += (bk + ca[2] + (cb[2] - ca[2]) * t) * VS;
                cnt++;
            }
            if (!cnt) continue;
            let gx = (fs[1] + fs[3] + fs[5] + fs[7]) - (fs[0] + fs[2] + fs[4] + fs[6]);
            let gy = (fs[2] + fs[3] + fs[6] + fs[7]) - (fs[0] + fs[1] + fs[4] + fs[5]);
            let gz = (fs[4] + fs[5] + fs[6] + fs[7]) - (fs[0] + fs[1] + fs[2] + fs[3]);
            let gl = Math.sqrt(gx * gx + gy * gy + gz * gz);
            if (gl < 1e-9) { gx = ax; gy = ay; gz = az; gl = Math.sqrt(gx * gx + gy * gy + gz * gz) || 1; }
            const vi = pos.length / 3;
            pos.push(ax / cnt, ay / cnt, az / cnt);
            nor.push(gx / gl, gy / gl, gz / gl);
            vids.set(bkey, vi);
        }
        const idx = [];
        const bkeyAt = (x, y, z) => this._dynEnc(x, y, z);
        const pushQuad = (a, b, c, dd, dx, dy, dz) => {
            if (a === undefined || b === undefined || c === undefined || dd === undefined) return;
            const ax = pos[a * 3], ay = pos[a * 3 + 1], az = pos[a * 3 + 2];
            const e1x = pos[b * 3] - ax, e1y = pos[b * 3 + 1] - ay, e1z = pos[b * 3 + 2] - az;
            const e2x = pos[c * 3] - ax, e2y = pos[c * 3 + 1] - ay, e2z = pos[c * 3 + 2] - az;
            const nx = e1y * e2z - e1z * e2y, ny = e1z * e2x - e1x * e2z, nz = e1x * e2y - e1y * e2x;
            if (nx * dx + ny * dy + nz * dz < 0) idx.push(a, c, b, a, dd, c);
            else idx.push(a, b, c, a, c, dd);
        };
        for (const [bkey, fl] of cm) {
            const [bi, bj, bk] = this._dynDecode(bkey);
            if (bi < x0 || bi >= x0 + CH || bj < y0 || bj >= y0 + CH || bk < z0 || bk >= z0 + CH) continue;
            if (fl & 1) {
                pushQuad(vids.get(bkeyAt(bi, bj - 1, bk - 1)), vids.get(bkeyAt(bi, bj, bk - 1)),
                         vids.get(bkey), vids.get(bkeyAt(bi, bj - 1, bk)),
                         (fl & 8) ? 1 : -1, 0, 0);
            }
            if (fl & 2) {
                pushQuad(vids.get(bkeyAt(bi - 1, bj, bk - 1)), vids.get(bkeyAt(bi, bj, bk - 1)),
                         vids.get(bkey), vids.get(bkeyAt(bi - 1, bj, bk)),
                         0, (fl & 16) ? 1 : -1, 0);
            }
            if (fl & 4) {
                pushQuad(vids.get(bkeyAt(bi - 1, bj - 1, bk)), vids.get(bkeyAt(bi, bj - 1, bk)),
                         vids.get(bkey), vids.get(bkeyAt(bi - 1, bj, bk)),
                         0, 0, (fl & 32) ? 1 : -1);
            }
        }
        if (!pos.length) {
            if (rec.mesh) rec.mesh.visible = false;
            rec.faces = 0; rec.verts = 0;
            return;
        }
        const posF = new Float32Array(pos), norF = new Float32Array(nor);
        const col = this._colorVerts(posF, norF);
        const g = new THREE.BufferGeometry();
        g.setAttribute('position', new THREE.BufferAttribute(posF, 3));
        g.setAttribute('normal', new THREE.BufferAttribute(norF, 3));
        g.setAttribute('color', new THREE.BufferAttribute(col, 3));
        g.setAttribute('uv', new THREE.BufferAttribute(this._uvVerts(posF, norF), 2));
        g.setIndex(idx);
        g.computeBoundingSphere();
        const mat = this._caveMat();
        if (!rec.mesh && this.scene) {
            rec.mesh = new THREE.Mesh(g, mat);
            rec.mesh.renderOrder = 1;
            this.scene.add(rec.mesh);
        } else if (rec.mesh) {
            rec.mesh.geometry.dispose();
            rec.mesh.geometry = g;
            rec.mesh.visible = true;
        }
        rec.faces = idx.length / 3;
        rec.verts = pos.length / 3;
    }

    _dynFlushChunks() {
        const d = this.dyn;
        if (d.dirty.size) {
            for (const ck of d.dirty) this._dynBuildChunk(ck);
            d.dirty.clear();
        }
        let mv = 0, mf = 0, mc = 0;
        for (const rec of d.chunks.values()) {
            if (rec.mesh && rec.mesh.visible) { mc++; mv += rec.verts; mf += rec.faces; }
        }
        d.meshCount = mc; d.totalVerts = mv; d.totalFaces = mf;
    }

    // Open a sloped surface trench down to the worm's tunnel (only some dives
    // get one; the rest stay sealed under the sand).
    _buildWormEntrance(worm, rT, Pworm, dir0, dEnd) {
        const pl = this.planet, R = this.R;
        const up = dir0.clone().normalize();
        let tHead = (worm.heading || new THREE.Vector3(1, 0, 0)).clone();
        tHead.addScaledVector(up, -tHead.dot(up));
        if (tHead.lengthSq() < 1e-6) tHead = new THREE.Vector3(1, 0, 0).cross(up);
        if (tHead.lengthSq() < 1e-6) tHead = new THREE.Vector3(0, 0, 1).cross(up);
        tHead.normalize();
        const e1 = tHead.clone().multiplyScalar(-1);      // approach from behind
        const e2 = new THREE.Vector3().crossVectors(up, e1).normalize();
        const slope = 0.32;
        const startDepth = -rT;
        const endDepth = rT;              // roof closes when the axis is one radius down
        const L = (endDepth - startDepth) / slope;
        const step = 4;
        const n = Math.max(2, Math.round(L / step));
        const ramp = [], pits = [];
        let mouth = null;
        for (let i = 0; i <= n; i++) {
            const f = i / n;
            const depth = startDepth + (endDepth - startDepth) * f;
            const u = -L * (1 - f);
            const d = up.clone().addScaledVector(e1, u / R).normalize();
            const surf = pl.radiusAt(d);
            const P = d.clone().multiplyScalar(surf - depth);
            ramp.push({ P, d, depth, f });
            const drop = depth + rT;
            if (drop > 0.05) {
                const bs = 0.45;
                const reach = rT + Math.max(0, depth) / bs + 2;
                pits.push({ dir: d.clone(), radiusM: reach, depth: drop, open: true, dyn: true,
                            tubeR: rT, axisDepth: depth, bankSlope: bs });
            }
        }
        mouth = ramp[ramp.length - 1].P.clone();
        // carve the surface trench
        if (pits.length) this._applyDrops(pl, this._pitDrops(pits), true);
        // SDF/voxel tunnel runs all the way up the trench to the surface, so
        // the throat is open: you can ride in AND back out.
        for (let i = 0; i < ramp.length; i++) {
            this._dynAddPoint(ramp[i].P, rT, null, i === 0);
            // every ramp segment is an open cylinder (no backward sphere caps)
            this.dyn.chain.openNext = (i < ramp.length - 1);
        }
        this.dyn.chain.openNext = false;
        // underground connector from the mouth down to the worm tunnel
        const P0 = mouth.clone();
        const dist = P0.distanceTo(Pworm);
        if (dist > 0.5) {
            const steps = Math.max(1, Math.ceil(dist / step));
            for (let i = 1; i <= steps; i++) {
                const t = i / steps;
                const Pi = P0.clone().lerp(Pworm, t);
                this._dynAddPoint(Pi, rT, null, false);
            }
        }
        this._dynFlushChunks();
        this.dyn.chain.lastWorm = Pworm.clone();
        this.dyn.entrances.push({
            dir: up.clone(), mouth: mouth, r: rT,
            inside: mouth.clone().addScaledVector(up, -rT * 1.8),
            mouthAt: mouth.clone(), dive: this.dyn.dives,
        });
    }

    // Called every frame by the worm: mines the tunnel while the worm is
    // deep enough, starts a new dive when it goes under, and decides whether
    // this dive gets a real surface passage or stays sealed.
    wormDig(worm) {
        const d = this.dyn;
        if (!worm || d.capped) return;
        const rT = Math.max(8, Math.min(16, worm.radius * 0.28));
        const tr = worm.trail && worm.trail[0];
        if (!tr || tr.cRad === undefined) return;
        const lift = worm.lift !== undefined ? worm.lift : 0.14;
        const cd = worm.depth - lift * worm.radius;   // head axis below smoothed sand
        const startD = rT + 30;   // keep sealed/live tunnels well under the dunes
        if (cd <= startD) {
            d.mining = false;
            d.chain = null;
            return;
        }
        const P = worm.dir.clone().multiplyScalar(tr.cRad);
        if (!d.mining) {
            if (d.segs.length + 2 >= d.cap) { d.capped = true; return; }
            d.mining = true;
            d.dives++;
            let open = false;
            if (d.dives === 1) open = true;
            else if (d.closedStreak >= 2) open = true;
            else if (!d.prevOpen && this._dynRnd() < 0.55) open = true;
            d.prevOpen = open;
            if (open) {
                d.openDives++; d.closedStreak = 0;
                this._buildWormEntrance(worm, rT, P, worm.dir.clone().normalize(), cd);
            } else {
                d.sealedDives++; d.closedStreak++;
                this._dynStartChain();
                this._dynAddPoint(P, rT, worm.heading ? worm.heading.clone() : null, true);
                d.chain.lastWorm = P.clone();
                d.sealed.push({ dir: worm.dir.clone(), center: P.clone(), r: rT, dive: d.dives });
            }
            return;
        }
        if (d.chain && d.chain.lastWorm) {
            const dist = P.distanceTo(d.chain.lastWorm);
            if (dist >= d.step) {
                if (d.segs.length + 1 >= d.cap) { d.capped = true; return; }
                this._dynAddPoint(P, rT, worm.heading ? worm.heading.clone() : null, false);
                this._dynFlushChunks();
                d.chain.lastWorm = P.clone();
            }
        }
    }
}
