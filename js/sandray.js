// Procedural sand ray (sky leviathan): low-poly unified mesh + pixel textures.
// No external model/texture files: everything below is generated at runtime.
// Model space: +X right wing, +Y forward (nose), +Z up. Tail is -Y.
(function (global) {
    const clamp = (x, a, b) => Math.max(a, Math.min(b, x));
    const lerp = (a, b, t) => a + (b - a) * t;
    const smooth = (a, b, x) => { const t = clamp((x - a) / (b - a), 0, 1); return t * t * (3 - 2 * t); };

    // ---------- shape functions (same proportions as the Blender asset) --------
    const CEN = [0, -0.15];
    const TAIL_LEN = 4.64;   // 20% shorter than the original 5.8
    const BST = [
        { y: 2.30, w: 0.18, top: 0.045, bot: -0.045 },
        { y: 2.06, w: 0.44, top: 0.14, bot: -0.12 },
        { y: 1.56, w: 0.72, top: 0.23, bot: -0.18 },
        { y: 0.75, w: 0.86, top: 0.28, bot: -0.21 },
        { y: -0.15, w: 0.84, top: 0.25, bot: -0.19 },
        { y: -1.05, w: 0.62, top: 0.17, bot: -0.14 },
        { y: -1.60, w: 0.28, top: 0.08, bot: -0.07 },
    ];
    function bodyAt(y) {
        if (y >= BST[0].y) return BST[0];
        if (y <= BST[BST.length - 1].y) return BST[BST.length - 1];
        for (let i = 0; i < BST.length - 1; i++) {
            if (y <= BST[i].y && y >= BST[i + 1].y) {
                const t = (BST[i].y - y) / (BST[i].y - BST[i + 1].y);
                return { w: lerp(BST[i].w, BST[i + 1].w, t), top: lerp(BST[i].top, BST[i + 1].top, t), bot: lerp(BST[i].bot, BST[i + 1].bot, t) };
            }
        }
        return BST[0];
    }
    function tailPos(t) { return [0, -1.55 - TAIL_LEN * t, 0.03 + 0.18 * Math.sin(Math.PI * 0.9 * t) * t]; }

    const WU = [0.00, 0.16, 0.34, 0.26, 0.70, 0.86, 1.00];
    const WX = [0.78, 1.38, 2.08, 2.78, 3.48, 4.10, 4.86];
    const WLE = [1.86, 1.57, 1.33, 1.02, 0.67, 0.25, -0.55];
    const WTE = [-1.53, -1.40, -1.24, -1.09, -0.94, -0.80, -0.62];
    function interpArr(xs, ys, x) {
        if (x <= xs[0]) return ys[0];
        if (x >= xs[xs.length - 1]) return ys[ys.length - 1];
        for (let i = 0; i < xs.length - 1; i++) if (x <= xs[i + 1]) return lerp(ys[i], ys[i + 1], (x - xs[i]) / (xs[i + 1] - xs[i]));
        return ys[ys.length - 1];
    }
    const wingLE = u => interpArr(WU, WLE, u);
    const wingTE = u => interpArr(WU, WTE, u);
    const wingX = u => interpArr(WU, WX, u);

    const FIN_YA = -0.38, FIN_YB = -1.70, FIN_YC = -1.74, FIN_H = 0.60;
    function finHeightAt(x, y) {
        if (y >= FIN_YA || y <= FIN_YC) return 0;
        let h;
        if (y > FIN_YB) {
            const t = (FIN_YA - y) / (FIN_YA - FIN_YB);
            h = FIN_H * (0.10 * t + 0.90 * Math.pow(t, 1.28));
        } else {
            const t = (y - FIN_YC) / (FIN_YB - FIN_YC);
            h = FIN_H * Math.pow(clamp(t, 0, 1), 0.88);
        }
        const t2 = clamp((FIN_YA - y) / (FIN_YA - FIN_YB), 0, 1);
        const blade = 0.028 + 0.016 * t2, blend = 0.080;
        const lat = 1 - smooth(blade, blade + blend, Math.abs(x));
        return h * lat;
    }

    // planform outline: flying wing + forward cephalic lobes + taut trailing edge
    const OUTLINE_R = [
        [0.00, 2.26],
        [0.10, 2.31], [0.16, 2.46], [0.21, 2.66], [0.27, 2.82],
        [0.32, 2.87], [0.36, 2.81], [0.37, 2.63], [0.40, 2.43], [0.47, 2.20],
        [0.64, 2.02], [0.90, 1.83], [1.25, 1.63], [1.75, 1.46], [2.35, 1.24],
        [3.05, 0.94], [3.75, 0.26], [4.40, 0.00], [4.86, -0.62],
        [4.55, -0.69], [3.85, -0.84], [3.10, -1.00], [2.40, -1.16],
        [1.80, -1.29], [1.30, -1.40], [0.82, -1.51], [0.44, -1.58],
        [0.27, -1.64], [0.21, -1.86],
    ];
    for (let i = 0; i < 8; i++) {
        const y = -2.12 - i * 0.555;
        const t = clamp((-1.55 - y) / TAIL_LEN, 0, 1);
        const r = 0.18 * Math.pow(1 - t, 0.82) + 0.018;
        OUTLINE_R.push([Math.max(0.014, r), y]);
    }
    OUTLINE_R.push([0.0, -1.55 - TAIL_LEN]);
    const OUTLINE = OUTLINE_R.slice();
    for (let i = OUTLINE_R.length - 2; i >= 1; i--) OUTLINE.push([-OUTLINE_R[i][0], OUTLINE_R[i][1]]);
    function rayOutline(theta) {
        const dx = Math.cos(theta), dy = Math.sin(theta);
        let best = -1;
        for (let i = 0; i < OUTLINE.length; i++) {
            const a = OUTLINE[i], b = OUTLINE[(i + 1) % OUTLINE.length];
            const ex = b[0] - a[0], ey = b[1] - a[1];
            const den = dx * ey - dy * ex;
            if (Math.abs(den) < 1e-10) continue;
            const ax = a[0] - CEN[0], ay = a[1] - CEN[1];
            const t = (ax * ey - ay * ex) / den;
            const s = (ax * dy - ay * dx) / den;
            if (t > 0 && s >= -1e-6 && s <= 1 + 1e-6 && t > best) best = t;
        }
        return [CEN[0] + dx * best, CEN[1] + dy * best];
    }

    function surfaceFields(x, y) {
        const ax = Math.abs(x);
        const st = bodyAt(y);
        const bodyC = (st.top + st.bot) * 0.5, bodyH = (st.top - st.bot) * 0.5;
        const maskBody = smooth(-1.85, -1.48, y) * (1 - smooth(2.26, 2.44, y));
        const inBodyY = y > -1.95 && y < 2.48;
        const latB = Math.exp(-Math.pow(ax / (st.w * 1.12), 2.4));
        const Tbody = inBodyY ? bodyH * latB * maskBody : 0;

        const u = clamp((ax - 0.78) / (4.86 - 0.78), 0, 1);
        const yl = wingLE(u), yt = wingTE(u);
        const vraw = (y - yl) / (yt - yl);
        const v = clamp(vraw, 0, 1);
        const winV = smooth(-0.06, 0.04, vraw) * (1 - smooth(0.96, 1.06, vraw));
        const prof = 0.15 + 0.85 * Math.exp(-Math.pow(v / 0.155, 1.65));
        const baseT = 0.135 * (1 - u) + 0.020;
        const wingFade = smooth(0.62, 1.02, ax);
        const Twing = baseT * prof * winV * wingFade;

        const tTail = clamp((-1.55 - y) / TAIL_LEN, 0, 1);
        const rTail = 0.18 * Math.pow(1 - tTail, 0.82) + 0.018;
        const maskTail = smooth(-1.35, -1.72, y);
        const latT = Math.sqrt(Math.max(0, 1 - Math.pow(ax / rTail, 2)));
        const Ttail = maskTail > 0 ? rTail * latT * maskTail : 0;

        let Thorn = 0, hornDz = 0;
        if (y > 1.72 && y < 2.98) {
            const th = clamp((y - 1.86) / 0.98, 0, 1);
            const xc = 0.29 + 0.028 * th * th;
            const rH = 0.032 + 0.058 * Math.pow(1 - th, 0.85);
            const dxH = ax - xc;
            const latH = Math.sqrt(Math.max(0, 1 - Math.pow(dxH / rH, 2)));
            const maskH = smooth(1.72, 1.98, y);
            Thorn = rH * latH * maskH;
            hornDz = -0.085 * Math.pow(th, 1.45) * latH * maskH;
        }
        const T = Math.max(0.004, Math.max(Tbody + Twing + Ttail, Thorn));

        const zcBody = bodyC;
        const zcWing = 0.02 + 0.09 * Math.sin(Math.PI * u) - 0.14 * u * u - 0.06 * v * v * (1 - 0.3 * u);
        const zcTail = 0.03 + 0.18 * Math.sin(Math.PI * 0.9 * tTail) * tTail;
        let zc = lerp(zcBody, zcWing, wingFade);
        zc = lerp(zc, zcTail, smooth(-1.30, -1.80, y));
        zc += hornDz;
        // dorsal fin is a separate clean blade (see buildGeometry), not part
        // of the height-field grid: sampling a thin blade through the radial
        // rings produced sawtooth slivers along the whole back.
        return { T, zc, topZ: zc + T * 1.06, botZ: zc - T * 0.94 };
    }
    const topZAt = (x, y) => surfaceFields(x, y).topZ;
    const botZAt = (x, y) => surfaceFields(x, y).botZ;

    // ---------- low-poly geometry accumulators ---------------------------------
    function buildGeometry() {
        const verts = [], faces = [], fmat = [];
        const addVert = p => { verts.push(p); return verts.length - 1; };
        const addFace = (idx, mat) => { faces.push(idx); fmat.push(mat); };
        function addFaceZ(idx, mat, sign) {
            const p0 = verts[idx[0]], p1 = verts[idx[1]], p2 = verts[idx[2]];
            const nz = (p1[0] - p0[0]) * (p2[1] - p0[1]) - (p1[1] - p0[1]) * (p2[0] - p0[0]);
            if (nz * sign < 0) idx = idx.slice().reverse();
            addFace(idx, mat);
        }

        // angular stations: coarse uniform ring + denser front/tail wedges
        const TAILLOW = -Math.PI / 2, FRONT = Math.PI / 2;
        const tailOffsets = [-0.055, 0, 0.055];
        const frontOffsets = [-0.24, -0.17, -0.11, -0.05, 0.05, 0.11, 0.17, 0.24];
        const angles = [];
        const NA_U = 24;
        for (let i = 0; i < NA_U; i++) {
            let a = -Math.PI + i * 2 * Math.PI / NA_U;
            let d = a - TAILLOW; while (d > Math.PI) d -= 2 * Math.PI; while (d < -Math.PI) d += 2 * Math.PI;
            if (Math.abs(d) < 0.15) continue;
            let df = a - FRONT; while (df > Math.PI) df -= 2 * Math.PI; while (df < -Math.PI) df += 2 * Math.PI;
            if (Math.abs(df) < 0.275) continue;
            angles.push(a);
        }
        for (const o of tailOffsets) angles.push(TAILLOW + o);
        for (const o of frontOffsets) angles.push(FRONT + o);
        angles.sort((a, b) => a - b);
        const NA = angles.length, NR = 10;
        const RHOS = [];
        // start at rho=0.055 so the centre fan is not a cloud of tiny slivers
        for (let k = 1; k <= NR; k++) RHOS.push(0.055 + 0.945 * Math.pow(k / NR, 1.35));
        const ANG_PTS = angles.map(a => rayOutline(a));

        const cellMat = (cx, cy, isTop) => {
            const ax = Math.abs(cx);
            if (ax > 0.95) {
                const u = clamp((ax - 0.78) / (4.86 - 0.78), 0, 1);
                const yl = wingLE(u), yt = wingTE(u);
                const vraw = (cy - yl) / Math.max(0.05, yt - yl);
                if (vraw > 0.81 || (ax > 4.15 && cy < -0.35)) return 2;
            }
            return isTop ? 0 : 1;
        };

        const topGrid = [], botGrid = [];
        for (let i = 0; i < NA; i++) {
            const bx = ANG_PTS[i][0], by = ANG_PTS[i][1];
            const dx = bx - CEN[0], dy = by - CEN[1];
            const rowT = [], rowB = [];
            for (let k = 0; k < NR; k++) {
                const rho = RHOS[k];
                const x = CEN[0] + dx * rho, y = CEN[1] + dy * rho;
                const f = surfaceFields(x, y);
                rowT.push(addVert([x, y, f.topZ]));
                rowB.push(addVert([x, y, f.botZ]));
            }
            topGrid.push(rowT); botGrid.push(rowB);
        }
        const f0 = surfaceFields(CEN[0], CEN[1]);
        const poleT = addVert([CEN[0], CEN[1], f0.topZ]);
        const poleB = addVert([CEN[0], CEN[1], f0.botZ]);
        for (let i = 0; i < NA; i++) {
            const i2 = (i + 1) % NA;
            addFaceZ([poleT, topGrid[i][0], topGrid[i2][0]], 0, 1);
            addFaceZ([poleB, botGrid[i2][0], botGrid[i][0]], 1, -1);
            for (let k = 0; k < NR - 1; k++) {
                const cxm = (verts[topGrid[i][k]][0] + verts[topGrid[i2][k + 1]][0]) * 0.5;
                const cym = (verts[topGrid[i][k]][1] + verts[topGrid[i2][k + 1]][1]) * 0.5;
                addFaceZ([topGrid[i][k], topGrid[i][k + 1], topGrid[i2][k + 1], topGrid[i2][k]], cellMat(cxm, cym, true), 1);
                addFaceZ([botGrid[i][k], botGrid[i2][k], botGrid[i2][k + 1], botGrid[i][k + 1]], cellMat(cxm, cym, false), -1);
            }
            const tb0 = topGrid[i][NR - 1], tb1 = topGrid[i2][NR - 1];
            const bb0 = botGrid[i][NR - 1], bb1 = botGrid[i2][NR - 1];
            const pcx = (verts[tb0][0] + verts[tb1][0]) * 0.5, pcy = (verts[tb0][1] + verts[tb1][1]) * 0.5;
            addFace([tb0, bb0, bb1, tb1], cellMat(pcx, pcy, true));
        }

        // dorsal fin: clean thin blade laid on the back along the centreline
        // (two sides, a ridge and a base buried slightly into the skin)
        {
            const FIN_N = 8;
            const fL = [], fR = [], fT = [];
            for (let i = 0; i <= FIN_N; i++) {
                const y = lerp(FIN_YA, FIN_YB, i / FIN_N);
                const t2 = clamp((FIN_YA - y) / (FIN_YA - FIN_YB), 0, 1);
                const skin = surfaceFields(0, y).topZ;
                const h = finHeightAt(0, y);
                const w = 0.028 + 0.016 * t2;
                fL.push(addVert([-w, y, skin - 0.02]));
                fR.push(addVert([w, y, skin - 0.02]));
                fT.push(addVert([0, y, skin + h]));
            }
            for (let i = 0; i < FIN_N; i++) {
                addFace([fL[i], fL[i + 1], fT[i + 1], fT[i]], 2);
                addFace([fR[i], fT[i], fT[i + 1], fR[i + 1]], 2);
            }
        }

        // one ragged membrane growth per wing, only near the tail
        {
            const cand = [];
            for (let i = 0; i < NA; i++) {
                const i2 = (i + 1) % NA;
                const t0 = topGrid[i][NR - 1], t1 = topGrid[i2][NR - 1], b0 = botGrid[i][NR - 1], b1 = botGrid[i2][NR - 1];
                const mx = (verts[t0][0] + verts[t1][0]) * 0.5, my = (verts[t0][1] + verts[t1][1]) * 0.5;
                if (Math.abs(mx) < 1.05 || Math.abs(mx) > 3.65) continue;
                const u = clamp((Math.abs(mx) - 0.78) / (4.86 - 0.78), 0, 1);
                if (my > wingTE(u) + 0.16) continue;
                cand.push({ t0, t1, b0, b1, mx, my, ax: Math.abs(mx) });
            }
            cand.sort((a, b) => a.ax - b.ax);
            const done = { L: false, R: false };
            for (const c of cand) {
                const side = c.mx > 0 ? 'L' : 'R';
                if (done[side]) continue;
                done[side] = true;
                const len = 0.42;
                const tip = addVert([c.mx, c.my - len, (verts[c.t0][2] + verts[c.b0][2]) * 0.5 - 0.05]);
                addFaceZ([c.t0, c.t1, tip], 2, 1);
                addFaceZ([c.b1, c.b0, tip], 2, -1);
                addFace([c.t0, c.b0, tip], 2);
                addFace([c.t1, tip, c.b1], 2);
                if (done.L && done.R) break;
            }
        }

        // curved bone spikes
        function addBoneSpike(base, dir, height, radius, bend, segs = 3, sides = 4) {
            const dl = Math.hypot(dir[0], dir[1], dir[2]) || 1;
            const ux = dir[0] / dl, uy = dir[1] / dl, uz = dir[2] / dl;
            const P = [];
            for (let i = 0; i <= segs; i++) {
                const t = i / segs, tp = Math.pow(t, 1.45);
                P.push([
                    base[0] + ux * height * t + (bend ? bend[0] * tp : 0),
                    base[1] + uy * height * t + (bend ? bend[1] * tp : 0),
                    base[2] + uz * height * t + (bend ? bend[2] * tp : 0),
                ]);
            }
            const rings = [];
            for (let i = 0; i < segs; i++) {
                const t = i / segs, p = P[i], pn = P[i + 1], pp = P[Math.max(0, i - 1)];
                let tx = pn[0] - pp[0], ty = pn[1] - pp[1], tz = pn[2] - pp[2];
                const tl = Math.hypot(tx, ty, tz) || 1; tx /= tl; ty /= tl; tz /= tl;
                let bx = [0, tz, -ty];
                let bl = Math.hypot(bx[0], bx[1], bx[2]);
                if (bl < 1e-4) { bx = [0, 1, 0]; bl = 1; }
                bx = [bx[0] / bl, bx[1] / bl, bx[2] / bl];
                const by = [ty * bx[2] - tz * bx[1], tz * bx[0] - tx * bx[2], tx * bx[1] - ty * bx[0]];
                const flare = 1 + 0.30 * Math.exp(-t * 7.0);
                const r = radius * flare * Math.pow(1 - t, 0.86) + 0.004;
                const ring = [];
                for (let k = 0; k < sides; k++) {
                    const a = 2 * Math.PI * k / sides;
                    ring.push(addVert([
                        p[0] + (bx[0] * Math.cos(a) + by[0] * Math.sin(a)) * r,
                        p[1] + (bx[1] * Math.cos(a) + by[1] * Math.sin(a)) * r,
                        p[2] + (bx[2] * Math.cos(a) + by[2] * Math.sin(a)) * r,
                    ]));
                }
                rings.push(ring);
            }
            for (let i = 0; i < segs - 1; i++) for (let k = 0; k < sides; k++) {
                const k2 = (k + 1) % sides;
                addFace([rings[i][k], rings[i][k2], rings[i + 1][k2], rings[i + 1][k]], 3);
            }
            const tip = addVert(P[segs]);
            for (let k = 0; k < sides; k++) addFace([rings[segs - 1][k], rings[segs - 1][(k + 1) % sides], tip], 3);
        }
        // 4 shoulder spines
        {
            const ys = [1.68, 1.30, 0.92, 0.54], hs = [0.34, 0.48, 0.40, 0.27], rs = [0.078, 0.098, 0.088, 0.068];
            for (let i = 0; i < 4; i++) {
                const y = ys[i];
                addBoneSpike([0, y, topZAt(0, y) - 0.045], [0, -0.22, 1], hs[i], rs[i], [0, -0.58 * hs[i], 0.035 * hs[i]], 3, 4);
            }
        }
        // 3 tail thorns in the first third behind the fin
        {
            const ts = [0.11, 0.21, 0.31], hs = [0.32, 0.26, 0.20], rs = [0.072, 0.062, 0.052];
            for (let i = 0; i < 3; i++) {
                const t = ts[i], p = tailPos(t), r = 0.18 * Math.pow(1 - t, 0.82) + 0.018;
                addBoneSpike([p[0], p[1], p[2] + r * 0.78], [0, -0.78, 0.63], hs[i], rs[i], [0, -0.36 * hs[i], -0.04 * hs[i]], 3, 4);
            }
        }

        // closed mouth seam + 3 gill slits per side at the wing-root level
        {
            const SEG = 7, X0 = -0.40, X1 = 0.40, YM = 1.84;
            let pA = null, pB = null;
            for (let i = 0; i <= SEG; i++) {
                const t = i / SEG, x = lerp(X0, X1, t), u = t * 2 - 1;
                const yc = YM - 0.075 * u * u, hw = 0.008 + 0.013 * Math.sin(Math.PI * t);
                const A = addVert([x, yc - hw, botZAt(x, yc - hw) - 0.013]);
                const B = addVert([x, yc + hw, botZAt(x, yc + hw) - 0.013]);
                if (pA !== null) addFace([pA, A, B, pB], 4);
                pA = A; pB = B;
            }
        }
        for (const side of [1, -1]) {
            for (let gi = 0; gi < 3; gi++) {
                const yFront = 1.34 - gi * 0.37, yBack = yFront - 0.28, xBase = 0.46 + gi * 0.045;
                const SEG = 4;
                let prevL = null, prevR = null;
                for (let s = 0; s <= SEG; s++) {
                    const t = s / SEG, y = lerp(yFront, yBack, t);
                    const cx = side * (xBase + 0.075 * Math.pow(t, 1.35) + 0.025 * Math.sin(Math.PI * t));
                    const hw = 0.004 + 0.022 * Math.sin(Math.PI * clamp(t, 0.05, 0.95));
                    const z = botZAt(cx, y) - 0.013;
                    const L = addVert([cx - hw, y, z]), R = addVert([cx + hw, y, z]);
                    if (prevL !== null) addFace([prevL, prevR, R, L], 4);
                    prevL = L; prevR = R;
                }
            }
        }

        // expand to non-indexed triangles grouped by material
        const triByMat = [[], [], [], [], []];
        for (let f = 0; f < faces.length; f++) {
            const idx = faces[f], mat = fmat[f];
            const addTri = (a, b, c) => triByMat[mat].push(a, b, c);
            if (idx.length === 3) addTri(idx[0], idx[1], idx[2]);
            else if (idx.length === 4) { addTri(idx[0], idx[1], idx[2]); addTri(idx[0], idx[2], idx[3]); }
            else for (let k = 1; k < idx.length - 1; k++) addTri(idx[0], idx[k], idx[k + 1]);
        }
        let triCount = 0;
        for (const g of triByMat) triCount += g.length / 3;
        const pos = new Float32Array(triCount * 9);
        const uvs = new Float32Array(triCount * 6);
        const groups = [];
        let vi = 0, ti = 0;
        for (let m = 0; m < 5; m++) {
            const g = triByMat[m], start = ti;
            for (let k = 0; k < g.length; k += 3, ti++) {
                for (let j = 0; j < 3; j++) {
                    const p = verts[g[k + j]];
                    pos[vi * 3] = p[0]; pos[vi * 3 + 1] = p[1]; pos[vi * 3 + 2] = p[2];
                    uvs[vi * 2] = (p[0] + 6.0) * 0.26;
                    uvs[vi * 2 + 1] = (p[1] + 9.0) * 0.26;
                    vi++;
                }
            }
            if (ti > start) groups.push({ start: start * 3, count: (ti - start) * 3, materialIndex: m });
        }
        return { basePos: pos, uvs, groups, triCount, vertCount: vi };
    }

    // ---------- pixel-art canvas textures --------------------------------------
    function hash2(x, y, s) {
        let n = (x * 374761393 + y * 668265263 + s * 1442695041) | 0;
        n = (n ^ (n >>> 13)) * 1274126177 | 0;
        return ((n ^ (n >>> 16)) >>> 0) / 4294967295;
    }
    const PAL = {
        skin: [[0.40, 0.29, 0.17], [0.58, 0.44, 0.26], [0.72, 0.57, 0.35], [0.83, 0.69, 0.45], [0.92, 0.81, 0.58]],
        belly: [[0.68, 0.57, 0.38], [0.79, 0.68, 0.47], [0.88, 0.78, 0.57], [0.95, 0.88, 0.70]],
        memb: [[0.58, 0.44, 0.25], [0.73, 0.58, 0.35], [0.84, 0.70, 0.45], [0.93, 0.82, 0.59]],
        bone: [[0.36, 0.29, 0.20], [0.51, 0.42, 0.29], [0.67, 0.58, 0.42], [0.83, 0.75, 0.58]],
        mouth: [[0.12, 0.06, 0.04], [0.18, 0.09, 0.06], [0.26, 0.14, 0.09]],
    };
    function makePixelTexture(name, painter) {
        const S = 64;
        const c = document.createElement('canvas');
        c.width = c.height = S;
        const ctx = c.getContext('2d');
        const img = ctx.createImageData(S, S);
        for (let y = 0; y < S; y++) for (let x = 0; x < S; x++) {
            const col = painter(x, y, S), o = (y * S + x) * 4;
            img.data[o] = Math.round(col[0] * 255);
            img.data[o + 1] = Math.round(col[1] * 255);
            img.data[o + 2] = Math.round(col[2] * 255);
            img.data[o + 3] = 255;
        }
        ctx.putImageData(img, 0, 0);
        const tex = new THREE.CanvasTexture(c);
        tex.magFilter = THREE.NearestFilter;
        tex.minFilter = THREE.NearestFilter;
        tex.wrapS = tex.wrapT = THREE.RepeatWrapping;
        tex.encoding = THREE.sRGBEncoding;
        tex.name = name;
        return tex;
    }
    function makeTextures() {
        return {
            skin: makePixelTexture('RayPixel_Skin', (x, y) => {
                const n = hash2(x, y, 7), band = Math.sin(y * 0.55 + Math.sin(x * 0.18) * 1.5);
                let i = band > 0.45 ? 3 : (band < -0.35 ? 1 : 2);
                if (n > 0.955) i = 1; else if (n < 0.03) i = 4;
                return PAL.skin[i];
            }),
            belly: makePixelTexture('RayPixel_Belly', (x, y) => {
                const n = hash2(x, y, 11);
                return PAL.belly[n < 0.30 ? 0 : (n < 0.66 ? 1 : (n < 0.93 ? 2 : 3))];
            }),
            memb: makePixelTexture('RayPixel_Membrane', (x, y) => {
                const n = hash2(x, y, 17), streak = Math.sin(x * 0.42 + Math.sin(y * 0.23) * 2.0);
                let i = streak > 0.45 ? 3 : (streak > -0.2 ? 2 : 1);
                if (n > 0.90) i = 0;
                return PAL.memb[i];
            }),
            bone: makePixelTexture('RayPixel_Bone', (x, y) => {
                const n = hash2(x, y, 23), crack = Math.sin(x * 0.8 + y * 0.31);
                let i = crack > 0.55 ? 3 : (crack > -0.15 ? 2 : 1);
                if (n > 0.91) i = 0;
                return PAL.bone[i];
            }),
            mouth: makePixelTexture('RayPixel_Mouth', (x, y) => {
                const n = hash2(x, y, 29);
                return PAL.mouth[n > 0.82 ? 2 : (n > 0.35 ? 1 : 0)];
            }),
        };
    }

    function create(opts) {
        opts = opts || {};
        const scale = opts.scale === undefined ? 2.5 : opts.scale;
        const geoData = buildGeometry();
        const geo = new THREE.BufferGeometry();
        geo.setAttribute('position', new THREE.BufferAttribute(geoData.basePos.slice(), 3));
        geo.setAttribute('uv', new THREE.BufferAttribute(geoData.uvs, 2));
        for (const gr of geoData.groups) geo.addGroup(gr.start, gr.count, gr.materialIndex);
        const tex = makeTextures();
        const mats = [
            new THREE.MeshLambertMaterial({ map: tex.skin, side: THREE.DoubleSide }),
            new THREE.MeshLambertMaterial({ map: tex.belly, side: THREE.DoubleSide }),
            new THREE.MeshLambertMaterial({ map: tex.memb, side: THREE.DoubleSide }),
            new THREE.MeshLambertMaterial({ map: tex.bone, side: THREE.DoubleSide }),
            new THREE.MeshLambertMaterial({ map: tex.mouth, side: THREE.DoubleSide }),
        ];
        const mesh = new THREE.Mesh(geo, mats);
        mesh.castShadow = true;
        mesh.receiveShadow = false;
        geo.computeVertexNormals();
        geo.computeBoundingSphere();
        const group = new THREE.Group();
        group.add(mesh);
        group.scale.setScalar(scale);

        const base = geoData.basePos;
        const pos = geo.attributes.position.array;
        let phaseNow = 0;
        // slow, heavy wingbeat (~10 s period) + tail / body secondary motion
        function update(time) {
            const ph = time;
            phaseNow = ph;
            for (let i = 0; i < geoData.vertCount; i++) {
                const o = i * 3;
                let x = base[o], y = base[o + 1], z = base[o + 2];
                const ax = Math.abs(x);
                if (ax > 0.55) {
                    const u = clamp((ax - 0.78) / (4.86 - 0.78), 0, 1);
                    const blend = smooth(0.55, 1.05, ax);
                    if (blend > 0) {
                        const side = x > 0 ? 1 : -1;
                        const chord = clamp((y - wingTE(u)) / Math.max(0.1, wingLE(u) - wingTE(u)), 0, 1);
                        const A = (0.12 + 0.24 * Math.pow(u, 1.1)) * Math.sin(ph - 1.6 * u - 0.45 * chord)
                            + 0.035 * Math.sin(2 * ph - 1.2 * u);
                        const ang = -side * A;
                        const hx = side * 0.58, hz = 0.02;
                        const dx = x - hx, dz = z - hz;
                        const xr = hx + dx * Math.cos(ang) + dz * Math.sin(ang);
                        const zr = hz - dx * Math.sin(ang) + dz * Math.cos(ang);
                        x = lerp(x, xr, blend); z = lerp(z, zr, blend);
                    }
                }
                if (y < -1.45) {
                    const tt = clamp((-1.55 - y) / 5.8, 0, 1);
                    const tw = smooth(-1.40, -1.85, y);
                    x += tw * (0.20 * Math.sin(ph - 1.8 * tt) + 0.05 * Math.sin(2 * ph - 2.0 * tt)) * tt;
                    z += tw * 0.05 * Math.sin(ph - 1.2 * tt) * tt;
                }
                z += 0.08 * Math.sin(ph + 0.2);
                pos[o] = x; pos[o + 1] = y; pos[o + 2] = z;
            }
            geo.attributes.position.needsUpdate = true;
            geo.computeVertexNormals();
            geo.computeBoundingSphere();
        }
        // ---- solid support surface for the bike ------------------------------
        // The top skin of the animated ray as a local height field (dorsal fin
        // excluded: it is a thin blade, not a road). Wingbeat is inverted
        // approximately so the collision matches the visible flapping wings.
        function inside(x, y) {
            if (x < -4.95 || x > 4.95 || y < -6.25 || y > 2.95) return false;
            const dx = x - CEN[0], dy = y - CEN[1];
            const th = Math.atan2(dy, dx);
            const p = rayOutline(th);
            const rx = p[0] - CEN[0], ry = p[1] - CEN[1];
            return dx * dx + dy * dy <= (rx * rx + ry * ry) * 1.004 + 0.002;
        }
        function topAt(x, y) {
            const ph = phaseNow;
            let x0 = x, zf = 0;
            for (let it = 0; it < 4; it++) {
                const f = surfaceFields(x0, y);
                let z0 = f.zc + f.T * 1.06;
                let xf = x0;
                zf = z0;
                const ax = Math.abs(x0);
                if (ax > 0.55) {
                    const u = clamp((ax - 0.78) / (4.86 - 0.78), 0, 1);
                    const blend = smooth(0.55, 1.05, ax);
                    if (blend > 0) {
                        const side = x0 > 0 ? 1 : -1;
                        const chord = clamp((y - wingTE(u)) / Math.max(0.1, wingLE(u) - wingTE(u)), 0, 1);
                        const A = (0.12 + 0.24 * Math.pow(u, 1.1)) * Math.sin(ph - 1.6 * u - 0.45 * chord)
                            + 0.035 * Math.sin(2 * ph - 1.2 * u);
                        const ang = -side * A;
                        const hx = side * 0.58, hz = 0.02;
                        const dx = x0 - hx, dz = z0 - hz;
                        const xr = hx + dx * Math.cos(ang) + dz * Math.sin(ang);
                        const zr = hz - dx * Math.sin(ang) + dz * Math.cos(ang);
                        xf = lerp(x0, xr, blend); zf = lerp(z0, zr, blend);
                    }
                }
                if (y < -1.45) {
                    const tt = clamp((-1.55 - y) / 5.8, 0, 1);
                    const tw = smooth(-1.40, -1.85, y);
                    zf += tw * 0.05 * Math.sin(ph - 1.2 * tt) * tt;
                }
                const err = x - xf;
                if (Math.abs(err) < 0.003) break;
                x0 += err;
            }
            return zf + 0.08 * Math.sin(ph + 0.2);
        }
        const _invQ = new THREE.Quaternion();
        const _l = new THREE.Vector3();
        const _dl = new THREE.Vector3();
        const _nl = new THREE.Vector3();
        // Intersect a planet radial line (worldDir) with this ray's top skin.
        // Returns false if the ray does not cover that direction, or if its top
        // is above the query height refR (the bike is still underneath it).
        function hitTop(dir, refR, out, needNormal) {
            const g = group;
            if (!g.visible) return false;
            const gp = g.position;
            const rayR = gp.length();
            if (rayR > refR + scale * 0.85) return false;
            if (rayR < refR - scale * 4.2) return false;
            const proj = gp.dot(dir);
            const ox = gp.x - dir.x * proj, oy = gp.y - dir.y * proj, oz = gp.z - dir.z * proj;
            const maxOff = scale * 6.4;
            if (ox * ox + oy * oy + oz * oz > maxOff * maxOff) return false;
            _invQ.copy(g.quaternion).invert();
            _dl.copy(dir).applyQuaternion(_invQ);
            const dzDl = _dl.z / scale;
            if (Math.abs(dzDl) < 1e-4) return false;
            let lam = rayR, lx = 0, ly = 0, lz = 0, zt = 0;
            for (let it = 0; it < 3; it++) {
                _l.copy(dir).multiplyScalar(lam).sub(gp).applyQuaternion(_invQ).multiplyScalar(1 / scale);
                lx = _l.x; ly = _l.y; lz = _l.z;
                if (!inside(lx, ly)) return false;
                zt = topAt(lx, ly);
                const err = zt - lz;
                lam += err / dzDl;
                if (Math.abs(err) < 0.0015) break;
            }
            if (!(lam > 0) || lam > refR + 0.85) return false;
            _l.copy(dir).multiplyScalar(lam).sub(gp).applyQuaternion(_invQ).multiplyScalar(1 / scale);
            if (!inside(_l.x, _l.y)) return false;
            out.radius = lam;
            if (needNormal) {
                const eps = 0.05;
                const fR = topAt(lx + eps, ly), fL = topAt(lx - eps, ly);
                const fU = topAt(lx, ly + eps), fD = topAt(lx, ly - eps);
                let nx = -(fR - fL) / (2 * eps), ny = -(fU - fD) / (2 * eps), nz = 1;
                const il = 1 / Math.hypot(nx, ny, nz);
                _nl.set(nx * il, ny * il, nz * il).applyQuaternion(g.quaternion).normalize();
                if (_nl.dot(dir) < 0) _nl.negate();
                out.nx = _nl.x; out.ny = _nl.y; out.nz = _nl.z;
            }
            return true;
        }
        update(0);
        return {
            group, mesh, geometry: geo, textures: tex, materials: mats,
            triangles: geoData.triCount, update, hitTop, topAt, inside,
            dispose() {
                geo.dispose();
                for (const m of mats) m.dispose();
                for (const k in tex) tex[k].dispose();
            },
        };
    }

    global.SandRayProcedural = { create };
})(typeof window !== 'undefined' ? window : globalThis);
