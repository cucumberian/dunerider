// Boot: generate the world behind a loading overlay, then wait for the player.

// Low-poly 3D title: extruded, triangulated letterforms in a shared
// perspective. "DUNE" is filled with a chunky pixel sand texture (lit
// facets), "FREESTYLE" is drawn as a depth-shaded wireframe.
function drawTitle3D() {
    const canvas = document.getElementById('title3d');
    if (!canvas || !window.THREE) return;
    // Angular low-poly glyphs on a 4 x 6 grid: outer contour + optional holes.
    const G = {
        D: { o: [[0, 0], [2.7, 0], [4, 1.3], [4, 4.7], [2.7, 6], [0, 6]],
             h: [[[1, 1], [1, 5], [2.4, 5], [3, 4.4], [3, 1.6], [2.4, 1]]] },
        U: { o: [[0, 6], [0, 0], [4, 0], [4, 6], [3, 6], [3, 1], [1, 1], [1, 6]] },
        N: { o: [[0, 0], [1, 0], [1, 3.4], [3.1, 0], [4, 0], [4, 6], [3, 6],
                 [3, 2.6], [0.9, 6], [0, 6]] },
        E: { o: [[0, 0], [4, 0], [4, 1], [1, 1], [1, 2.5], [3.2, 2.5],
                 [3.2, 3.5], [1, 3.5], [1, 5], [4, 5], [4, 6], [0, 6]] },
        F: { o: [[0, 0], [1, 0], [1, 2.5], [3.2, 2.5], [3.2, 3.5], [1, 3.5],
                 [1, 5], [4, 5], [4, 6], [0, 6]] },
        R: { o: [[0, 0], [1, 0], [1, 2.4], [2.2, 2.4], [3.2, 0], [4, 0],
                 [3.0, 2.4], [4, 2.4], [4, 6], [0, 6]],
             h: [[[1, 3.4], [1, 5], [3, 5], [3, 3.4]]] },
        S: { o: [[0, 0], [4, 0], [4, 3.4], [1, 3.4], [1, 5], [4, 5], [4, 6],
                 [0, 6], [0, 2.6], [3, 2.6], [3, 1], [0, 1]] },
        T: { o: [[1.5, 0], [2.5, 0], [2.5, 5], [4, 5], [4, 6], [0, 6],
                 [0, 5], [1.5, 5]] },
        Y: { o: [[0, 6], [1.5, 3.2], [1.5, 0], [2.5, 0], [2.5, 3.2], [4, 6],
                 [2.8, 6], [2, 4.2], [1.2, 6]] },
        L: { o: [[0, 0], [4, 0], [4, 1], [1, 1], [1, 6], [0, 6]] },
    };
    const area = (pts) => {
        let a = 0;
        for (let i = 0; i < pts.length; i++) {
            const p = pts[i], q = pts[(i + 1) % pts.length];
            a += p[0] * q[1] - q[0] * p[1];
        }
        return a / 2;
    };
    const orient = (pts, sign) => (area(pts) * sign < 0 ? pts.slice().reverse() : pts.slice());
    const DEPTH = 1.15, HALF = DEPTH / 2;
    const GW = 4, GAP = 1, WORD = 3;
    const wordW = (t) => t.length * GW + (t.length - 1) * GAP;
    const totalW = wordW('DUNE') + WORD + wordW('FREESTYLE');

    const verts = [], vmap = new Map(), tris = [], edgeMap = new Map(), edges = [];
    const V = (x, y, z) => {
        const k = x.toFixed(3) + ',' + y.toFixed(3) + ',' + z.toFixed(3);
        let v = vmap.get(k);
        if (!v) {
            v = { id: verts.length, p: [x, y, z] };
            verts.push(v); vmap.set(k, v);
        }
        return v;
    };
    const addEdge = (a, b) => {
        const k = a.id < b.id ? a.id + ',' + b.id : b.id + ',' + a.id;
        if (!edgeMap.has(k)) { edgeMap.set(k, true); edges.push([a, b]); }
    };
    const addTri = (v, textured) => {
        tris.push({ v, textured });
        addEdge(v[0], v[1]); addEdge(v[1], v[2]); addEdge(v[2], v[0]);
    };

    let xpos = -totalW / 2;
    for (const [text, textured] of [['DUNE', true], ['FREESTYLE', false]]) {
        for (let ci = 0; ci < text.length; ci++) {
            const gl = G[text[ci]];
            const outer = orient(gl.o, 1).map(([x, y]) => new THREE.Vector2(x + xpos, y));
            const holes = (gl.h || []).map((h) =>
                orient(h, -1).map(([x, y]) => new THREE.Vector2(x + xpos, y)));
            const all = outer.concat(...holes);
            const faces = THREE.ShapeUtils.triangulateShape(outer, holes);
            for (const f of faces) {
                let A = all[f[0]], B = all[f[1]], C = all[f[2]];
                const cr = (B.x - A.x) * (C.y - A.y) - (B.y - A.y) * (C.x - A.x);
                if (cr < 0) { const t = B; B = C; C = t; }
                const front = [V(A.x, A.y, HALF), V(B.x, B.y, HALF), V(C.x, C.y, HALF)];
                const back = [V(A.x, A.y, -HALF), V(C.x, C.y, -HALF), V(B.x, B.y, -HALF)];
                addTri(front, textured);
                addTri(back, textured);
            }
            // Extruded side walls (outer loop and hole walls) as quads -> 2 tris.
            for (const loop of [outer, ...holes]) {
                for (let i = 0; i < loop.length; i++) {
                    const p = loop[i], q = loop[(i + 1) % loop.length];
                    const pf = V(p.x, p.y, HALF), qf = V(q.x, q.y, HALF);
                    const pb = V(p.x, p.y, -HALF), qb = V(q.x, q.y, -HALF);
                    addTri([pf, qb, qf], textured);
                    addTri([pf, pb, qb], textured);
                }
            }
            xpos += GW + (ci < text.length - 1 ? GAP : 0);
        }
        xpos += WORD;
    }

    const W = 680, H = 132;
    canvas.width = W; canvas.height = H;
    const ctx = canvas.getContext('2d');
    ctx.imageSmoothingEnabled = false;
    ctx.clearRect(0, 0, W, H);

    // Full front view: orthographic with no isometric shift, so letters sit
    // perfectly level and square-on to the viewer.
    let minX = Infinity, maxX = -Infinity, minY = Infinity, maxY = -Infinity;
    for (const v of verts) {
        const x0 = v.p[0], y0 = v.p[1], z0 = v.p[2];
        v.r = [x0, y0, z0];
        v.s = [x0, y0];
        if (v.s[0] < minX) minX = v.s[0];
        if (v.s[0] > maxX) maxX = v.s[0];
        if (v.s[1] < minY) minY = v.s[1];
        if (v.s[1] > maxY) maxY = v.s[1];
    }
    const M = 8;
    const sc = Math.min((W - M * 2) / (maxX - minX), (H - M * 2) / (maxY - minY));
    const ox = (W - (maxX + minX) * sc) / 2;
    const oy = (H + (maxY + minY) * sc) / 2;
    for (const v of verts) {
        v.q = [ox + v.s[0] * sc, oy - v.s[1] * sc];
    }

    const faceInfo = (tri) => {
        const a = tri.v[0].r, b = tri.v[1].r, c = tri.v[2].r;
        const e1x = b[0] - a[0], e1y = b[1] - a[1], e1z = b[2] - a[2];
        const e2x = c[0] - a[0], e2y = c[1] - a[1], e2z = c[2] - a[2];
        let nx = e1y * e2z - e1z * e2y;
        let ny = e1z * e2x - e1x * e2z;
        let nz = e1x * e2y - e1y * e2x;
        const nl = Math.hypot(nx, ny, nz) || 1;
        nx /= nl; ny /= nl; nz /= nl;
        return { nx, ny, nz, z: (a[2] + b[2] + c[2]) / 3 };
    };

    // Chunky sand pixel texture for DUNE.
    const tex = document.createElement('canvas');
    tex.width = 32; tex.height = 32;
    const tctx = tex.getContext('2d');
    const sand = ['#d99938', '#e2a744', '#eab453', '#cf8d32', '#f0bf62', '#c17e2a', '#e8b04e'];
    for (let j = 0; j < 8; j++) {
        for (let i = 0; i < 8; i++) {
            const h = (((i * 73856093) ^ (j * 19349663) ^ 0x9e3779b9) >>> 0);
            tctx.fillStyle = sand[h % sand.length];
            tctx.fillRect(i * 4, j * 4, 4, 4);
        }
    }
    const pattern = ctx.createPattern(tex, 'repeat');
    const Lx = -0.42, Ly = 0.76, Lz = 0.62;
    const Ln = Math.hypot(Lx, Ly, Lz);

    const texTris = [];
    for (const tri of tris) {
        if (!tri.textured) continue;
        const info = faceInfo(tri);
        if (info.nz <= 0.001) continue;       // front faces only in front view
        texTris.push({ tri, info });
    }
    texTris.sort((a, b) => a.info.z - b.info.z);
    for (const { tri, info } of texTris) {
        const p0 = tri.v[0].q, p1 = tri.v[1].q, p2 = tri.v[2].q;
        ctx.beginPath();
        ctx.moveTo(p0[0], p0[1]);
        ctx.lineTo(p1[0], p1[1]);
        ctx.lineTo(p2[0], p2[1]);
        ctx.closePath();
        ctx.fillStyle = pattern;
        ctx.fill();
        const diff = Math.max(0, (info.nx * Lx + info.ny * Ly + info.nz * Lz) / Ln);
        const shade = 0.32 + 0.68 * diff;
        ctx.fillStyle = 'rgba(26,11,3,' + (0.58 * (1 - shade)).toFixed(3) + ')';
        ctx.fill();
        if (info.ny > 0.2) {
            ctx.fillStyle = 'rgba(255,236,176,' + (0.22 * info.ny).toFixed(3) + ')';
            ctx.fill();
        }
        ctx.strokeStyle = 'rgba(64,28,8,0.78)';
        ctx.lineWidth = 0.9;
        ctx.stroke();
    }

    // FREESTYLE: see-through wireframe, far edges dimmer than near ones.
    const splitX = wordW('DUNE') + WORD - totalW / 2;
    let zmin = Infinity, zmax = -Infinity;
    const wire = [];
    for (const [a, b] of edges) {
        if (Math.min(a.p[0], b.p[0]) < splitX) continue;
        const z = (a.r[2] + b.r[2]) / 2;
        if (z < zmin) zmin = z;
        if (z > zmax) zmax = z;
        wire.push([a, b, z]);
    }
    wire.sort((a, b) => a[2] - b[2]);
    const zspan = Math.max(1e-3, zmax - zmin);
    ctx.lineCap = 'butt';
    for (const [a, b, z] of wire) {
        const t = Math.min(1, Math.max(0, (z - zmin) / zspan));
        const r = Math.round(112 + 143 * t);
        const g = Math.round(58 + 150 * t);
        const bl = Math.round(20 + 82 * t);
        ctx.strokeStyle = 'rgba(' + r + ',' + g + ',' + bl + ',' +
            (0.36 + 0.64 * t).toFixed(3) + ')';
        ctx.lineWidth = 0.9 + 0.7 * t;
        ctx.beginPath();
        ctx.moveTo(a.q[0], a.q[1]);
        ctx.lineTo(b.q[0], b.q[1]);
        ctx.stroke();
    }
}

drawTitle3D();

window.addEventListener('load', () => {
    const loading = document.getElementById('loading');
    const start = document.getElementById('start');
    // test hook: #n=384 builds a lighter planet
    const nTok = location.hash.match(/n=(\d+)/);
    if (nTok) CFG.PLANET_N = Math.max(96, Math.min(2048, parseInt(nTok[1], 10)));
    const game = new Game();
    game.init(() => {
        window._game = game;
        loading.style.display = 'none';
        start.style.display = 'flex';
        const tokens = location.hash.slice(1).split(',');
        let riding = false;
        // Hide the mouse cursor while actually riding; show it on the start
        // screen, behind the Esc menu and in the Tab planetarium.
        const syncCursor = () => {
            const hide = riding && !game.paused && !game.planetarium;
            document.body.classList.toggle('riding', hide);
        };
        const begin = () => {
            start.style.display = 'none';
            game.start();
            riding = true;
            syncCursor();
            window.removeEventListener('keydown', begin);
            start.removeEventListener('click', begin);
        };
        setInterval(syncCursor, 60);
        window.addEventListener('keydown', (e) => {
            if (e.code === 'Escape' || e.code === 'Tab') setTimeout(syncCursor, 0);
            if (e.code === 'KeyQ') window._riderSide = 1;     // hang off left
            if (e.code === 'KeyE') window._riderSide = -1;    // hang off right
        });
        window.addEventListener('keyup', (e) => {
            if (e.code === 'KeyQ' || e.code === 'KeyE') window._riderSide = 0;
        });
        window.addEventListener('blur', () => { window._riderSide = 0; });
        start.addEventListener('click', begin);
        window.addEventListener('keydown', begin);
        if (tokens.includes('auto') || tokens.includes('drive') || tokens.includes('cine') || tokens.includes('nn')) begin();
        if (tokens.includes('drive')) window._drive = true;
        if (tokens.includes('nn')) window._nnDrive = true;   // neural-network rider
        if (tokens.includes('night')) game.sky.time = 21.5;
        if (tokens.includes('sunset')) game.sky.time = 18.6;
        if (tokens.includes('storm')) {
            const w = game.weather;
            w.state = 'STORM'; w.targetStorm = 1; w.targetHaze = 0.5;
            w.stormFactor = 1; w.timer = 9999;
        }
        if (tokens.includes('cine')) game.cameraMode = 2;
    });
});
