// Day/night cycle: sun & moon lights, sky/fog colors, stars.
class Sky {
    constructor(scene) {
        this.scene = scene;
        this.time = CFG.START_HOUR;         // hours 0..24
        this.nightFactor = 0;

        this.sun = new THREE.DirectionalLight(0xffe8c0, 1.0);
        this.sun.castShadow = false;
        scene.add(this.sun);
        this.moon = new THREE.DirectionalLight(0x8fa8ff, 0.0);
        scene.add(this.moon);
        this.hemi = new THREE.HemisphereLight(0xbfd4ff, 0xc09060, 0.5);
        scene.add(this.hemi);

        this.fog = new THREE.Fog(0xd8c8a8, 60, 520);
        scene.fog = this.fog;
        scene.background = new THREE.Color(0xd8c8a8);

        // stars
        const sg = new THREE.BufferGeometry();
        const sp = new Float32Array(600 * 3);
        const SR = 2400;
        for (let i = 0; i < 600; i++) {
            const t = Math.random() * Math.PI * 2, p = Math.acos(Math.random() * 0.95);
            sp[i * 3] = Math.sin(p) * Math.cos(t) * SR;
            sp[i * 3 + 1] = Math.cos(p) * SR;
            sp[i * 3 + 2] = Math.sin(p) * Math.sin(t) * SR;
        }
        sg.setAttribute('position', new THREE.BufferAttribute(sp, 3));
        this.stars = new THREE.Points(sg, new THREE.PointsMaterial({
            color: 0xffffff, size: 2.2, sizeAttenuation: false,
            transparent: true, opacity: 0, fog: false,
        }));
        this.stars.frustumCulled = false;
        scene.add(this.stars);

        // sun & moon discs
        const disc = (color, r) => {
            const m = new THREE.Mesh(new THREE.CircleGeometry(r, 16),
                new THREE.MeshBasicMaterial({ color, fog: false }));
            m.frustumCulled = false;
            scene.add(m);
            return m;
        };
        this.sunDisc = disc(0xffd070, 26);
        this.moonDisc = disc(0xdfe6ff, 16);

        this.sunDir = new THREE.Vector3(0, 1, 0);
        this._buildGiant();
        this._sunI = 1;
        // color keyframes over the day
        this.stops = [
            { h: 0,    sky: 0x070a16, fog: 0x0b1020, sun: 0x223044, sunI: 0, amb: 0.10 },
            { h: 5,    sky: 0x141a30, fog: 0x1a2038, sun: 0x30405c, sunI: 0, amb: 0.14 },
            { h: 6.5,  sky: 0x6a5a8c, fog: 0x8a6a5c, sun: 0xff9a50, sunI: 0.45, amb: 0.28 },
            { h: 8,    sky: 0x9ec2e8, fog: 0xd6c4a2, sun: 0xffd9a0, sunI: 0.95, amb: 0.5 },
            { h: 13,   sky: 0xa8cdf0, fog: 0xdccbaa, sun: 0xfff2dc, sunI: 1.15, amb: 0.55 },
            { h: 17.5, sky: 0xa8927e, fog: 0xd8a878, sun: 0xffb060, sunI: 0.85, amb: 0.45 },
            { h: 19,   sky: 0x7a4a58, fog: 0x9a5a48, sun: 0xff7a38, sunI: 0.4, amb: 0.28 },
            { h: 20.5, sky: 0x1a1834, fog: 0x241c38, sun: 0x30405c, sunI: 0, amb: 0.14 },
            { h: 24,   sky: 0x070a16, fog: 0x0b1020, sun: 0x223044, sunI: 0, amb: 0.10 },
        ];
        this._c = { sky: new THREE.Color(), fog: new THREE.Color(), sun: new THREE.Color() };
    }

    // the gas giant this planet orbits on a low orbit: it hangs HUGE in the
    // sky, rings tilted, with several moons circling in the ring plane
    _buildGiant() {
        const c = document.createElement('canvas');
        c.width = 128; c.height = 64;
        const ctx = c.getContext('2d');
        const img = ctx.createImageData(128, 64);
        const nz = new Noise(555);
        const pal = [[0.78, 0.62, 0.42], [0.88, 0.76, 0.55], [0.62, 0.44, 0.30], [0.83, 0.68, 0.48]];
        for (let y = 0; y < 64; y++) {
            const band = Math.sin(y * 0.45 + nz.n1(y * 0.3) * 2.2);
            const p = pal[Math.abs(Math.floor(band * 1.99 + 2)) % 4];
            for (let x = 0; x < 128; x++) {
                const w = 0.85 + nz.n2(x * 0.08, y * 0.2) * 0.3;
                img.data[(y * 128 + x) * 4] = Math.min(255, p[0] * 255 * w);
                img.data[(y * 128 + x) * 4 + 1] = Math.min(255, p[1] * 255 * w);
                img.data[(y * 128 + x) * 4 + 2] = Math.min(255, p[2] * 255 * w);
                img.data[(y * 128 + x) * 4 + 3] = 255;
            }
        }
        ctx.putImageData(img, 0, 0);
        const tex = new THREE.CanvasTexture(c);
        tex.magFilter = tex.minFilter = THREE.NearestFilter;

        this.giantGroup = new THREE.Group();
        this.giant = new THREE.Mesh(new THREE.SphereGeometry(750, 18, 12),
            new THREE.MeshBasicMaterial({ map: tex, fog: false }));
        this.giant.frustumCulled = false;
        this.giantGroup.add(this.giant);

        // rings: flat bands of vertex-colored quads
        const NB = 9, SEG = 30, r0 = 1000, r1 = 1750;
        const pos = [], col = [];
        const bandCol = [[0.85, 0.72, 0.5], [0.6, 0.45, 0.32], [0.75, 0.62, 0.45], [0.5, 0.4, 0.3]];
        for (let b = 0; b < NB; b++) {
            const ra = r0 + (r1 - r0) * b / NB, rb = r0 + (r1 - r0) * (b + 1) / NB;
            const cc = bandCol[b % 4];
            const dim = 0.55 + 0.45 * Math.sin(b * 2.1);
            for (let sg = 0; sg < SEG; sg++) {
                const a0 = sg / SEG * Math.PI * 2, a1 = (sg + 1) / SEG * Math.PI * 2;
                const push = (r, a) => pos.push(Math.cos(a) * r, 0, Math.sin(a) * r);
                const ca = cc.map(v => v * dim);
                push(ra, a0); push(rb, a0); push(ra, a1);
                push(ra, a1); push(rb, a0); push(rb, a1);
                for (let k = 0; k < 6; k++) col.push(ca[0], ca[1], ca[2]);
            }
        }
        const rg = new THREE.BufferGeometry();
        rg.setAttribute('position', new THREE.BufferAttribute(new Float32Array(pos), 3));
        rg.setAttribute('color', new THREE.BufferAttribute(new Float32Array(col), 3));
        this.rings = new THREE.Mesh(rg, new THREE.MeshBasicMaterial({
            vertexColors: true, transparent: true, opacity: 0.85,
            fog: false, side: THREE.DoubleSide, depthWrite: false,
        }));
        this.rings.frustumCulled = false;
        this.rings.rotation.set(-0.55, 0.3, 0.15);
        this.giantGroup.add(this.rings);

        // moons sharing the ring plane
        this.moonPlane = new THREE.Group();
        this.moonPlane.rotation.copy(this.rings.rotation);
        this.giantGroup.add(this.moonPlane);
        this.moons = [];
        const mdefs = [
            { r: 34, orb: 1150, sp: 0.016, col: 0xd8c8a8 },
            { r: 22, orb: 1350, sp: 0.024, col: 0xb8a890 },
            { r: 46, orb: 1550, sp: 0.011, col: 0xc8b090 },
            { r: 18, orb: 950,  sp: 0.033, col: 0xa89878 },
        ];
        for (let i = 0; i < mdefs.length; i++) {
            const d = mdefs[i];
            const moon = new THREE.Mesh(new THREE.SphereGeometry(d.r, 8, 6),
                new THREE.MeshBasicMaterial({ color: d.col, fog: false }));
            moon.frustumCulled = false;
            this.moonPlane.add(moon);
            this.moons.push({ mesh: moon, orb: d.orb, sp: d.sp, ang: Math.random() * 6.28 });
        }
        this.scene.add(this.giantGroup);
        this.giantDir = new THREE.Vector3(0, 0.5, -1);
    }

    _sample(t) {
        const s = this.stops;
        let a = s[0], b = s[s.length - 1];
        for (let i = 0; i < s.length - 1; i++) {
            if (t >= s[i].h && t <= s[i + 1].h) { a = s[i]; b = s[i + 1]; break; }
        }
        const f = (t - a.h) / (b.h - a.h || 1);
        this._c.sky.setHex(a.sky).lerp(new THREE.Color(b.sky), f);
        this._c.fog.setHex(a.fog).lerp(new THREE.Color(b.fog), f);
        this._c.sun.setHex(a.sun).lerp(new THREE.Color(b.sun), f);
        const sunI = a.sunI + (b.sunI - a.sunI) * f;
        this._sunI = sunI;
        return { sunI, amb: a.amb + (b.amb - a.amb) * f };
    }

    update(dt, weather) {
        this.time = (this.time + dt * 24 / CFG.DAY_LENGTH) % 24;
        this.giant.rotation.y += dt * 0.03;
        for (const m of this.moons) m.ang += m.sp * dt;
        const th = (this.time / 24) * Math.PI * 2 - Math.PI / 2;
        this.sunDir.set(Math.cos(th), Math.sin(th), 0.35).normalize();
        const elev = Math.max(0, this.sunDir.y);
        const pal = this._sample(this.time);
        this.nightFactor = 1 - THREE.MathUtils.clamp(elev * 4 + pal.sunI, 0, 1);

        this.sun.position.copy(this.sunDir).multiplyScalar(300);
        this.sun.color.copy(this._c.sun);
        this.sun.intensity = pal.sunI;
        this.moon.position.copy(this.sunDir).multiplyScalar(-300);
        this.moon.position.y = Math.abs(this.moon.position.y);
        this.moon.intensity = this.nightFactor * 0.25;
        this.hemi.intensity = pal.amb;

        // weather blends fog toward storm orange and cuts visibility
        const storm = weather.stormFactor;
        const fogCol = this._c.fog.clone().lerp(new THREE.Color(0xc07840), storm * 0.8);
        const skyCol = this._c.sky.clone().lerp(new THREE.Color(0xb06030), storm * 0.85);
        this.fog.color.copy(fogCol);
        this.scene.background.copy(skyCol);
        const baseFar = 560 * (1 - storm * 0.78) * (1 - weather.hazeFactor * 0.35);
        this.fog.near = 30 + storm * 6;
        this.fog.far = Math.max(70, baseFar);
        this.fog.near = Math.min(this.fog.near, this.fog.far * 0.4);

        this.stars.material.opacity = Math.max(0, this.nightFactor - storm * 0.8) * 0.9;
    }

    updateVisuals(camera) {
        const ang = this.time / 24 * Math.PI + 1.2;
        this.giantDir.set(Math.cos(ang) * 0.85, 0.42 + Math.sin(ang) * 0.3, -0.5).normalize();
        this.giantGroup.position.copy(camera.position).addScaledVector(this.giantDir, 1500);
        for (const m of this.moons) {
            m.mesh.position.set(Math.cos(m.ang) * m.orb, 0, Math.sin(m.ang) * m.orb);
            m.mesh.material.color.setScalar(0.5 + 0.55 * this._sunI);
        }
        const glow = 0.32 + 0.75 * this._sunI;
        this.giant.material.color.setScalar(glow);
        this.rings.material.color.setScalar(glow * 0.9);
        this.stars.position.copy(camera.position);
        this.sunDisc.position.copy(camera.position).addScaledVector(this.sunDir, 2200);
        this.sunDisc.lookAt(camera.position);
        this.moonDisc.position.copy(camera.position).addScaledVector(this.sunDir, -2200);
        this.moonDisc.lookAt(camera.position);
        const sunUp = this.sunDir.y > -0.05;
        const moonUp = this.sunDir.y < 0.05;
        this.sunDisc.visible = sunUp;
        this.moonDisc.visible = moonUp;
    }

    clockString() {
        const h = Math.floor(this.time), m = Math.floor((this.time - h) * 60);
        return String(h).padStart(2, '0') + ':' + String(m).padStart(2, '0');
    }
}
