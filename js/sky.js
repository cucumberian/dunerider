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
        for (let i = 0; i < 600; i++) {
            const t = Math.random() * Math.PI * 2, p = Math.acos(Math.random() * 0.95);
            sp[i * 3] = Math.sin(p) * Math.cos(t) * 900;
            sp[i * 3 + 1] = Math.cos(p) * 900;
            sp[i * 3 + 2] = Math.sin(p) * Math.sin(t) * 900;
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
        return {
            sunI: a.sunI + (b.sunI - a.sunI) * f,
            amb: a.amb + (b.amb - a.amb) * f,
        };
    }

    update(dt, weather) {
        this.time = (this.time + dt * 24 / CFG.DAY_LENGTH) % 24;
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
        this.stars.position.copy(camera.position);
        this.sunDisc.position.copy(camera.position).addScaledVector(this.sunDir, 820);
        this.sunDisc.lookAt(camera.position);
        this.moonDisc.position.copy(camera.position).addScaledVector(this.sunDir, -820);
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
