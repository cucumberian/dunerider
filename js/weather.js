// Weather state machine: clear / haze / sandstorm, with drifting wind and gusts.
class Weather {
    constructor(seed) {
        this.noise = new Noise(seed + 999);
        this.wind = { x: 1, y: 0, z: 0.2 };
        this.windSpeed = 4;
        this.gust = 0;
        this.t = 0;
        this.state = 'CLEAR';
        this.stormFactor = 0;   // 0..1 smoothed storm intensity
        this.hazeFactor = 0;
        this.targetStorm = 0;
        this.targetHaze = 0;
        this.timer = 50;
        this._pickTimer();
    }
    _pickTimer() {
        const r = this.noise._hash(Math.floor(this.t * 7) + Math.floor(Math.random() * 1e6), 5);
        this.timer = 25 + r * 45;
    }
    _nextState() {
        const r = Math.random();
        if (this.state === 'CLEAR')       this.state = r < 0.65 ? 'CLEAR' : (r < 0.9 ? 'HAZE' : 'STORM');
        else if (this.state === 'HAZE')   this.state = r < 0.4 ? 'CLEAR' : (r < 0.75 ? 'HAZE' : 'STORM');
        else                              this.state = r < 0.55 ? 'HAZE' : (r < 0.85 ? 'CLEAR' : 'STORM');
        this._pickTimer();
        this.targetStorm = this.state === 'STORM' ? 1 : 0;
        this.targetHaze  = this.state === 'HAZE' ? 1 : (this.state === 'STORM' ? 0.5 : 0);
    }
    update(dt) {
        this.t += dt;
        this.timer -= dt;
        if (this.timer <= 0) this._nextState();
        // smooth intensity ramps
        const k = 1 - Math.exp(-dt * 0.25);
        this.stormFactor += (this.targetStorm - this.stormFactor) * k;
        this.hazeFactor  += (this.targetHaze - this.hazeFactor) * k;
        // wind direction drifts slowly, speed by state, plus gusts
        const drift = this.noise.n1(this.t * 0.02) * 6.28;
        const dirX = Math.cos(drift), dirZ = Math.sin(drift);
        const baseSpeed = 2.5 + this.stormFactor * 13 + this.hazeFactor * 4;
        this.gust = this.noise.n1(this.t * 0.6);
        const speed = baseSpeed * (0.6 + this.gust * 0.8) * (1 + this.stormFactor * 0.4);
        this.windSpeed = speed;
        const sk = 1 - Math.exp(-dt * 0.5);
        this.wind.x += (dirX * speed - this.wind.x) * sk;
        this.wind.z += (dirZ * speed - this.wind.z) * sk;
    }
    strength() { return THREE.MathUtils.clamp(this.windSpeed / 22, 0, 1); }
    gripMul() { return 1 - this.stormFactor * 0.25; }
    name() { return this.state === 'STORM' ? 'ПЕСЧАНАЯ БУРЯ' : (this.state === 'HAZE' ? 'ПЫЛЬНАЯ МГЛА' : 'ЯСНО'); }
}
