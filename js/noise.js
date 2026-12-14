// Deterministic seeded value-noise, used for the endless terrain.
class Noise {
    constructor(seed) {
        this.seed = seed >>> 0;
    }
    _hash(x, y) {
        let h = (x * 374761393 + y * 668265263 + this.seed * 2246822519) >>> 0;
        h = (h ^ (h >> 13)) >>> 0;
        h = Math.imul(h, 1274126177) >>> 0;
        return ((h ^ (h >> 16)) >>> 0) / 4294967296;
    }
    n2(x, y) {
        const xi = Math.floor(x), yi = Math.floor(y);
        const xf = x - xi, yf = y - yi;
        const u = xf * xf * (3 - 2 * xf), v = yf * yf * (3 - 2 * yf);
        const a = this._hash(xi, yi),     b = this._hash(xi + 1, yi);
        const c = this._hash(xi, yi + 1), d = this._hash(xi + 1, yi + 1);
        return a + (b - a) * u + (c - a) * v + (a - b - c + d) * u * v;
    }
    fbm(x, y, oct = 4, lac = 2.0, gain = 0.5) {
        let amp = 1, freq = 1, sum = 0, norm = 0;
        for (let i = 0; i < oct; i++) {
            sum += amp * this.n2(x * freq, y * freq);
            norm += amp; amp *= gain; freq *= lac;
        }
        return sum / norm;
    }
    // smooth 1D noise drifting over time (for wind gusts)
    n1(t) { return this.n2(t, 17.31); }
}
