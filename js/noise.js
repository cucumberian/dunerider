// Deterministic seeded value-noise, used for the endless terrain.
class Noise {
    constructor(seed) {
        this.seed = seed >>> 0;
    }
    _hash(x, y) {
        // same unsigned-shift fix as _h3 (see there)
        let h = (Math.imul(x | 0, 374761393) + Math.imul(y | 0, 668265263) +
                 Math.imul(this.seed | 0, 2246822519)) | 0;
        h = Math.imul(h ^ (h >>> 13), 1274126177);
        h = Math.imul(h ^ (h >>> 16), 2246822519);
        return ((h ^ (h >>> 16)) >>> 0) / 4294967296;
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
    _h3(x, y, z) {
        // NOTE: the shifts must be UNSIGNED. With `>>` the sign bit leaked into
        // the mix and the hash only ever produced values in [0, 0.5): fbm3 came
        // out in 0.04..0.46, so every `pow(noise, k)` feature (mountains, dune
        // ridges, rock outcrops) was silently built at a fraction of the
        // intended height and thresholds like `noise > 0.58` never matched.
        let h = (Math.imul(x | 0, 374761393) + Math.imul(y | 0, 668265263) +
                 Math.imul(z | 0, 2246822519) + Math.imul(this.seed | 0, 1013904223)) | 0;
        h = Math.imul(h ^ (h >>> 13), 1274126177);
        h = Math.imul(h ^ (h >>> 16), 2246822519);
        return ((h ^ (h >>> 16)) >>> 0) / 4294967296;
    }
    n3(x, y, z) {
        const xi = Math.floor(x), yi = Math.floor(y), zi = Math.floor(z);
        const xf = x - xi, yf = y - yi, zf = z - zi;
        const u = xf * xf * (3 - 2 * xf), v = yf * yf * (3 - 2 * yf), w = zf * zf * (3 - 2 * zf);
        const l = (a, b, t) => a + (b - a) * t;
        const c000 = this._h3(xi, yi, zi),         c100 = this._h3(xi + 1, yi, zi);
        const c010 = this._h3(xi, yi + 1, zi),     c110 = this._h3(xi + 1, yi + 1, zi);
        const c001 = this._h3(xi, yi, zi + 1),     c101 = this._h3(xi + 1, yi, zi + 1);
        const c011 = this._h3(xi, yi + 1, zi + 1), c111 = this._h3(xi + 1, yi + 1, zi + 1);
        return l(l(l(c000, c100, u), l(c010, c110, u), v),
                 l(l(c001, c101, u), l(c011, c111, u), v), w);
    }
    fbm3(x, y, z, oct = 4, lac = 2.0, gain = 0.5) {
        let amp = 1, freq = 1, sum = 0, norm = 0;
        for (let i = 0; i < oct; i++) {
            sum += amp * this.n3(x * freq, y * freq, z * freq);
            norm += amp; amp *= gain; freq *= lac;
        }
        return sum / norm;
    }
}
