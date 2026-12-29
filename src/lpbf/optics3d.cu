// One thread per incident subcell. Coordinates and root convention follow
// optics3d.bundle. Each frame owns an independent flux map and two counters.
__device__ inline double entering(double b, double c, double d,
                                  double lo, double hi) {
    double t;
    if (fabs(d) < 1e-14) {
        if (c <= 0) return -1;
        t = -b / c;
    } else {
        double disc = c * c - 4 * d * b;
        if (disc <= 0) return -1;
        double root = sqrt(disc);
        t = c > 0 ? -2 * b / (c + root) : (root - c) / (2 * d);
    }
    return t > 1e-8 && lo - 1e-10 <= t && t <= hi + 1e-10 ? t : -1;
}

extern "C" __global__ void reflect(
    const double* nodes, const double* wy, const double* wx, const double* beam,
    int nframes, int ny, int nx, int samples, int budget,
    int separable, double absorption, double* output) {
    int q = blockDim.x * blockIdx.x + threadIdx.x;
    int per_cell = samples * samples;
    int r = q % per_cell;
    int cell = q / per_cell;
    int frame = cell / (nx * ny);
    if (frame >= nframes) return;
    int i = cell % nx;
    int j = (cell / nx) % ny;
    double power = separable ?
        wy[(frame * ny + j) * samples + r / samples] *
        wx[(frame * nx + i) * samples + r % samples] :
        beam[cell] / per_cell;
    if (power == 0) return;
    const double* grid = nodes + frame * (ny + 1) * (nx + 1);
    double* out = output + frame * (ny * nx + 2);
    double px = i + (r % samples + 0.5) / samples;
    double py = j + (r / samples + 0.5) / samples;
    double pz = 0, u = 0, v = 0, w = 1, lo = 0;
    int remaining = budget;
    while (i >= 0 && i < nx && j >= 0 && j < ny && remaining > 0) {
        const double* patch = grid + j * (nx + 1) + i;
        double a = patch[0], sx = patch[1] - a, sy = patch[nx+1] - a;
        double cross = patch[nx+2] - a - sx - sy;
        double dx = px - i, dy = py - j;
        double z = a + sx * dx + sy * dy + cross * dx * dy;
        if (remaining == budget) {
            pz = z;
        } else {
            double tx = fabs(u) > 1e-14 ? (i + (u > 0) - px) / u : 1e100;
            double ty = fabs(v) > 1e-14 ? (j + (v > 0) - py) / v : 1e100;
            double hi = fmin(tx,ty);
            double t = entering(pz-z, w-sx*u-sy*v-cross*(u*dy+v*dx),
                                -cross*u*v, lo, hi);
            if (t < 0) {
                if (hi >= 1e100) break;
                if (tx <= ty) i += u > 0 ? 1 : -1;
                if (ty <= tx) j += v > 0 ? 1 : -1;
                lo = hi;
                continue;
            }
            px += t*u;
            py += t*v;
            pz += t*w;
        }
        atomicAdd(out + j * nx + i, absorption * power);
        power *= 1 - absorption;
        --remaining;
        double ax = sx + cross * (py-j), ay = sy + cross * (px-i);
        double dot = 2 * (w-ax*u-ay*v) / (1+ax*ax+ay*ay);
        u += dot * ax;
        v += dot * ay;
        w -= dot;
        lo = 0;
        if (fabs(u) + fabs(v) < 1e-14 || power == 0) {
            remaining = -1;
            break;
        }
    }
    atomicAdd(out + nx * ny + (remaining == 0), power);
}
