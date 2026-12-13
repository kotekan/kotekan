/* Fixed-step explicit RK propagation of K satellite states in an inertial (TEME) frame:
 * point mass + zonal J2..J6 (EGM96) + optional tesserals of degree 2..4 (JGM-3, unnormalised)
 * + optional constant along-track acceleration. Tableau passed in (DOP853's 12-stage 8th order).
 * With set_field(nmax, ...) (nmax > 0) the gravity is instead a full spherical-harmonic field to
 * degree and order nmax (unnormalised C, S; Montenbruck & Gill's V/W recursion, AccelHarmonic).
 * Build: gcc -O2 -shared -fPIC -o orbit_rk.so orbit_rk.c -lm
 */
#include <math.h>
#include <stddef.h>

#define MU 3.986004418e14
#define RE 6378136.3
#define WIN 7.292115855e-5

static const double J[7] = {0, 0, 1.08262668355e-3, -2.53265648533e-6, -1.61962159137e-6,
                            -2.27296082869e-7, 5.40681239107e-7};
/* C[n][m], S[n][m] */
static const double TC[5][5] = {{0}, {0},
                                {0, -2.41399954e-10, 1.57446037456e-6, 0, 0},
                                {0, 2.19263852917e-6, 3.08989206881e-7, 1.00548778064e-7, 0},
                                {0, -5.08725303146e-7, 7.84122307591e-8, 5.92157432427e-8, -3.98239574041e-9}};
static const double TS[5][5] = {{0}, {0},
                                {0, 1.54309997e-9, -9.03803806639e-7, 0, 0},
                                {0, 2.68424890297e-7, -2.11437612437e-7, 1.97222559006e-7, 0},
                                {0, -4.49144872839e-7, 1.48177868296e-7, -1.20077667634e-8, 6.52560581133e-9}};

#define MAXN 80
static int NMAX = 0;
static double GMF = 0, REF = 0;
static double CU[MAXN + 1][MAXN + 1], SU[MAXN + 1][MAXN + 1];

void set_field(int nmax, double gm, double re, const double *C, const double *S)
{
    NMAX = nmax > MAXN ? MAXN : nmax;
    GMF = gm; REF = re;
    for (int n = 0; n <= NMAX; n++)
        for (int m = 0; m <= n; m++) { CU[n][m] = C[n * (nmax + 1) + m]; SU[n][m] = S[n * (nmax + 1) + m]; }
}

static void accel_sh(double x, double y, double z, double *a)
{
    static double V[MAXN + 2][MAXN + 2], W[MAXN + 2][MAXN + 2];
    int N = NMAX;
    double r2 = x * x + y * y + z * z, rho = REF * REF / r2;
    double x0 = REF * x / r2, y0 = REF * y / r2, z0 = REF * z / r2;
    V[0][0] = REF / sqrt(r2); W[0][0] = 0;
    V[1][0] = z0 * V[0][0]; W[1][0] = 0;
    for (int n = 2; n <= N + 1; n++) {
        V[n][0] = ((2 * n - 1) * z0 * V[n - 1][0] - (n - 1) * rho * V[n - 2][0]) / n;
        W[n][0] = 0;
    }
    for (int m = 1; m <= N + 1; m++) {
        V[m][m] = (2 * m - 1) * (x0 * V[m - 1][m - 1] - y0 * W[m - 1][m - 1]);
        W[m][m] = (2 * m - 1) * (x0 * W[m - 1][m - 1] + y0 * V[m - 1][m - 1]);
        if (m <= N) {
            V[m + 1][m] = (2 * m + 1) * z0 * V[m][m];
            W[m + 1][m] = (2 * m + 1) * z0 * W[m][m];
        }
        for (int n = m + 2; n <= N + 1; n++) {
            V[n][m] = ((2 * n - 1) * z0 * V[n - 1][m] - (n + m - 1) * rho * V[n - 2][m]) / (n - m);
            W[n][m] = ((2 * n - 1) * z0 * W[n - 1][m] - (n + m - 1) * rho * W[n - 2][m]) / (n - m);
        }
    }
    double ax = 0, ay = 0, az = 0;
    for (int m = 0; m <= N; m++)
        for (int n = m; n <= N; n++) {
            double C = CU[n][m], S = SU[n][m];
            if (m == 0) {
                ax -= C * V[n + 1][1];
                ay -= C * W[n + 1][1];
                az -= (n + 1) * C * V[n + 1][0];
            } else {
                double f = (double)(n - m + 2) * (n - m + 1);
                ax += 0.5 * (-C * V[n + 1][m + 1] - S * W[n + 1][m + 1]) + 0.5 * f * (C * V[n + 1][m - 1] + S * W[n + 1][m - 1]);
                ay += 0.5 * (-C * W[n + 1][m + 1] + S * V[n + 1][m + 1]) + 0.5 * f * (-C * W[n + 1][m - 1] + S * V[n + 1][m - 1]);
                az += (n - m + 1) * (-C * V[n + 1][m] - S * W[n + 1][m]);
            }
        }
    double g = GMF / (REF * REF);
    a[0] = g * ax; a[1] = g * ay; a[2] = g * az;
}

static double vtess(double x, double y, double z)
{
    double r = sqrt(x * x + y * y + z * z), rxy = sqrt(x * x + y * y);
    double s = z / r, c = rxy / r, cl = x / rxy, sl = y / rxy;
    double P[5][5];
    P[2][1] = 3 * s * c; P[2][2] = 3 * c * c;
    P[3][1] = 1.5 * (5 * s * s - 1) * c; P[3][2] = 15 * s * c * c; P[3][3] = 15 * c * c * c;
    P[4][1] = 2.5 * (7 * s * s * s - 3 * s) * c; P[4][2] = 7.5 * (7 * s * s - 1) * c * c;
    P[4][3] = 105 * s * c * c * c; P[4][4] = 105 * c * c * c * c;
    double cm[5], sm[5];
    cm[0] = 1; sm[0] = 0;
    for (int m = 1; m <= 4; m++) {
        cm[m] = cm[m - 1] * cl - sm[m - 1] * sl;
        sm[m] = sm[m - 1] * cl + cm[m - 1] * sl;
    }
    double q = RE / r, qn = q, out = 0;
    for (int n = 2; n <= 4; n++) {
        qn *= q;
        double t = 0;
        for (int m = 1; m <= n; m++) t += P[n][m] * (TC[n][m] * cm[m] + TS[n][m] * sm[m]);
        out += qn * t;
    }
    return MU / r * out;
}

static void accel(const double *p, const double *v, double theta, int tess, double at, double *a)
{
    double x = p[0], y = p[1], z = p[2];
    if (NMAX > 0) {
        double c = cos(theta), sn = sin(theta), g[3];
        accel_sh(c * x + sn * y, -sn * x + c * y, z, g);
        a[0] = c * g[0] - sn * g[1];
        a[1] = sn * g[0] + c * g[1];
        a[2] = g[2];
        if (at != 0) {
            double vn = sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]);
            a[0] += at * v[0] / vn; a[1] += at * v[1] / vn; a[2] += at * v[2] / vn;
        }
        return;
    }
    double r2 = x * x + y * y + z * z, r = sqrt(r2), s = z / r;
    double k = -MU / (r2 * r);
    a[0] = k * x; a[1] = k * y; a[2] = k * z;
    double P[7], dP[7];
    P[0] = 1; P[1] = s; dP[0] = 0; dP[1] = 1;
    for (int n = 2; n <= 6; n++) {
        P[n] = ((2 * n - 1) * s * P[n - 1] - (n - 1) * P[n - 2]) / n;
        dP[n] = n * P[n - 1] + s * dP[n - 1];
    }
    double dUdr = 0, dUds = 0, q = RE / r, qn = q;
    for (int n = 2; n <= 6; n++) {
        qn *= q;
        dUdr += MU / r2 * J[n] * (n + 1) * qn * P[n];
        dUds += -MU / r * J[n] * qn * dP[n];
    }
    a[0] += dUdr * x / r - dUds * s * x / r2;
    a[1] += dUdr * y / r - dUds * s * y / r2;
    a[2] += dUdr * z / r + dUds * (1.0 / r - s * z / r2);
    if (tess) {
        double c = cos(theta), sn = sin(theta);
        double xe = c * x + sn * y, ye = -sn * x + c * y, h = 1.0;
        double gx = (vtess(xe + h, ye, z) - vtess(xe - h, ye, z)) / (2 * h);
        double gy = (vtess(xe, ye + h, z) - vtess(xe, ye - h, z)) / (2 * h);
        double gz = (vtess(xe, ye, z + h) - vtess(xe, ye, z - h)) / (2 * h);
        a[0] += c * gx - sn * gy;
        a[1] += sn * gx + c * gy;
        a[2] += gz;
    }
    if (at != 0) {
        double vn = sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]);
        a[0] += at * v[0] / vn; a[1] += at * v[1] / vn; a[2] += at * v[2] / vn;
    }
}

/* X0: K x 6; theta0, at: K; out: (nsteps + 1) x K x 6. h signed. A: S x S, B, Cc: S. */
void propagate(int K, const double *X0, const double *theta0, const double *at, int tess, double h, int nsteps,
               int S, const double *A, const double *B, const double *Cc, double *out)
{
    double Ks[16][6], X[6], Xi[6];
    for (int k = 0; k < K; k++) {
        for (int j = 0; j < 6; j++) { X[j] = X0[k * 6 + j]; out[k * 6 + j] = X[j]; }
        double t = 0;
        for (int st = 0; st < nsteps; st++) {
            for (int i = 0; i < S; i++) {
                for (int j = 0; j < 6; j++) {
                    double acc = 0;
                    for (int l = 0; l < i; l++) acc += A[i * S + l] * Ks[l][j];
                    Xi[j] = X[j] + h * acc;
                }
                Ks[i][0] = Xi[3]; Ks[i][1] = Xi[4]; Ks[i][2] = Xi[5];
                accel(Xi, Xi + 3, theta0[k] + WIN * (t + Cc[i] * h), tess, at[k], Ks[i] + 3);
            }
            for (int j = 0; j < 6; j++) {
                double acc = 0;
                for (int i = 0; i < S; i++) acc += B[i] * Ks[i][j];
                X[j] += h * acc;
            }
            t += h;
            double *o = out + ((size_t)(st + 1) * K + k) * 6;
            for (int j = 0; j < 6; j++) o[j] = X[j];
        }
    }
}
