#include <stdint.h>

typedef long long ll;

static inline ll lmin(ll a, ll b) { return a < b ? a : b; }
static inline ll lmax(ll a, ll b) { return a > b ? a : b; }

ll joint_lhs(int n, const ll *T, const ll *DL, const ll *CL, const ll *CH,
             const int *hc, ll t1, ll t2)
{
    ll t = t2 - t1;
    ll L1 = 0, L2 = 0, L3 = 0, H = 0;
    ll un_sum = 0, un_maxdl = 0;
    for (int i = 0; i < n; i++) {
        ll Ti = T[i], dl = DL[i];
        ll g = Ti - dl;
        if (!hc[i] || t <= g) {
            ll dbfl = (t1 >= dl) ? ((t1 - dl) / Ti + 1) * CL[i] : 0;
            ll mod1 = t1 % Ti;
            ll un = (dl > mod1 && (t1 / Ti) * Ti + dl <= t2) ? lmin(CL[i], mod1) : 0;
            L1 += dbfl;
            un_sum += un;
            if (dl > un_maxdl) un_maxdl = dl;
        } else {
            ll q = t / Ti, m = t % Ti;
            ll dbfh = q * CH[i];
            ll nl = t2 / Ti - q - 1;
            ll dbflx = lmax(0, nl) * CL[i];
            if (m > g && (q + 1) * Ti <= t2) {
                ll co = lmin(CL[i], m - g);
                L2 += dbflx + CL[i] - co;
                H += dbfh + co + CH[i] - CL[i];
            } else {
                L3 += dbflx + CL[i];
                H += dbfh;
            }
        }
    }
    L1 += lmin(un_maxdl, un_sum);
    return lmin(t1, L1 + L2 + L3) + H;
}

int joint_first_violation(int n, const ll *T, const ll *DL, const ll *CL, const ll *CH,
                          const int *hc, ll H1, ll Ht, ll budget, ll *out)
{
    ll ming = -1;
    for (int i = 0; i < n; i++)
        if (hc[i]) { ll g = T[i] - DL[i]; if (ming < 0 || g < ming) ming = g; }
    if (ming < 0) return 0;
    ll used = 0;
    ll t2max = H1 + Ht;
    for (ll t2 = 0; t2 <= t2max; t2++) {
        ll lo = lmax(0, t2 - Ht + 1);
        ll hi = lmin(t2 - ming - 1, H1 - 1);
        for (ll t1 = lo; t1 <= hi; t1++) {
            if (++used > budget) { out[0] = -1; out[1] = -1; out[2] = 0; return 2; }
            ll v = joint_lhs(n, T, DL, CL, CH, hc, t1, t2);
            if (v > t2) { out[0] = t1; out[1] = t2; out[2] = v; return 1; }
        }
    }
    return 0;
}

int joint_t_violation(int n, const ll *T, const ll *DL, const ll *CL, const ll *CH,
                      const int *hc, ll t, ll H1, ll *out)
{
    ll ming = -1;
    for (int i = 0; i < n; i++)
        if (hc[i]) { ll g = T[i] - DL[i]; if (ming < 0 || g < ming) ming = g; }
    if (ming < 0 || t <= ming) return 0;
    for (ll t1 = 0; t1 < H1; t1++) {
        ll v = joint_lhs(n, T, DL, CL, CH, hc, t1, t1 + t);
        if (v > t1 + t) { out[0] = t1; out[1] = t1 + t; out[2] = v; return 1; }
    }
    return 0;
}
