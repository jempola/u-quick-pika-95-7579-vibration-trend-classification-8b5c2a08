import json, math, os
from statistics import median as md


def tail(at, cl, b0):
    ct = [c[0] for c in cl]
    cv = [c[1] for c in cl]
    L = len(cl)
    c = 0
    while c < L and cv[L - 1 - c] > 1.25 * b0:
        c += 1
    if 2 <= c <= 5 and L - c - 1 >= 0:
        first = ct[L - c]
        prev = [x for x in at if x < first]
        if prev and first - prev[-1] <= 7 and at[-1] - (prev[-1] + first) / 2 < 7:
            return "insufficient_data", None
    return "no_change", None


def classify(t, v):
    n = len(t)
    s = sorted(v)
    thr, best = None, 0.0
    for i in range(n - 1):
        if s[i] <= 0:
            continue
        r = s[i + 1] / s[i]
        if (r >= 1.5 and r > best and s[i] / s[0] <= 6 and s[i] <= 0.5
                and n - i - 1 >= 5):
            best, thr = r, s[i]
    act = [(a, b) for a, b in zip(t, v) if thr is None or b > thr]
    at = [a for a, _ in act]
    if len(act) < 15 or at[-1] - at[0] < 14:
        return "insufficient_data", None
    m = len(act)
    cl = []
    for i, (ti, vi) in enumerate(act):
        nb = [act[j][1] for j in range(max(0, i - 5), min(m, i + 6)) if j != i]
        mm = md(nb) if nb else vi
        if mm > 0 and (vi > 3 * mm or vi < mm / 3):
            continue
        cl.append((ti, vi))
    if len(cl) < 8:
        cl = act
    ct = [c[0] for c in cl]
    cv = [c[1] for c in cl]
    L = len(cl)
    f = sorted(math.log(x) for x in cv[: max(5, 2 * L // 5)])
    bc, b0 = 0, md(cv[: max(5, L // 4)])
    le = 0
    for ri in range(len(f)):
        while f[ri] - f[le] > 0.1:
            le += 1
        if ri - le + 1 > bc:
            bc, bl, br = ri - le + 1, le, ri
    if bc:
        b0 = math.exp(md(f[bl: br + 1]))
    lg = sorted(math.log(x) for x in cv[: max(5, L // 2)])
    lm = md(lg)
    sig = 1.4826 * (md([abs(x - lm) for x in lg]) or 0.05)
    th = b0 * max(1.13, min(math.exp(2.5 * sig), 1.18))
    w = 5
    sm = [md(cv[i: i + w]) for i in range(L - w + 1)]
    sm3 = [md(cv[i: i + 3]) for i in range(L - 2)]
    k = 0
    dep = None
    dw = w
    while k < len(sm):
        if sm[k] <= th:
            k += 1
            continue
        j = k
        while j < len(sm) and sm[j] > th:
            j += 1
        e1 = min(L - 1, j + w - 2)
        ne = sum(1 for x in cv[k: e1 + 1] if x > th)
        pk = max(sm[k:j])
        ev = [ct[i] for i in range(k, e1 + 1) if cv[i] > th]
        ed = 0
        if ev:
            rs = ev[0]
            for a in range(1, len(ev)):
                if ev[a] - ev[a - 1] > 7:
                    ed = max(ed, ev[a - 1] - rs)
                    rs = ev[a]
            ed = max(ed, ev[-1] - rs)
        if j < len(sm) and ((ne < 6 and pk < 1.8 * b0 and ed < 3)
                            or (j - k <= 2 and pk < 1.35 * b0)):
            k = j
            continue
        dep = (k, j, j < len(sm), pk)
        break
    if dep is None:
        # secondary spike scan: small window, large elevation only,
        # and only if the level recovers afterwards (not a tail)
        for k in range(len(sm3)):
            if sm3[k] > 1.8 * b0 and any(x < 1.5 * b0 for x in cv[k + 3:]):
                dep = (k, k + 1, True, sm3[k])
                dw = 3
                break
    if dep is None:
        return tail(at, cl, b0)
    k, j, ended, pk = dep
    on = k + dw - 1
    while on > 0 and cv[on - 1] > 1.05 * b0 and md(cv[on - 1: on + 2]) > 1.05 * b0:
        on -= 1
    o = ct[on]
    pre = [x for x in at if x < o]
    post = [x for x in at if x >= o]
    pv = cv[on:]
    e = md(pv[-max(3, len(pv) // 5):])
    p = max(sm3[max(0, on - 2):]) if on - 2 < len(sm3) else e
    p = max(p, pk)
    if (len(pre) < 6 or (len(pre) > 1 and pre[-1] - pre[0] < 10)
            or len(post) < 7 or post[-1] - post[0] < 14):
        if p < 1.22 * b0:
            return "no_change", None
        return "insufficient_data", None
    if p > 1.4 * b0 and e < 0.8 * p and e < 1.6 * b0:
        return "spike_recovery", o
    if e > 1.18 * b0:
        span = ct[-1] - o
        a0 = o + min(5.0, 0.2 * span)
        a1 = o + 0.4 * span
        early = [vi for ti, vi in zip(ct[on:], cv[on:]) if a0 <= ti <= a1]
        if not early:
            early = [vi for ti, vi in zip(ct[on:], cv[on:]) if ti > o][:3]
        l1 = md(early) if early else e
        if l1 > b0 + 0.55 * (e - b0):
            return "step_stable", o
        return "sustained_rise", o
    return "no_change", None


def main():
    ind = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    outd = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    os.makedirs(outd, exist_ok=True)
    try:
        names = [f for f in os.listdir(ind) if f.endswith(".in")]
    except OSError:
        return
    for name in names:
        try:
            with open(os.path.join(ind, name)) as f:
                d = json.load(f)
            lab, on = classify(d["timestamps"], d["values"])
        except Exception:
            lab, on = "insufficient_data", None
        with open(os.path.join(outd, name[:-3] + ".out"), "w") as f:
            f.write(json.dumps({"label": lab, "onset_time": on}))


if __name__ == "__main__":
    main()
