"""組手の技（突・蹴り）を見つけ、「技の引き度」と「技の連続性」を測る

組手の技は 0.1〜0.2 秒で出て戻るため、1 秒 10 コマの骨格では捉えにくい。そこで、試合の全体を元の動画のコマ数
（1 秒 30 コマ）で、2 人の選手の範囲だけ骨格を検出し直す（RTMPose-m、CPU。1 試合 2〜3 分。結果はキャッシュする）。

技 = 拳（手首）または足（足首）が、肩・腰からの距離（体幹の長さで割った値）で急に伸びた瞬間のうち、次をすべて満たすもの
    ・伸びた量・速さが一定以上（PRM）。蹴りは足が反対の足より高く上がっている
    ・相手の近く（腰と腰の横の距離が体幹の長さの DMAX 倍以内）で、相手の方へ伸ばしている
    ・腕・脚がまっすぐ（肘・膝の角度が ANG_P / ANG_K 度以上）で、肩・肘・手首（腰・膝・足首）がはっきり写っている
    ・2 人の胴体が大きく重なっていない（重なると腕の取り違えが多い）
    ・拳・足が相手の頭・肩・腰のどれかの、体幹の長さの REACH 倍以内まで届いている
  （2026.12.13 の大会の 28 試合で、見つけた技を映像で確かめると 7 割ほどが本当の技。得点した攻防では、得点した側の
    技が 85%、相手側が 70% の割合で見つかる。1 台のカメラでは、2 人が重なった瞬間の奥の選手の技は見えない）

技の引き度 = 見つけた技のうち、伸びきってから出した量の半分まで RET_FAST 秒以内に戻した技の割合
技の連続性 = 見つけた技のうち、前後 GAP 秒以内に別の技がある技の割合（連続技の中の技）
どちらも技が 2 本以上見つかった時だけ測る
"""
import os, json, hashlib
import numpy as np

VERSION = 1
CH = 5.0                     # 1 度に読む秒数
TH = 0.4
PRM = dict(reach=0.8, rise=0.2, speed=4.0, kreach=1.5, krise=0.4, kspeed=6.0, klift=0.4)
DMAX = 3.5
ANG_P, ANG_K = 130, 120
CONF = 0.5
OVL = 0.5
REACH = 1.4
RET_FAST = 0.25
GAP = 0.8
MIN_TECH = 2
SEED_DIR = None              # 検証用: ここに同じ形式の検出結果があれば使う（ファイル名 <動画名>_<開始秒>.npz、red/blue）


def _med(x, h):
    out = np.full(len(x), np.nan)
    for i in range(len(x)):
        w = x[max(0, i - h):i + h + 1]
        if np.isfinite(w).any():
            out[i] = np.nanmedian(w)
    return out


# ---------------------------------------------------------------- 1 秒 30 コマの骨格
def detect30(item, info, geo, series, t10, cache_dir, cancel=lambda: False, log=print):
    """series: [(k 補正後 (T,17,2), c (T,17))] 2 人分。t10: 1 秒 10 コマの時刻（動画の秒）。
    戻り値 dict(t=試合の始めからの秒, p0_kp, p0_sc, p1_kp, p1_sc)（kp は補正後の座標）。読めなければ None"""
    from . import punch_hifps as H
    ga = geo is not None and geo.active()
    key = [VERSION, os.path.basename(item.src), round(item.start, 2), round(item.end, 2), len(t10),
           [[round(float(np.nanmedian(k[:, j, 0])), -1) if np.isfinite(k[:, j, 0]).any() else None for j in (11, 12)] for k, _ in series]]
    h = hashlib.md5(json.dumps(key).encode()).hexdigest()[:12]
    path = os.path.join(cache_dir, f'hi30_{os.path.splitext(os.path.basename(item.src))[0]}_{item.start:.1f}_{h}.npz')
    if os.path.exists(path):
        z = np.load(path)
        return {k: z[k] for k in z.files}
    if SEED_DIR:
        r = _seed(item, series, t10)
        if r is not None:
            np.savez_compressed(path, **r)
            return r
    W, Hh = info['width'], info['height']
    fps = H._fps(info)
    srcs = []
    for k, c in series:
        k = k.copy(); ok = (c > 0.3) & np.isfinite(k).all(-1)
        for j in range(17):
            g = np.where(ok[:, j])[0]
            if len(g) >= 2:
                for a in range(2):
                    k[:, j, a] = np.interp(np.arange(len(k)), g, k[g, j, a])
        srcs.append((geo.to_src(k) if ga else k, ok))
    m = H.model()
    KP = [[], []]; SC = [[], []]; TT = []
    end = float(t10[-1]) + 0.1
    s = float(t10[0])
    while s < end - 0.05:
        if cancel():
            return None
        e = min(s + CH, end)
        tt = np.arange(s, e, 1 / fps)
        boxes = []
        for ks, ok in srcs:
            kk = np.stack([np.stack([np.interp(tt, t10, ks[:, j, a]) for a in range(2)], -1) for j in range(17)], 1)
            okk = np.stack([np.interp(tt, t10, ok[:, j].astype(float)) > 0.5 for j in range(17)], 1)
            boxes.append([H._bbox(kk[n], okk[n] & np.isfinite(kk[n]).all(-1), W, Hh, extra=0.45) for n in range(len(tt))])
        allb = np.array([b for bs in boxes for b in bs if b is not None])
        if len(allb):
            x0, y0 = int(allb[:, 0].min()) // 2 * 2, int(allb[:, 1].min()) // 2 * 2
            x1, y1 = int(np.ceil(allb[:, 2].max())), int(np.ceil(allb[:, 3].max()))
            frames, ft = H._read(item.src, s, e, (x0, y0, (x1 - x0) // 2 * 2, (y1 - y0) // 2 * 2), fps)
            for n, img in enumerate(frames):
                tn = min(len(tt) - 1, int(round((ft[n] - s) * fps)))
                TT.append(ft[n])
                for q, bs in enumerate(boxes):
                    b = bs[tn]
                    if b is None:
                        KP[q].append(np.full((17, 2), np.nan, np.float32)); SC[q].append(np.zeros(17, np.float32)); continue
                    kp, sc = m(img, [[b[0] - x0, b[1] - y0, b[2] - x0, b[3] - y0]])
                    KP[q].append((kp[0] + [x0, y0]).astype(np.float32)); SC[q].append(sc[0].astype(np.float32))
            del frames
        s = e
    res = {'t': np.array(TT) - item.start}
    for q in range(2):
        kp = np.array(KP[q]).reshape(-1, 17, 2)
        res[f'p{q}_kp'] = geo.kp(kp) if ga else kp
        res[f'p{q}_sc'] = np.array(SC[q]).reshape(-1, 17)
    np.savez_compressed(path, **res)
    return res


def _seed(item, series, t10):
    f = os.path.join(SEED_DIR, f'{os.path.basename(item.src)}_{item.start:.0f}.npz')
    if not os.path.exists(f):
        return None
    z = np.load(f)
    t = z['t'] + item.start
    hx = lambda kp: np.nanmedian(kp[:, [11, 12], 0], 1)
    cost = []
    for side in ('red', 'blue'):
        a = np.interp(t10, t, hx(z[side + '_kp']))
        cost.append([np.nanmedian(np.abs(a - hx(k))) for k, _ in series])
    same = cost[0][0] + cost[1][1] <= cost[0][1] + cost[1][0]
    order = ('red', 'blue') if same else ('blue', 'red')
    return {'t': z['t'], 'p0_kp': z[order[0] + '_kp'], 'p0_sc': z[order[0] + '_sc'],
            'p1_kp': z[order[1] + '_kp'], 'p1_sc': z[order[1] + '_sc']}


# ---------------------------------------------------------------- 技を見つける
def _raw(t, kp, sc):
    N = len(t)
    if N < 30:
        return []
    dt = np.median(np.diff(t))
    sh, hp = kp[:, [5, 6]].mean(1), kp[:, [11, 12]].mean(1)
    okt = (sc[:, [5, 6, 11, 12]] > TH).all(1)
    tl = _med(np.where(okt, np.linalg.norm(sh - hp, axis=1), np.nan), 15)
    out = []
    for kind, a, e, oe in (('punch', 5, 9, None), ('punch', 6, 10, None), ('kick', 11, 15, 16), ('kick', 12, 16, 15)):
        ok = (sc[:, [a, e]] > TH).all(1)
        pe = np.where(ok[:, None], kp[:, e], np.nan)
        pe = np.stack([_med(pe[:, 0], 1), _med(pe[:, 1], 1)], -1)
        pa = np.stack([_med(np.where(ok, kp[:, a, 0], np.nan), 1), _med(np.where(ok, kp[:, a, 1], np.nan), 1)], -1)
        with np.errstate(all='ignore'):
            r = np.linalg.norm(pe - pa, axis=1) / tl
            v = np.r_[np.nan, np.linalg.norm(np.diff(pe, axis=0), axis=1) / tl[1:] / dt]
        W = int(round(0.3 / dt))
        last = -99
        for i in range(W, N - 2):
            if not np.isfinite(r[i]) or i - last <= int(0.25 / dt) or r[i] < np.nanmax(r[i - 2:i + 3]):
                continue
            prev = r[i - W:i]
            if not np.isfinite(prev).any():
                continue
            seg = v[i - W:i + 1]
            vmax = np.nanmax(seg) if np.isfinite(seg).any() else np.nan
            if kind == 'punch':
                if r[i] < PRM['reach'] or r[i] - np.nanmin(prev) < PRM['rise'] or not vmax >= PRM['speed']:
                    continue
            else:
                lift = (kp[i, oe, 1] - kp[i, e, 1]) / tl[i]
                if r[i] < PRM['kreach'] or r[i] - np.nanmin(prev) < PRM['krise'] or not vmax >= PRM['kspeed'] or not lift >= PRM['klift']:
                    continue
            out.append(dict(i=i, t=t[i], kind=kind, r=r, e=e, a=a, base=np.nanmin(prev)))
            last = i
    out.sort(key=lambda d: d['t'])
    res = []
    for d in out:
        if res and d['t'] - res[-1]['t'] <= 0.15 and d['kind'] == res[-1]['kind']:
            continue
        res.append(d)
    return res


def _angle(p, a, b, c):
    u, v = p[a] - p[b], p[c] - p[b]
    return np.degrees(np.arccos(np.clip(u @ v / (np.linalg.norm(u) * np.linalg.norm(v) + 1e-9), -1, 1)))


def _box(kp, sc):
    g = sc > 0.3
    return (kp[g, 0].min(), kp[g, 1].min(), kp[g, 0].max(), kp[g, 1].max()) if g.sum() >= 4 else None


def _overlap(b1, b2):
    if b1 is None or b2 is None:
        return 0.0
    w = max(0, min(b1[2], b2[2]) - max(b1[0], b2[0])); h = max(0, min(b1[3], b2[3]) - max(b1[1], b2[1]))
    return w * h / max(1e-9, min((b1[2] - b1[0]) * (b1[3] - b1[1]), (b2[2] - b2[0]) * (b2[3] - b2[1])))


CHAIN = {9: (5, 7, 9), 10: (6, 8, 10), 15: (11, 13, 15), 16: (12, 14, 16)}
TGT = [0, 1, 2, 3, 4, 5, 6, 11, 12]


def techs(t, kp, sc, ko, so):
    """1 人分の技の一覧。kp/sc: その選手、ko/so: 相手（どちらも 1 秒 30 コマ・補正後の座標）"""
    with np.errstate(all='ignore'):
        hs = np.where((sc[:, [11, 12]] > 0.3).all(1), kp[:, [11, 12], 0].mean(1), np.nan)
        ho = np.where((so[:, [11, 12]] > 0.3).all(1), ko[:, [11, 12], 0].mean(1), np.nan)
        tl = np.nanmedian(np.linalg.norm(kp[:, [5, 6]].mean(1) - kp[:, [11, 12]].mean(1), axis=1))
    out = []
    for d in _raw(t, kp, sc):
        i = d['i']; w = slice(max(0, i - 15), i + 16)
        seg = ho[w] - hs[w]
        if not np.isfinite(seg).any():
            continue
        dh = np.nanmedian(seg)
        if abs(dh) / tl > DMAX or (kp[i, d['e'], 0] - kp[i, d['a'], 0]) * np.sign(dh) <= 0:
            continue
        a, b, c = CHAIN[d['e']]
        if min(sc[i, a], sc[i, b], sc[i, c]) < CONF:
            continue
        if _angle(kp[i], a, b, c) < (ANG_P if d['kind'] == 'punch' else ANG_K):
            continue
        tb = lambda k_, q_: _box(k_[[5, 6, 11, 12]], q_[[5, 6, 11, 12]])
        if _overlap(tb(kp[i], sc[i]), tb(ko[i], so[i])) > OVL:
            continue
        best = np.inf
        for j in range(max(0, i - 3), min(len(kp), i + 4)):
            okj = so[j, TGT] > 0.3
            if okj.any():
                best = min(best, np.min(np.linalg.norm(ko[j, TGT][okj] - kp[j, d['e']], axis=1)) / tl)
        if best <= REACH:
            out.append(d)
    return out


def retract_time(d, t, maxs=1.0):
    """伸びきってから、出した量の半分まで戻るのにかかった秒（戻らなければ maxs）"""
    r, i = d['r'], d['i']
    th = r[i] - 0.5 * (r[i] - d['base'])
    j = i + 1
    while j < len(r) and t[j] - t[i] <= maxs:
        if np.isfinite(r[j]) and r[j] <= th:
            f = (r[j - 1] - th) / max(r[j - 1] - r[j], 1e-6) if np.isfinite(r[j - 1]) else 1.0
            return (t[j - 1] - t[i]) + f * (t[j] - t[j - 1])
        j += 1
    return maxs


def features(z):
    """detect30 の結果 → [選手 0 の値, 選手 1 の値]。値 = dict(n, per_min, ret_fast, cont, times)"""
    t = z['t']
    dur = max((t[-1] - t[0]) / 60, 1e-6) if len(t) > 1 else 1.0
    out = []
    for q in range(2):
        o = 1 - q
        T = techs(t, z[f'p{q}_kp'], z[f'p{q}_sc'], z[f'p{o}_kp'], z[f'p{o}_sc'])
        rt = np.array([retract_time(d, t) for d in T])
        ts = np.array([d['t'] for d in T])
        ch = np.zeros(len(ts), bool)
        for i in range(1, len(ts)):
            if ts[i] - ts[i - 1] <= GAP:
                ch[i] = ch[i - 1] = True
        ok = len(T) >= MIN_TECH
        out.append(dict(n=len(T), per_min=len(T) / dur,
                        ret_fast=float(np.mean(rt <= RET_FAST)) if ok else None,
                        cont=float(ch.mean()) if ok else None,
                        times=[[round(float(d['t']), 2), d['kind'], round(float(x), 2)] for d, x in zip(T, rt)]))
    return out


def punch_speeds(z, q, b3, fps10, cam_h):
    """1 秒 30 コマで見つけた技のうちの突の速さ。戻り値 [(速さ m/秒, 向きの補正の倍率, 試合の始めからの秒, 手首の点)]。
    速さ = 突が伸びきるまでの 0.3 秒の間の、拳（手首）の画面の上の速さ（前後のコマの差）の最大 x 足元の 1 画素の実際の長さ
           x 向きの補正（3 次元の推定での腕の向き。punch_hifps と同じ）"""
    from . import punch_hifps as PH
    from .lift3d import COCO2H36 as c2h
    t = z['t']
    kp, sc, o = z[f'p{q}_kp'], z[f'p{q}_sc'], 1 - q
    D, A = b3['D'], b3['A']
    out = []
    for d in techs(t, kp, sc, z[f'p{o}_kp'], z[f'p{o}_sc']):
        if d['kind'] != 'punch':
            continue
        i, e, a = d['i'], d['e'], d['a']
        ok = sc[:, e] > TH
        pe = np.where(ok[:, None], kp[:, e], np.nan)
        pe = np.stack([_med(pe[:, 0], 1), _med(pe[:, 1], 1)], -1)
        lo = max(0, i - 9)
        seg = pe[lo:i + 1]
        if len(seg) < 3:
            continue
        with np.errstate(all='ignore'):
            v = np.linalg.norm(seg[2:] - seg[:-2], axis=1) / (t[lo + 2:i + 1] - t[lo:i - 1])
        if not np.isfinite(v).any():
            continue
        j = int(np.clip(round(float(t[i]) * fps10), 0, len(D) - 1))
        if not (np.isfinite(D[j]) and D[j] > 0):
            continue
        f = PH._dir_factor(A, c2h[e], j, c2h[a])
        out.append((float(np.nanmax(v)) * cam_h / float(D[j]) * f, f, float(t[i]), e))
    # 左右の手が同時（0.05 秒以内）に出ている時は 1 本の突として数える（速さの平均。左右の手首を同じ手の上に付けた検出のことが多い）
    out.sort(key=lambda x: x[2])
    res, used = [], set()
    for n, (v, f, ti, e) in enumerate(out):
        if n in used:
            continue
        tw = [m for m in range(n + 1, len(out)) if m not in used and out[m][3] != e and abs(out[m][2] - ti) <= 0.05]
        if tw:
            m = tw[0]; used.add(m)
            v, f = (v + out[m][0]) / 2, (f + out[m][1]) / 2
        res.append((v, f, ti, e))
    return res
