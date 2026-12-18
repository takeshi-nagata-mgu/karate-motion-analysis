"""手持ち撮影の映像の、カメラの回転（左右・上下に振る・傾く）を打ち消して、固定したカメラで撮ったような映像に作り直す（Colab の解析ツール用）

考え方:
  手持ちのぶれは、ほとんどがカメラの向きの変化（回転）。撮る人の位置の動き（数 cm〜数十 cm）は、選手までの距離（数 m）に比べて小さい。
  1. 背景（壁・柱・床の模様）の点を、コマからコマへ追いかける（オプティカルフロー）。
  2. 点を光線（カメラから見た向き）に直し、2 つのコマの光線を最もよく重ねる回転を求める（RANSAC で、動いている選手の上の点を除く）。
  3. 回転をつなげて、どのコマも「全部のコマの平均の向き」に固定したカメラから見た映像に作り直す。
     画面は円筒図法（横は角度に比例・縦は tan に比例）で作るので、カメラを左右に大きく振って選手を追いかけた映像も入る。
     作り直した映像は geometry.SRC_LENS = 'cyl' として、そのまま今の解析（水平補正・床の上の位置と速さ）にかけられる。
前提: 撮る人はその場に立っている（歩きながら撮ると、位置の動きの分だけずれる）。ズームしない。
"""
import subprocess
import numpy as np
from . import geometry as G

PROC_W = 1920            # 作り直す映像の長い辺の最大（画素）。解析の骨格検出は 1280 なので十分
MAX_W, MAX_H = 3200, 1800  # 作り直した映像の大きさの上限
STEP = 8                 # 対応表を計算する格子の間隔（画素）
MOVE_TH = 1.0            # カメラの向きの変化がこの角度（度）以下なら、固定したカメラとみなして作り直さない


def _fps(info):
    try:
        a, b = str(info.get('fps', '30/1')).split('/')
        return float(a) / float(b)
    except Exception:
        return 30.0


def _frames(src, t0, t1, fps, w, h, gray):
    """[t0, t1] を fps で読み出す（w x h、gray なら 1 ch）"""
    fmt, ch = ('gray', 1) if gray else ('bgr24', 3)
    p = subprocess.Popen(['ffmpeg', '-v', 'error', '-ss', f'{t0:.3f}', '-t', f'{t1 - t0:.3f}', '-i', src, '-an',
                          '-vf', f'fps={fps:.5f},scale={w}:{h},format={fmt}', '-f', 'rawvideo', '-'], stdout=subprocess.PIPE)
    n = w * h * ch
    try:
        while True:
            b = p.stdout.read(n)
            if len(b) < n:
                break
            yield np.frombuffer(b, np.uint8).reshape((h, w) if gray else (h, w, 3))
    finally:
        p.stdout.close()
        p.wait()


def _kabsch(a, b):
    """b ≈ R a（a, b: (N,3) の単位ベクトル）となる回転 R"""
    U, _, Vt = np.linalg.svd(a.T @ b)
    d = np.sign(np.linalg.det(Vt.T @ U.T))
    return Vt.T @ np.diag([1, 1, d]) @ U.T


def _rot_ransac(a, b, it=150, th=np.radians(0.25), rng=None):
    """外れ（動いている選手の上の点など）を除いて回転を求める。戻り値 (R, 使った点の割合)。
    乱数は呼ぶたびに同じ種から作る（引数の既定値で 1 つの乱数を使い回すと、同じ動画でも前に何本解析したかで結果が変わった。2026-12-18）"""
    rng = np.random.default_rng(0) if rng is None else rng
    n = len(a)
    if n < 8:
        return np.eye(3), 0.0
    best = None
    for _ in range(it):
        i = rng.choice(n, 3, replace=False)
        R = _kabsch(a[i], b[i])
        ok = np.arccos(np.clip(((a @ R.T) * b).sum(1), -1, 1)) < th
        if best is None or ok.sum() > best.sum():
            best = ok
    if best.sum() < 6:
        return np.eye(3), 0.0
    R = _kabsch(a[best], b[best])
    return R, float(best.mean())


def _deg(R):
    return float(np.degrees(np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1))))


def estimate(src, t0, t1, info, log=print):
    """各コマのカメラの向き。戻り値 dict(fps, M: (T,3,3) そのコマのカメラの光線 → 始めのコマのカメラの光線, inl: 使えた背景の点の割合)。
    光線は今のレンズの式（geometry.SRC_LENS・F_PER_W。clip.set_camera で決める）で求める"""
    import cv2
    W, H = info['width'], info['height']
    fps = min(30.0, _fps(info))
    w = 640 if W >= H else int(round(640 * W / H / 2)) * 2
    h = int(round(w * H / W / 2)) * 2
    s = W / w
    # 基準のコマ（キーフレーム）の背景の点を、今のコマまで直接追いかけて回転を求める（コマからコマへつなぐと誤差が積み重なるため）。
    # 追いかけられる点が減った時（カメラが大きく動いた・人が前を横切った）だけ、基準を今のコマに変える。
    lk = dict(winSize=(21, 21), maxLevel=4, criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01))
    M, inl = [], []
    key = None
    for g in _frames(src, t0, t1, fps, w, h, True):
        if key is None:
            Mk = M[-1] if M else np.eye(3)
            pk = cv2.goodFeaturesToTrack(g, 800, 0.01, 8)
            if pk is None or len(pk) < 8:
                M.append(Mk)
                inl.append(0.0)
                continue
            key = (g, pk, Mk, pk.copy())                     # 基準の画像・点・向き・今のコマでの点の位置（推定）
            M.append(Mk)
            inl.append(1.0)
            continue
        gk, pk, Mk, guess = key
        p1, st, _ = cv2.calcOpticalFlowPyrLK(gk, g, pk, guess.copy(), flags=cv2.OPTFLOW_USE_INITIAL_FLOW, **lk)
        pb, st2, _ = cv2.calcOpticalFlowPyrLK(g, gk, p1, pk.copy(), flags=cv2.OPTFLOW_USE_INITIAL_FLOW, **lk)
        ok = (st[:, 0] == 1) & (st2[:, 0] == 1) & (np.linalg.norm(pb - pk, axis=-1)[:, 0] < 1.0)
        R, q = np.eye(3), 0.0
        if ok.sum() >= 8:
            a_ = G.src_rays(pk[ok, 0].astype(np.float64) * s, W, H)
            b_ = G.src_rays(p1[ok, 0].astype(np.float64) * s, W, H)
            R, q = _rot_ransac(a_, b_)
        good = q * ok.mean()                                  # 基準の点のうち、回転に合って追いかけられた割合
        if q == 0.0:
            R = None
        if R is None:
            M.append(M[-1])
        else:
            # 光線 v(今) = R v(基準) → 始めのコマの光線 u = Mk v(基準) = Mk R^T v(今)
            M.append(Mk @ R.T)
            # 次のコマの推定位置: 回転をそのまま使う（点が見えなかったものも位置を予測する）
            guess = G.ray_to_src(G.src_rays(pk[:, 0].astype(np.float64) * s, W, H) @ R.T, W, H) / s
            guess = guess.astype(np.float32).reshape(-1, 1, 2)
            key = (gk, pk, Mk, guess)
        inl.append(good)
        if good < 0.45:                                      # 基準を今のコマ（向きは今求めたもの）に変える
            pn = cv2.goodFeaturesToTrack(g, 800, 0.01, 8)
            if pn is not None and len(pn) >= 8:
                key = (g, pn, M[-1], pn.copy())
    M = np.array(M)
    log(f'カメラの向きを求めました（{len(M)} コマ、背景の点の使えた割合 {np.mean(inl) if inl else 0:.0%}）')
    return dict(fps=fps, M=M, inl=np.array(inl))


def summary(M):
    """カメラの向きの変化の大きさ（度）: 平均の向きからの最大、左右・上下・傾きの幅"""
    Rm = _mean_rot(M)
    N = np.einsum('ij,tjk->tik', Rm.T, M)
    fw = N[:, :, 2]                                       # カメラの正面の向き（平均の向きの座標）
    yaw = np.degrees(np.arctan2(fw[:, 0], fw[:, 2]))
    pitch = np.degrees(np.arctan2(fw[:, 1], np.hypot(fw[:, 0], fw[:, 2])))
    up = N[:, :, 1]
    roll = np.degrees(np.arctan2(up[:, 0], up[:, 1]))
    return dict(max=max(_deg(n) for n in N), yaw=float(np.ptp(yaw)), pitch=float(np.ptp(pitch)), roll=float(np.ptp(roll)))


def _mean_rot(M):
    U, _, Vt = np.linalg.svd(M.sum(0))
    R = U @ Vt
    if np.linalg.det(R) < 0:
        U[:, -1] *= -1
        R = U @ Vt
    return R


VERT_TOL = 1.5           # 鉛直を求める時、縦の線の面がこの角度（度）以内なら鉛直に合っているとみなす
VERT_MIN = 20            # 鉛直を決めるのに必要な縦の線の数
VERT_SMOOTH = 0.75       # 左右の傾きの直しをなめらかにする幅（秒。ガウスの σ）


def _vlines(src, t0, t1, info, est, every):
    """縦に近い線分を、every コマおきに見つける。戻り値 [(コマ番号, 面の法線（そのコマのカメラの光線の向き） (n,3), 長さ (n,))]"""
    import cv2
    W, H = info['width'], info['height']
    M, fps = est['M'], est['fps']
    sc = min(1.0, 1280 / max(W, H))
    w, h = int(round(W * sc / 2)) * 2, int(round(H * sc / 2)) * 2
    out = []
    for i, img in enumerate(_frames(src, t0, t1, fps, w, h, True)):
        if i >= len(M):
            break
        if i % every:
            continue
        e = cv2.Canny(cv2.GaussianBlur(img, (3, 3), 0), 50, 150)
        ls = cv2.HoughLinesP(e, 1, np.pi / 720, 60, minLineLength=int(0.08 * max(w, h)), maxLineGap=4)
        if ls is None:
            continue
        ls = ls.reshape(-1, 4).astype(np.float64) / sc
        d = ls[:, 2:] - ls[:, :2]
        ls = ls[np.degrees(np.arctan2(np.abs(d[:, 0]), np.abs(d[:, 1]))) < 40]     # 画面の縦から 40 度以内
        if not len(ls):
            continue
        n = np.cross(G.src_rays(ls[:, :2], W, H), G.src_rays(ls[:, 2:], W, H))
        n /= np.linalg.norm(n, axis=1, keepdims=True)
        out.append((i, n, np.linalg.norm(ls[:, 2:] - ls[:, :2], axis=1)))
    return out


def _fit_vertical(Nn, Wt, near=None, near_deg=60.0, it=400, min_inl=VERT_MIN):
    """面の法線（鉛直の線の面なら鉛直に直交）から、最もよく直交する向き（+y 側）。near があれば、その向きから near_deg 度以内だけ"""
    th = np.sin(np.radians(VERT_TOL))
    ref = np.array([0.0, 1.0, 0.0]) if near is None else near
    rng = np.random.default_rng(0)
    best = (0.0, None)
    if len(Nn) < 2:
        return None
    for _ in range(it):
        i, j = rng.choice(len(Nn), 2, replace=False)
        g = np.cross(Nn[i], Nn[j])
        if np.linalg.norm(g) < 0.05:
            continue
        g /= np.linalg.norm(g)
        if g @ ref < 0:
            g = -g
        if g @ ref < np.cos(np.radians(near_deg)):
            continue
        sc_ = Wt[np.abs(Nn @ g) < th].sum()
        if sc_ > best[0]:
            best = (sc_, g)
    if best[1] is None:
        return None
    g = best[1]
    for _ in range(3):                                         # 合った線だけで求め直す（重み付きの最小二乗）
        m = np.abs(Nn @ g) < th
        if m.sum() < 2:
            break
        _, _, Vt = np.linalg.svd(Nn[m] * np.sqrt(Wt[m])[:, None], full_matrices=False)
        g2 = Vt[-1] if Vt[-1] @ ref > 0 else -Vt[-1]
        g = g2 / np.linalg.norm(g2)
    m = np.abs(Nn @ g) < th
    if m.sum() < min_inl:
        return None
    return g, int(m.sum())


def _rotvec(a, b):
    """向き a を b に重ねる最小の回転（回転ベクトル）"""
    v = np.cross(a, b)
    s_, c_ = np.linalg.norm(v), float(np.clip(a @ b, -1, 1))
    return np.zeros(3) if s_ < 1e-12 else v / s_ * np.arctan2(s_, c_)


def _rotmat(r):
    th = np.linalg.norm(r)
    if th < 1e-12:
        return np.eye(3)
    k = r / th
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + np.sin(th) * K + (1 - np.cos(th)) * K @ K


def vertical(src, t0, t1, info, est, log=print, win=1.0):
    """柱・ドア・カーテンなど縦の線から、本当の鉛直の向きを求め、カメラの向きの追跡のずれ（傾き）も直す。
    鉛直の線の面（線分の両端の光線が作る面）は鉛直の向きを含むので、法線はみな鉛直に直交する。
    1. 全体の鉛直 g（始めのコマの光線の向き）を、全部のコマの縦の線から求める。
    2. 背景の点を追いかけて求めた向き（est の M）は、カメラを大きく振ったり撮る人が動いたりすると、左右の傾き（光軸の周りの回転）が
       数十度ずれることがある（2026.1218 の手持ちの動画 A で、15〜28 秒に最大 40 度。柱が傾いて写った）。そこで win 秒ごとの縦の線で、
       その時の鉛直を求め、左右の傾きだけを直す（線が少ない時は前後から補間）。直した M で 1 からもう一度。
       前後の傾き（上下の向き）は直さない: スマホの画角では縦の線がほとんど平行に写り、線からは前後の傾きが決まらない
       （直すと 0.5 秒ごとに ±20 度跳び、選手の足元の高さが跳んで、別の人と判断されて 469 コマ中 357 コマが捨てられた）
    戻り値 dict(g, M（直した向き）, n, inl, frames, fixed（直した時間の割合）, maxfix（最大の直し・度）) か、線が足りない時 None"""
    M0, fps = est['M'], est['fps']
    T = len(M0)
    ev = max(1, int(round(fps / 6)))                           # 1 秒 6 コマくらい
    segs = _vlines(src, t0, t1, info, est, ev)
    if sum(len(n) for _, n, _ in segs) < VERT_MIN:
        return None
    # 窓（win 秒）ごとの鉛直を、その窓の中心のコマのカメラから見た向き gc で求める。窓の中の他のコマの線は、
    # 近い時間どうしの相対の回転（短い時間ならずれは小さい）で中心のコマへ移す。スマホはほぼ立てて持つので、
    # 画面の下向き (0,1,0) から 40 度以内で探す（全体の向き M は大きくずれることがあり、それに頼ると天井や床の線を
    # 鉛直と取り違えた。2026.1218 の手持ちの動画 B で、カメラが 43 度上を向いていると出て、映像が 30 度傾いた）
    cs = np.arange(0, T, max(1, int(round(win * fps / 2))))
    tk, gcs, wts = [], [], []
    for c in cs:
        sel = [(i, n, w) for i, n, w in segs if abs(i - c) <= win * fps / 2]
        if not sel:
            continue
        Ni = np.concatenate([n @ (M0[c].T @ M0[i]).T for i, n, _ in sel])
        Wi = np.concatenate([w for _, _, w in sel])
        ri = _fit_vertical(Ni, Wi, near=np.array([0.0, 1.0, 0.0]), near_deg=40, it=200, min_inl=3)
        if ri is None:
            continue
        gc = ri[0] if ri[0][1] > 0 else -ri[0]
        tk.append(c)
        gcs.append(gc)
        wts.append(ri[1])
    if len(tk) < 2:
        return None
    tk, gcs, wts = np.array(tk), np.array(gcs), np.array(wts, float)
    M = M0.copy()
    fixed, maxfix = 0.0, 0.0
    for rnd in range(3):
        # 全体の鉛直 g = 窓ごとの鉛直を、始めのコマの光線の向きへ移した平均（外れを除く）
        gw = np.einsum('nij,nj->ni', M[tk], gcs)
        g = np.average(gw, axis=0, weights=wts)
        g /= np.linalg.norm(g)
        for _ in range(2):
            ok = np.degrees(np.arccos(np.clip(gw @ g, -1, 1))) < 10
            if ok.sum() >= 2:
                g = np.average(gw[ok], axis=0, weights=wts[ok])
                g /= np.linalg.norm(g)
        if rnd == 2:
            break
        # そのコマのカメラから見た、窓の鉛直 gc と全体の鉛直 g0c の、光軸に垂直な面での角度の差 = 左右の傾きのずれ
        g0c = np.einsum('nji,j->ni', M[tk], g)
        rl = np.arctan2(g0c[:, 0], g0c[:, 1]) - np.arctan2(gcs[:, 0], gcs[:, 1])
        rl = (rl + np.pi) % (2 * np.pi) - np.pi
        # 外れ（1 つだけ大きく違う窓）は、前後の中央値で置き換える
        for j in range(len(rl)):
            med = np.median(rl[max(0, j - 2):j + 3])
            if abs(rl[j] - med) > np.radians(3):
                rl[j] = med
        d = np.interp(np.arange(T), tk.astype(float), rl)
        # なめらかにする（窓ごとの値は ±1〜2 度ばらつく。そのまま使うと、画面の端の人が 0.5 秒ごとに上下に揺れ、
        # 「腰の上下動」が増えることがある）。ずれ自体は何秒もかけて変わるので、σ = VERT_SMOOTH 秒でならす
        sg = VERT_SMOOTH * fps
        kx = np.arange(-int(3 * sg), int(3 * sg) + 1)
        ker = np.exp(-0.5 * (kx / sg) ** 2)
        ker /= ker.sum()
        d = np.convolve(np.pad(d, len(kx) // 2, mode='edge'), ker, mode='valid')[:T]
        mag = np.degrees(np.abs(d))
        fixed = max(fixed, float(np.mean(mag > 2)))
        maxfix = max(maxfix, float(mag.max()))
        # M' = M Rz(δ): Rz(δ) はカメラの光軸（z）の周りの回転（gc を g0c に重ねる向き）
        Rz = np.zeros((T, 3, 3))
        Rz[:, 0, 0] = Rz[:, 1, 1] = np.cos(d)
        Rz[:, 0, 1], Rz[:, 1, 0] = np.sin(d), -np.sin(d)
        Rz[:, 2, 2] = 1.0
        M = np.einsum('tij,tjk->tik', M, Rz)
    Nn = np.concatenate([n @ M[i].T for i, n, _ in segs])
    Wt = np.concatenate([w for _, _, w in segs])
    inl = int((np.degrees(np.arcsin(np.clip(np.abs(Nn @ g), 0, 1))) < VERT_TOL).sum())
    log(f'柱など縦の線から鉛直を求めました（{len(segs)} コマ・縦の線 {len(Nn)} 本のうち {inl} 本が合う。'
        f'カメラの向きの追跡のずれを直した時間 {fixed:.0%}・最大 {maxfix:.0f} 度）')
    return dict(g=g, M=M, n=int(len(Nn)), inl=int(inl), frames=len(segs), fixed=fixed, maxfix=maxfix)


def render(src, t0, t1, info, est, out, log=print, up=None, corr=None, same=None):
    """カメラの回転を打ち消した映像（円筒図法）を作る。戻り値 dict(path, W, H, f, cy, N: (T,3,3) コマのカメラの光線 → 作った映像の光線, fps)。
    up: 本当の鉛直の向き（vertical() の g。始めのコマの光線の向き）。あれば円筒の軸を鉛直に合わせる（柱がどこでも垂直な直線になり、
    水平線は行 cy）。無ければ、全部のコマの平均の向きを正面にする（カメラが下を向いていると、柱が傾いて写る）"""
    import cv2
    W, H = info['width'], info['height']
    M, fps = est['M'], est['fps']
    if up is not None:
        y = np.asarray(up, np.float64) / np.linalg.norm(up)
        fw = np.einsum('tij,j->ti', M, [0.0, 0.0, 1.0]).mean(0)    # 平均の正面の向き（始めのコマの光線）
        z = fw - (fw @ y) * y
        z /= np.linalg.norm(z)
        Rw = np.stack([np.cross(y, z), y, z])                 # 始めのコマの光線 → 鉛直に合わせた光線
        N = np.einsum('ij,tjk->tik', Rw, M)
    else:
        N = np.einsum('ij,tjk->tik', _mean_rot(M).T, M)     # 平均の向きを正面にする
    if corr is not None:                                     # 作った映像の光線をさらに回す（コマごとの上下の向きの直し。clip._pitch_drift）
        N = np.einsum('tij,tjk->tik', corr[:len(N)], N[:len(corr)])
    sc = min(1.0, PROC_W / max(W, H))
    w, h = int(round(W * sc / 2)) * 2, int(round(H * sc / 2)) * 2
    f = G.lens_f(W) * sc                                     # 作る映像の f（元の映像の中心と同じ大きさ）
    # 元の映像の縁が、作る映像のどこに来るか → 作る映像の範囲（全部のコマが入る）
    e = np.linspace(0, 1, 9)
    edge = np.concatenate([np.stack([e * W, 0 * e], 1), np.stack([e * W, 0 * e + H], 1),
                           np.stack([0 * e, e * H], 1), np.stack([0 * e + W, e * H], 1)])
    v = G.src_rays(edge, W, H)
    u = np.einsum('tij,nj->tni', N, v)
    ph = np.arctan2(u[..., 0], u[..., 2])
    tt = u[..., 1] / np.maximum(np.hypot(u[..., 0], u[..., 2]), 1e-9)
    pmax = min(float(np.abs(ph).max()), np.radians(135))
    tlo, thi = max(float(tt.min()), -3.0), min(float(tt.max()), 3.0)   # 縦は上下で違う（下を向いて撮ると、水平線より下が広い）
    Wo, Ho = 2 * pmax * f, (thi - tlo) * f
    k = min(1.0, MAX_W / Wo, MAX_H / Ho)
    f *= k
    Wo, Ho = int(round(Wo * k / 2)) * 2, int(round(Ho * k / 2)) * 2
    cy = float(round(-tlo * f))                               # 水平線（仰角 0）の行
    if same is not None:                                      # 前に作った映像と同じ大きさ・位置にする（骨格の点をそのまま使えるように）
        Wo, Ho, f, cy = same['W'], same['H'], same['f'], same['cy']
    # 対応表（作る映像の画素 → 元の映像の画素）は、STEP 画素ごとの粗い格子で計算して広げる（なめらかなので誤差は小さい。
    # 全部の画素で計算すると、Colab の CPU では 40 秒の動画に数百秒かかった。2026-12-16）
    # 格子点 i は画素 (i-1)*STEP + (STEP-1)/2（cv2.resize で STEP 倍に広げて STEP 画素切り落とすと、画素の位置がちょうど合う）
    gw, gh = Wo // STEP + 3, Ho // STEP + 3
    xs = ((np.arange(gw) - 1) * STEP + (STEP - 1) / 2 + 0.5 - Wo / 2) / f
    ys = ((np.arange(gh) - 1) * STEP + (STEP - 1) / 2 + 0.5 - cy) / f
    PH, TT = np.meshgrid(xs, ys)
    U = np.stack([np.sin(PH), TT, np.cos(PH)], -1).astype(np.float32)
    U /= np.linalg.norm(U, axis=-1, keepdims=True)
    log(f'カメラの動きを打ち消した映像を作っています（{Wo}×{Ho}、{len(N)} コマ）...')
    wr = subprocess.Popen(['ffmpeg', '-v', 'error', '-y', '-f', 'rawvideo', '-pix_fmt', 'bgr24', '-s', f'{Wo}x{Ho}', '-r', f'{fps:.5f}',
                           '-i', '-', '-c:v', 'libx264', '-preset', 'veryfast', '-crf', '18', '-pix_fmt', 'yuv420p', out],
                          stdin=subprocess.PIPE)
    n = 0
    for img in _frames(src, t0, t1, fps, w, h, False):
        if n >= len(N):
            break
        vv = U.reshape(-1, 3) @ N[n].astype(np.float32)      # 作る映像の光線 u → そのコマのカメラの光線 v = N^T u
        p = G.ray_to_src(vv.astype(np.float64), W, H) * sc
        bad = vv[:, 2] <= 1e-3 if G.SRC_LENS in ('rect', 'cyl') else np.zeros(len(vv), bool)
        p[bad] = 0
        # 粗い格子 → 全部の画素
        mx = cv2.resize(p[:, 0].reshape(gh, gw).astype(np.float32), (gw * STEP, gh * STEP), interpolation=cv2.INTER_LINEAR)
        my = cv2.resize(p[:, 1].reshape(gh, gw).astype(np.float32), (gw * STEP, gh * STEP), interpolation=cv2.INTER_LINEAR)
        mx, my = mx[STEP:STEP + Ho, STEP:STEP + Wo], my[STEP:STEP + Ho, STEP:STEP + Wo]
        if bad.any():                                     # カメラの後ろの向き（写らない所）は黒に
            mb = cv2.resize(bad.reshape(gh, gw).astype(np.float32), (gw * STEP, gh * STEP), interpolation=cv2.INTER_LINEAR)
            mb = mb[STEP:STEP + Ho, STEP:STEP + Wo] > 0
            mx[mb] = -1
            my[mb] = -1
        wr.stdin.write(cv2.remap(img, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT).tobytes())
        n += 1
    wr.stdin.close()
    wr.wait()
    return dict(path=out, W=Wo, H=Ho, f=f, cy=cy, N=N[:max(n, 1)], fps=fps, up=up is not None)


def to_stab(st, t_rel, pts, W, H):
    """元の映像の画素（t_rel 秒のコマ）→ 作り直した映像の画素"""
    i = int(np.clip(round(t_rel * st['fps']), 0, len(st['N']) - 1))
    v = G.src_rays(np.asarray(pts, np.float64), W, H)
    u = v @ st['N'][i].T
    ph = np.arctan2(u[..., 0], u[..., 2])
    tt = u[..., 1] / np.maximum(np.hypot(u[..., 0], u[..., 2]), 1e-9)
    return np.stack([st['W'] / 2 + st['f'] * ph, st.get('cy', st['H'] / 2) + st['f'] * tt], -1)
