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


def _rot_ransac(a, b, it=150, th=np.radians(0.25), rng=np.random.default_rng(0)):
    """外れ（動いている選手の上の点など）を除いて回転を求める。戻り値 (R, 使った点の割合)"""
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


def render(src, t0, t1, info, est, out, log=print):
    """カメラの回転を打ち消した映像（円筒図法）を作る。戻り値 dict(path, W, H, f, N: (T,3,3) コマのカメラの光線 → 作った映像の光線, fps)"""
    import cv2
    W, H = info['width'], info['height']
    M, fps = est['M'], est['fps']
    N = np.einsum('ij,tjk->tik', _mean_rot(M).T, M)         # 平均の向きを正面にする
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
    tmax = min(float(np.abs(tt).max()), 3.0)
    Wo, Ho = 2 * pmax * f, 2 * tmax * f
    k = min(1.0, MAX_W / Wo, MAX_H / Ho)
    f *= k
    Wo, Ho = int(round(Wo * k / 2)) * 2, int(round(Ho * k / 2)) * 2
    # 対応表（作る映像の画素 → 元の映像の画素）は、STEP 画素ごとの粗い格子で計算して広げる（なめらかなので誤差は小さい。
    # 全部の画素で計算すると、Colab の CPU では 40 秒の動画に数百秒かかった。2026-12-16）
    # 格子点 i は画素 (i-1)*STEP + (STEP-1)/2（cv2.resize で STEP 倍に広げて STEP 画素切り落とすと、画素の位置がちょうど合う）
    gw, gh = Wo // STEP + 3, Ho // STEP + 3
    xs = ((np.arange(gw) - 1) * STEP + (STEP - 1) / 2 + 0.5 - Wo / 2) / f
    ys = ((np.arange(gh) - 1) * STEP + (STEP - 1) / 2 + 0.5 - Ho / 2) / f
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
    return dict(path=out, W=Wo, H=Ho, f=f, N=N[:max(n, 1)], fps=fps)


def to_stab(st, t_rel, pts, W, H):
    """元の映像の画素（t_rel 秒のコマ）→ 作り直した映像の画素"""
    i = int(np.clip(round(t_rel * st['fps']), 0, len(st['N']) - 1))
    v = G.src_rays(np.asarray(pts, np.float64), W, H)
    u = v @ st['N'][i].T
    ph = np.arctan2(u[..., 0], u[..., 2])
    tt = u[..., 1] / np.maximum(np.hypot(u[..., 0], u[..., 2]), 1e-9)
    return np.stack([st['W'] / 2 + st['f'] * ph, st['H'] / 2 + st['f'] * tt], -1)
