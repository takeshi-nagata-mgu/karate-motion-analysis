"""撮影カメラ（SONY FDR-X1000V）の魚眼レンズの歪曲補正と、カメラの傾き（水平・上下の向き）の補正

補正後の画像 = 元の画像と同じ大きさ（W x H）で、「縦の線（柱・立っている人）がまっすぐ垂直に写る」画像。
  円筒図法（横 = 方位角に比例、縦 = 仰角の tan）。完全に直線にする方式（透視図法）は、このカメラの横約 130 度を
  入れると画面の端が大きく引き伸ばされ、中央の選手が半分以下に小さくなる（2026-12-13 組手で中央の倍率 0.42）ため使わない。
  円筒図法では縦の線は垂直な直線、水平線の高さ（目の高さ）の横線も直線。床と壁の境目などは少し弓なりに残る。
ffmpeg の v360 フィルター（input=equisolid → output=cylindrical）で作る。解析（骨格の点）は同じ式で補正後の座標へ移す
  （式と ffmpeg の結果の差は 0.4 画素。geometry の点のテストで確認）。

レンズ: 等立体角射影（r = 2 f sin(θ/2)）。f は 4K（幅 3840）で 1700 画素。
  2026-12-13 の素材（C0003・C0004）の 24 コマから、壁・柱・天井の照明など長くまっすぐな線を自動で拾い、
  補正後にまっすぐになる f を探して決めた（曲がり 6.3/1000 → 1.8/1000）。仕様の焦点距離 2.8mm・画素 1.55µm（≒ 1806 画素）とも合う。

カメラの向き（動画ファイルごと。電池交換でカメラがずれることがあるため）:
  柱・扉の枠など建物の縦の線（試合中のコマから自動で拾う）が最も多く垂直（±1 度以内）になる
  上下の向き（pitch）と水平の回転（roll）を探す。床・天井の線はパースがあるので使わない。
  画面の左・中央・右にバランスよく縦の線がある時は線だけ、そうでない時は選手の脊柱線（±2 度以内）も合わせて使う
  （ユーザー指定 2026-12-15。上下の向きは画面の左右の端の線、回転は中央の線で決まるため）。
  上下の向きも直すのは、カメラが少し下を向いていると、まっすぐ立った人でも画面の端ほど外側へ傾いて写るため
  （2026-12-13 組手: 画面の左端 -13.5 度 〜 右端 +4.4 度 → 補正後 +1.4 〜 -3.2 度）。

写す範囲（fo, dx, dy）: 選手が動いた範囲が必ず入り、元の映像より拡大はしない（fo <= f）範囲で、
  元の映像が写っていない所（黒）がいちばん少なくなるように自動で選ぶ。
"""
import math
import numpy as np

GEO_VERSION = 3
F_PER_W = 1700.0 / 3840.0           # 等立体角射影の f（画像の幅に対する比）
# 元の映像のレンズ: 'equisolid' = 魚眼（等立体角射影。誠和道場の大会のカメラ）、'rect' = ふつうのレンズ（透視投影。スマホなど）、
# 'cyl' = 円筒図法（手持ちの映像のカメラの回転を打ち消して作り直した映像。stabilize.py）。
# 動画編集ツールは 'equisolid' のまま。Colab の解析ツール（clip.py）は、使う人が選んだカメラに合わせて SRC_LENS と F_PER_W を変える
SRC_LENS = 'equisolid'
CYL_CY = None                       # 'cyl' の時、仰角 0（水平線）の行（画素）。None なら画面の縦の中央（stabilize.render が鉛直に合わせて作った映像は、下向きの分だけずれる）
LEVEL_TOL = 2.0                     # この角度以内を「垂直」とみなす（度）


def lens_f(W):
    return F_PER_W * W


def _rot(pitch, roll):
    """補正後カメラの光線 u → 元カメラの光線 v = R u（v360 の pitch・roll と同じ向き。点の位置で確かめ済み）"""
    p, r = math.radians(pitch), math.radians(roll)
    Rx = np.array([[1, 0, 0], [0, math.cos(p), -math.sin(p)], [0, math.sin(p), math.cos(p)]])
    Rz = np.array([[math.cos(r), -math.sin(r), 0], [math.sin(r), math.cos(r), 0], [0, 0, 1]])
    return Rx @ Rz


def src_rays(p, W, H):
    """元画像の画素 (...,2) → 元カメラの光線（単位ベクトル, x 右・y 下・z 前）"""
    p = np.asarray(p, np.float64)
    f = lens_f(W)
    d = p - [W / 2, H / 2]
    if SRC_LENS == 'cyl':
        ph, t = d[..., 0] / f, (p[..., 1] - (H / 2 if CYL_CY is None else CYL_CY)) / f
        v = np.stack([np.sin(ph), t, np.cos(ph)], -1)
        return v / np.linalg.norm(v, axis=-1, keepdims=True)
    rd = np.hypot(d[..., 0], d[..., 1])
    th = np.arctan(rd / f) if SRC_LENS == 'rect' else 2 * np.arcsin(np.clip(rd / (2 * f), 0, 1))
    s = np.where(rd > 0, np.sin(th) / np.maximum(rd, 1e-9), 0)
    return np.stack([d[..., 0] * s, d[..., 1] * s, np.cos(th)], -1)


def ray_to_src(v, W, H):
    v = np.asarray(v, np.float64)
    f = lens_f(W)
    if SRC_LENS == 'cyl':
        ph = np.arctan2(v[..., 0], v[..., 2])
        t = v[..., 1] / np.maximum(np.hypot(v[..., 0], v[..., 2]), 1e-12)
        return np.stack([W / 2 + f * ph, (H / 2 if CYL_CY is None else CYL_CY) + f * t], -1)
    th = np.arccos(np.clip(v[..., 2] / np.maximum(np.linalg.norm(v, axis=-1), 1e-12), -1, 1))
    h = np.hypot(v[..., 0], v[..., 1])
    rd = f * np.tan(np.minimum(th, math.radians(89))) if SRC_LENS == 'rect' else 2 * f * np.sin(th / 2)
    s = np.where(h > 0, rd / np.maximum(h, 1e-12), 0)
    return np.stack([W / 2 + v[..., 0] * s, H / 2 + v[..., 1] * s], -1)


def cyl_coords(u):
    """補正後カメラの光線 → 円筒図法の (方位角, 仰角の tan)"""
    h = np.hypot(u[..., 0], u[..., 2])
    with np.errstate(all='ignore'):
        return np.arctan2(u[..., 0], u[..., 2]), np.where(h > 1e-9, u[..., 1] / h, np.nan)


class Geo:
    """1 つの動画ファイルの補正。
    lens=True : 歪曲補正（円筒図法）。level=True なら pitch・roll も直す
    lens=False: level=True なら水平の回転（roll）だけ（魚眼のまま回す）"""

    def __init__(self, W, H, lens=True, level=True, pitch=0.0, roll=0.0, fo=None, dx=0, dy=0):
        self.W, self.H = int(W), int(H)
        self.lens = bool(lens)
        self.level = bool(level)
        self.pitch = float(pitch) if (level and lens) else 0.0
        self.roll = float(roll) if level else 0.0
        self.fo = float(fo or lens_f(W))
        self.dx, self.dy = (int(dx), int(dy)) if lens else (0, 0)   # 補正後の画面の中心のずらし（画素）
        self.R = _rot(self.pitch, self.roll)
        self.hshift = 0.0     # 水平線の行だけをずらす量（画素。映像・点は動かさない）。柱に合わせて作り直した手持ち撮影で、
                              # 身長と撮影の高さから上下の向きを直す時に使う（映像を回すと柱が傾き、体幹の傾きを誤って測った）

    def horizon(self):
        """補正後の画面での水平線の行"""
        return self.H / 2 - self.dy + getattr(self, 'hshift', 0.0)

    def active(self):
        return self.lens or abs(self.roll) > 1e-6

    def sig(self):
        """キャッシュ・解析結果の見分け用（補正しない時は None）"""
        if not self.active():
            return None
        sg = [GEO_VERSION, int(self.lens), round(self.pitch, 2), round(self.roll, 2), round(self.fo, 1),
              self.dx, self.dy]
        if getattr(self, 'hshift', 0.0):
            sg.append(round(self.hshift, 1))
        return sg

    # ---- 座標の変換
    def to_corr(self, p):
        """元画像の画素 (...,2) → 補正後の画素。写らない点は nan"""
        p = np.asarray(p, np.float64)
        if not self.active():
            return p.copy()
        if not self.lens:
            a = math.radians(self.roll)
            d = p - [self.W / 2, self.H / 2]
            x = d[..., 0] * math.cos(a) + d[..., 1] * math.sin(a)
            y = -d[..., 0] * math.sin(a) + d[..., 1] * math.cos(a)
            return np.stack([x + self.W / 2, y + self.H / 2], -1)
        phi, t = cyl_coords(src_rays(p, self.W, self.H) @ self.R)      # R^T v
        return np.stack([self.W / 2 + self.fo * phi - self.dx, self.H / 2 + self.fo * t - self.dy], -1)

    def to_src(self, q):
        """補正後の画素 (...,2) → 元画像の画素"""
        q = np.asarray(q, np.float64)
        if not self.active():
            return q.copy()
        if not self.lens:
            a = math.radians(self.roll)
            d = q - [self.W / 2, self.H / 2]
            x = d[..., 0] * math.cos(a) - d[..., 1] * math.sin(a)
            y = d[..., 0] * math.sin(a) + d[..., 1] * math.cos(a)
            return np.stack([x + self.W / 2, y + self.H / 2], -1)
        phi = (q[..., 0] - self.W / 2 + self.dx) / self.fo
        t = (q[..., 1] - self.H / 2 + self.dy) / self.fo
        u = np.stack([np.sin(phi), t, np.cos(phi)], -1)
        return ray_to_src(u @ self.R.T, self.W, self.H)

    def kp(self, k):
        """骨格の点 (...,17,2) を補正後の座標へ（float32）"""
        return self.to_corr(k).astype(np.float32)

    # ---- ffmpeg
    def vf(self):
        """元の映像の先頭に付ける ffmpeg のフィルター（末尾に ','）。補正しない時は ''。
        元の映像が写っていない所（補正で画面の角などにできる）は、元の映像をぼかして広げたもので埋める
        （真っ黒より目立たない）。後ろのフィルターはこの出力につながる"""
        if not self.active():
            return ''
        W, H = self.W, self.H
        f = lens_f(W)
        if SRC_LENS == 'rect':
            ih, iv, inp = math.degrees(2 * math.atan(W / 2 / f)), math.degrees(2 * math.atan(H / 2 / f)), 'flat'
        elif SRC_LENS == 'cyl':
            ih, iv, inp = math.degrees(W / f), math.degrees(2 * math.atan(H / 2 / f)), 'cylindrical'
        else:
            ih, iv, inp = math.degrees(4 * math.asin(min(1.0, W / (4 * f)))), math.degrees(4 * math.asin(min(1.0, H / (4 * f)))), 'equisolid'
        if not self.lens:
            fg = (f'v360=input={inp}:output={inp}:ih_fov={ih:.5f}:iv_fov={iv:.5f}:h_fov={ih:.5f}:'
                  f'v_fov={iv:.5f}:roll={self.roll:.4f}:interp=cubic:w={W}:h={H}:alpha_mask=1')
        else:
            # 中心のずらしは、大きめに作って切り出す（円筒図法では横・縦とも平行移動になる）
            W2, H2 = W + 2 * abs(self.dx), H + 2 * abs(self.dy)
            hf = math.degrees(W2 / self.fo)
            vfov = math.degrees(2 * math.atan(H2 / 2 / self.fo))
            fg = (f'v360=input={inp}:output=cylindrical:ih_fov={ih:.5f}:iv_fov={iv:.5f}:h_fov={hf:.5f}:'
                  f'v_fov={vfov:.5f}:pitch={self.pitch:.4f}:roll={self.roll:.4f}:interp=cubic:w={W2}:h={H2}:'
                  f'alpha_mask=1,crop@geo={W}:{H}:{abs(self.dx) + self.dx}:{abs(self.dy) + self.dy}')
        bw, bh = max(2, W // 8 // 2 * 2), max(2, H // 8 // 2 * 2)
        return (f'split=2[geo_a][geo_b];[geo_b]scale={bw}:{bh},boxblur=12:2,scale={W}:{H}[geo_bg];'
                f'[geo_a]{fg}[geo_fg];[geo_bg][geo_fg]overlay=format=auto,format=yuv420p,')

    def valid_fraction(self, box=None, n=48):
        """補正後の画面（または box=(x0,y0,x1,y1)）のうち、元の映像が写っている割合"""
        x0, y0, x1, y1 = box or (0, 0, self.W, self.H)
        xs, ys = np.meshgrid(np.linspace(x0, x1, n), np.linspace(y0, y1, n))
        s = self.to_src(np.stack([xs, ys], -1))
        ok = (s[..., 0] >= 0) & (s[..., 0] <= self.W) & (s[..., 1] >= 0) & (s[..., 1] <= self.H)
        return float(ok.mean())


def spine_tilt(hip_rays, sh_rays, R):
    """補正後の画面での脊柱線の傾き（度, 右に傾くと +）。円筒図法でも透視図法でも、鉛直線は画面の縦線になる"""
    uh, us = hip_rays @ R, sh_rays @ R
    with np.errstate(all='ignore'):
        ph = uh[:, :2] / uh[:, 2:]
        ps = us[:, :2] / us[:, 2:]
    d = ps - ph
    return np.degrees(np.arctan2(d[:, 0], -d[:, 1]))


def estimate_level(hips, shoulders, W, H, lens=True):
    """脊柱線（元画像の腰の中点・肩の中点, (N,2)）が最も多く垂直（±LEVEL_TOL 度）になる向き。
    lens=False の時は roll だけ。戻り値 dict(pitch, roll, before, after, n) または None"""
    vh, vs = src_rays(hips, W, H), src_rays(shoulders, W, H)
    if len(vh) < 30:
        return None
    if not lens:
        # 魚眼のまま回す時は、元画像の上での傾き
        d = np.asarray(shoulders, float) - np.asarray(hips, float)
        a = np.degrees(np.arctan2(d[:, 0], -d[:, 1]))
        cnt = lambda r: int((np.abs(a - r) < LEVEL_TOL).sum())
        best = max((cnt(r), r) for r in np.arange(-15, 15.001, 0.05))   # 傾き r の向きへ回すと垂直になる（点で確認済み）
        return dict(pitch=0.0, roll=round(float(best[1]), 2), before=round(cnt(0) / len(a), 3),
                    after=round(best[0] / len(a), 3), n=int(len(a)))

    def count(p, r):
        return int((np.abs(spine_tilt(vh, vs, _rot(p, r))) < LEVEL_TOL).sum())

    best = max((count(p, r), p, r) for p in np.arange(-40, 40.1, 1.0) for r in np.arange(-15, 15.01, 0.5))
    _, p0, r0 = best
    best = max((count(p, r), p, r) for p in np.arange(p0 - 1, p0 + 1.001, 0.1)
               for r in np.arange(r0 - 0.5, r0 + 0.501, 0.05))
    n, p, r = best
    return dict(pitch=round(float(p), 2), roll=round(float(r), 2),
                before=round(count(0, 0) / len(vh), 3), after=round(n / len(vh), 3), n=int(len(vh)))


def find_vertical_lines(gray, geo0, scale):
    """歪みだけ直した画像（geo0 で作った gray, 1/scale に縮小）から、縦に近い長い直線を拾い、
    元画像の画素の (上端, 下端, 長さ) を返す"""
    import cv2
    L = cv2.createLineSegmentDetector().detect(gray)[0]
    if L is None:
        return np.zeros((0, 2)), np.zeros((0, 2)), np.zeros(0)
    L = L.reshape(-1, 4) * scale
    d = L[:, 2:] - L[:, :2]
    ln = np.hypot(d[:, 0], d[:, 1])
    ang = np.degrees(np.arctan2(np.abs(d[:, 0]), np.abs(d[:, 1])))
    k = (ln > 0.06 * geo0.H) & (ang < 25)
    L, ln = L[k], ln[k]
    a, b = geo0.to_src(L[:, :2]), geo0.to_src(L[:, 2:])
    up = (a[:, 1] < b[:, 1])[:, None]
    return np.where(up, a, b), np.where(up, b, a), ln


def estimate_level_lines(top, bot, ln, W, H, lens=True, tol=1.0):
    """建物の縦の線（元画像の上端・下端, (N,2)、長さ）が最も多く垂直（±tol 度, 長さで重み）になる向き。
    lens=False の時は回転だけ（上下の向きは 0 として）。戻り値 dict(pitch, roll, before, after, n) または None"""
    if len(ln) < 10:
        return None
    vt, vb = src_rays(top, W, H), src_rays(bot, W, H)
    w = np.asarray(ln, float) / np.sum(ln)

    def score(p, r):
        return float((w * (np.abs(spine_tilt(vb, vt, _rot(p, r))) < tol)).sum())

    ps = np.arange(-30, 30.1, 1.0) if lens else np.array([0.0])
    best = max((score(p, r), p, r) for p in ps for r in np.arange(-12, 12.01, 0.5))
    _, p0, r0 = best
    ps = np.arange(p0 - 1, p0 + 1.001, 0.1) if lens else np.array([0.0])
    best = max((score(p, r), p, r) for p in ps for r in np.arange(r0 - 0.5, r0 + 0.501, 0.05))
    sc, p, r = best
    return dict(pitch=round(float(p), 2), roll=round(float(r), 2), before=round(score(0, 0), 3),
                after=round(sc, 3), n=int(len(ln)))


def fit_view(points, W, H, pitch, roll, margin=0.02, q=0.1):
    """補正後に points（元画像の画素, (N,2): 選手の骨格の点）が収まる (fo, dx, dy, 収まる割合)。
    元の映像より拡大はしない（fo <= f）。その範囲で、元の映像が写っていない所がいちばん少ない中心を選ぶ。
    q: 端の外れ値として除く割合（%）"""
    f = lens_f(W)
    phi, t = cyl_coords(src_rays(points, W, H) @ _rot(pitch, roll))
    ok = np.isfinite(phi) & np.isfinite(t)
    phi, t = phi[ok], t[ok]
    x0, x1 = np.percentile(phi, [q, 100 - q])
    y0, y1 = np.percentile(t, [q, 100 - q])
    fo = min(f, W * (1 - 2 * margin) / (x1 - x0), H * (1 - 2 * margin) / (y1 - y0))
    mx, my = W * margin, H * margin
    # 選手の範囲が画面に入る中心のずらしの範囲
    dx_lo, dx_hi = fo * x1 - W / 2 + mx, fo * x0 + W / 2 - mx
    dy_lo, dy_hi = fo * y1 - H / 2 + my, fo * y0 + H / 2 - my
    best = None
    for dx in np.linspace(dx_lo, dx_hi, 9) if dx_hi > dx_lo else [(dx_lo + dx_hi) / 2]:
        for dy in np.linspace(dy_lo, dy_hi, 9) if dy_hi > dy_lo else [(dy_lo + dy_hi) / 2]:
            g = Geo(W, H, True, True, pitch, roll, fo, round(dx), round(dy))
            v = g.valid_fraction(n=32)
            if best is None or v > best[0] + 1e-6:
                best = (v, round(dx), round(dy))
    g = Geo(W, H, True, True, pitch, roll, fo, best[1], best[2])
    c = g.to_corr(np.asarray(points, float)[ok])
    inside = float(((c[:, 0] >= 0) & (c[:, 0] < W) & (c[:, 1] >= 0) & (c[:, 1] < H)).mean())
    return float(fo), best[1], best[2], inside


LINE_BALANCE = 0.12      # 左・中央・右の 3 つの範囲それぞれに、縦の線の長さの合計の 12% 以上あれば「バランスよく写っている」
LINE_MIN = 30            # 縦の線がこの本数以上


def line_balance(top, bot, ln, W):
    """縦の線の長さの、画面の左・中央・右（3 等分）への配分"""
    if len(ln) == 0:
        return [0.0, 0.0, 0.0]
    x = (np.asarray(top)[:, 0] + np.asarray(bot)[:, 0]) / 2
    z = np.clip((x / W * 3).astype(int), 0, 2)
    w = np.asarray(ln, float)
    return [round(float(w[z == i].sum() / w.sum()), 3) for i in range(3)]


def estimate_level_auto(top, bot, ln, hips, shoulders, W, H):
    """柱など縦の線がバランスよくあれば線だけ、なければ線と選手の脊柱線の両方が最も多く垂直になる向き。
    戻り値 dict(pitch, roll, by, balance, lines_before, lines_after, n_lines, spines_before, spines_after, n_spines)"""
    bal = line_balance(top, bot, ln, W)
    nl = len(ln)
    use_lines = nl >= 10
    use_spines = len(hips) >= 30 and not (nl >= LINE_MIN and min(bal) >= LINE_BALANCE)
    by = 'lines' if use_lines and not use_spines else 'lines+spines' if use_lines else 'spines' if use_spines else None
    out = dict(pitch=0.0, roll=0.0, by=by, balance=bal, n_lines=int(nl), n_spines=int(len(hips)),
               lines_before=None, lines_after=None, spines_before=None, spines_after=None)
    if by is None:
        return out
    if use_lines:
        vt, vb = src_rays(top, W, H), src_rays(bot, W, H)
        wl = np.asarray(ln, float) / np.sum(ln)
    if len(hips):
        vh, vs = src_rays(hips, W, H), src_rays(shoulders, W, H)

    def fl(p, r):
        return float((wl * (np.abs(spine_tilt(vb, vt, _rot(p, r))) < 1.0)).sum())

    def fs(p, r):
        return float((np.abs(spine_tilt(vh, vs, _rot(p, r))) < LEVEL_TOL).mean())

    def score(p, r):
        return (fl(p, r) if use_lines else 0.0) + (fs(p, r) if use_spines else 0.0)

    _, p0, r0 = max((score(p, r), p, r) for p in np.arange(-30, 30.1, 1.0) for r in np.arange(-12, 12.01, 0.5))
    _, p, r = max((score(p, r), p, r) for p in np.arange(p0 - 1, p0 + 1.001, 0.1)
                  for r in np.arange(r0 - 0.5, r0 + 0.501, 0.05))
    out.update(pitch=round(float(p), 2), roll=round(float(r), 2))
    if use_lines:
        out.update(lines_before=round(fl(0, 0), 3), lines_after=round(fl(p, r), 3))
    if len(hips) >= 30:
        out.update(spines_before=round(fs(0, 0), 3), spines_after=round(fs(p, r), 3))
    return out
