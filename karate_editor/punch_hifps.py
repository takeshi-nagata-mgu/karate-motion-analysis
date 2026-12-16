"""突の速さを、元の動画のコマ数（1 秒 30 コマ）で測り直す

骨格の解析は 1 秒 10 コマで行うが、突は 0.1 秒ほどで伸びきるため、10 コマ/秒では速い人と普通の人の差が出にくい
（伸びきる前後の 2 コマの間で、どちらもほぼ同じだけ動いて見える）。そこで、10 コマ/秒の解析で見つけた突の場面の
前後（0.4 秒前〜0.25 秒後）だけ、元の動画を全コマ読み、選手の範囲を切り出して骨格を検出し直す（RTMPose-m、CPU で 1 枚 約 20 ms）。

速さ = 手首の画面の上の速さ（前後のコマの差）の最大 [画素/秒]
      x 1 画素の実際の長さ（カメラの高さ / 足元の地平線からの下がり D）[m/画素]
      x 向きの補正（3 次元の推定で、伸びきった腕（肩→手首）の向きのうち画面に平行な成分の割合の逆数。カメラの方へ向かう突ほど大きい。1〜2.5）
"""
import os, json, hashlib, subprocess
import numpy as np

MODEL_URL = ('https://download.openmmlab.com/mmpose/v1/projects/rtmposev1/onnx_sdk/'
             'rtmpose-m_simcc-body7_pt-body7_420e-256x192-e48f03d0_20230504.zip')
VERSION = 1
PRE, POST = 0.4, 0.25             # 突の瞬間の前後に読む秒数
DIR_MAX = 2.0                     # 向きの補正の上限（カメラの方へ 60 度まで）
ARM_RATIO = 0.425                 # 腕（肩→手首）の長さ / 体幹＋太もも＋すねの長さ（人体の標準的な比率）
RADIAL_MIN = 0.25                 # 速さを測るコマの、手首の動きのうち肩から離れる向きの割合の下限
LEVEL_MAX = 0.5                   # 手首の動きのうち上下の成分の割合の上限（水平から 30 度）
SC_MIN = 0.5                      # 手首の検出の信頼度がこれ未満のコマは使わない

_model = None
DEVICE = 'cpu'                    # 動画編集ツールは CPU（解析の値をそろえるため）。Colab の解析ツール（clip.py）は 'cuda'


def model():
    global _model
    if _model is None:
        import onnxruntime as ort
        ort.set_default_logger_severity(3)
        from rtmlib import RTMPose
        _model = RTMPose(MODEL_URL, model_input_size=(192, 256), backend='onnxruntime', device=DEVICE)
    return _model


def _fps(info):
    a, b = str(info.get('fps', '30000/1001')).split('/') if '/' in str(info.get('fps', '')) else (info.get('fps', 30), 1)
    return float(a) / float(b)


def _read(src, s, e, crop, fps):
    """元の動画の s〜e 秒を全コマ、crop=(x, y, w, h) で切り出して読む → (n, h, w, 3) BGR と各コマの時刻"""
    from .render import CREATE_NO_WINDOW  # noqa
    x, y, w, h = crop
    cmd = ['ffmpeg', '-v', 'error', '-ss', f'{max(0.0, s - 2.0):.3f}', '-i', src, '-ss', f'{min(2.0, s):.3f}',
           '-t', f'{e - s:.3f}', '-vf', f'crop={w}:{h}:{x}:{y}', '-f', 'rawvideo', '-pix_fmt', 'bgr24', '-']
    p = subprocess.run(cmd, capture_output=True, creationflags=CREATE_NO_WINDOW)
    buf = np.frombuffer(p.stdout, np.uint8)
    n = len(buf) // (w * h * 3)
    return buf[:n * w * h * 3].reshape(n, h, w, 3), s + np.arange(n) / fps


def _bbox(kp, ok, W, H, extra=0.3):
    """関節の点から選手の枠（突の腕が伸びる分、横に広げる）"""
    p = kp[ok]
    if len(p) < 4:
        return None
    x0, y0 = p.min(0)
    x1, y1 = p.max(0)
    w, h = x1 - x0, y1 - y0
    m = max(w, h)
    return [max(0, x0 - extra * m - 0.1 * w), max(0, y0 - 0.15 * h), min(W, x1 + extra * m + 0.1 * w), min(H, y1 + 0.1 * h)]


def measure(src, info, geo, players, cache_dir, cam_height, cancel=lambda: False):
    """players: [dict(t=10fps の時刻 (T,), k=補正後の骨格 (T,17,2), c=(T,17), events=[(i, wr), ...],
                       D=足元の地平線からの下がり (T,) 画素, A=3 次元の関節（m, Human3.6M 順）, c2h=COCO→H36M の対応)]
    → 各選手の突の速さ（m/秒）の一覧（events と同じ順。測れなかった突は nan）"""
    W, H = info['width'], info['height']
    fps = _fps(info)
    ga = geo is not None and geo.active()
    # 読む範囲（前後の突が重なれば 1 つにまとめる。2 人の選手の突もまとめて読む）
    wins = []
    for pi, pl in enumerate(players):
        for ei, (i, wr) in enumerate(pl['events']):
            t = float(pl['t'][i])
            wins.append([t - PRE, t + POST, [(pi, ei)]])
    wins.sort()
    merged = []
    for w in wins:
        if merged and w[0] <= merged[-1][1] + 0.1:
            merged[-1][1] = max(merged[-1][1], w[1])
            merged[-1][2] += w[2]
        else:
            merged.append(w)
    out = [[np.nan] * len(pl['events']) for pl in players]
    for s, e, evs in merged:
        if cancel():
            return None
        pis = sorted({pi for pi, _ in evs})
        # 各コマの選手の枠（元の画像の座標）。10 コマ/秒の骨格を補間して求める
        tt = np.arange(s, e, 1 / fps)
        boxes = {}
        for pi in pis:
            pl = players[pi]
            kk = np.stack([np.stack([np.interp(tt, pl['t'], pl['k'][:, j, a]) for a in range(2)], -1)
                           for j in range(17)], 1)
            ok = np.stack([np.interp(tt, pl['t'], pl['c'][:, j]) > 0.3 for j in range(17)], 1)
            if ga:
                kk = geo.to_src(kk)
            boxes[pi] = [_bbox(kk[n], ok[n] & np.isfinite(kk[n]).all(-1), W, H) for n in range(len(tt))]
        allb = np.array([b for pi in pis for b in boxes[pi] if b is not None])
        if not len(allb):
            continue
        x0, y0 = int(allb[:, 0].min()) // 2 * 2, int(allb[:, 1].min()) // 2 * 2
        x1, y1 = int(np.ceil(allb[:, 2].max())), int(np.ceil(allb[:, 3].max()))
        crop = (x0, y0, (x1 - x0) // 2 * 2, (y1 - y0) // 2 * 2)
        key = [VERSION, os.path.basename(src), round(s, 3), round(e, 3), list(crop),
               [[None if b is None else [round(v) for v in b] for b in boxes[pi]] for pi in pis]]
        h = hashlib.md5(json.dumps(key).encode()).hexdigest()[:12]
        path = os.path.join(cache_dir, f'hifps_{os.path.splitext(os.path.basename(src))[0]}_{s:.1f}_{h}.npz')
        if os.path.exists(path):
            z = np.load(path)
            ft, KP, SC = z['t'], z['kp'], z['sc']
        else:
            frames, ft = _read(src, s, e, crop, fps)
            KP = np.full((len(pis), len(frames), 17, 2), np.nan, np.float32)
            SC = np.zeros((len(pis), len(frames), 17), np.float32)
            m = model()
            for n, img in enumerate(frames):
                tn = min(len(tt) - 1, int(round((ft[n] - s) * fps)))
                for q, pi in enumerate(pis):
                    b = boxes[pi][tn]
                    if b is None:
                        continue
                    kp, sc = m(img, [[b[0] - x0, b[1] - y0, b[2] - x0, b[3] - y0]])
                    KP[q, n] = kp[0] + [x0, y0]
                    SC[q, n] = sc[0]
            np.savez_compressed(path, t=ft, kp=KP, sc=SC)
        for q, pi in enumerate(pis):
            pl = players[pi]
            kp = geo.kp(KP[q]) if ga else KP[q]
            for pj, ei in evs:
                if pj != pi:
                    continue
                i, wr = pl['events'][ei]
                t = float(pl['t'][i])
                mpp = cam_height / pl['D'][i] if np.isfinite(pl['D'][i]) and pl['D'][i] > 0 else np.nan
                if not np.isfinite(mpp):
                    continue
                arm_px = ARM_RATIO * pl['size'] / mpp
                sh = wr - 4
                v, r_ext = _speed(ft, kp[:, wr], kp[:, sh], SC[q][:, wr], SC[q][:, sh], t, arm_px)
                if not np.isfinite(v):
                    continue
                # 向きの補正: 3 次元の推定と、画面の上で腕が短く写っている割合（腕の長さ / 伸びきった時の肩→手首）の小さい方
                f2 = float(np.clip(arm_px * 0.95 / r_ext, 1.0, DIR_MAX)) if r_ext > 0 else 1.0
                f = min(f2, _dir_factor(pl['A'], pl['c2h'][wr], i, pl['c2h'][sh]))
                # (速さ m/秒, 向きの補正の倍率)。倍率が大きいほどカメラの方（奥行きの向き）へ出た突
                out[pi][ei] = (v * mpp * f, f)
    return out


def _smooth(p, ok):
    """信頼度の低いコマを除き、前後 3 コマの中央値でならす（検出がたまに跳ぶと、ならさないと実際より何倍も速く出る）"""
    q = np.where(ok[:, None], p, np.nan)
    m = q.copy()
    for n in range(1, len(q) - 1):
        w = q[n - 1:n + 2]
        if np.isfinite(w).all(-1).sum() >= 2 and np.isfinite(q[n]).all():
            m[n] = np.nanmedian(w, 0)
    return m


def _speed(ft, p, s, sc, scs, t, arm_px):
    """突の速さ [画素/秒] と、伸びきった時の肩→手首の画面の上の長さ [画素]。
    手首の画面の上の速さ（前後のコマの差）の、突の瞬間（腕が伸びきった 10 コマ/秒のコマ）の 0.25 秒前〜0.1 秒後での最大。ただし
      ・腕が伸びている最中（手首の動きの 25% 以上が肩から離れる向き）のコマだけ。突は腰から拳が出て体も回るので、
        離れる向きの成分は 4 割ほどのことが多い。また、突の間に腕が腕の長さの 1/4 以上伸びること（体の回転や腕を振る動きは除く）
      ・手首が肩から腕の長さの 1.25 倍以内（背景などに跳んだ検出を除く）
      ・手首の動きの向きが水平から 30 度以内（突は水平に出る。カメラは肩の高さに近いので、カメラの方へ向かう突も画面の上で上下にはほとんど動かない）
      ・手首・肩の検出の信頼度が SC_MIN 以上"""
    w = _smooth(p, sc >= SC_MIN)
    sh = _smooth(s, scs >= SC_MIN)
    r = np.linalg.norm(w - sh, axis=1)
    r[r > 1.25 * arm_px] = np.nan
    best, r_ext = np.nan, np.nan
    for n in range(2, len(ft) - 2):
        if not (t - 0.25 <= ft[n] <= t + 0.1):
            continue
        dt = ft[n + 1] - ft[n - 1]
        dw = w[n + 1] - w[n - 1]
        v = np.linalg.norm(dw) / dt
        if np.isfinite(v) and abs(dw[1]) > LEVEL_MAX * np.linalg.norm(dw):
            continue                  # 上下に大きく動く（下段払いなど、突ではない）
        dr = (r[n + 1] - r[n - 1]) / dt
        if not (np.isfinite(v) and np.isfinite(dr)) or dr < RADIAL_MIN * v:
            continue
        if not (v <= best):
            best = v
    sel = (ft >= t - 0.1) & (ft <= t + 0.15) & np.isfinite(r)
    if sel.any():
        r_ext = float(r[sel].max())
    pre = (ft >= t - 0.4) & (ft <= t) & np.isfinite(r)
    if not pre.any() or not (r_ext - r[pre].min() >= 0.25 * arm_px):
        return np.nan, r_ext
    return best, r_ext


def _dir_factor(A, w, i, sh=None):
    """3 次元の推定から、突が伸びきった時の「肩→手首」の向きのうち、画面に平行な成分（x, y）の割合の逆数
    （突は腕の向きに伸びるので、腕がカメラの方を向くほど、画面の上の動きは実際より小さく写る）"""
    if A is None or sh is None:
        return 1.0
    d = np.nanmedian(A[max(0, i - 1):i + 2, w] - A[max(0, i - 1):i + 2, sh], 0)
    full = np.linalg.norm(d)
    plane = np.hypot(d[0], d[1])
    if not (full > 0 and plane > 0):
        return 1.0
    return float(np.clip(full / plane, 1.0, DIR_MAX))
