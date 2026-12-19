"""Colab の解析ツール用: 1 本の動画の、指定した範囲・人物の動作を解析する（画面なし）

動画編集ツールと同じ計算（pose.measure_players）を使う。違いは次のとおり:
  ・試合の区間・選手は自動では決めず、使う人が範囲と人物を選ぶ
  ・歪曲補正・水平補正は、その範囲の映像（柱などの縦の線と、立っている人の脊柱線）から求める
  ・撮影の高さは使う人が入れる（床の上の位置・速さを m で求めるのに使う）
  ・骨格の検出は GPU があれば GPU で行う
点数の基準（SCORE_REF・SCORE_SD）は誠和道場の 2026.12.13 の大会のもの。撮り方が違うと、点数の意味が少し変わる。
解析部（pose.py など）を更新したら、このファイルと colab_tool/ も合わせて更新すること（作業メモ参照）。
"""
import os, subprocess, time, types
import numpy as np
from . import pose as P, geometry as G, punch_hifps, stabilize as STB
from .render import probe

SK = [(5, 7), (7, 9), (6, 8), (8, 10), (5, 6), (11, 12), (5, 11), (6, 12), (11, 13), (13, 15), (12, 14), (14, 16), (0, 5), (0, 6)]
COLORS = [(230, 60, 60), (60, 110, 230), (40, 170, 70), (220, 150, 20), (160, 70, 200), (20, 170, 190)]   # RGB


def use_gpu():
    """GPU があれば、骨格の検出（RTMO・RTMPose）を GPU で行う。
    GPU の部品（CUDA）が合わないと、エラーを出さずに CPU で動くことがあるので、検出モデルが実際に使っている部品で確かめる"""
    try:
        m = P.model(log=lambda s: None)
        prov = m.session.get_providers()
        if P._device == 'cuda' and prov and prov[0] == 'CUDAExecutionProvider':
            punch_hifps.DEVICE = 'cuda'
            return True
    except Exception:
        pass
    punch_hifps.DEVICE = 'cpu'
    return False


def _rotation(src):
    """動画の回転の情報（度。スマホの縦撮りは 90 か 270 のことが多い）"""
    import json
    try:
        d = json.loads(subprocess.run(['ffprobe', '-v', 'error', '-select_streams', 'v:0', '-show_entries',
                                       'stream_tags=rotate:stream_side_data=rotation', '-of', 'json', src],
                                      capture_output=True, text=True).stdout)
        st = d['streams'][0]
        r = st.get('tags', {}).get('rotate')
        if r is None:
            r = next((x['rotation'] for x in st.get('side_data_list', []) if 'rotation' in x), 0)
        return int(round(float(r))) % 360
    except Exception:
        return 0


def load(src):
    """動画の情報（長さ・大きさ）。骨格検出に渡す画像の大きさを、動画の縦横比に合わせる（縦長の動画もゆがめない）"""
    info = probe(src)
    if _rotation(src) % 180 == 90:                 # スマホの縦撮り（回転の情報つき）: ffmpeg は回転して読むので、縦横を入れ替える
        info['width'], info['height'] = info['height'], info['width']
        info['codec'] = info['codec'] + '_rotated'   # GPU のデコーダでの切り出しは回転の前に行われるので使わない（CPU で読む）
    W, H = info['width'], info['height']
    s = 1280 / max(W, H)
    P.AW, P.AH = int(round(W * s / 2)) * 2, int(round(H * s / 2)) * 2
    return info


def frame(src, t, info, width=None):
    """t 秒のコマ（RGB）。width を指定するとその幅に縮める"""
    W, H = info['width'], info['height']
    w = width or W
    h = int(round(H * w / W / 2)) * 2
    raw = subprocess.run(['ffmpeg', '-v', 'error', '-ss', f'{max(0.0, t):.3f}', '-i', src, '-frames:v', '1',
                          '-vf', f'scale={w}:{h}', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-'], capture_output=True).stdout
    if len(raw) < w * h * 3:
        return None
    return np.frombuffer(raw[:w * h * 3], np.uint8).reshape(h, w, 3).copy()


def people(src, t, info):
    """t 秒のコマに写っている人（骨格の点が 5 つ以上見える人）。戻り値 [dict(box=(x0,y0,x1,y1), k, c)]（元の動画の画素）"""
    import cv2
    img = frame(src, t, info)
    if img is None:
        return []
    k, c = P.model()(cv2.resize(img[:, :, ::-1], (P.AW, P.AH)))
    k = np.asarray(k, np.float32).reshape(-1, 17, 2) * [info['width'] / P.AW, info['height'] / P.AH]
    c = np.asarray(c, np.float32).reshape(-1, 17)
    out = []
    for kk, cc in zip(k, c):
        ok = cc > P.KP_TH
        if ok.sum() < 5:
            continue
        p = kk[ok]
        out.append(dict(box=(float(p[:, 0].min()), float(p[:, 1].min()), float(p[:, 0].max()), float(p[:, 1].max())), k=kk, c=cc))
    return out


def draw_people(img, ppl, picked, scale):
    """人物の枠を描く。選んだ人は色付きで番号、選んでいない人は灰色"""
    import cv2
    img = img.copy()
    lw = max(2, int(round(img.shape[1] / 400)))
    for i, p in enumerate(ppl):
        x0, y0, x1, y1 = [int(v * scale) for v in p['box']]
        if i in picked:
            n = picked.index(i)
            col = COLORS[n % len(COLORS)]
            cv2.rectangle(img, (x0, y0), (x1, y1), col, lw + 1)
            cv2.putText(img, str(n + 1), (x0 + 4, y0 + 8 + 14 * lw), cv2.FONT_HERSHEY_SIMPLEX, 0.5 * lw, col, lw + 1)
        else:
            cv2.rectangle(img, (x0, y0), (x1, y1), (200, 200, 200), lw)
    return img


def pick_at(ppl, x, y):
    """クリックした点（元の動画の画素）にいる人の番号。枠の中なら、枠が小さい（手前でない重なりも選べる）方"""
    best = None
    for i, p in enumerate(ppl):
        x0, y0, x1, y1 = p['box']
        m = 0.1 * (x1 - x0)
        if x0 - m <= x <= x1 + m and y0 - m <= y <= y1 + m:
            a = (x1 - x0) * (y1 - y0)
            if best is None or a < best[0]:
                best = (a, i)
    return None if best is None else best[1]


# カメラの種類: (画面での名前, レンズの式, 長い辺の画角（度）)。ふつうのレンズの画角は、スマホのふつうの撮影（35 mm 換算 26 mm 前後、
# 動画の手ぶれ補正で少し狭くなる）とスマホの 0.5 倍の広角（13 mm 前後）の目安。魚眼は誠和道場の大会のカメラ（等立体角射影）の値
CAMERAS = {'normal': ('スマホ・ビデオカメラ（ふつうのレンズ）', 'rect', 66.0),
           'wide': ('スマホの広角（0.5 倍）', 'rect', 100.0),
           'fisheye': ('アクションカメラ・魚眼レンズ', 'equisolid', None)}
F0_FISHEYE = G.F_PER_W                    # 魚眼の f（長い辺に対する比）


def set_camera(camera, W, H, hfov=None):
    """レンズの式と焦点距離（画素）を決める。hfov: 長い辺の画角（度）。入れなければカメラの種類の目安の値。
    床の上の距離（m）・速さは、この焦点距離とカメラの高さから求めるので、画角が 1 割違うと速さも 1 割くらい違う"""
    name, model, fov = CAMERAS[camera]
    fov = float(hfov) if hfov else fov
    L = max(W, H)
    G.SRC_LENS = model
    if model == 'rect':
        f = L / 2 / np.tan(np.radians(fov) / 2)
    elif fov:
        f = L / (4 * np.sin(np.radians(fov) / 4))
    else:
        f = F0_FISHEYE * L
        fov = float(np.degrees(4 * np.arcsin(min(1.0, L / (4 * f)))))
    G.F_PER_W = f / W
    return f'{name}・長い辺の画角 {fov:.0f} 度'


def _geometry(src, info, t0, t1, det, level, log):
    """映像の補正（レンズのゆがみを直し、円筒図法の画面にする）と、カメラの傾き（水平補正）を、解析範囲の映像から求める
    （動画編集ツールの ensure_geometry と同じ考え方）。床の上の距離・速さを m で測るには、この補正が必要（ふつうのレンズでも行う）。
    level=False の時は、カメラは傾いていない（水平・まっすぐ前を向いている）とみなす"""
    W, H = info['width'], info['height']
    hips, shs, allp = [], [], []
    for f in range(len(det['t'])):
        for kp, sc in zip(det['kp'][f], det['sc'][f]):
            ok = sc > P.KP_TH
            if ok.sum() >= 5:
                allp.append(kp[ok])
            if P._standing(kp, sc):
                hips.append(kp[[P.L_HIP, P.R_HIP]].mean(0)); shs.append(kp[[P.L_SH, P.R_SH]].mean(0))
    hips, shs = np.array(hips, np.float64).reshape(-1, 2), np.array(shs, np.float64).reshape(-1, 2)
    allp = np.concatenate(allp) if allp else np.zeros((0, 2))
    pitch = roll = 0.0
    by = None
    txt = '水平補正なし（カメラは傾いていないとみなす）'
    if level:
        g0 = G.Geo(W, H, True, False, fo=G.lens_f(W) * 0.8)
        sw, sh_ = W // 2 // 2 * 2, H // 2 // 2 * 2
        tops, bots, lns = [], [], []
        for t in np.linspace(t0, t1, 10, endpoint=False) + 0.05:
            raw = subprocess.run(['ffmpeg', '-v', 'error', '-ss', f'{t:.2f}', '-i', src, '-frames:v', '1',
                                  '-vf', g0.vf() + f'scale={sw}:{sh_},format=gray', '-f', 'rawvideo', '-'], capture_output=True).stdout
            if len(raw) != sw * sh_:
                continue
            a_, b_, l_ = G.find_vertical_lines(np.frombuffer(raw, np.uint8).reshape(sh_, sw), g0, W / sw)
            tops.append(a_); bots.append(b_); lns.append(l_)
        top = np.concatenate(tops) if tops else np.zeros((0, 2))
        bot = np.concatenate(bots) if bots else np.zeros((0, 2))
        lns = np.concatenate(lns) if lns else np.zeros(0)
        if len(hips) < 30:
            hips, shs = np.zeros((0, 2)), np.zeros((0, 2))
        lv = G.estimate_level_auto(top, bot, lns, hips, shs, W, H)
        by = lv.get('by')
        if by:
            pitch, roll = float(lv['pitch']), float(lv['roll'])
        txt = P.level_text(lv)
    if len(allp) >= 100:
        fo, dx, dy, _ = G.fit_view(allp, W, H, pitch, roll)
    else:
        fo, dx, dy = G.lens_f(W), 0, 0
    geo = G.Geo(W, H, True, True, pitch, roll, fo, dx, dy)
    geo.allp = allp
    geo.level_by = by
    return geo, txt


def _horizon_fit(geo, det, chosen):
    """選んだ選手の大きさ（画面の上の身長）と足元の高さから、補正後の画面での水平線の y を求める。
    同じ人の身長は変わらないので、身長 = a ×（足元の y − 水平線の y）。前後に十分動いていない時は None"""
    ays, Ls = [], []
    for tr in chosen:
        k, c = P._series(det, tr)
        k = geo.kp(k)
        c = np.where(np.isfinite(k).all(-1), c, 0)
        L = P._local_height(k, c)
        ok = (c[:, [P.L_ANK, P.R_ANK]] > P.KP_TH).all(1) & np.isfinite(L)
        ays.append(k[ok][:, [P.L_ANK, P.R_ANK], 1].mean(1))
        Ls.append(L[ok] / np.nanmedian(L[ok]) if ok.sum() else L[ok])
    ay, L = np.concatenate(ays), np.concatenate(Ls)
    if len(ay) < 30:
        return None
    m = np.ones(len(ay), bool)
    for _ in range(3):
        A = np.c_[ay[m], np.ones(m.sum())]
        (a, b), *_ = np.linalg.lstsq(A, L[m], rcond=None)
        res = L - (a * ay + b)
        m = np.abs(res) < 3 * 1.4826 * np.median(np.abs(res[m])) + 1e-9
    if a <= 0:
        return None
    yh = -b / a
    lo, hi = np.percentile(ay[m], [10, 90])
    if (hi - yh) / max(lo - yh, 1e-6) < 1.25 or lo - yh <= 0:
        return None                                  # 遠近の差が小さい（大きさの変わり方から水平線を決められない）
    return float(yh)


def _horizon_from_size(geo, det, chosen, hs, cam_h):
    """身長とカメラの高さが分かっている時の、補正後の画面での水平線の y（各コマの中央値）。
    足首の y − 水平線の y = (カメラの高さ − 足首の高さ) × f / 距離、見かけの体幹と脚の長さ L = 0.78 × 身長 × f / 距離 なので
    水平線の y = 足首の y − (カメラの高さ − 足首の高さ) × L / (0.78 × 身長)。前後にあまり動かない演武でも、1 コマごとに決まる"""
    ys = []
    for tr, h in zip(chosen, hs):
        if not h:
            continue
        k, c = P._series(det, tr)
        k = geo.kp(k)
        c = np.where(np.isfinite(k).all(-1), c, 0)
        L = P._local_height(k, c)
        ok = (c[:, [P.L_ANK, P.R_ANK]] > P.KP_TH).all(1) & np.isfinite(L)
        ay = k[ok][:, [P.L_ANK, P.R_ANK], 1].max(1)
        ys.append(ay - (cam_h - P.ANKLE_H) * L[ok] / (0.78 * h))
    y = np.concatenate(ys) if ys else np.zeros(0)
    return float(np.median(y)) if len(y) >= 30 else None


PITCH_FIX_MAX = 15.0   # 身長と撮影の高さから上下の向きを直す時の上限（度）。これより大きい時は計算が外れている（2026.1218 の手持ちの動画 B で +60 度）


def _pitch_from_size(geo, det, chosen, hs, cam_h, log):
    """身長とカメラの高さの両方が分かっている時、カメラの上下の向きを選手の写る大きさから決める（手持ちのスマホで、
    縦の線から求めた向きがずれていた。2026-12-18 の動画 6 本で、身長から逆算した高さが 0.5〜0.7 m になった）"""
    W, H = geo.W, geo.H
    stab = getattr(geo, 'level_by', None) == 'stab'       # 柱で作り直した映像: 向きは柱で決めた向きからの直し
    if stab:
        # 柱で鉛直に合わせて作り直した映像は回さない（回すと画面の端で柱・体幹が傾く。2026.1218 の手持ちの動画 C で、
        # −9.9 度回して体幹の傾きが 3.8 度 → 5.3 度になった）。水平線の行だけをずらし、床の上の距離を身長と撮影の高さに合わせる
        yh = _horizon_from_size(geo, det, chosen, hs, cam_h)
        if yh is None:
            return geo, ''
        sh = yh - geo.horizon()
        d = float(np.degrees(np.arctan(sh / geo.fo)))
        if abs(d) > PITCH_FIX_MAX:
            log(f'身長と撮影の高さから求めた上下の向きの直しが {d:+.0f} 度と大きすぎるので、使いませんでした')
            return geo, ''
        g = G.Geo(W, H, True, True, geo.pitch, geo.roll, geo.fo, geo.dx, geo.dy)
        g.hshift = sh
        g.allp, g.level_by = geo.allp, 'stab+size'
        # 水平線が下（sh > 0）へずれる = カメラは柱で決めたより上を向いている → 下向きの直しは −d
        log(f'身長と撮影の高さから、カメラの下向きを {-d:+.1f} 度直しました（下向きが +。映像は回さず、水平線の位置だけずらす。柱は垂直のまま）')
        return g, f'身長と撮影の高さから、カメラの下向きを {-d:+.1f} 度直しました（下向きが +。映像は回さず、水平線の位置だけずらす。柱は垂直のまま）。'
    g = G.Geo(W, H, True, True, geo.pitch, geo.roll, geo.fo, geo.dx, geo.dy)   # geo は書き換えない（直しが 0 の時に、geo の印まで変わっていた）
    for _ in range(4):
        yh = _horizon_from_size(g, det, chosen, hs, cam_h)
        if yh is None:
            return geo, ''
        d = float(np.degrees(np.arctan((yh - (H / 2 - g.dy)) / g.fo)))
        if abs(d) < 0.2:
            break
        best = None
        for sg in (1, -1):
            pitch = g.pitch + sg * d
            fo, dx, dy, _ = G.fit_view(geo.allp, W, H, pitch, geo.roll) if len(geo.allp) >= 100 else (g.fo, 0, 0, None)
            g2 = G.Geo(W, H, True, True, pitch, geo.roll, fo, dx, dy)
            y2 = _horizon_from_size(g2, det, chosen, hs, cam_h)
            if y2 is None:
                continue
            e = abs(np.degrees(np.arctan((y2 - (H / 2 - g2.dy)) / g2.fo)))
            if best is None or e < best[0]:
                best = (e, g2)
        if best is None:
            return geo, ''
        g = best[1]
    if abs(g.pitch - geo.pitch) > PITCH_FIX_MAX:
        log(f'身長と撮影の高さから求めた上下の向きの直しが {g.pitch - geo.pitch:+.0f} 度と大きすぎるので、使いませんでした')
        return geo, ''                                   # 直さない（撮影の高さは身長から決める）
    g.allp = geo.allp
    g.level_by = 'size'
    up = '（上向き。手持ちの撮影ではまれなので、撮影の高さ・身長を確かめてください）' if g.pitch < -1 and not stab else ''
    if stab:
        log(f'身長と撮影の高さから、柱で決めた前後の傾きを {g.pitch:+.1f} 度直しました（下向きが +）')
        g.allp, g.level_by = geo.allp, 'stab+size'
        return g, f'前後の傾きは、身長と撮影の高さから、柱で決めた向きを {g.pitch:+.1f} 度直しました（下向きが +）。'
    log(f'身長と撮影の高さから、カメラの上下の向きを {g.pitch:+.1f} 度（下向きが +）に決めました（縦の線からは {geo.pitch:+.1f} 度）{up}')
    return g, f'身長と撮影の高さから、上下の向きを {g.pitch:+.1f} 度（下向きが +）に決めました（縦の線からは {geo.pitch:+.1f} 度）{up}。'


def _refine_pitch(geo, det, chosen, log):
    """柱などの縦の線から求めたカメラの上下の向きを、選手の大きさの変わり方（遠くへ行くと小さく写る）で確かめて直す。
    手持ちのスマホなど、画角が分からない・縦の線が画面の片側に偏っている時に、上下の向きが数度ずれることがある
    （ずれると、遠くで身長が違って見えて別の人と判断され、その時間の演武が計算に入らなかった。2026-12-16）。
    縦の線が画面にバランスよくある時（線だけで決まった時）は使わない（試験の映像で、線だけの方が正しかった。推定身長 1.49 → 1.30 m にずれた）"""
    if getattr(geo, 'level_by', None) == 'lines':
        return geo, ''                               # 縦の線が画面にバランスよくあり、線だけで決まった時は直さない
    W, H = geo.W, geo.H
    yh = _horizon_fit(geo, det, chosen)
    if yh is None:
        return geo, ''
    d = float(np.degrees(np.arctan((yh - (H / 2 - geo.dy)) / geo.fo)))
    if abs(d) < 1.0 or abs(d) > 20:
        return geo, ''
    best = None
    for sg in (1, -1):
        pitch = geo.pitch + sg * d
        fo, dx, dy, _ = G.fit_view(geo.allp, W, H, pitch, geo.roll) if len(geo.allp) >= 100 else (geo.fo, 0, 0, None)
        g2 = G.Geo(W, H, True, True, pitch, geo.roll, fo, dx, dy)
        y2 = _horizon_fit(g2, det, chosen)
        if y2 is None:
            continue
        e = abs(np.degrees(np.arctan((y2 - (H / 2 - g2.dy)) / g2.fo)))
        if best is None or e < best[0]:
            best = (e, g2)
    if best is None or best[0] > abs(d) / 2:
        return geo, ''
    g2 = best[1]
    g2.allp = geo.allp
    log(f'選手の大きさの変わり方から、カメラの上下の向きを {g2.pitch - geo.pitch:+.1f} 度直しました')
    return g2, f'選手の大きさの変わり方（遠くへ行くと小さく写る）から、上下の向きを {g2.pitch - geo.pitch:+.1f} 度直しました（{g2.pitch:+.1f} 度）。'


DRIFT_WIN = 1.5      # 上下の向きのずれをならす幅（秒）
DRIFT_MAX = 15.0     # 直す上限（度）
DRIFT_SMOOTH = 0.6   # 直しをなめらかにする幅（秒。ガウスの σ）


def _pitch_drift(det, chosen, f, cy, T, fps, log):
    """手持ち撮影を作り直した映像で、カメラの上下の向きの追跡のずれ（コマごと）を、選手の足元と写る大きさから求める。
    水平線が行 cy の時、床に立つ人では 見かけの大きさ L / (足首の行 − 水平線の行) が距離によらず一定（= 身長 / (撮影の高さ − 足首の高さ)）。
    これが時間で変わるのは、水平線が上下にずれた時（背景の点の追跡で上下の向きがずれる。縦の線は画角が狭いとほとんど平行に写り、
    上下の向きは決まらない。2026.1218 の手持ちの動画 A で、12・22・35 秒付近に 5〜7 度ずれ、その時間が「別の人」として捨てられた）。
    全体の中央値の比に合う水平線の行 yh'(t) = 足首の行 − L / 比 を求め、DRIFT_WIN 秒の中央値でならす。
    戻り値: (T,3,3) 作った映像の光線を回す行列（x 軸の周り）と、ずれの最大（度）。求められない時は (None, 0)"""
    ts, eps = [], []
    for tr in chosen:
        k, c = P._series(det, tr)
        L = P._local_height(k, c)
        ok = (c[:, [P.L_ANK, P.R_ANK]] > P.KP_TH).all(1) & np.isfinite(L)
        ay = k[:, [P.L_ANK, P.R_ANK], 1].max(1)
        ok &= ay - cy > 0.2 * L
        if ok.sum() < 20:
            continue
        r0 = np.median(L[ok] / (ay[ok] - cy))
        yh = ay - L / r0                                       # その時の本当の水平線の行
        e = np.degrees(np.arctan((yh - cy) / f))
        ts.append(det['t'][ok])
        eps.append(e[ok])
    if not ts:
        return None, 0.0
    t_all, e_all = np.concatenate(ts), np.concatenate(eps)
    o = np.argsort(t_all)
    t_all, e_all = t_all[o], e_all[o]
    grid = np.arange(T) / fps
    hw = DRIFT_WIN / 2
    sm = np.array([np.median(e_all[(t_all >= t - hw) & (t_all <= t + hw)]) if ((t_all >= t - hw) & (t_all <= t + hw)).sum() >= 3
                   else np.nan for t in grid[::max(1, int(round(fps / 10)))]])
    tg = grid[::max(1, int(round(fps / 10)))]
    okg = np.isfinite(sm)
    if okg.sum() < 2:
        return None, 0.0
    a = np.clip(np.interp(grid, tg[okg], sm[okg]), -DRIFT_MAX, DRIFT_MAX)
    # 中央値は階段状に変わる。その段差は「腰の上下動」（1 秒より速い揺れ）に入る（2026.1218 の手持ちの動画 C で 5.1% → 10.9%）ので、
    # なめらかにする（ガウス σ = DRIFT_SMOOTH 秒）
    sg = DRIFT_SMOOTH * fps
    kx = np.arange(-int(3 * sg), int(3 * sg) + 1)
    ker = np.exp(-0.5 * (kx / sg) ** 2)
    ker /= ker.sum()
    a = np.convolve(np.pad(a, len(kx) // 2, mode='edge'), ker, mode='valid')[:T]
    a = np.radians(a)
    R = np.zeros((T, 3, 3))
    R[:, 0, 0] = 1.0
    R[:, 1, 1] = R[:, 2, 2] = np.cos(a)
    R[:, 1, 2], R[:, 2, 1] = -np.sin(a), np.sin(a)
    return R, float(np.degrees(np.abs(a)).max())


def _rot_points(det, R, fps, W, H):
    """骨格の点（作った映像の画素）を、コマごとの回転 R で回した映像の画素へ"""
    kp = det['kp'].copy()
    ti = np.clip(np.round(det['t'] * fps).astype(int), 0, len(R) - 1)
    for i in range(len(kp)):
        p = kp[i].reshape(-1, 2)
        u = G.src_rays(p.astype(np.float64), W, H) @ R[ti[i]].T
        kp[i] = G.ray_to_src(u, W, H).reshape(kp[i].shape)
    return dict(det, kp=kp)


def _overlay(src, info, det, chosen, out, log, width=1280, t_off=0.0, audio=None):
    """骨格の検出結果を重ねた動画（元の動画と同じ 1 秒のコマ数。最大 30 コマ）。
    骨格の検出は 1 秒 10 コマなので、選んだ人の骨格はコマの間を補間して、動画に合わせてなめらかに動かす。
    選んだ人は色付きの骨格と番号、ほかの人は細い灰色（いちばん近い検出のコマ）"""
    import cv2
    W, H = info['width'], info['height']
    w = min(width, W) // 2 * 2
    h = int(round(H * w / W / 2)) * 2
    s = w / W
    fps = min(30.0, punch_hifps._fps(info))
    t0, T = float(det['t'][0]), len(det['t'])
    dur = T / P.FPS
    rd = subprocess.Popen(['ffmpeg', '-v', 'error', '-ss', f'{t0:.3f}', '-t', f'{dur:.3f}', '-i', src, '-an',
                           '-vf', f'fps={fps:.5f},scale={w}:{h},format=rgb24', '-f', 'rawvideo', '-'], stdout=subprocess.PIPE)
    wr = subprocess.Popen(['ffmpeg', '-v', 'error', '-y', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', f'{w}x{h}', '-r', f'{fps:.5f}',
                           '-i', '-', '-ss', f'{t0 + (audio[1] if audio else 0):.3f}', '-t', f'{dur:.3f}', '-i', audio[0] if audio else src, '-map', '0:v', '-map', '1:a?',
                           '-c:v', 'libx264', '-pix_fmt', 'yuv420p', '-crf', '23', '-c:a', 'aac', '-shortest',
                           '-movflags', '+faststart', out], stdin=subprocess.PIPE)
    ser = [P._series(det, tr) for tr in chosen]           # 選んだ人の (k (T,17,2), c (T,17))
    mine = set()
    for f, p in chosen:
        mine |= {(int(a), int(b)) for a, b in zip(f, p)}
    lw = max(2, w // 400)

    def bones(img, k, c, col, th, dots):
        for a, b in SK:
            if c[a] > P.KP_TH and c[b] > P.KP_TH:
                cv2.line(img, (int(k[a, 0]), int(k[a, 1])), (int(k[b, 0]), int(k[b, 1])), col, th, cv2.LINE_AA)
        if dots:
            for j in np.where(c > P.KP_TH)[0]:
                cv2.circle(img, (int(k[j, 0]), int(k[j, 1])), th + 1, col, -1, cv2.LINE_AA)
    n = 0
    while True:
        buf = rd.stdout.read(w * h * 3)
        if len(buf) < w * h * 3:
            break
        img = np.frombuffer(buf, np.uint8).reshape(h, w, 3).copy()
        x = n / fps * P.FPS                                  # 検出のコマの番号（小数）
        i0 = int(np.clip(np.floor(x), 0, T - 1)); i1 = min(i0 + 1, T - 1); a = float(np.clip(x - i0, 0, 1))
        fi = int(np.clip(round(x), 0, T - 1))
        for pi in range(det['kp'].shape[1]):
            if (fi, pi) in mine or (det['sc'][fi, pi] > P.KP_TH).sum() < 5:
                continue
            bones(img, det['kp'][fi, pi] * s, det['sc'][fi, pi], (170, 170, 170), 1, False)
        for q, (k, c) in enumerate(ser):
            ok0, ok1 = c[i0] > P.KP_TH, c[i1] > P.KP_TH
            if ok0.sum() < 5 and ok1.sum() < 5:
                continue
            kk = np.where((ok0 & ok1)[:, None], (1 - a) * k[i0] + a * k[i1], np.where(ok0[:, None], k[i0], k[i1])) * s
            cc = np.where(ok0 | ok1, np.maximum(c[i0], c[i1]), 0)
            col = COLORS[q % len(COLORS)]
            bones(img, kk, cc, col, lw + 1, True)
            top = kk[cc > P.KP_TH].min(0)
            cv2.putText(img, str(q + 1), (int(top[0]), max(20, int(top[1]) - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.4 * lw, col, lw + 1)
        cv2.putText(img, f'{t_off + t0 + n / fps:.1f}s', (10, 10 + 12 * lw), cv2.FONT_HERSHEY_SIMPLEX, 0.35 * lw, (255, 255, 255), lw)
        wr.stdin.write(img.tobytes())
        n += 1
    rd.stdout.close(); rd.wait()
    wr.stdin.close(); wr.wait()
    return out


FOLLOW_H = 0.62        # 拡大して追う時、選手（2 人なら 2 人を囲む枠）の高さが画面の高さに占める割合（下の 3 割弱はグラフ）
FOLLOW_TOP = 0.07      # 枠の上の余白（画面の高さに対する割合）
FOLLOW_MIN = 0.35      # 切り出す高さの下限（元の画面の高さに対する割合。拡大しすぎて粗くならないように）
FOLLOW_SMOOTH = 0.7    # 切り出す位置・大きさをならす幅（秒。ガウスの σ）


def _follow_extent(ser, T):
    """各コマで選んだ人（全員）の点を囲む枠 (x0, y0, x1, y1)。写っていないコマは nan"""
    ext = np.full((T, 4), np.nan)
    for i in range(T):
        pts = [k[i][c[i] > P.KP_TH] for k, c in ser if (c[i] > P.KP_TH).sum() >= 5]
        if pts:
            q = np.concatenate(pts)
            ext[i] = (*q.min(0), *q.max(0))
    return ext


FOLLOW_MX = 0.12       # 左右の余白（人の高さに対する割合。手首の点の先のこぶし・足先の分。突きで腕が出ても切れないように）
FOLLOW_HOLD = 1.5      # 枠の大きさは前後この秒数の中で一番大きく要る値に合わせる（ならした時に、突きの一瞬などで枠が足りなくならないように）


def _follow_boxes(ser, T, W, H, aspect, ext=None):
    """1 秒 10 コマの各コマで切り出す枠 (cx, cy, h)（元の画素）。選んだ人（全員）を囲む枠が、画面の上 FOLLOW_H（下はグラフ）に
    左右・上下とも収まるように。まず要る大きさを前後 FOLLOW_HOLD 秒の最大でとってからならし、ならした後に収まらないコマが
    残れば、そこを広げてやり直す（2026-12-19: 突きで腕が出る・演武が画面から外れるのを直した）"""
    from scipy.ndimage import gaussian_filter1d, maximum_filter1d
    ext = _follow_extent(ser, T) if ext is None else ext
    ok = np.isfinite(ext[:, 0])
    if ok.sum() == 0:
        return None
    idx = np.arange(T)
    e = np.stack([np.interp(idx, idx[ok], ext[ok, j]) for j in range(4)], 1)
    x0, y0, x1, y1 = e.T
    ph = np.maximum(y1 - y0, 1.0)
    hmed = float(np.median(ph))                      # 人の高さ（しゃがむ・跳ぶでも余白が変わりすぎないように中央値も使う）
    mx = FOLLOW_MX * np.maximum(ph, hmed)
    L, R = x0 - mx, x1 + mx                           # 収めたい左右
    Tp = y0 - 0.10 * np.maximum(ph, hmed)             # 頭の上（目の点の上に頭）
    B = y1 + 0.06 * np.maximum(ph, hmed)              # 足の下
    sg = FOLLOW_SMOOTH * P.FPS
    hold = int(round(FOLLOW_HOLD * P.FPS))
    boost = np.ones(T)
    for _ in range(6):
        # 要る高さ: 上下が上 FOLLOW_H（と上の余白）に、左右が幅に収まる
        need = np.maximum((B - Tp) / (FOLLOW_H - FOLLOW_TOP), (R - L) / aspect) * boost
        h = gaussian_filter1d(maximum_filter1d(need, 2 * hold + 1, mode='nearest'), sg, mode='nearest')
        h = np.clip(h, FOLLOW_MIN * H, H)
        w = np.minimum(h * aspect, W)
        h = w / aspect
        cx = gaussian_filter1d((L + R) / 2, sg, mode='nearest')
        top = gaussian_filter1d(Tp, sg, mode='nearest')
        cy = top - FOLLOW_TOP * h + h / 2
        # 左右・上下のはみ出しは、まず位置をずらして直す（大きさは変えない）
        cx = np.maximum(cx, R - w / 2); cx = np.minimum(cx, L + w / 2)
        cy = np.minimum(cy, Tp - FOLLOW_TOP * h + h / 2)
        cy = np.maximum(cy, B - (FOLLOW_H * h) + h / 2)
        cx = gaussian_filter1d(cx, sg / 2, mode='nearest')
        cy = gaussian_filter1d(cy, sg / 2, mode='nearest')
        cx = np.clip(cx, w / 2, W - w / 2)
        cy = np.clip(cy, h / 2, H - h / 2)
        # 確かめる: 元の画面の中にある部分が、切り出した枠に収まっているか
        out_ = _follow_misses(e, (L, Tp, R, B), cx, cy, h, aspect, W, H)
        if not out_.any() or (h[out_] >= H - 1).all():
            break
        bad = maximum_filter1d(out_.astype(np.uint8), 2 * hold + 1) > 0
        boost = np.where(bad, boost * 1.12, boost)
    return cx, cy, h


def _follow_misses(e, need, cx, cy, h, aspect, W, H, tol=2.0):
    """切り出した枠（グラフより上の部分）から、収めたい範囲（元の画面に入る分だけ）がはみ出すコマ"""
    L, Tp, R, B = need
    w = h * aspect
    l, r = np.maximum(L, 0), np.minimum(R, W)
    t, b = np.maximum(Tp, 0), np.minimum(B, H)
    return ((l < cx - w / 2 - tol) | (r > cx + w / 2 + tol) | (t < cy - h / 2 - tol) |
            (b > cy - h / 2 + FOLLOW_H * h + tol))


SCORE_SHOW = 6.0     # 解析結果を重ねた動画の最後に、点数の画面を出す秒数（試合動画の試合後の表示と同じ。ユーザーの指示 2026-12-19）


def _overlay_follow(src, info, det, chosen, traces, kind, out, log, width=1280, t_off=0.0, ms=None, audio=None):
    """選んだ選手を拡大して追い、骨格と解析結果（overlay.py: 体幹の傾き・腰の高さ・移動・突・技・下のグラフ）を重ねた動画。
    元の動画と同じ 1 秒のコマ数（最大 30 コマ）。出力は 16:9（縦長の動画は 9:16）"""
    import cv2
    from . import overlay as OV
    W, H = info['width'], info['height']
    portrait = H > W
    OW, OH = (720, 1280) if portrait else (width, int(round(width * 9 / 16 / 2)) * 2)
    aspect = OW / OH
    rw = min(W, 1920 if not portrait else 1080) // 2 * 2       # 読み出す大きさ（元が大きい時は縮めて読む）
    rh = int(round(H * rw / W / 2)) * 2
    s = rw / W
    fps = min(30.0, punch_hifps._fps(info))
    t0, T = float(det['t'][0]), len(det['t'])
    dur = T / P.FPS
    ser = [P._series(det, tr) for tr in chosen]
    ext = _follow_extent(ser, T)
    fb = _follow_boxes(ser, T, W, H, aspect, ext)
    if fb is None:
        raise RuntimeError('選手が写っていません')
    # 確かめる: 選手の点（目・手首・足首など）が、グラフより上の見える範囲から外れたコマ（元の画面から外れている分は除く）
    ok_ = np.isfinite(ext[:, 0])
    miss = _follow_misses(ext, (ext[:, 0], ext[:, 1], ext[:, 2], ext[:, 3]), *fb, aspect, W, H)[ok_]
    log(f'拡大して追う枠: 選手の点が見える範囲から外れたコマ {int(miss.sum())} / {int(ok_.sum())}')
    tracks = [OV.Track(tr, COLORS[q % len(COLORS)], use='k0') for q, tr in enumerate(traces)]
    painter = OV.Painter(OW, OH, tracks, kind)
    rd = subprocess.Popen(['ffmpeg', '-v', 'error', '-ss', f'{t0:.3f}', '-t', f'{dur:.3f}', '-i', src, '-an',
                           '-vf', f'fps={fps:.5f},scale={rw}:{rh},format=rgb24', '-f', 'rawvideo', '-'], stdout=subprocess.PIPE)
    wr = subprocess.Popen(['ffmpeg', '-v', 'error', '-y', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', f'{OW}x{OH}', '-r', f'{fps:.5f}',
                           '-i', '-', '-ss', f'{t0 + (audio[1] if audio else 0):.3f}', '-t', f'{dur:.3f}', '-i', audio[0] if audio else src, '-map', '0:v', '-map', '1:a?',
                           '-c:v', 'libx264', '-pix_fmt', 'yuv420p', '-crf', '23', '-c:a', 'aac', '-af', 'apad',
                           '-t', f'{dur + (SCORE_SHOW if ms else 0):.3f}',       # 点数の画面の間は音なし（apad で無音を足す）
                           '-movflags', '+faststart', out], stdin=subprocess.PIPE)
    idx = np.arange(T)
    n = 0
    try:
        while True:
            buf = rd.stdout.read(rw * rh * 3)
            if len(buf) < rw * rh * 3:
                break
            img = np.frombuffer(buf, np.uint8).reshape(rh, rw, 3)
            t = t0 + n / fps
            x = np.clip((t - t0) * P.FPS, 0, T - 1)
            cx, cy, h = (float(np.interp(x, idx, a)) for a in fb)
            w = h * aspect
            x0, y0 = cx - w / 2, cy - h / 2
            M = np.array([[OW / w, 0, -x0 * OW / w], [0, OH / h, -y0 * OH / h]]) @ np.diag([1 / s, 1 / s, 1])   # 読んだ画素 → 出力
            frame = cv2.warpAffine(img, M, (OW, OH), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
            xf = lambda p, x0=x0, y0=y0, w=w, h=h: (p - [x0, y0]) * [OW / w, OH / h]
            frame = painter.draw(np.ascontiguousarray(frame), t, xf)
            cv2.putText(frame, f'{t_off + t:.1f}s', (10, 34), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2)
            wr.stdin.write(np.ascontiguousarray(frame).tobytes())
            last = frame
            n += 1
        # 最後に点数の画面（最後のコマを暗くした上に、選手ごとのパネル。骨格の色と同じ枠）
        if ms and n:
            from PIL import Image
            from .card import render_score
            panels = [(f'選手 {q + 1}', COLORS[q % len(COLORS)], m) for q, m in enumerate(ms)]
            sc = np.asarray(render_score(Image.fromarray(np.ascontiguousarray(last)), panels, kind, (OW, OH)))
            nf = int(round(SCORE_SHOW * fps))
            for q in range(nf):              # 0.3 秒で明るく出す
                al = min(1.0, (q + 1) / (0.3 * fps))
                f_ = sc if al >= 1 else (sc * al + last * (1 - al)).astype(np.uint8)
                wr.stdin.write(np.ascontiguousarray(f_).tobytes())
    finally:
        rd.stdout.close(); rd.wait()
        wr.stdin.close(); wr.wait()
    return out


KEYS = {'kata': [('体幹の垂直性', [('体幹の傾き_中央値_度', '体幹の傾き（中央値）', '度')]),
                 ('上下動の少なさ・腰の低さ', [('上下動_体幹長比_%', '腰の上下動（体幹の長さに対して）', '%'), ('腰の高さ_脊柱長比', '腰の高さ（脊柱の長さに対して）', '倍'), ('閉足立ち_除いた秒', '立って構えていた・演武の前後で外した時間', '秒'), ('跳躍_除いた秒', '跳躍（両足が床から離れた）で外した時間', '秒')]),
                 ('緩急度', [('緩急_素点', '静と動のコントラストの素点', '')]),
                 ('突の速度', [('突の速度_m毎秒', '突の速さ', 'm/秒'), ('突の数', '見つけた突', '本')]),
                 ('移動の速度', [('移動の速度_m毎秒', '移動の速さ', 'm/秒')]),
                 ('方向転換の速さ', [('方向転換の速さ_度毎秒', '方向転換の回る速さ（中央値）', '度/秒'), ('方向転換の数', '見つけた方向転換', '回')])],
        'kumite': [('突の速度', [('突の速度_m毎秒', '突の速さ', 'm/秒'), ('突の数', '見つけた突', '本')]),
                   ('移動の速度', [('移動の速度_m毎秒', '移動の速さ（前後を合わせて）', 'm/秒'), ('移動の速度_前_m毎秒', '前（相手の方）への速さ', 'm/秒'), ('移動の速度_後_m毎秒', '後ろへの速さ', 'm/秒')]),
                   ('技の引き度', [('技の引き度_すばやく引いた技の割合', 'すばやく引いた技の割合', '')]),
                   ('技の連続性', [('技の連続性_連続した技の割合', '連続技の中の技の割合', ''), ('技の数', '見つけた技', '本')]),
                   ('下がり度', [('下がり度_後ろへ動いた割合', '相手の方向の動きのうち後ろへ動いた割合', '')])]}


BACK_MAX = 0.45      # 形: 選手がカメラに背中を向けていた時間がこの割合以上なら、突の速度は測らない（「—」）。
                     # 2026.12.13 の大会の形 44 人は 23〜41%。平安初段を背中側から撮った手持ちの動画は 49% で、奥へ向かう突が 1 本も見つからず、
                     # 手刀受けを突と数えていた（2026-12-16）


def back_frac(k, c):
    """カメラに背中を向けていたコマの割合（肩の左右が入れ替わって見える。真横に近い時は顔の点が見えない）。測れない時は None"""
    ok = (c[:, [P.L_SH, P.R_SH, P.L_HIP, P.R_HIP]] > P.KP_TH).all(1)
    if ok.sum() < 20:
        return None
    torso = np.linalg.norm(k[:, [P.L_SH, P.R_SH]].mean(1) - k[:, [P.L_HIP, P.R_HIP]].mean(1), axis=1)
    with np.errstate(all='ignore'):
        sd = (k[:, P.L_SH, 0] - k[:, P.R_SH, 0]) / torso     # 正面向き: 左肩が画面の右（+）、背中向き: −
    face = (c[:, [0, 1, 2]] > P.KP_TH).sum(1)
    back = (sd < -0.15) | ((np.abs(sd) <= 0.15) & (face == 0))
    return float(back[ok].mean())


def _punch_notes(kind, ms, series):
    """背中側から撮った時の突の注意（形で背中を向けていた時間が長い時は、突の速度を「—」にする）"""
    notes = {}
    for n, (m, (k, c)) in enumerate(zip(ms, series)):
        if m is None:
            continue
        bf = back_frac(k, c)
        if bf is None:
            continue
        r = m.get('生データ') or {}
        few = (r.get('突の数') or 0) < P.PUNCH_MIN
        if kind == 'kata' and bf >= BACK_MAX:
            m['突の速度'] = None
            r.pop('突の速度_m毎秒', None)
            m['平均点'] = P.total_of(m, kind)
            notes[n] = (f'  ※ 選手がカメラに背中を向けていた時間が {bf:.0%} あり、奥へ向かう突は見つけられないため、突の速度は測りませんでした'
                        '（受けなどを突と取り違えることもあります）。突を測るには、選手の横か斜め前から撮ってください。')
        elif few and bf >= 0.3:
            notes[n] = (f'  ※ 見つけた突が少ないです。選手がカメラに背中を向けていた時間が {bf:.0%} あり、奥へ向かう突は見つけられません。'
                        '突を測るには、選手の横か斜め前から撮ってください。')
    return notes


def report(kind, ms, geo_txt, cam_h, t0, t1, notes=None, cam_src='', heights=None):
    """解析結果の文章"""
    L = [f'種目: {"形" if kind == "kata" else "組手"}　解析範囲: {t0:.1f}〜{t1:.1f} 秒　撮影の高さ: {cam_h:.2f} m{cam_src}',
         f'カメラ: {geo_txt}', '']
    for n, m in enumerate(ms):
        L.append(f'■ 人物 {n + 1}')
        if m is None:
            L += ['  骨格を十分に検出できなかったため、解析できませんでした。', '']
            continue
        r = m.get('生データ') or {}
        hn = heights[n] if heights and n < len(heights) else None
        if r.get('推定身長_m'):
            L.append(f'  推定身長: {r["推定身長_m"]:.2f} m' + (f'（入力した身長 {hn:.2f} m）' if hn else ''))
        for key, raws in KEYS[kind]:
            v = m.get(key)
            L.append(f'  {key}: {"—" if v is None else f"{v} 点"}')
            for rk, lab, unit in raws:
                x = r.get(rk)
                if x is not None:
                    L.append(f'      {lab}: {x}{(" " + unit) if unit else ""}')
        L.append(f'  平均点: {"—" if m.get("平均点") is None else str(m["平均点"]) + " 点"}')
        if notes and n in notes:
            L.append(notes[n])
        L.append('')
    L += ['点数は 0〜100 点（高いほど良い）。誠和道場の 2026 年 12 月の大会の選手を基準にした目安です。',
          '撮影の高さ・距離・カメラが違うと、速さ（m/秒）や点数が少しずれます。「—」は測れなかった項目です。']
    if kind == 'kumite' and len(ms) != 2:
        L.append('組手の技の引き度・技の連続性は、2 人を選んだ時だけ測ります。')
    return '\n'.join(L)


def analyze(src, t0, t1, kind, picks, cam_h=1.5, camera='normal', level=True, work_dir='.', log=print, hfov=None, stab='auto', heights=None,
            cam_known=False):
    """picks: [(t 秒, x, y)]（元の動画の画素。その時刻にクリックした人）。
    heights: 選んだ人の本当の身長（m。picks と同じ順。分からない人は None）。1 人でも入っていれば、カメラの高さはそこから決める
    （床の上の長さ・速さはすべて「カメラの高さ − 足首の高さ」に比例するので、推定身長が本当の身長に合うように直す）。
    cam_known: 撮影の高さ cam_h も分かっている（だいたいで良い）。身長と合わせて、カメラの上下の向きを選手の写る大きさから決める
    （手持ちのスマホでは縦の線から求めた向きがずれることがある。高さは cam_h のまま使う）。
    stab: 'auto' = カメラが動いていれば（手持ち撮影）、カメラの回転を打ち消した映像に作り直してから解析する。True/False で強制。
    戻り値 dict(text=結果の文章, video=骨格の検出結果の動画, metrics=[人物ごとの指標])"""
    info = load(src)
    t_start = time.time()
    log0 = log
    log = lambda s: log0(f'[{time.time() - t_start:.0f} 秒] {s}')
    log('骨格の検出: ' + ('GPU' if use_gpu() else 'CPU（GPU が使えません。とても時間がかかります）'))
    G.CYL_CY = None
    cam_txt = set_camera(camera, info['width'], info['height'], hfov)
    P.CAM_HEIGHT = float(cam_h)
    cache = os.path.join(work_dir, 'cache')
    os.makedirs(cache, exist_ok=True)
    t1 = min(float(t1), info['duration'] - 0.05)
    if t1 - t0 < 2:
        raise ValueError('解析範囲が短すぎます（2 秒以上にしてください）')
    T0, T1 = float(t0), t1                              # 元の動画の範囲（結果の文章に書く）
    stab_txt = ''
    st = None
    if stab:
        log('カメラが動いているか（手持ち撮影か）を調べています...')
        est = STB.estimate(src, float(t0), t1, info, log)
        sm = STB.summary(est['M'])
        if stab is True or sm['max'] > STB.MOVE_TH:
            vert = STB.vertical(src, float(t0), t1, info, est, log) if level else None
            if vert:
                est = dict(est, M=vert['M'])           # 縦の線で直したカメラの向き
            st = STB.render(src, float(t0), t1, info, est, os.path.join(work_dir, 'stabilized.mp4'), log,
                            up=vert['g'] if vert else None)
            W0, H0 = info['width'], info['height']
            src0, info0, lens0 = src, info, (G.SRC_LENS, G.F_PER_W, G.CYL_CY)
            picks = [(tp - T0, *STB.to_stab(st, tp - T0, [[x, y]], W0, H0)[0]) for tp, x, y in picks]
            src = st['path']
            info = load(src)
            G.SRC_LENS, G.F_PER_W, G.CYL_CY = 'cyl', st['f'] / info['width'], st['cy']
            t0, t1 = 0.0, info['duration'] - 0.05
            stab_txt = (f'手持ち撮影: カメラの動き（左右 {sm["yaw"]:.0f} 度・上下 {sm["pitch"]:.0f} 度・傾き {sm["roll"]:.0f} 度）を'
                        '打ち消して、固定したカメラの映像に作り直してから解析しました。')
            if vert:
                dn = float(np.degrees(np.arcsin(np.clip(np.einsum('tij,j->ti', est['M'], [0.0, 0.0, 1.0]).mean(0)
                                                         @ vert['g'] / np.linalg.norm(np.einsum('tij,j->ti', est['M'], [0.0, 0.0, 1.0]).mean(0)), -1, 1))))
                stab_txt += (f'柱など縦の線（{vert["frames"]} コマ・{vert["n"]} 本のうち {vert["inl"]} 本）から本当の鉛直を求め、'
                             f'鉛直を軸に作り直しました（柱が垂直に立つ。カメラは平均 {dn:.0f} 度下を向いていました。'
                             f'背景の点から求めたカメラの向きのずれを、縦の線で直した時間 {vert["fixed"]:.0%}・最大 {vert["maxfix"]:.0f} 度）。')
            elif level:
                stab_txt += '縦の線が少なく、本当の鉛直を求められなかったので、カメラの平均の向きで作り直しました（柱が傾いて写ることがあります）。'
        else:
            stab_txt = f'カメラは固定されていました（向きの変化 最大 {sm["max"]:.2f} 度）。'
    log('骨格を検出しています（1 秒 10 コマ）...')
    det = P.detect_range(src, float(t0), t1, (1.0, 0.5, 0.5), info)
    T = len(det['t'])
    heights = list(heights or [])
    def _select(det, picks):
        tracks = P.merge_tracks(det, P.track(det))
        chosen = []
        ch_h = []                                          # chosen と同じ順の本当の身長
        for n, (tp, x, y) in enumerate(picks):
            f0 = int(np.clip(round((tp - t0) * P.FPS), 0, T - 1))
            # 選んだ点が、その人の骨格の枠の中（少し広げた枠）にある人を選ぶ。そのコマで本人の骨格が検出されていない時は、
            # 一番近い別の人を拾わないように、前後 1 秒のコマで探す（2026.1218 の動画で、隣の人を追っていた）
            best, fi = None, f0
            for off in sorted(range(-int(P.FPS), int(P.FPS) + 1), key=abs):
                f_ = f0 + off
                if not 0 <= f_ < T:
                    continue
                for pi in range(det['kp'].shape[1]):
                    c = det['sc'][f_, pi]
                    if (c > P.KP_TH).sum() < 5:
                        continue
                    k = det['kp'][f_, pi][c > P.KP_TH]
                    x0, y0 = k.min(0)
                    x1, y1 = k.max(0)
                    mg = 0.25 * max(x1 - x0, y1 - y0)
                    if not (x0 - mg <= x <= x1 + mg and y0 - mg <= y <= y1 + mg):
                        continue
                    d = np.hypot(*(k.mean(0) - [x, y]))
                    if best is None or d < best[0]:
                        best = (d, pi)
                if best:
                    fi = f_
                    break
            tr = None
            if best:
                # その点を含む追跡のうち、いちばん長いもの
                for f, p in tracks:
                    if ((f == fi) & (p == best[1])).any() and (tr is None or len(f) > len(tr[0])):
                        tr = (f, p)
            if tr is None:
                raise ValueError(f'人物 {n + 1} を追跡できませんでした。別の時刻で選び直してください')
            if any(tr[0] is f for f, _ in chosen):
                continue
            chosen.append(tr)
            ch_h.append(heights[n] if n < len(heights) else None)
        if len(chosen) == 2:
            chosen = P._fill_gaps(det, chosen, tracks)
        return chosen, ch_h, tracks

    chosen, ch_h, tracks = _select(det, picks)
    if st is not None and st.get('up') and level:
        # 上下の向きの追跡のずれを、選手の足元と大きさから直し、映像を作り直す（骨格は検出し直さず、同じ回転で動かす）
        # 2 回: 直した座標で追跡し直すと、選手の追跡が長くつながり、ずれを求められる時間が増える
        Rt, mxt = None, 0.0
        for _ in range(2):
            R, mx = _pitch_drift(det, chosen, st['f'], st['cy'], len(st['N']), st['fps'], log)
            if R is None or mx <= 1.0:
                break
            det = _rot_points(det, R, st['fps'], info['width'], info['height'])
            pk = []
            for tp, x, y in picks:
                u = G.src_rays(np.array([[x, y]], np.float64), info['width'], info['height']) @ R[min(len(R) - 1, int(round(tp * st['fps'])))].T
                pk.append((tp, *G.ray_to_src(u, info['width'], info['height'])[0]))
            picks = pk
            # 追跡と選手選びも、直した座標でやり直す（直す前の座標では、2 コマ見失っただけで追跡が切れたことがある。2026.1218 の子どもの選手の動画）
            chosen, ch_h, tracks = _select(det, picks)
            Rt = R if Rt is None else np.einsum('tij,tjk->tik', R, Rt)
            mxt = float(np.degrees(np.abs(np.arctan2(Rt[:, 2, 1], Rt[:, 1, 1]))).max())
        if Rt is not None:
            log(f'カメラの上下の向きの追跡のずれ（最大 {mxt:.1f} 度）を、選手の足元と写る大きさから直しました。映像を作り直しています...')
            lens1 = (G.SRC_LENS, G.F_PER_W, G.CYL_CY)
            G.SRC_LENS, G.F_PER_W, G.CYL_CY = lens0          # 元の映像のレンズで作り直す
            try:
                STB.render(src0, float(T0), T1, info0, est, st['path'], log, up=vert['g'], corr=Rt, same=st)
            finally:
                G.SRC_LENS, G.F_PER_W, G.CYL_CY = lens1
            stab_txt += f'上下の向きの追跡のずれ（最大 {mxt:.1f} 度）は、選手の足元と写る大きさから、時間ごとに直しました。'
    log('カメラの傾きと、床の上の距離の求め方を決めています...')
    if st is not None and st.get('up'):
        # 鉛直に合わせて作り直した映像: 柱は垂直・水平線は行 cy で決まっているので、傾き・上下の向きは求め直さない（補正は何もしない）
        W_, H_ = info['width'], info['height']
        geo = G.Geo(W_, H_, True, True, 0.0, 0.0, G.lens_f(W_), 0, int(round(H_ / 2 - st['cy'])))
        ok_ = det['sc'] > P.KP_TH
        geo.allp, geo.level_by = det['kp'][ok_].astype(np.float64), 'stab'   # 前後の傾きを直す時、画面に収める範囲（fit_view）に使う
        geo_txt = '左右の傾きは、手持ち撮影の作り直しで柱に合わせて決定。'
    else:
        geo, geo_txt = _geometry(src, info, float(t0), t1, det, level, log)
    use_size = bool(cam_known and any(ch_h))     # 手持ち撮影（柱で作り直した映像）でも、前後の傾きは身長と撮影の高さで決める（線からは数度しか決まらない）     # 身長と撮影の高さの両方が分かる時は、上下の向きを選手の写る大きさから決める
    if use_size:
        geo, fix_txt = _pitch_from_size(geo, det, chosen, ch_h, float(cam_h), log)
        geo_txt += fix_txt
        use_size = bool(fix_txt)
    if level and not use_size and getattr(geo, 'level_by', None) != 'stab':
        geo, fix_txt = _refine_pitch(geo, det, chosen, log)
        geo_txt += fix_txt
    geo_txt = cam_txt + '。' + geo_txt + ('\n' + stab_txt if stab_txt else '')
    log('指標を計算しています（突・技は 1 秒 30 コマで測り直します）...')
    item = types.SimpleNamespace(src=src, start=float(t0), end=t1, mid=t1, kind=kind, swap=False)
    if kind == 'kumite' and len(chosen) == 2:
        # 組み合って重なった後の取り違えを、見た目（頭と胴の色。フェースガードの有無・髪など）で直す（2026-12-19）
        try:
            log('2 人の見た目（頭と胴の色）を調べて、取り違えがないか確かめています...')
            A = P.appearance(item, info, det, (1.0, 0.5, 0.5), os.path.join(cache, 'appearance.npz'))
            fixed, _ = P.fix_identity(det, [(tr, np.zeros(2)) for tr in chosen], A, log)
            chosen = [tr for tr, _ in fixed]
        except Exception as e:
            log(f'見た目での確かめに失敗しました（位置だけで追います）: {e}')
    traces = []
    r = P.measure_players(item, info, det, [(tr, np.zeros(2)) for tr in chosen], T, geo, cache, log=log, traces=traces)
    if r is None:
        raise RuntimeError('解析を中止しました')
    _, ms = r
    cam_src = ''
    ratios = [h / (m['生データ']['推定身長_m']) for h, m in zip(ch_h, ms)
              if h and m and (m.get('生データ') or {}).get('推定身長_m')]
    if use_size:
        cam_src = '（入力した高さ。上下の向きは身長と撮影の高さから決定）'
    elif any(ch_h):
        if ratios:
            k = float(np.mean(ratios))
            new = (P.CAM_HEIGHT - P.ANKLE_H) * k + P.ANKLE_H
            log(f'選手の身長から、カメラの高さを {new:.2f} m と決めました（入力 {cam_h:.2f} m の代わり）。指標を計算し直しています...')
            P.CAM_HEIGHT = new
            traces = []
            r = P.measure_players(item, info, det, [(tr, np.zeros(2)) for tr in chosen], T, geo, cache, log=log, traces=traces)
            if r is None:
                raise RuntimeError('解析を中止しました')
            _, ms = r
            cam_h = new
            cam_src = f'（選手の身長 {len(ratios)} 人分から推定）'
        else:
            cam_src = '（身長が入っていましたが、推定身長を測れなかったため、入力したカメラの高さを使いました）'
    aud = (src0, T0) if st else None     # 手ぶれを補正した映像には音声が無い: 元の動画の音声（補正した映像の 0 秒 ＝ 元の T0 秒）
    log('骨格の検出結果と解析結果を重ねた動画（選手を拡大して追う）を作っています...')
    try:
        video = _overlay_follow(src, info, det, chosen, traces, kind, os.path.join(work_dir, 'skeleton.mp4'), log, t_off=T0 - float(t0), ms=ms, audio=aud)
    except Exception as e:
        log(f'解析結果を重ねた動画を作れなかったので、骨格だけの動画にします: {e}')
        video = _overlay(src, info, det, chosen, os.path.join(work_dir, 'skeleton.mp4'), log, t_off=T0 - float(t0), audio=aud)
    series = []
    for tr in chosen:
        k, c = P._series(det, tr)
        k = geo.kp(k)
        series.append((k, np.where(np.isfinite(k).all(-1), c, 0)))
    notes = _punch_notes(kind, ms, series)
    return dict(text=report(kind, ms, geo_txt, cam_h, T0, T1, notes, cam_src, ch_h), video=video, metrics=ms)
