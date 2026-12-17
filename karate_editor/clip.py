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


def _overlay(src, info, det, chosen, out, log, width=1280, t_off=0.0):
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
                           '-i', '-', '-ss', f'{t0:.3f}', '-t', f'{dur:.3f}', '-i', src, '-map', '0:v', '-map', '1:a?',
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


KEYS = {'kata': [('体幹の垂直性', [('体幹の傾き_中央値_度', '体幹の傾き（中央値）', '度')]),
                 ('上下動の少なさ・腰の低さ', [('上下動_体幹長比_%', '腰の上下動（体幹の長さに対して）', '%'), ('腰の高さ_脊柱長比', '腰の高さ（脊柱の長さに対して）', '倍'), ('閉足立ち_除いた秒', '両足をそろえて立っていたので外した時間', '秒')]),
                 ('緩急度', [('緩急_素点', '静と動のコントラストの素点', '')]),
                 ('突の速度', [('突の速度_m毎秒', '突の速さ', 'm/秒'), ('突の数', '見つけた突', '本')]),
                 ('移動の速度', [('移動の速度_m毎秒', '移動の速さ', 'm/秒')])],
        'kumite': [('突の速度', [('突の速度_m毎秒', '突の速さ', 'm/秒'), ('突の数', '見つけた突', '本')]),
                   ('移動の速度', [('移動の速度_m毎秒', '移動の速さ', 'm/秒')]),
                   ('技の引き度', [('技の引き度_すばやく引いた技の割合', 'すばやく引いた技の割合', '')]),
                   ('技の連続性', [('技の連続性_連続した技の割合', '連続技の中の技の割合', ''), ('技の数', '見つけた技', '本')])]}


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


def analyze(src, t0, t1, kind, picks, cam_h=1.5, camera='normal', level=True, work_dir='.', log=print, hfov=None, stab='auto', heights=None):
    """picks: [(t 秒, x, y)]（元の動画の画素。その時刻にクリックした人）。
    heights: 選んだ人の本当の身長（m。picks と同じ順。分からない人は None）。1 人でも入っていれば、カメラの高さはそこから決める
    （床の上の長さ・速さはすべて「カメラの高さ − 足首の高さ」に比例するので、推定身長が本当の身長に合うように直す）。
    stab: 'auto' = カメラが動いていれば（手持ち撮影）、カメラの回転を打ち消した映像に作り直してから解析する。True/False で強制。
    戻り値 dict(text=結果の文章, video=骨格の検出結果の動画, metrics=[人物ごとの指標])"""
    info = load(src)
    t_start = time.time()
    log0 = log
    log = lambda s: log0(f'[{time.time() - t_start:.0f} 秒] {s}')
    log('骨格の検出: ' + ('GPU' if use_gpu() else 'CPU（GPU が使えません。とても時間がかかります）'))
    cam_txt = set_camera(camera, info['width'], info['height'], hfov)
    P.CAM_HEIGHT = float(cam_h)
    cache = os.path.join(work_dir, 'cache')
    os.makedirs(cache, exist_ok=True)
    t1 = min(float(t1), info['duration'] - 0.05)
    if t1 - t0 < 2:
        raise ValueError('解析範囲が短すぎます（2 秒以上にしてください）')
    T0, T1 = float(t0), t1                              # 元の動画の範囲（結果の文章に書く）
    stab_txt = ''
    if stab:
        log('カメラが動いているか（手持ち撮影か）を調べています...')
        est = STB.estimate(src, float(t0), t1, info, log)
        sm = STB.summary(est['M'])
        if stab is True or sm['max'] > STB.MOVE_TH:
            st = STB.render(src, float(t0), t1, info, est, os.path.join(work_dir, 'stabilized.mp4'), log)
            W0, H0 = info['width'], info['height']
            picks = [(tp - T0, *STB.to_stab(st, tp - T0, [[x, y]], W0, H0)[0]) for tp, x, y in picks]
            src = st['path']
            info = load(src)
            G.SRC_LENS, G.F_PER_W = 'cyl', st['f'] / info['width']
            t0, t1 = 0.0, info['duration'] - 0.05
            stab_txt = (f'手持ち撮影: カメラの動き（左右 {sm["yaw"]:.0f} 度・上下 {sm["pitch"]:.0f} 度・傾き {sm["roll"]:.0f} 度）を'
                        '打ち消して、固定したカメラの映像に作り直してから解析しました。')
        else:
            stab_txt = f'カメラは固定されていました（向きの変化 最大 {sm["max"]:.2f} 度）。'
    log('骨格を検出しています（1 秒 10 コマ）...')
    det = P.detect_range(src, float(t0), t1, (1.0, 0.5, 0.5), info)
    T = len(det['t'])
    tracks = P.merge_tracks(det, P.track(det))
    chosen = []
    heights = list(heights or [])
    ch_h = []                                          # chosen と同じ順の本当の身長
    for n, (tp, x, y) in enumerate(picks):
        fi = int(np.clip(round((tp - t0) * P.FPS), 0, T - 1))
        best = None
        for pi in range(det['kp'].shape[1]):
            c = det['sc'][fi, pi]
            if (c > P.KP_TH).sum() < 5:
                continue
            k = det['kp'][fi, pi][c > P.KP_TH]
            d = np.hypot(*(k.mean(0) - [x, y]))
            if best is None or d < best[0]:
                best = (d, pi)
        tr = None
        if best:
            for f, p in tracks:
                if ((f == fi) & (p == best[1])).any():
                    tr = (f, p)
                    break
        if tr is None:
            raise ValueError(f'人物 {n + 1} を追跡できませんでした。別の時刻で選び直してください')
        if any(tr[0] is f for f, _ in chosen):
            continue
        chosen.append(tr)
        ch_h.append(heights[n] if n < len(heights) else None)
    if len(chosen) == 2:
        chosen = P._fill_gaps(det, chosen, tracks)
    log('カメラの傾きと、床の上の距離の求め方を決めています...')
    geo, geo_txt = _geometry(src, info, float(t0), t1, det, level, log)
    if level:
        geo, fix_txt = _refine_pitch(geo, det, chosen, log)
        geo_txt += fix_txt
    geo_txt = cam_txt + '。' + geo_txt + ('\n' + stab_txt if stab_txt else '')
    log('指標を計算しています（突・技は 1 秒 30 コマで測り直します）...')
    item = types.SimpleNamespace(src=src, start=float(t0), end=t1, mid=t1, kind=kind, swap=False)
    r = P.measure_players(item, info, det, [(tr, np.zeros(2)) for tr in chosen], T, geo, cache, log=log)
    if r is None:
        raise RuntimeError('解析を中止しました')
    _, ms = r
    cam_src = ''
    ratios = [h / (m['生データ']['推定身長_m']) for h, m in zip(ch_h, ms)
              if h and m and (m.get('生データ') or {}).get('推定身長_m')]
    if any(ch_h):
        if ratios:
            k = float(np.mean(ratios))
            new = (P.CAM_HEIGHT - P.ANKLE_H) * k + P.ANKLE_H
            log(f'選手の身長から、カメラの高さを {new:.2f} m と決めました（入力 {cam_h:.2f} m の代わり）。指標を計算し直しています...')
            P.CAM_HEIGHT = new
            r = P.measure_players(item, info, det, [(tr, np.zeros(2)) for tr in chosen], T, geo, cache, log=log)
            if r is None:
                raise RuntimeError('解析を中止しました')
            _, ms = r
            cam_h = new
            cam_src = f'（選手の身長 {len(ratios)} 人分から推定）'
        else:
            cam_src = '（身長が入っていましたが、推定身長を測れなかったため、入力したカメラの高さを使いました）'
    log('骨格の検出結果の動画を作っています...')
    video = _overlay(src, info, det, chosen, os.path.join(work_dir, 'skeleton.mp4'), log, t_off=T0 - float(t0))
    series = []
    for tr in chosen:
        k, c = P._series(det, tr)
        k = geo.kp(k)
        series.append((k, np.where(np.isfinite(k).all(-1), c, 0)))
    notes = _punch_notes(kind, ms, series)
    return dict(text=report(kind, ms, geo_txt, cam_h, T0, T1, notes, cam_src, ch_h), video=video, metrics=ms)
