"""骨格検出（RTMO）による選手の動作指標

試合区間を 10fps で骨格検出し、赤・青の選手を追跡して 5 つの指標と平均点を計算する。
  体幹の垂直性   : 肩の中点と腰の中点を結ぶ線（体幹）の鉛直からの傾き
  上下動の少なさ・腰の低さ : 腰の高さの速い上下（1 秒より短い周期の揺れ）の小ささ（50 点）と、腰の低さ（腰〜足首の高さ ÷ 脊柱の長さ。50 点）
  緩急度         : 速く動く時間と、ぴたりと止まる時間のメリハリ
  突の速度       : 手を水平に突き出した時の手首の速さ（速い 5 本の平均）
  移動の速度     : 腰の移動の速さ（速く動く 1 割の時間の平均。補正した画面では床の上の動き）
いずれも 0〜100 点（高いほど良い）に換算し、元の値（生データ）も残す。平均点は 形: 5 項目の平均、組手: 突・移動・技の引き度・技の連続性の重み付き平均（0〜100 点）。
速さ・長さは実際の長さ（m）で測る（SCORE_VERSION 9 から。身長では割らない）: 床の上の位置は、足首の点が地平線から下がった量と
カメラの高さ（CAM_HEIGHT - ANKLE_H）から求め、選手の体の大きさもそこから求めて、関節の 3 次元の推定（lift3d.py）を m に直す。
上下動だけは体幹の長さに対する割合のまま（子供と大人を同じ基準で比べるため）。
緩急度は 3 次元の関節の速さ（m/秒）。突の速度は、突の瞬間の前後だけ元の動画の 1 秒 30 コマで検出し直して測る（punch_hifps.py）。
点数は、どの項目も道場の 1 位（2026.12.13 の大会。選手ごとの試合の平均。形と組手を合わせた中の 1 位）が 90 点（1 位の人の平均点が 80 点）になる固定の式（大会をまたいで比べられる）。
手前と奥での揃い方の検証（2 大会、作業メモ参照）: 同時に同じ形を演じる 2 人（手前・奥）の比較で、
上下動・緩急・突はほぼ同じ。体幹の傾きは手前の人が 1 割小さく出る（2 次元の映像の限界）。
移動は画面の上の動きだと手前の人が 1 割遅く出たため（斜めから見るため）、床の上の動きで測る（ほぼ同じになった）。
座標は、映像の補正（geometry.py: 魚眼の歪曲・カメラの傾き）をした後の画面のもの。

形の指標は演武区間、組手は試合区間全体で計算する。
選手の位置（試合後の数値表示用）は勝ちの宣言直後のフレーム（declare_time）から取る。
"""
import os, subprocess, threading, hashlib, json, warnings
import numpy as np
warnings.filterwarnings('ignore', category=RuntimeWarning, module=__name__)
from .render import probe, crop_box, has_cuvid, CREATE_NO_WINDOW

MODEL_URL = ('https://download.openmmlab.com/mmpose/v1/projects/rtmo/onnx_sdk/'
             'rtmo-l_16xb16-600e_body7-640x640-b37118ce_20231211.zip')
FPS = 10
AW, AH = 1280, 720                 # 骨格検出に渡す画像サイズ
VERSION = 2                        # 解析方法を変えたら上げる（キャッシュ無効化）

# COCO 17 点
L_SH, R_SH, L_HIP, R_HIP = 5, 6, 11, 12
LIMBS = list(range(5, 17))         # 肩・肘・手首・腰・膝・足首
KP_TH = 0.3

SCORE_VERSION = 25                 # 点数の付け方を変えたら上げる（検出はやり直さない）

# 補正していない映像（床の位置が分からず m で測れない）の時だけ使う、画面の上の緩急度の速さの基準（体幹長/秒）
SPEED_REF = 4.0
RATIO3_OFF = 0.473                 # 緩急の比の点 = log10(比) - これ（3 次元の速さで 3 倍で 0、30 倍で 1）
PUNCH3 = dict(advance=0.03)        # 3 次元の推定は速い動きを少しならすので、前へ出る量の条件をゆるめる
CAM_HEIGHT = 1.55                  # カメラの床からの高さ（m。誠和道場の大会の撮影）。床の上の位置・速さを m で求める
ANKLE_H = 0.07                     # 足首の点の床からの高さ（m）。床の位置は足首の点で測るので、カメラとの高さの差は CAM_HEIGHT - これ
                                   # （身長 1.65 m の選手の推定身長が 1.69〜1.75 m と 4〜5% 大きく出ていたのを直す）
# 点数（SCORE_VERSION 19）: 速さは身長で割らず、実際の速さ（m/秒）で測る（上下動だけは体幹の長さに対する割合のまま。
# 子供と大人を同じ基準で比べるため）。どの項目も
#   点 = TOP_PTS ± SD_PTS x (値 - 1 位の値 SCORE_REF) / 道場のばらつき SCORE_SD     （小さいほど良い項目は −。0〜100 点）
# 1 位の値 = 道場の 1 位（2026.12.13 の大会。選手ごとの、形・組手それぞれの試合の平均。形と組手を合わせた中の 1 位）。
# 道場のばらつき = 選手ごとの平均の標準偏差。どの項目も「ばらつき 1 つ分 = SD_PTS 点」にそろえる（項目によって点の開き方が違うと、
# 重みを同じにしても、開きの大きい項目ばかりが効くため。2026-12-16）。TOP_PTS は 1 位の人の平均点がちょうど 80 点になる値。
# 大会ごとには変えない（大会をまたいで比べられるように）。
#   上下動の少なさ・腰の低さ = 上下動の少なさ（50 点満点）＋腰の低さ（50 点満点）。それぞれ上の式の半分
#   緩急度（形だけ）: 素点 = 静と動のコントラスト + KAN_FAST_W x 速く動く時の速さ（kankyu2）
#   組手は垂直性・上下動と腰の低さ・緩急度を付けない（平均点にも入れない）
TILT_ZERO, BOB_ZERO = 27.0, 15.0          # 体幹の垂直性・上下動の少なさが 0 点になる値（度、%）
MOVE_REST, MOVE_MIN, MOVE_TOP = 0.3, 0.5, 5   # 組手の移動: 止まっているとみなす速さ・数える動きの最低の速さ（m/秒）・平均する回数
MOVE_RUN = 1.5                            # 組手の移動: 止まるまでがこの秒数を超える動きは走り込みとして除く
MOVE_MAX = 4.0                     # 腰の床の上の速さの上限（m/秒）。これを超えるコマは追跡のずれとして除く
KAN_FAST_REF = 1.54                       # 補正していない映像の緩急度の速い時の速さの基準
KAN_FAST_W = 0.262                        # 緩急の素点の、速く動く時の速さ（m/秒）の重み（コントラスト 7 : 速さ 3 を、道場のばらつきでそろえた値）
KAN_WIN = 8                               # 緩急: 速い動きの山の後、止まるまでを見る長さ（コマ = 0.8 秒）
STILL_TH = 0.35                           # 止まって立つ: 体の 12 点の速い方 1 割の速さ（体幹の長さ/秒。前後 0.2 秒の中央値）がこれ未満
                                          #   （大会の形: 止まって立つ時 0.1〜0.2、形の途中 0.5〜4。2026-12-18）
EDGE_GAP = 3                              # 演武の前・後の立っている間の、これ（コマ・10 コマ/秒）以内の乱れは続きとみなす
EDGE_MAX = 0.25                           # 演武の前・後として外すのは、最初・最後のこの割合の中で止まって構えた所から
CLOSED_FEET = 0.85                        # 両足をそろえて〜肩幅に開いて立つ（用意・直れの構えも。ユーザーの指示 2026-12-18。以前は 0.6）: 両足の間（3 次元の推定）が脚の長さのこれより小さく、
CLOSED_KNEE = 160.0                       #   両膝の角度（画面の上）がこれ（度）より伸びている時。腰が必ず高くなるので、腰の高さ・上下動から外す
                                          #   （2026.12.13 の大会の形の、正解を付けた 2 組のコマで決めた。両足の間 0.55〜0.65・膝 160〜165 度で結果はほぼ同じ）
CLOSED_MIN = 0.5                          #   これ（秒）以上続いた時だけ（正解を付けたコマでは、そろえて立った区間は 0.8 秒以上か 0.4 秒以下に分かれ、
                                          #   0.4 秒以下は形の途中で一瞬真っすぐになった瞬間。その腰の浮きは上下動として測る）
CLOSED_PRE, CLOSED_POST = 1.1, 0.3        #   その前・後（秒）も外す。大会の形でそろえた区間の前後の腰の高さを平均すると、
                                          #   そろえる 1.1 秒前から腰が上がり始め、そろえ終わって 0.3 秒で下がり終わる
JUMP_LIFT = 0.15        # 跳躍: 両方の足首が「床に着いている時の高さ」より、見かけの大きさ L（体幹＋太もも＋すね）のこれ以上上にあり、
JUMP_HIP = 0.12         #   腰も前後 2 秒の中央値より L のこれ以上上がり（足首だけの条件では、床の高さの見積もりの誤差で 0.23 まで出て、6 本で 30 か所も拾った。
                        #   本当の跳躍は 足首 0.29〜0.58・腰 0.19〜0.26、誤りは 腰 0.05 以下）、
JUMP_MIN = 0.15         #   これ（秒）以上続いた時。平安五段など形で決まっている跳躍で、腰の上下動が跳ね上がった（2026.1218 の平安五段の動画 4%→11%）。
JUMP_PAD = 0.3          #   踏み切り・着地の前後（秒）も外す。片足が床に着いていれば跳躍ではない（蹴り・片足立ちは外さない）
LOW_Q = 25                                # 腰の低さ: 試合中の腰の高さの、低い方から何パーセントの値（深く構えた時の低さ）
MOVE_KATA_Q = 0.8                         # 形の移動: 速さの、速い方から 2 割の平均
PUNCH_MIN = 3                             # 突の速度の点を付けるのに必要な突の数
PTS_KNEE = 85.0                           # これより上の点は、100 点に近づくほど上がりにくくする（pts）
TOP_PTS = 94.0                            # 各指標の 1 位の点。1 位の人（形・組手を合わせて、試合の平均）の平均点がちょうど 80 点になる値
SD_PTS = 10.0                             # 道場のばらつき（選手ごとの平均の標準偏差）1 つ分の点
SCORE_REF = dict(tilt=3.0025, bob=4.76, low=1.248, kan=1.322, punch=5.93, move=1.7467, hiki=0.9723, ren=0.6042, back=0.383, turn=177.75)   # 1 位の値（TOP_PTS 点）
SCORE_SD = dict(tilt=0.6029, bob=0.6877, low=0.0389, kan=0.1099, punch=0.9534, move=0.209, hiki=0.2024, ren=0.1725, back=0.0466, turn=19.0415)                   # 道場のばらつき
LOWER_BETTER = ('tilt', 'bob', 'low', 'back')
TWIN_GAP = 0.05                           # 突: 左右の手首でこの秒数以内に同時に出た突は 1 本と数える（連続技の右→左は別々に数える）
# 平均点の重み。形は 5 項目、組手は 突・移動・技の引き度・技の連続性 の 4 項目（組手は垂直性・上下動と腰の低さ・緩急度を付けない）。
# 重みは 2026.12.13 の大会の順位の上位（形・組手それぞれ）と最もよく合うもの。どの項目も 0.1 以上（0 にしない。ユーザーの指示）。組手は技の引き度をできるだけ重く（2026-12-16）
KATA_W = {'体幹の垂直性': 0.1, '上下動の少なさ・腰の低さ': 0.1, '緩急度': 0.2, '突の速度': 0.35, '移動の速度': 0.1, '方向転換の速さ': 0.15}   # 2026-12-19 85 点より上を上がりにくくした後に探し直した（1 位の点を 93.8〜94.6 のどれにしても大会の 1・2 位が一致する組み合わせ。ユーザーの指示）
KUMITE_W = {'突の速度': 0.15, '移動の速度': 0.5, '技の引き度': 0.1, '技の連続性': 0.1, '下がり度': 0.15}   # 2026-12-19 同上（大会の 1 位が一致し、上位 5 人のうち 3 人・ずれ 10。前の D は 2 人・ずれ 14 になった）


def total_of(sc, kind):
    """平均点（0〜100 点）: 測れた項目の重み付き平均（測れなかった項目は除き、残りの重みで割る）"""
    w = KUMITE_W if kind == 'kumite' else KATA_W
    got = [(sc[k], x) for k, x in w.items() if sc.get(k) is not None]
    return int(round(sum(v * x for v, x in got) / sum(x for _, x in got))) if got else None

_model = None
_device = None


def model(log=print):
    global _model, _device
    if _model is None:
        import onnxruntime as ort
        ort.set_default_logger_severity(3)
        try:
            ort.preload_dlls()
        except Exception:
            pass
        from rtmlib import RTMO
        devs = (['cuda'] if 'CUDAExecutionProvider' in ort.get_available_providers() else []) + ['cpu']
        for dev in devs:
            try:
                m = RTMO(MODEL_URL, model_input_size=(640, 640), backend='onnxruntime', device=dev)
                m(np.zeros((AH, AW, 3), np.uint8))       # 実際に動くか確認
                _model, _device = m, dev
                break
            except Exception as e:
                log(f'骨格検出（{dev}）を使えません: {e}')
        if _model is None:
            raise RuntimeError('骨格検出モデルを読み込めませんでした')
        log(f'骨格検出: RTMO-l（{"GPU" if _device == "cuda" else "CPU"}）')
    return _model


def analysis_crop(item, geo_active=False):
    """骨格検出に使う切り出し範囲。
    選手を追う拡大（item.cam）があれば、その試合で選手 2 人が動いた全範囲を必ず含む範囲を使う。
    無ければ表示用の拡大より少し広く取る（以前のやり方）"""
    a = (item.cam or {}).get('ana')
    if a:
        return float(a[0]), float(a[1]), float(a[2])
    if geo_active:
        return 1.0, 0.5, 0.5          # 拡大の値は補正後の画面のもの。元の映像では画面全体を見る
    z = max(1.0, item.zoom / 1.25)
    return z, item.cx, item.cy


def read_frames(src, s, e, crop, info, fps=FPS):
    """[s, e] を fps で読み出す（BGR, AW x AH）"""
    W, H = info['width'], info['height']
    z, cx, cy = crop
    x, y, w, h = crop_box(W, H, z, cx, cy)
    cmd = ['ffmpeg', '-v', 'error']
    gpu = has_cuvid() and info['codec'] in ('h264', 'hevc')
    if gpu:
        cmd += ['-c:v', f"{info['codec']}_cuvid", '-crop', f'{y}x{H - y - h}x{x}x{W - x - w}',
                '-resize', f'{AW}x{AH}']
        vf = f'fps={fps},format=bgr24'
    else:
        vf = f'fps={fps},crop={w}:{h}:{x}:{y},scale={AW}:{AH},format=bgr24'
    cmd += ['-ss', f'{s:.3f}', '-t', f'{e - s:.3f}', '-i', src, '-map', '0:v:0', '-an',
            '-vf', vf, '-f', 'rawvideo', '-']
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                         creationflags=CREATE_NO_WINDOW)
    n = AW * AH * 3
    try:
        while True:
            buf = p.stdout.read(n)
            if len(buf) < n:
                break
            yield np.frombuffer(buf, np.uint8).reshape(AH, AW, 3)
    finally:
        p.stdout.close()
        p.wait()
    return (x, y, w, h)


def detect_range(src, s, e, crop, info, cache_path=None, cancel=lambda: False):
    """区間の骨格を検出。戻り値 dict(t, kp(T,P,17,2: ソース画素), sc(T,P,17))"""
    if cache_path and os.path.exists(cache_path):
        d = np.load(cache_path)
        return dict(t=d['t'], kp=d['kp'], sc=d['sc'], col=d['col'])
    m = model()
    W, H = info['width'], info['height']
    x0, y0, w, h = crop_box(W, H, *crop)
    kps, scs, cols = [], [], []
    for fr in read_frames(src, s, e, crop, info):
        if cancel():
            return None
        k, c = m(fr)
        k = np.asarray(k, np.float32).reshape(-1, 17, 2)
        c = np.asarray(c, np.float32).reshape(-1, 17)
        cols.append(glove_colors(fr, k, c))
        k[..., 0] = k[..., 0] * (w / AW) + x0
        k[..., 1] = k[..., 1] * (h / AH) + y0
        kps.append(k)
        scs.append(c)
    T = len(kps)
    P = max([len(k) for k in kps] + [1])
    KP = np.full((T, P, 17, 2), np.nan, np.float32)
    SC = np.zeros((T, P, 17), np.float32)
    CO = np.zeros((T, P, 2), np.float32)
    for i, (k, c, co) in enumerate(zip(kps, scs, cols)):
        KP[i, :len(k)] = k
        SC[i, :len(c)] = c
        CO[i, :len(co)] = co
    t = s + np.arange(T) / FPS
    if cache_path:
        np.savez_compressed(cache_path, t=t, kp=KP, sc=SC, col=CO)
    return dict(t=t, kp=KP, sc=SC, col=CO)


def glove_colors(img, k, c):
    """各人物の手首付近の「赤らしさ」「青らしさ」（組手のグローブの色）"""
    import cv2
    out = np.zeros((len(k), 2), np.float32)
    if not len(k):
        return out
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    h, sat, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    red = ((h < 8) | (h > 170)) & (sat > 110) & (v > 60)
    blue = (h > 98) & (h < 128) & (sat > 110) & (v > 40)
    for i in range(len(k)):
        sh = k[i, [L_SH, R_SH]].mean(0); hp = k[i, [L_HIP, R_HIP]].mean(0)
        r = max(4, int(0.22 * np.linalg.norm(sh - hp)))
        for w in (9, 10):
            if c[i, w] < KP_TH:
                continue
            x, y = int(k[i, w, 0]), int(k[i, w, 1])
            y0, y1, x0, x1 = max(0, y - r), min(AH, y + r), max(0, x - r), min(AW, x + r)
            if y1 <= y0 or x1 <= x0:
                continue
            out[i, 0] = max(out[i, 0], red[y0:y1, x0:x1].mean())
            out[i, 1] = max(out[i, 1], blue[y0:y1, x0:x1].mean())
    return out


# ---------------------------------------------------------------- 追跡

def _center_size(kp, sc):
    """人物ごとの中心（肩・腰の平均）と体幹長。使えない人物は nan"""
    pts = [L_SH, R_SH, L_HIP, R_HIP]
    ok = sc[:, pts] > KP_TH
    good = ok.sum(1) >= 3
    c = np.where(ok[..., None], kp[:, pts], np.nan)
    with np.errstate(all='ignore'):
        cen = np.nanmean(c, 1)
        sh = np.nanmean(c[:, :2], 1)
        hp = np.nanmean(c[:, 2:], 1)
        L = np.linalg.norm(sh - hp, axis=1)
    cen[~good] = np.nan
    return cen, L


def track(det, max_lost=15, gate=1.2):
    """最近傍＋ハンガリアン法で人物を追跡。戻り値: tracks = [(frame_idx 配列, person_idx 配列)]"""
    from scipy.optimize import linear_sum_assignment
    kp, sc = det['kp'], det['sc']
    T = len(kp)
    tracks = []          # dict(f=[], p=[], pos, L, lost)
    active = []
    for f in range(T):
        cen, L = _center_size(kp[f], sc[f])
        idx = [i for i in range(len(cen)) if np.isfinite(cen[i]).all() and np.isfinite(L[i]) and L[i] > 5]
        if active and idx:
            cost = np.zeros((len(active), len(idx)))
            for a, tr in enumerate(active):
                for b, i in enumerate(idx):
                    # 位置のずれ + 体の大きさの違い（手前の人と奥の人が重なっても取り違えない）
                    cost[a, b] = np.linalg.norm(cen[i] - tr['pos']) / max(tr['L'], 1) \
                        / (1 + 0.3 * tr['lost']) + 2.5 * abs(np.log(max(L[i], 1) / max(tr['L'], 1)))
            ra, rb = linear_sum_assignment(cost)
        else:
            ra, rb, cost = [], [], None
        used = set()
        for a, b in zip(ra, rb):
            if cost[a, b] < gate:
                tr, i = active[a], idx[b]
                tr['f'].append(f); tr['p'].append(i)
                tr['pos'] = cen[i]; tr['L'] = 0.8 * tr['L'] + 0.2 * L[i]; tr['lost'] = 0
                used.add(i)
        for tr in active:
            if not tr['f'] or tr['f'][-1] != f:
                tr['lost'] += 1
        active = [tr for tr in active if tr['lost'] <= max_lost]
        for i in idx:
            if i not in used:
                tr = dict(f=[f], p=[i], pos=cen[i], L=float(L[i]), lost=0)
                tracks.append(tr)
                active.append(tr)
    return [(np.array(tr['f']), np.array(tr['p'])) for tr in tracks]


def _series(det, tr):
    """追跡結果を時系列（T,17,2）/（T,17）に展開。いない時刻は nan / 0"""
    T = len(det['kp'])
    k = np.full((T, 17, 2), np.nan, np.float32)
    c = np.zeros((T, 17), np.float32)
    f, p = tr
    k[f] = det['kp'][f, p]
    c[f] = det['sc'][f, p]
    return k, c


def _local_torso(k, c):
    """各フレームの体幹長（前後 1 秒の中央値。カメラに近づくと大きく写るので、その時々の大きさで割るため）"""
    ok = (c[:, [L_SH, R_SH, L_HIP, R_HIP]] > KP_TH).all(1)
    sh = k[:, [L_SH, R_SH]].mean(1)
    hp = k[:, [L_HIP, R_HIP]].mean(1)
    L = np.where(ok, np.linalg.norm(sh - hp, axis=1), np.nan)
    if np.isfinite(L).sum() < 2:
        return L
    r = FPS // 2
    with np.errstate(all='ignore'), warnings.catch_warnings():
        warnings.simplefilter('ignore')
        Lr = np.array([np.nanmedian(L[max(0, i - r):i + r + 1]) for i in range(len(L))])
    return _interp(Lr)


L_KNEE, R_KNEE, L_ANK, R_ANK = 13, 14, 15, 16


def _local_height(k, c):
    """各フレームの見かけの身長（画素）。体幹（肩の中点〜腰の中点）＋太もも＋すね。
    膝を曲げても骨の長さは変わらないので、構えの高さに左右されない。太もも・すねは左右の長い方
    （斜めを向いて短く写る側を避ける）。前後 1 秒の 75 パーセンタイルでならす（前かがみ・向きで短く写るコマを避ける）。
    奥にいると小さく、手前にいると大きく写るので、これで割れば奥と手前で同じ物差しになる"""
    def seg(a, b):
        ok = (c[:, a] > KP_TH) & (c[:, b] > KP_TH)
        return np.where(ok, np.linalg.norm(k[:, a] - k[:, b], axis=1), np.nan)
    ok = (c[:, [L_SH, R_SH, L_HIP, R_HIP]] > KP_TH).all(1)
    torso = np.where(ok, np.linalg.norm(k[:, [L_SH, R_SH]].mean(1) - k[:, [L_HIP, R_HIP]].mean(1), axis=1), np.nan)
    with np.errstate(all='ignore'), warnings.catch_warnings():
        warnings.simplefilter('ignore')
        thigh = np.fmax(seg(L_HIP, L_KNEE), seg(R_HIP, R_KNEE))
        shin = np.fmax(seg(L_KNEE, L_ANK), seg(R_KNEE, R_ANK))
        h = torso + thigh + shin
        if np.isfinite(h).sum() < 2:
            return h
        r = FPS
        hr = np.array([np.nanpercentile(h[max(0, i - r):i + r + 1], 75) for i in range(len(h))])
    return _interp(hr)


def _motion(k, c, local=False):
    """各フレームの動き（体幹長で正規化した手足の移動量の平均）。
    local=True: その時々の体幹長で割る（動作指標用）。False: 試合全体の中央値で割る（選手選び用・以前のまま）"""
    ok = (c[1:, LIMBS] > KP_TH) & (c[:-1, LIMBS] > KP_TH)
    d = np.linalg.norm(k[1:, LIMBS] - k[:-1, LIMBS], axis=2)
    if local:
        Lt = _local_torso(k, c)
        Lm = (Lt[1:] + Lt[:-1]) / 2
    else:
        sh = np.nanmean(k[:, [L_SH, R_SH]], 1)
        hp = np.nanmean(k[:, [L_HIP, R_HIP]], 1)
        L = np.linalg.norm(sh - hp, axis=1)
        Lm = np.nanmedian(L) if np.isfinite(L).any() else np.nan
    with np.errstate(all='ignore'):
        v = np.where(ok, d, np.nan)
        v = np.nanmean(v, 1) / Lm
    return v


def _ends(det, tr):
    f, p = tr
    a, La = _center_size(det['kp'][f[0]], det['sc'][f[0]])
    b, L = _center_size(det['kp'][f[-1]], det['sc'][f[-1]])
    return a[p[0]], b[p[-1]], L[p[-1]], La[p[0]]


def merge_tracks(det, tracks, max_gap=60):
    """途切れた追跡（同じ人の続き）をつなぐ"""
    tracks = sorted(tracks, key=lambda tr: tr[0][0])
    changed = True
    while changed:
        changed = False
        best = None
        for i, a in enumerate(tracks):
            _, ae, L, _ = _ends(det, a)
            for j, b in enumerate(tracks):
                if i == j:
                    continue
                gap = b[0][0] - a[0][-1]
                if not (-10 <= gap <= max_gap) or b[0][-1] <= a[0][-1]:
                    continue
                bs, _, _, Lb = _ends(det, b)
                d = np.linalg.norm(bs - ae) / max(L, 1) / (1 + max(gap, 0) / 10) \
                    + 1.5 * abs(np.log(max(Lb, 1) / max(L, 1)))
                if d < 1.6 and (best is None or d < best[0]):
                    best = (d, i, j)
        if best:
            _, i, j = best
            a, b = tracks[i], tracks[j]
            keep = b[0] > a[0][-1]
            tracks[i] = (np.concatenate([a[0], b[0][keep]]), np.concatenate([a[1], b[1][keep]]))
            del tracks[j]
            changed = True
    return tracks


def _posture(k, c):
    """(膝の下がり, 腰の移動範囲) を体幹長で割った値。
    椅子や正座で座っている人は膝が腰とほぼ同じ高さで、腰もほとんど動かない"""
    ok = (c[:, [L_HIP, R_HIP, L_SH, R_SH]] > KP_TH).all(1)
    if ok.sum() < 5:
        return np.nan, np.nan, np.nan, np.nan, np.nan
    sh = k[ok][:, [L_SH, R_SH]].mean(1); hp = k[ok][:, [L_HIP, R_HIP]].mean(1)
    L = float(np.median(np.linalg.norm(sh - hp, axis=1)))
    kn_ok = (c[ok][:, [13, 14]] > KP_TH).all(1)
    drop = np.nan
    if kn_ok.sum() >= 5:
        kn = k[ok][kn_ok][:, [13, 14]].mean(1)
        drop = float(np.median((kn[:, 1] - hp[kn_ok][:, 1]) / max(L, 1)))
    an_ok = (c[ok][:, [15, 16]] > KP_TH).all(1)
    ankle = np.nan
    if an_ok.sum() >= 5:
        an = k[ok][an_ok][:, [15, 16]].mean(1)
        ankle = float(np.median((an[:, 1] - hp[an_ok][:, 1]) / max(L, 1)))
    rng = np.percentile(hp, 95, axis=0) - np.percentile(hp, 5, axis=0)
    travel = float(np.linalg.norm(rng) / max(L, 1))
    y = float(np.median(hp[:, 1]))
    return drop, travel, ankle, L, y


def _drop_seated(det, tr, win=51):
    """追跡のうち、座っている区間（膝が腰とほぼ同じ高さで、腰がほとんど動かない状態が前後 5 秒続く）のコマを除く。
    選手の追跡が、近くに座る旗の審判などに乗り移った区間を取り除くため。
    形の騎馬立ちなどの深い立ち方（膝が腰に近い）を除かないよう、腰が 5 秒ほとんど動かないことも条件にする"""
    f, p = tr
    if len(f) < win:
        return tr
    k, c = det['kp'][f, p], det['sc'][f, p]
    ok = (c[:, [L_HIP, R_HIP, L_SH, R_SH, 13, 14]] > KP_TH).all(1)
    L = np.linalg.norm(k[:, [L_SH, R_SH]].mean(1) - k[:, [L_HIP, R_HIP]].mean(1), axis=1)
    hp = k[:, [L_HIP, R_HIP]].mean(1)
    drop = np.where(ok, (k[:, [13, 14], 1].mean(1) - hp[:, 1]) / np.maximum(L, 1), np.nan)
    h = win // 2
    seated = np.zeros(len(f), bool)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        for i in range(len(f)):
            sl = slice(max(0, i - h), i + h + 1)
            if not ok[sl].sum() >= 10 or not np.nanmedian(drop[sl]) < 0.45:
                continue
            q = hp[sl][ok[sl]]
            Lm = np.nanmedian(L[sl][ok[sl]])
            seated[i] = np.linalg.norm(np.percentile(q, 90, 0) - np.percentile(q, 10, 0)) < 0.3 * max(Lm, 1)
    return f[~seated], p[~seated]


def pick_players(det, n_eval, use_gloves=False):
    """選手 2 人を選ぶ。座っている人を除き、動きの大きい 2 人（同時に映っている組）。
    組手はグローブの色（赤・青）も手掛かりにする。
    戻り値: [(track, glove(red,blue))]"""
    # 座っている人（旗の審判・待機中の選手）の追跡は、つなぐ前に除く。
    # つないだ後で除くと、選手と審判が 1 本の追跡につながった時に、審判の区間がその選手の値に混ざる
    raw = []
    for tr in track(det):
        tr = _drop_seated(det, tr)
        if not len(tr[0]):
            continue
        if len(tr[0]) >= 20:
            k, c = _series(det, tr)
            drop, _, ankle, _, _ = _posture(k, c)
            if (np.isfinite(ankle) and ankle < 1.0) or (np.isfinite(drop) and drop < 0.45):
                continue
        raw.append(tr)
    tracks = merge_tracks(det, raw)
    cand = []
    for tr in tracks:
        f = tr[0]
        inside = f[f < n_eval]
        if len(inside) < max(10, 0.2 * n_eval):
            continue
        k, c = _series(det, tr)
        drop, travel, ankle, L, y = _posture(k[:n_eval], c[:n_eval])
        if (np.isfinite(ankle) and ankle < 1.0) or (np.isfinite(drop) and drop < 0.45) \
                or (np.isfinite(travel) and travel < 0.6):
            continue                      # 座っている・その場から動かない（待機中の選手・観客・旗の審判）
        v = _motion(k[:n_eval], c[:n_eval])
        act = np.nansum(np.clip(v, 0, 1.0))
        g = det['col'][tr[0], tr[1]] if 'col' in det else np.zeros((len(f), 2))
        glove = np.sort(g, 0)[int(len(g) * 0.75)] if len(g) else np.zeros(2)   # 上位 25% 点
        cand.append(dict(act=act, tr=tr, glove=glove, L=L, y=y))
    if use_gloves and len(cand) >= 3:
        # 組手の主審は選手より奥（画面の上側）に立つことが多い: いちばん動いている人より
        # はっきり奥にいる人は割り引く
        top = max(cand, key=lambda x: x['act'])
        for x in cand:
            if x is not top and x['y'] < top['y'] - 1.0 * x['L']:
                x['act'] *= 0.6
    cand.sort(key=lambda x: -x['act'])
    cand = cand[:8]

    def overlap(a, b):
        fa, fb = set(a['tr'][0].tolist()), set(b['tr'][0].tolist())
        return len(fa & fb) / max(1, min(len(fa), len(fb)))

    best, pair = -1, None
    for i in range(len(cand)):
        for j in range(i + 1, len(cand)):
            a, b = cand[i], cand[j]
            if overlap(a, b) < 0.3:
                continue
            s = a['act'] + b['act']
            if use_gloves:
                # 一方が赤、他方が青のグローブなら加点
                gs = max(min(a['glove'][0], b['glove'][1]), min(a['glove'][1], b['glove'][0]))
                s *= 1 + 2 * min(gs, 0.25)
            if s > best:
                best, pair = s, (a, b)
    if pair is None and cand:
        pair = (cand[0],)
    trs = _fill_gaps(det, [x['tr'] for x in (pair or ())], tracks)
    return [(tr, x['glove']) for tr, x in zip(trs, pair or ())]


APP_VERSION = 1
APP_BINS = (8, 3, 3)          # 見た目の色の分布（HSV の色相・彩度・明るさの区切り）


def _app_regions(k, c, Lt):
    """1 人の頭と胴の四角（検出に渡した画像の画素）。点が足りなければ None"""
    out = []
    face = [q for q in range(5) if c[q] > KP_TH]
    if face and np.isfinite(Lt):
        cx, cy = k[face, 0].mean(), k[face, 1].mean()
        r = 0.42 * Lt
        out.append((cx - r, cy - 1.1 * r, cx + r, cy + 0.9 * r))
    else:
        out.append(None)
    q = [L_SH, R_SH, L_HIP, R_HIP]
    if (c[q] > KP_TH).all():
        x0, x1 = k[q, 0].min(), k[q, 0].max()
        y0, y1 = k[q, 1].min(), k[q, 1].max()
        pad = 0.1 * Lt
        out.append((x0 - pad, y0, x1 + pad, y1))
    else:
        out.append(None)
    return out


def appearance(item, info, det, crop, cache_path=None, cancel=lambda: False):
    """検出した全員の見た目（頭と胴の色の分布）。(T, P, 2, D)、無い所は nan。
    組手の選手が組み合って重なった後に、赤と青を取り違えないために使う（フェースガードの有無・髪・道着の色など）"""
    import cv2
    if cache_path and os.path.exists(cache_path):
        d = np.load(cache_path)
        if int(d['v']) == APP_VERSION and d['a'].shape[:2] == det['kp'].shape[:2]:
            return d['a'].astype(np.float32)
    W, H = info['width'], info['height']
    x0, y0, w, h = crop_box(W, H, *crop)
    T, P = det['kp'].shape[:2]
    D = int(np.prod(APP_BINS))
    A = np.full((T, P, 2, D), np.nan, np.float32)
    t = 0
    for fr in read_frames(item.src, item.start, item.end, crop, info):
        if t >= T:
            break
        if cancel():
            return None
        hsv = cv2.cvtColor(fr, cv2.COLOR_BGR2HSV)
        kk = det['kp'][t].copy()
        kk[..., 0] = (kk[..., 0] - x0) * (AW / w)
        kk[..., 1] = (kk[..., 1] - y0) * (AH / h)
        cen, L = _center_size(kk, det['sc'][t])
        for i in range(P):
            if not np.isfinite(cen[i]).all():
                continue
            for j, b in enumerate(_app_regions(kk[i], det['sc'][t, i], L[i])):
                if b is None:
                    continue
                a0, b0, a1, b1 = [int(round(v)) for v in b]
                a0, b0, a1, b1 = max(0, a0), max(0, b0), min(AW, a1), min(AH, b1)
                if a1 - a0 < 4 or b1 - b0 < 4:
                    continue
                hist = cv2.calcHist([hsv[b0:b1, a0:a1]], [0, 1, 2], None, list(APP_BINS), [0, 180, 0, 256, 0, 256]).ravel()
                A[t, i, j] = hist / max(hist.sum(), 1)
        t += 1
    if cache_path:
        np.savez_compressed(cache_path, a=A.astype(np.float16), v=APP_VERSION)
    return A


def _app_dist(a, b):
    """色の分布の違い（Hellinger 距離。0〜1）。無い時は nan"""
    if not (np.isfinite(a).all() and np.isfinite(b).all()):
        return np.nan
    return float(np.sqrt(max(0.0, 1 - np.sum(np.sqrt(a * b)))))


def fix_identity(det, players, A, log=print):
    """2 人の選手の追跡が、組み合って重なった時に入れ替わったのを、見た目で直す。
    2 人が近い（または片方が見えない）時だけ入れ替わりが起こりうるとして、各コマで「そのまま」「入れ替え」のどちらが
    それぞれの選手の見た目（試合全体で求め直す）に合うかを、ビタビ法で決める（離れている間は入れ替えない）。
    2026-12-19: 組手の決勝で、フェースガードの選手とつけていない選手が何度も入れ替わっていた"""
    if len(players) != 2 or A is None:
        return players, 0
    T = len(det['kp'])
    (ta, ga), (tb, gb) = players
    pa = np.full(T, -1); pa[ta[0]] = ta[1]
    pb = np.full(T, -1); pb[tb[0]] = tb[1]
    cen = np.full((T, 2, 2), np.nan); Ls = np.full((T, 2), np.nan)
    for t in range(T):
        cc, L = _center_size(det['kp'][t], det['sc'][t])
        for q, pp in enumerate((pa[t], pb[t])):
            if pp >= 0:
                cen[t, q], Ls[t, q] = cc[pp], L[pp]
    def feat(pp, t):
        return A[t, pp] if pp >= 0 else np.full(A.shape[2:], np.nan)
    fa = np.stack([feat(pa[t], t) for t in range(T)]); fb = np.stack([feat(pb[t], t) for t in range(T)])
    dist = np.linalg.norm(cen[:, 0] - cen[:, 1], axis=1) / np.nanmean(Ls, 1)
    # 入れ替わりが起こりうるコマ: 2 人が体幹 2.5 本分より近い、またはどちらかが見えない（その前後 1 コマも）
    can = ~(dist > 2.5)
    can = can | np.roll(can, 1) | np.roll(can, -1)
    far = ~can
    swap = np.zeros(T, bool)
    for it in range(4):
        # 見た目の代表（今の割り当てで、2 人が離れているコマの中央値）
        A1 = np.where(swap[:, None, None], fb, fa); B1 = np.where(swap[:, None, None], fa, fb)
        sel = far & np.isfinite(A1).all((1, 2)) & np.isfinite(B1).all((1, 2))
        if sel.sum() < 10:
            return players, 0
        PA, PB = np.median(A1[sel], 0), np.median(B1[sel], 0)
        def e(x, y):   # x の人を A、y の人を B とした時の違い（頭と胴の平均）
            ds = [_app_dist(x[j], PA[j]) for j in range(2)] + [_app_dist(y[j], PB[j]) for j in range(2)]
            ds = [d for d in ds if np.isfinite(d)]
            return float(np.mean(ds)) if ds else 0.0
        ek = np.array([e(fa[t], fb[t]) for t in range(T)])
        es = np.array([e(fb[t], fa[t]) for t in range(T)])
        # ビタビ法（状態 0: そのまま、1: 入れ替え）。離れている時に状態を変えるのは禁止、近い時は少しの手間
        INF, tau = 1e9, 0.15
        cost = np.array([ek[0], es[0]]); back = np.zeros((T, 2), int)
        for t in range(1, T):
            tr = tau if can[t] else INF
            nc = np.empty(2)
            for s_ in range(2):
                stay, move = cost[s_], cost[1 - s_] + tr
                back[t, s_] = s_ if stay <= move else 1 - s_
                nc[s_] = min(stay, move) + (ek[t] if s_ == 0 else es[t])
            cost = nc
        st = int(np.argmin(cost)); new = np.zeros(T, bool)
        for t in range(T - 1, -1, -1):
            new[t] = st == 1; st = back[t, st]
        if (new == swap).all():
            break
        swap = new
    n = int(np.sum(swap[1:] != swap[:-1]) + swap[0])
    if not swap.any():
        return players, 0
    na = np.where(swap, pb, pa); nb = np.where(swap, pa, pb)
    mk = lambda pp: (np.where(pp >= 0)[0], pp[pp >= 0])
    log(f'  見た目で、選手の取り違えを {n} か所直しました（{swap.sum() / FPS:.1f} 秒分）')
    return [(mk(na), ga), (mk(nb), gb)], n


def _fill_gaps(det, chosen, tracks):
    """選んだ選手の追跡が途中で途切れた時（相手と重なって見失った時など）、その選手が見えていない時間に写っている
    追跡の切れ端をつなぐ。体の大きさが同じくらいで、途切れた位置の近くから続き、もう一方の選手と同時に写っているもの
    （関係ない人が 1 人で歩いているのではない）だけ。2026.12.13 の大会で、小さい子が相手と重なった後の演武が
    計算に入っていなかった（形の 1 試合で 4 割しか追えていなかった）"""
    out = [(np.asarray(f), np.asarray(p)) for f, p in chosen]
    if len(out) != 2:
        return out
    size = lambda tr: _posture(*_series(det, tr))[3]
    def pos(tr, i):
        f, p = tr
        k, c = det['kp'][f[i], p[i]], det['sc'][f[i], p[i]]
        m = c[[L_SH, R_SH, L_HIP, R_HIP]] > KP_TH
        return k[[L_SH, R_SH, L_HIP, R_HIP]][m].mean(0) if m.any() else None
    for t in sorted(tracks, key=lambda t: t[0][0]):
        if len(t[0]) < 10 or any(t[0] is f for f, _ in out):
            continue
        Lt = size(t)
        if not np.isfinite(Lt):
            continue
        best = None
        for i in range(2):
            f, p = out[i]
            other = out[1 - i][0]
            if len(np.intersect1d(t[0], f)) > 0.1 * len(t[0]):
                continue                                      # その選手が見えている時間の追跡ではない
            if len(np.intersect1d(t[0], other)) < 0.5 * len(t[0]):
                continue                                      # もう一方の選手と同時に写っていない
            La = size(out[i])
            if not np.isfinite(La) or abs(np.log(Lt / La)) > 0.25:
                continue                                      # 体の大きさが違う
            d = []
            before, after = np.where(f < t[0][0])[0], np.where(f > t[0][-1])[0]
            if len(before):
                a, b = pos(out[i], before[-1]), pos(t, 0)
                gap = t[0][0] - f[before[-1]]
                if a is not None and b is not None:
                    d.append(np.linalg.norm(a - b) / La / (1 + gap / 10))
            if len(after):
                a, b = pos(t, len(t[0]) - 1), pos(out[i], after[0])
                gap = f[after[0]] - t[0][-1]
                if a is not None and b is not None:
                    d.append(np.linalg.norm(a - b) / La / (1 + gap / 10))
            if d and min(d) < 2.0 and (best is None or min(d) < best[0]):
                best = (min(d), i)
        if best:
            i = best[1]
            f, p = out[i]
            keep = ~np.isin(t[0], f)
            o = np.argsort(np.concatenate([f, t[0][keep]]))
            out[i] = (np.concatenate([f, t[0][keep]])[o], np.concatenate([p, t[1][keep]])[o])
    return out


# ---------------------------------------------------------------- 指標

def _interp(x):
    x = x.copy()
    ok = np.isfinite(x)
    if ok.sum() < 2:
        return x
    i = np.arange(len(x))
    x[~ok] = np.interp(i[~ok], i[ok], x[ok])
    return x


def _movavg(x, n):
    k = np.ones(n) / n
    pad = n // 2
    xp = np.pad(x, (pad, n - 1 - pad), mode='edge')
    return np.convolve(xp, k, mode='valid')


L_EL, R_EL, L_WR, R_WR = 7, 8, 9, 10
PUNCH_TOP = 3                      # 突の速度: 速い方から何本の平均をとるか（5 本では、見つかった突が少ない人ほど遅い突まで平均に入って不利。2026-12-16）
PUNCH_SIDE_MAX = 1.25              # 突の速度: 向きの補正の倍率がこれ以下（腕が画面に対してほぼ横に伸びた）の突だけで測る。足りない時は全部の突で
PUNCH = dict(straight=0.85, level=30, reach=0.2, advance=0.08, settle=0.03)   # settle: 伸びきった後のゆっくりした伸び（見かけの身長の割合）


def punch_events(k, c, Hh, prm=None, with_t=False):
    """突（手を水平に突き出す動き）を見つけ、1 本ごとの手首の速さ（見かけの身長/秒）を返す。
    突 = 腕がほぼ伸びきり（肩→手首の長さが 上腕＋前腕 の 85% 以上）、肩→手首が水平から 30 度以内、
         手首が肩から見かけの身長の 0.2 倍以上離れ、直前 0.2 秒で 0.08 倍以上 前へ出た瞬間（伸びきったコマ）。
    その瞬間までの 0.2 秒間（2 コマ分の移動）の手首の速さの大きい方を、その突の速さとする"""
    q = dict(PUNCH, **(prm or {}))
    T = len(k)
    out = []
    for sh, el, wr in ((L_SH, L_EL, L_WR), (R_SH, R_EL, R_WR)):
        ok = (c[:, [sh, el, wr]] > KP_TH).all(1) & np.isfinite(Hh)
        S, E, W = k[:, sh], k[:, el], k[:, wr]
        with np.errstate(all='ignore'):
            reach = np.linalg.norm(W - S, axis=1)
            arm = np.linalg.norm(E - S, axis=1) + np.linalg.norm(W - E, axis=1)
            straight = reach / arm
            d = W - S
            level = np.abs(d[:, 1]) <= np.tan(np.radians(q['level'])) * np.abs(d[:, 0])
            r = reach / Hh
            v = np.full(T, np.nan)
            v[1:] = np.where(ok[1:] & ok[:-1], np.linalg.norm(W[1:] - W[:-1], axis=1), np.nan) * FPS \
                / ((Hh[1:] + Hh[:-1]) / 2)
        hit = ok & (straight >= q['straight']) & level & (r >= q['reach'])
        last = -99
        for t in range(2, T):
            if not hit[t] or t - last <= 2:
                continue
            if not (ok[t - 2] and r[t] - r[t - 2] >= q['advance']):
                continue
            # 伸びきる瞬間（次のコマの方がさらに大きく伸びるなら、そちらを使う。伸びきった後にゆっくり少し伸びるのは使わない:
            # 以前は少しでも伸びると次のコマへずらし、0.2 秒前からの伸びが足りなくなって突を見落としていた。2026-12-19）
            if t + 1 < T and hit[t + 1] and r[t + 1] > r[t] + q['settle']:
                continue
            sp = np.nanmax(v[t - 1:t + 1])
            if np.isfinite(sp):
                out.append((float(sp), t, wr) if with_t else float(sp))
                last = t
    return out


def punch_speed(k, c, Hh, prm=None):
    """突の速度: 速い方から PUNCH_TOP 本の突の速さの平均（見かけの身長/秒）と、見つかった突の数"""
    ev = sorted(punch_events(k, c, Hh, prm), reverse=True)
    if not ev:
        return None, 0
    return float(np.mean(ev[:PUNCH_TOP])), len(ev)


def _rmed(x, r):
    with np.errstate(all='ignore'), warnings.catch_warnings():
        warnings.simplefilter('ignore')
        return np.array([np.nanmedian(x[max(0, i - r):i + r + 1]) for i in range(len(x))])


def floor_track(k, c, Hh, geo):
    """腰の床の上の位置（m）。補正（円筒図法・水平）した画面でだけ使える。
    円筒図法で水平を直した画面では、地平線は画面の高さ H/2-dy の行にあり、床の点の
    「地平線からの下がり D」は距離に反比例する: 距離 = fo x (カメラの高さ - 足首の高さ) / D。カメラの高さ（CAM_HEIGHT）を使えば m で求まる
    （身長で割る必要はない）。横の位置は画面の横の角度 (x - 中心) / fo から求める。
    足は両足首の中点を使い、前後 0.5 秒の中央値でならす（蹴りで片足が上がっても動かない）。
    画面で下の方の足（手前の足）だけを使うと、奥行き方向に歩くたびに手前の足が入れ替わって位置が跳ぶため使わない。
    戻り値 dict(X, Z: m, ok, D: 画素, size_m)。size_m = その選手の体幹＋太もも＋すねの実際の長さ（m）
    = 見かけの長さ / D x カメラの高さ（3 次元の推定の大きさを m に直すのに使う）"""
    if geo is None or not (getattr(geo, 'lens', False) and getattr(geo, 'level', False)):
        return None
    yh = geo.horizon()
    cx = geo.W / 2 - geo.dx
    with np.errstate(all='ignore'), warnings.catch_warnings():
        warnings.simplefilter('ignore')
        ay = np.where(c[:, [L_ANK, R_ANK]] > KP_TH, k[:, [L_ANK, R_ANK], 1], np.nan)
        D = _rmed(np.nanmean(ay, 1) - yh, FPS // 2)
        D[D < 0.05 * geo.H] = np.nan                 # 地平線に近すぎる（遠すぎる）足は使わない
        if np.isfinite(D).sum() < 20:
            return None
        D = _interp(D)
        size_m = float(np.nanmedian(Hh / D)) * (CAM_HEIGHT - ANKLE_H)
        ok = (c[:, [L_HIP, R_HIP]] > KP_TH).all(1)
        hx = _interp(np.where(ok, k[:, [L_HIP, R_HIP], 0].mean(1), np.nan))
        R = geo.fo * (CAM_HEIGHT - ANKLE_H) / D
        ph = (hx - cx) / geo.fo
    return dict(X=R * np.sin(ph), Z=R * np.cos(ph), ok=ok, D=D, size_m=size_m)


def move_speed(k, c, Hh, geo=None, kind='kata'):
    """移動の速度（m/秒）と、組手で使った動き始めの数。腰の床の上の速さ（0.3 秒の移動平均でならす）で測る。
    形   : 速い方から 1 割の平均。
    組手 : 止まった状態（MOVE_REST m/秒 未満が 0.2 秒以上）からの動き始めごとに、動き始めから 1 秒の間の最高の速さを取り、
           速い方から MOVE_TOP 回の平均。動き始めから止まるまでが MOVE_RUN 秒を超える動きは、走り込み
           （本来の組手の動きではない）として除く。MOVE_MIN m/秒 に届かない動き（足の位置を直す程度）は数えない。
    奥行き方向の動きも、斜めから見た動きも実際の長さで測れる。補正していない映像では測れない（None）"""
    ft = floor_track(k, c, Hh, geo)
    if ft is None:
        return None, None
    X, Z, ok = _movavg(ft['X'], 3), _movavg(ft['Z'], 3), ft['ok']
    with np.errstate(all='ignore'):
        v = np.hypot(np.diff(X), np.diff(Z)) * FPS
    good = (ok[1:] & ok[:-1]) & np.isfinite(v)
    # 腰が床の上を MOVE_MAX m/秒 を超えて動くことはない（追跡が一瞬ずれた・検出が飛んだ）。そのコマと前後 2 コマを除く
    bad = np.convolve((v > MOVE_MAX) & good, np.ones(5), 'same') > 0
    good &= ~bad
    if good.sum() < 20:
        return None, None
    if kind != 'kumite':
        vs = np.sort(v[good])
        return float(vs[int(len(vs) * MOVE_KATA_Q):].mean()), None
    v = np.where(good, v, np.nan)
    win, rest_n = int(round(FPS)), int(round(0.2 * FPS))
    peaks, still, i = [], 0, 0
    while i < len(v):
        if not np.isfinite(v[i]):
            still, i = 0, i + 1
        elif v[i] < MOVE_REST:
            still, i = still + 1, i + 1
        elif still >= rest_n:
            j = i
            while j < len(v) and np.isfinite(v[j]) and v[j] >= MOVE_REST:
                j += 1
            if j - i <= MOVE_RUN * FPS:       # 止まるまでが MOVE_RUN 秒を超える動きは走り込みとして除く
                peaks.append(float(np.nanmax(v[i:i + win])))
            i, still = j, 0
        else:
            still, i = 0, i + 1
    peaks = sorted((p for p in peaks if p >= MOVE_MIN), reverse=True)
    if not peaks:
        return None, 0
    return float(np.mean(peaks[:MOVE_TOP])), len(peaks)


def kumite_dirs(me, opp, geo):
    """組手の前後の動き。me / opp: (k, c, Hh)（自分と相手）。前 = 相手に近づく向き（床の上で、その時の相手の方向）。
    戻り値 dict(fwd: 前への移動の速さ（m/秒。move_speed と同じく、止まった状態からの動き始めごとの 1 秒の間の最高の
    「相手の方向の速さ」の、速い方から MOVE_TOP 回の平均）, back: 後ろへの同じ速さ, n_fwd, n_back,
    ratio: 下がり度（相手の方向の動きのうち、後ろへ動いた距離の割合。0〜1。MOVE_REST m/秒 以上で動いたコマだけ）,
    v: 各コマの相手の方向の速さ（m/秒。前が +。動画の表示・グラフ用）)。床の位置が分からない時は None"""
    a, b = floor_track(*me, geo), floor_track(*opp, geo)
    if a is None or b is None:
        return None
    X, Z = _movavg(a['X'], 3), _movavg(a['Z'], 3)
    oX, oZ = _movavg(_interp(np.where(b['ok'], b['X'], np.nan)), 5), _movavg(_interp(np.where(b['ok'], b['Z'], np.nan)), 5)
    with np.errstate(all='ignore'):
        ux, uz = oX - X, oZ - Z
        n = np.hypot(ux, uz)
        ux, uz = ux / n, uz / n
        dx, dz = np.diff(X) * FPS, np.diff(Z) * FPS
        sp = np.hypot(dx, dz)
        al = dx * ux[:-1] + dz * uz[:-1]                    # 相手の方向の速さ（前が +）
    good = (a['ok'][1:] & a['ok'][:-1]) & np.isfinite(al) & np.isfinite(sp) & (n[:-1] > 0.3)
    good &= ~(np.convolve((sp > MOVE_MAX) & good, np.ones(5), 'same') > 0)
    if good.sum() < 20:
        return None
    al = np.where(good, al, np.nan)
    sp = np.where(good, sp, np.nan)
    mv = good & (sp >= MOVE_REST)
    tot = np.abs(al[mv]).sum()
    ratio = float(np.clip(-al[mv], 0, None).sum() / tot) if tot > 0 else None
    win, rest_n = int(round(FPS)), int(round(0.2 * FPS))
    fw, bk, still, i = [], [], 0, 0
    while i < len(sp):
        if not np.isfinite(sp[i]):
            still, i = 0, i + 1
        elif sp[i] < MOVE_REST:
            still, i = still + 1, i + 1
        elif still >= rest_n:
            j = i
            while j < len(sp) and np.isfinite(sp[j]) and sp[j] >= MOVE_REST:
                j += 1
            if j - i <= MOVE_RUN * FPS:
                seg = al[i:i + win]
                net = np.nansum(al[i:j])
                (fw if net > 0 else bk).append(float(np.nanmax(seg) if net > 0 else -np.nanmin(seg)))
            i, still = j, 0
        else:
            still, i = 0, i + 1
    fw = sorted((x for x in fw if x >= MOVE_MIN), reverse=True)
    bk = sorted((x for x in bk if x >= MOVE_MIN), reverse=True)
    return dict(fwd=float(np.mean(fw[:MOVE_TOP])) if fw else None, back=float(np.mean(bk[:MOVE_TOP])) if bk else None,
                n_fwd=len(fw), n_back=len(bk), ratio=ratio, v=np.r_[np.nan, al])


# ---------------------------------------------------------------- 3 次元（緩急度・突の速度）

def body3d(k, c, Hh, geo=None):
    """関節の 3 次元の位置（T,17,3: Human3.6M 順。m）。
    骨盤から見た関節の位置は lift3d（VideoPose3D）で推定し、その選手の実際の大きさ（floor_track の size_m）で m に直す
    （推定モデルは誰でも大人の大きさで出すため）。骨盤そのものの移動は床の上の位置（m）を足す。
    補正していない映像（床の位置が分からない）では None"""
    from . import lift3d as L3
    if not L3.available() or not np.isfinite(Hh).any():
        return None
    ft = floor_track(k, c, Hh, geo)
    if ft is None:
        return None
    kk = np.where(((c > 0) & np.isfinite(k).all(-1))[..., None], k, np.nan)
    hx, hy = (np.nanmean(kk[:, [L_HIP, R_HIP], a], 1) for a in (0, 1))
    if np.isfinite(hx).sum() < 20:
        return None
    hx, hy = _interp(hx), _interp(hy)
    cen = np.stack([_movavg(hx, 5), _movavg(hy, 5)], 1)
    rel = L3.lift(kk, 1, 1, fps=FPS, norm=(cen, _interp(Hh)))
    if rel is None:
        return None
    with np.errstate(all='ignore'):
        torso = np.linalg.norm(rel[:, [L3.L_SH, L3.R_SH]].mean(1) - rel[:, [L3.L_HIP, L3.R_HIP]].mean(1), axis=1)
        thigh = np.fmax(np.linalg.norm(rel[:, L3.L_HIP] - rel[:, L3.L_KNEE], axis=1),
                        np.linalg.norm(rel[:, L3.R_HIP] - rel[:, L3.R_KNEE], axis=1))
        shin = np.fmax(np.linalg.norm(rel[:, L3.L_KNEE] - rel[:, L3.L_FOOT], axis=1),
                       np.linalg.norm(rel[:, L3.R_KNEE] - rel[:, L3.R_FOOT], axis=1))
    rel = rel / float(np.median(torso + thigh + shin)) * ft['size_m']
    root = np.zeros((len(k), 3))
    root[:, 0], root[:, 2] = _movavg(ft['X'], 3), _movavg(ft['Z'], 3)
    return dict(A=rel + root[:, None, :], rel=rel, size_m=ft['size_m'], D=ft['D'])


_C2H = None


def _c2h():
    global _C2H
    if _C2H is None:
        from .lift3d import COCO2H36
        _C2H = COCO2H36
    return _C2H


KAN_FAST, KAN_STILL = 0.5, 0.2    # 緩急: 速い動き = その人の最高の速さ（上位 5%）の 5 割以上、静止 = 2 割未満
KAN_HOLD, KAN_KIME = 3, 4          # 静止とみなす長さ（コマ = 0.3 秒）・速い動きの後この コマ数（0.4 秒）以内に止まれば「決め」
KAN_SLOW = 10                      # ゆっくりした動き: 中間の速さがなめらかに 1 秒（10 コマ）以上続く
KAN_ZERO = -1.0                    # 緩急の素点がこの値（すべて中途半端・迷いの静止）で 0 点


def _runs(mask):
    out, i, n = [], 0, len(mask)
    while i < n:
        if mask[i]:
            j = i
            while j < n and mask[j]:
                j += 1
            out.append((i, j))
            i = j
        else:
            i += 1
    return out


def kankyu(v):
    """形の緩急（3 次元の関節の速さ v, m/秒, 1 秒 10 コマ）。
    各コマを その人の最高の速さ（上位 5%）に対する割合で 4 つに分ける（体の大きさに左右されない）:
      速い動き   : 最高の KAN_FAST 以上
      静止       : 最高の KAN_STILL 未満が 0.3 秒以上続く
      ゆっくり   : その間の速さが、なめらかに 1 秒以上続く（ゆっくりした動きのない形もあるので、減点も加点もしない）
      中途半端   : どれでもない（止まりきらない・速くもない）
    静止は、速い動きの後 0.4 秒以内に止まった「決めの静止」と、それ以外の「迷いの静止」（次の動きを探して止まるなど）に分ける。
    素点 = 決めの静止の時間の割合 − 迷いの静止の割合 − 中途半端の割合。
    2026.12.13 の形 22 試合で、旗の多い方が高く出たのは 68%（速い時と遅い時の速さの比による以前の緩急度は 45%）。
    戻り値: (素点, 内訳 dict) / 測れない時 (None, None)"""
    v = np.asarray(v, float)
    with np.errstate(all='ignore'), warnings.catch_warnings():
        warnings.simplefilter('ignore')
        sm = np.array([np.nanmedian(v[max(0, i - 1):i + 2]) for i in range(len(v))])   # 0.3 秒の中央値でならす
        good = np.isfinite(sm)
        N = int(good.sum())
        if N < 50:
            return None, None
        peak = float(np.nanpercentile(sm, 95))
    F, ST = KAN_FAST * peak, KAN_STILL * peak
    still = np.zeros(len(sm), bool)
    for a, b in _runs(good & (sm < ST)):
        if b - a >= KAN_HOLD:
            still[a:b] = True
    fast = good & (sm >= F)
    kime = np.zeros(len(sm), bool)
    for a, b in _runs(fast):
        nx = np.where(still[b:b + KAN_KIME])[0]
        if len(nx):
            e = b + nx[0]
            while e < len(sm) and still[e]:
                kime[e] = True
                e += 1
    mid = good & ~still & ~fast
    slow = np.zeros(len(sm), bool)
    for a, b in _runs(mid):
        seg = sm[a:b]
        if b - a >= KAN_SLOW and np.nanstd(np.diff(seg)) < 0.08 and np.nanmean(seg) < 0.6 * F:
            slow[a:b] = True
    part = dict(速い動き=fast.sum() / N, 決めの静止=kime.sum() / N, 迷いの静止=(still & ~kime).sum() / N,
                ゆっくりした動き=slow.sum() / N, 中途半端=(mid & ~slow).sum() / N)
    raw = part['決めの静止'] - part['迷いの静止'] - part['中途半端']
    return float(raw), {k: round(float(x), 3) for k, x in part.items()}


def kankyu2(k, c, D, fast):
    """形の緩急（静と動のコントラスト）。
    動きの速さ = 両肩・肘・手首・腰・膝・足首（12 点）の画面の上の速さの平均を、足元の 1 画素の実際の長さで m/秒 に直したもの
    （8 点以上が前後のコマで写っているコマだけ。0.3 秒の中央値でならす）。
    速い動きの山（その人の最高の速さ（上位 5%）の 5 割以上で、前後 0.8 秒の中で一番速いコマ）ごとに、
    山の後 0.8 秒の間に一番遅くなった速さとの比をとり、コントラスト = log10(山の速さ / その後の一番遅い速さ) の平均。
    速く動いてからぴたりと止まるほど大きい（10 倍で 1）。
    3 次元の推定（VideoPose3D）は速い動きと止まりをならしてしまうため、止まりの判定には画面の上の動きを使う
    （比なので、手前と奥で写る大きさが違っても同じに測れる。手前÷奥 1.04）。
    素点 = コントラスト + KAN_FAST_W x 速く動く時の速さ（3 次元、m/秒）。
    2026.12.13 の形 22 試合: 同じ選手の別の試合での値のそろい方（ICC）0.55、旗の多い方が高い 73%
    （以前の「決めの静止 − 迷いの静止 − 中途半端」は ICC ほぼ 0）。
    戻り値: (素点, 内訳 dict) / 測れない時 (None, None)"""
    J = LIMBS
    if D is None or fast is None or not np.isfinite(D).any():
        return None, None
    with np.errstate(all='ignore'), warnings.catch_warnings():
        warnings.simplefilter('ignore')
        mpp = (CAM_HEIGHT - ANKLE_H) / _interp(np.asarray(D, float))
        ok = (c[1:, J] > KP_TH) & (c[:-1, J] > KP_TH)
        d = np.where(ok, np.linalg.norm(k[1:, J] - k[:-1, J], axis=2), np.nan)
        v = np.nanmean(d, 1) * FPS * mpp[1:]
        v[ok.sum(1) < len(J) * 2 // 3] = np.nan
        v = np.array([np.nanmedian(v[max(0, i - 1):i + 2]) for i in range(len(v))])
        g = np.isfinite(v)
        if g.sum() < 50:
            return None, None
        pk = float(np.nanpercentile(v, 95))
        W = KAN_WIN
        r = []
        for i in range(1, len(v) - 1):
            if not (g[i] and v[i] >= 0.5 * pk and v[i] == np.nanmax(v[max(0, i - W):i + W + 1])):
                continue
            a, b = v[i + 1:i + W + 1], v[max(0, i - W):i]
            if not (np.isfinite(a).any() and np.isfinite(b).any()):
                continue
            r.append(np.log10(v[i] / max(1e-3, np.nanmin(a))))
    if len(r) < 5:
        return None, None
    con = float(np.mean(r))
    return con + KAN_FAST_W * float(fast), dict(コントラスト=round(con, 3), 速い動きの山の数=len(r), 速く動く時の速さ=round(float(fast), 3))


def pts(key, v, half=False):
    """値 → 点（0〜100。half=True は上下動・腰の低さの 0〜50）"""
    if v is None:
        return None
    sg = -1 if key in LOWER_BETTER else 1
    x = TOP_PTS + SD_PTS * sg * (v - SCORE_REF[key]) / SCORE_SD[key]
    if x > PTS_KNEE:
        # PTS_KNEE 点より上は、100 点に近づくほど上がりにくくする（道場の 1 位を少し超えただけで 100 点にならないように。
        # PTS_KNEE で傾きが続き、100 点には届かない。ユーザーの指示 2026-12-19「100 点は良すぎ。せめて 95 点くらいに」）
        r = 100 - PTS_KNEE
        x = PTS_KNEE + r * (1 - np.exp(-(x - PTS_KNEE) / r))
    x = float(np.clip(x, 0, 100))
    return x / 2 if half else x


def rescore(m, kind):
    """生データから点数を付け直す（点数の基準を変えた時に、骨格の解析をやり直さずに済むように）"""
    r = m['生データ']
    kata = kind != 'kumite'
    rnd = lambda x: None if x is None else int(round(x))
    bp = pts('bob', r.get('上下動_体幹長比_%'), True)
    lp = pts('low', r.get('腰の高さ_脊柱長比'), True)
    m['体幹の垂直性'] = rnd(pts('tilt', r.get('体幹の傾き_中央値_度'))) if kata else None
    m['上下動の少なさ・腰の低さ'] = (rnd(min(100, bp + lp)) if lp is not None else rnd(min(100, 2 * bp))) if kata and bp is not None else None
    if r.get('緩急_素点') is not None or not r.get('速さの測り方', '').startswith('画面'):
        m['緩急度'] = rnd(pts('kan', r.get('緩急_素点'))) if kata else None    # 補正していない映像は、以前の式の点のまま
    m['突の速度'] = rnd(pts('punch', r.get('突の速度_m毎秒')))
    m['移動の速度'] = rnd(pts('move', r.get('移動の速度_m毎秒')))
    if not kata:
        m['技の引き度'] = rnd(pts('hiki', r.get('技の引き度_すばやく引いた技の割合')))
        m['技の連続性'] = rnd(pts('ren', r.get('技の連続性_連続した技の割合')))
        # 組手の移動の速度は、前・後ろを合わせた全体の速さ。下がるのは良くないので、下がり度（後ろへ動いた割合）を別の項目にする
        # （前への速さだけで点を付けると、大会の上位 5 人のうち 2 人しか合わず、全体の速さ＋下がり度は 4 人。ユーザーの選択 2026-12-19）
        if '移動の速度_全体_m毎秒' in r:
            m['移動の速度'] = rnd(pts('move', r.get('移動の速度_全体_m毎秒')))
        m['下がり度'] = rnd(pts('back', r.get('下がり度_後ろへ動いた割合')))
    else:
        m['方向転換の速さ'] = rnd(pts('turn', r.get('方向転換の速さ_度毎秒')))
    r['上下動の少なさ_50点満点'] = None if bp is None else round(bp, 1)
    r['腰の低さ_50点満点'] = None if lp is None else round(lp, 1)
    w = KUMITE_W if not kata else KATA_W
    m['平均点'] = total_of(m, kind)
    r['平均点_欠けた項目'] = [k_ for k_ in w if m.get(k_) is None]
    return m


def motion3d(b3, c):
    """各コマの動き（両肩・肘・手首・腰・膝・足首 12 点の 3 次元の速さの平均。m/秒）。
    12 点のうち 8 点以上が前後のコマで検出できたコマだけ"""
    idx = [_c2h()[j] for j in LIMBS]
    A = b3['A'][:, idx]
    d = np.linalg.norm(A[1:] - A[:-1], axis=2).mean(1) * FPS
    det = c[:, LIMBS] > KP_TH
    good = (det[1:] & det[:-1]).sum(1) >= 8
    return np.where(good, d, np.nan)


def punch_events3d(b3, c, prm=None, with_t=False):
    """突（3 次元）: 条件は punch_events と同じ（腕がほぼ伸びきる・肩→手首が水平から 30 度以内・
    肩から離れ・直前 0.2 秒で前へ）。長さは選手の体幹＋太もも＋すねの長さに対する割合で判定する（判定の条件だけ。
    速さは m/秒）。カメラの方へ向かう突も、斜めの突も見つかる"""
    q = dict(PUNCH, **(prm or {}))
    rel, A = b3['rel'] / b3['size_m'], b3['A']
    T = len(rel)
    m = _c2h()
    out = []
    for sh, el, wr in ((L_SH, L_EL, L_WR), (R_SH, R_EL, R_WR)):
        ok = (c[:, [sh, el, wr]] > KP_TH).all(1)
        S, E, W = rel[:, m[sh]], rel[:, m[el]], rel[:, m[wr]]
        reach = np.linalg.norm(W - S, axis=1)
        arm = np.linalg.norm(E - S, axis=1) + np.linalg.norm(W - E, axis=1)
        straight = reach / np.maximum(arm, 1e-6)
        d = W - S
        level = np.abs(d[:, 1]) <= np.tan(np.radians(q['level'])) * np.hypot(d[:, 0], d[:, 2])
        v = np.full(T, np.nan)
        v[1:] = np.where(ok[1:] & ok[:-1], np.linalg.norm(A[1:, m[wr]] - A[:-1, m[wr]], axis=1), np.nan) * FPS
        hit = ok & (straight >= q['straight']) & level & (reach >= q['reach'])
        last = -99
        for t in range(2, T):
            if not hit[t] or t - last <= 2:
                continue
            if not (ok[t - 2] and reach[t] - reach[t - 2] >= q['advance']):
                continue
            if t + 1 < T and hit[t + 1] and reach[t + 1] > reach[t]:
                continue
            sp = np.nanmax(v[t - 1:t + 1])
            if np.isfinite(sp):
                out.append((float(sp), t, wr) if with_t else float(sp))
                last = t
    return out


def punch_candidates(k, c, Hh, b3):
    """突の瞬間（10 コマ/秒のコマ番号と手首）。画面の上の条件（punch_events）か 3 次元の条件（punch_events3d）の
    どちらかで見つける（3 次元の推定は速い動きを少しならすので、横向きの突は画面の上の方が確実に見つかり、
    カメラの方へ向かう突は 3 次元でしか見つからない）。同じ腕で 0.2 秒以内に重なるものは 1 本とする"""
    ev = [(t, wr) for _, t, wr in punch_events(k, c, Hh, with_t=True)]
    ev += [(t, wr) for _, t, wr in punch_events3d(b3, c, PUNCH3, with_t=True)]
    ev.sort()
    out, last = [], {}
    for t, wr in ev:
        if t < 2 or t - last.get(wr, -99) <= 2:
            continue
        last[wr] = t
        out.append((t, wr))
    return out


TURN_ANG = 70.0          # 方向転換: 体（腰と肩の左右の向きの平均。3 次元の推定）の向きが 1 秒でこれ（度）以上変わった所
TURN_JUMP = 60.0         #   1 コマ（0.1 秒）でこれ以上向きが跳ぶ転換は使わない（推定の誤り）
TURN_MIN = 3             #   点を付けるのに必要な転換の数


def turn_speed(b3):
    """turn_events の速さの中央値と、転換の数（転換が TURN_MIN 回より少ない時は None）"""
    ev = turn_events(b3)
    if len(ev) < TURN_MIN:
        return None, len(ev)
    return float(np.median([e[2] for e in ev])), len(ev)


def turn_events(b3):
    """方向転換ごとの (回し始めのコマ, 回し終わりのコマ（1 割・9 割に達したコマ。小数）, 速さ 度/秒, 回した角度 度)。方向転換の速さ（度/秒）: 転換ごとに、回した角度の 1 割〜9 割にかかった時間での平均の速さ。その中央値と、転換の数。
    大会の形で、同じ選手の試合どうしのそろい方 ICC 0.44、大会の順位との順位相関 0.62（2026-12-19）"""
    if b3 is None:
        return []
    from . import lift3d as L3
    A = b3['rel']
    with np.errstate(all='ignore'):
        sv = A[:, L3.L_SH] - A[:, L3.R_SH]
        hv = A[:, L3.L_HIP] - A[:, L3.R_HIP]
        v = sv / np.linalg.norm(sv, axis=1, keepdims=True) + hv / np.linalg.norm(hv, axis=1, keepdims=True)
        ang = np.arctan2(v[:, 2], v[:, 0])
    ok = np.isfinite(ang)
    if ok.sum() < 20:
        return []
    ang = np.interp(np.arange(len(ang)), np.flatnonzero(ok), ang[ok])
    yaw = np.degrees(np.unwrap(ang))
    w = FPS
    ch = np.array([yaw[min(len(yaw) - 1, i + w)] - yaw[i] for i in range(len(yaw))])
    i, ev = 0, []
    while i < len(ch):
        if abs(ch[i]) < TURN_ANG:
            i += 1
            continue
        j = i
        while j < len(ch) and abs(ch[j]) >= TURN_ANG:
            j += 1
        seg = yaw[i:min(len(yaw), j + w)]
        tot = seg[-1] - seg[0]
        if len(seg) > 2 and np.abs(np.diff(seg)).max() <= TURN_JUMP and abs(tot) > 1:
            r = (seg - seg[0]) / tot
            # 1 割・9 割に達した時刻は、前後のコマの間を直線でつないで細かく求める（10 コマ/秒の 0.1 秒刻みのままでは、
            # 0.5 秒ほどで回る速い転換で 1 割近くずれる。2026-12-19）
            def cross(q):
                n_ = int(np.argmax(r >= q))
                if n_ == 0 or r[n_] <= r[n_ - 1]:
                    return float(n_)
                return n_ - 1 + float((q - r[n_ - 1]) / (r[n_] - r[n_ - 1]))
            f1, f2 = cross(0.1), cross(0.9)
            if f2 > f1:
                ev.append((i + f1, i + f2, 0.8 * abs(tot) / ((f2 - f1) / FPS), abs(float(tot))))
        i = j + w
    return ev


def punch_speeds_lo(b3, c, cands):
    """1 秒 10 コマのままの突の速さ（3 次元、m/秒）。1 秒 30 コマで測れない時の代わり（速い突ほど遅めに出る）"""
    m = _c2h()
    A = b3['A']
    out = []
    for t, wr in cands:
        w = m[wr]
        ok = (c[t - 2:t + 1, wr] > KP_TH).all()
        out.append(float(np.linalg.norm(A[t - 1:t + 1, w] - A[t - 2:t, w], axis=1).max() * FPS) if ok else np.nan)
    return out


def prepare(k, c, geo=None):
    """指標の計算の前に、3 次元の推定と突の瞬間を求める（1 秒 30 コマでの測り直しに使う）"""
    Hh = _local_height(k, c)
    b3 = body3d(k, c, Hh, geo)
    cands = punch_candidates(k, c, Hh, b3) if b3 is not None else []
    return dict(Hh=Hh, b3=b3, cands=cands)


def jumps(k, c, geo=None):
    """両足が床から離れているコマ（跳躍）。(T,) bool。前後 JUMP_PAD 秒も含める。
    床に立つ人では 見かけの大きさ L ÷ (足首の行 − 水平線の行) がほぼ一定なので、その中央値から「床に着いている時の足首の行」を求め、
    両方の足首がそれより L × JUMP_LIFT 以上上にあるコマ。水平線が分からない時（補正なし）は、前後 2 秒の足首の行の中央値を床とする（確かめていない）"""
    T = len(k)
    L = _local_height(k, c)
    oka = (c[:, [L_ANK, R_ANK]] > KP_TH).all(1) & np.isfinite(L)
    ya = k[:, [L_ANK, R_ANK], 1]
    m = np.zeros(T, bool)
    if oka.sum() < 20:
        return m
    with np.errstate(all='ignore'), warnings.catch_warnings():
        warnings.simplefilter('ignore')
        if geo is not None and geo.lens and geo.level:
            yh = geo.horizon()
            low = ya.max(1)                                    # 下の足首（床に着いている方）
            r0 = np.median(L[oka] / (low[oka] - yh))
            floor = yh + L / r0
        else:
            low = np.where(oka, ya.max(1), np.nan)
            r = 2 * FPS
            floor = np.array([np.nanmedian(low[max(0, i - r):i + r + 1]) for i in range(T)])
        lift = (floor[:, None] - ya) / L[:, None]              # 上が正
        hip = np.where((c[:, [L_HIP, R_HIP]] > KP_TH).all(1), k[:, [L_HIP, R_HIP], 1].mean(1), np.nan)
        r = 2 * FPS
        # 画面の上の腰の行の、前後 2 秒の中央値からの上がり（床からの高さ（見かけの大きさで割る）で比べる方法も試したが、
        # 踏み出しを跳躍と取り違えた。2026.1218 の手持ちの動画 C の 15 秒。小さな跳躍（同じ動画の 36.7 秒、足首 0.14〜0.23・腰 0.05）は見つけられない）
        hup = (np.array([np.nanmedian(hip[max(0, i - r):i + r + 1]) for i in range(T)]) - hip) / L
        m = oka & (lift > JUMP_LIFT).all(1) & (hup > JUMP_HIP)
    mn = max(1, int(round(JUMP_MIN * FPS)))
    i = 0
    while i < T:
        if m[i]:
            j = i
            while j < T and m[j]:
                j += 1
            if j - i < mn:
                m[i:j] = False
            i = j
        else:
            i += 1
    out = m.copy()
    for s_ in range(1, int(round(JUMP_PAD * FPS)) + 1):
        out[:-s_] |= m[s_:]
        out[s_:] |= m[:-s_]
    return out


def closed_stance(k, c, b3=None, pre=None, post=None):
    """両足をそろえ（八字立ちくらいまで）、膝を伸ばして立っているコマ（閉足立ち・結び立ち・気をつけ・礼など）。(T,) bool。
    前 CLOSED_PRE 秒・後 CLOSED_POST 秒も含める。膝の角度は画面の上の点で、両足の間は 3 次元の推定（無ければ画面の上）で測る"""
    pre = CLOSED_PRE if pre is None else pre
    post = CLOSED_POST if post is None else post
    nrm = lambda v: np.linalg.norm(v, axis=-1)
    with np.errstate(all='ignore'):
        ang = lambda h, kn, f: np.degrees(np.arccos(np.clip(((k[:, h] - k[:, kn]) * (k[:, f] - k[:, kn])).sum(-1)
                                                            / nrm(k[:, h] - k[:, kn]) / nrm(k[:, f] - k[:, kn]), -1, 1)))
        straight = (ang(R_HIP, R_KNEE, R_ANK) > CLOSED_KNEE) & (ang(L_HIP, L_KNEE, L_ANK) > CLOSED_KNEE)
        if b3 is not None:
            from . import lift3d as L3
            A = b3['A']
            leg = np.nanmedian((nrm(A[:, L3.R_HIP] - A[:, L3.R_KNEE]) + nrm(A[:, L3.R_KNEE] - A[:, L3.R_FOOT])
                                + nrm(A[:, L3.L_HIP] - A[:, L3.L_KNEE]) + nrm(A[:, L3.L_KNEE] - A[:, L3.L_FOOT])) / 2)
            d = nrm(A[:, L3.R_FOOT] - A[:, L3.L_FOOT]) / leg
        else:                                  # 3 次元の推定が無い時: 画面の上の足首の間 ÷ 脚の長さ（確かめていない）
            leg = (nrm(k[:, R_HIP] - k[:, R_KNEE]) + nrm(k[:, R_KNEE] - k[:, R_ANK]) + nrm(k[:, L_HIP] - k[:, L_KNEE]) + nrm(k[:, L_KNEE] - k[:, L_ANK])) / 2
            d = nrm(k[:, R_ANK] - k[:, L_ANK]) / leg
        m = straight & (d < CLOSED_FEET)
        up = m & (c[:, [L_HIP, R_HIP, L_KNEE, R_KNEE, L_ANK, R_ANK]] > KP_TH).all(1)   # 膝を伸ばし、足を肩幅以内にして立っている（動いていても）
        # 体全体が止まっている（手・上半身も）。方向を変える時に一瞬足が交差したり、そろったりするのは外さない（ユーザーの指示 2026-12-18）。
        # 12 点（肩・肘・手首・腰・膝・足首）のうち速い方から 1 割の点の速さ（その時の体幹の長さ/秒）の、前後 0.2 秒の中央値
        Lt = _local_torso(k, c)
        okj = c[:, LIMBS] > KP_TH
        v = nrm(np.diff(k[:, LIMBS], axis=0)) * FPS / Lt[1:, None]
        v = np.where(okj[1:] & okj[:-1], v, np.nan)
        fast = np.full(len(k), np.nan)
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            fast[1:] = np.nanpercentile(v, 90, axis=1)
            sm = np.array([np.nanmedian(fast[max(0, i - 2):i + 3]) for i in range(len(k))])
        m &= sm < STILL_TH
    m &= (c[:, [L_HIP, R_HIP, L_KNEE, R_KNEE, L_ANK, R_ANK]] > KP_TH).all(1)
    mn = int(round(CLOSED_MIN * FPS))
    i = 0
    while i < len(m):                                      # 短い区間は捨てる
        if m[i]:
            j = i
            while j < len(m) and m[j]:
                j += 1
            if j - i < mn:
                m[i:j] = False
            i = j
        else:
            i += 1
    out = m.copy()
    # 演武の前と後: 最初に止まって構えた区間（用意）の終わりまで、最後に止まって構えた区間（直れ）の始めから後ろは、
    # 礼・手を下ろすなど動いていても、まだ（もう）演武ではないので、すべて外す（ユーザーの指示 2026-12-18）
    T = len(m)
    idx = np.flatnonzero(m)
    if len(idx):
        lim = int(round(EDGE_MAX * T))
        if idx[0] < lim:
            j = idx[0]
            while j < T and m[j]:
                j += 1
            out[:j] = True
        if idx[-1] >= T - lim:
            i = idx[-1]
            while i > 0 and m[i - 1]:
                i -= 1
            out[i:] = True
    # 区間の始めから立っている間と、最後に立ってから区間の終わりまで（直れ・礼で手や上体が動いていても）。0.3 秒以内の乱れは続きとみなす
    gap = EDGE_GAP
    def run_from(seq):
        n, miss = 0, 0
        for x in seq:
            if x:
                n += miss + 1; miss = 0
            else:
                miss += 1
                if miss > gap:
                    break
        return n
    nh = run_from(up)
    if nh >= FPS:
        out[:nh] = True
    nt = run_from(up[::-1])
    if nt >= FPS:
        out[T - nt:] = True
    for s_ in range(1, int(round(pre * FPS)) + 1):        # 前: そろえる直前
        out[:-s_] |= m[s_:]
    for s_ in range(1, int(round(post * FPS)) + 1):       # 後: そろえた後
        out[s_:] |= m[:-s_]
    return out


def metrics_of(k, c, geo=None, pre=None, punch=None, kind='kata'):
    """1 人分の指標。k:(T,17,2) 補正後の画素, c:(T,17), geo: 補正（床の上の位置・m で測るため）。
    pre: prepare() の結果（無ければここで求める）。kind: 'kata'/'kumite'（今は点数の基準に使わない）。punch: 突の瞬間（pre['cands']）ごとの 1 秒 30 コマで測った速さ（m/秒）"""
    ref_ = SCORE_REF
    ok = (c[:, [L_SH, R_SH, L_HIP, R_HIP]] > KP_TH).all(1)
    if ok.sum() < 20:
        return None
    sh = k[:, [L_SH, R_SH]].mean(1)
    hp = k[:, [L_HIP, R_HIP]].mean(1)
    sh[~ok] = np.nan
    hp[~ok] = np.nan
    # 体幹の傾き（度）
    tilt = np.degrees(np.arctan2(np.abs(sh[:, 0] - hp[:, 0]), hp[:, 1] - sh[:, 1]))
    tilt_mean = float(np.nanmean(tilt))
    tilt_med = float(np.nanmedian(tilt))     # 点数は中央値で（回る・蹴る瞬間の大きな傾きに引っぱられない。平均より ICC 0.29→0.60）
    pre = pre or prepare(k, c, geo)
    # 閉足立ち（両足をそろえて立つ）のコマは、腰が必ず高くなるので、上下動・腰の低さから外す（形だけ）
    closed = closed_stance(k, c, pre['b3']) if kind != 'kumite' else np.zeros(len(k), bool)
    if (ok & ~closed).sum() < 20:
        closed = np.zeros(len(k), bool)
    # 跳躍（両足が床から離れた時間）も、上下動・腰の低さから外す（形で決まっている跳躍。形の名前は使わず、映像から見つける）
    jump = jumps(k, c, geo)
    if (ok & ~closed & ~jump).sum() >= 20:
        closed = closed | jump
    else:
        jump = np.zeros(len(k), bool)
    # 上下動: 腰の高さから 1 秒の移動平均を引いた速い揺れの大きさ（その時々の体幹長比 %）
    y = hp[:, 1].copy()
    y[closed] = np.nan                     # 閉足立ちの間は前後から線でつなぐ（移動平均に入れない）
    y = _interp(y)
    hpass = y - _movavg(y, FPS + 1)
    hpass[~ok | closed] = np.nan
    Lt = _local_torso(k, c)
    with np.errstate(all='ignore'):
        bob = float(np.sqrt(np.nanmean((hpass / Lt) ** 2)) * 100)
    # 腰の低さ: 腰の中点から両足首の中点までの高さ ÷ 脊柱（体幹）の長さ の中央値（低いほど良い。普通に立つと約 1.7）
    okl = ok & ~closed & (c[:, [L_ANK, R_ANK]] > KP_TH).all(1)
    with np.errstate(all='ignore'), warnings.catch_warnings():
        warnings.simplefilter('ignore')
        lr = (k[:, [L_ANK, R_ANK], 1].mean(1) - k[:, [L_HIP, R_HIP], 1].mean(1)) / Lt
        low = float(np.nanpercentile(lr[okl], LOW_Q)) if okl.sum() >= 20 else None   # 深く構えた時の低さ（中央値より ICC 0.53→0.70）
    b3 = pre['b3']
    # 緩急: 動きの速さの上位 20% と下位 30% の対比。3 次元の速さ（m/秒）。
    # 補正していない映像（m で測れない）では、画面の上の速さ（その時々の体幹長/秒）で以前の式
    if b3 is not None:
        v = motion3d(b3, c)
        ref, roff = KAN_FAST_REF, RATIO3_OFF
    else:
        v = _motion(k, c, local=True) * FPS
        ref, roff = SPEED_REF, 0.5
    v = v[np.isfinite(v)]
    if len(v) < 20:
        return None
    v = np.sort(v)
    fast = float(v[int(len(v) * 0.8):].mean())
    slow = float(v[:max(1, int(len(v) * 0.3))].mean())
    ratio = fast / max(slow, 1e-3)
    kan_raw = kan_part = None
    if kind == 'kumite':
        kan_sc = None                      # 組手は緩急度を測らない（勝ち負けと合う測り方が見つからなかった。2026-12-16）
    elif b3 is not None:
        kan_raw, kan_part = kankyu2(k, c, b3['D'], fast)
        kan_sc = None
    else:                                  # 補正していない映像: 以前の式（0〜100 点）
        kan_sc = 70 * np.clip(np.log10(ratio) - roff, 0, 1) + 30 * min(1.0, fast / ref)
    # 突: 1 秒 30 コマで測った速さ（無ければ 1 秒 10 コマの 3 次元の速さ）の、速い PUNCH_TOP 本の平均（m/秒）。
    # カメラの方（奥行きの向き）へ出た突は、画面の上で腕が短く写り、速さの推定が不確か（補正しても遅めに出やすい）。
    # そこで、腕がほぼ横に伸びた突（向きの補正の倍率 ≤ PUNCH_SIDE_MAX）が PUNCH_MIN 本以上あれば、それだけで測る
    punch_how = None
    pairs = []                             # [(速さ m/秒, 向きの補正の倍率)]
    if b3 is not None and (pre['cands'] or punch):
        if punch is not None:
            pairs = [tuple(x[:2]) if isinstance(x, tuple) else (x, 1.0) for x in punch]
            punch_how = '1秒30コマ'
        else:
            pairs = [(x, 1.0) for x in punch_speeds_lo(b3, c, pre['cands'])]
            punch_how = '1秒10コマ（3次元）'
        pairs = [(float(v), float(f)) for v, f in pairs if np.isfinite(v)]
    side = sorted([v for v, f in pairs if f <= PUNCH_SIDE_MAX], reverse=True)
    ev = side if len(side) >= PUNCH_MIN else sorted([v for v, _ in pairs], reverse=True)
    punch_side = len(side) >= PUNCH_MIN
    # 突が PUNCH_MIN 本より少ない時は点を付けない（1〜2 本ではたまたまの値に左右されるため。「—」）
    p_speed = float(np.mean(ev[:PUNCH_TOP])) if len(ev) >= PUNCH_MIN else None
    move, n_move = move_speed(k, c, pre['Hh'], geo, kind)
    size_m = b3['size_m'] if b3 is not None else None
    sc = {k_: None for k_ in ('体幹の垂直性', '上下動の少なさ・腰の低さ', '緩急度', '突の速度', '移動の速度')}
    turn_v, turn_n = turn_speed(pre['b3']) if kind != 'kumite' else (None, 0)
    if kind != 'kumite' and b3 is None and kan_sc is not None:   # 補正していない映像: 以前の式の緩急度（0〜100 点）
        sc['緩急度'] = int(round(np.clip(kan_sc, 0, 100)))
    m = {
        **sc,
        '平均点': None,
        '生データ': {
            '平均点_欠けた項目': [k for k, v in sc.items() if v is None and k in (KUMITE_W if kind == 'kumite' else KATA_W)],
            '体幹の平均傾き_度': round(tilt_mean, 2),
            '体幹の傾き_中央値_度': round(tilt_med, 2),
            '上下動_体幹長比_%': round(bob, 2),
            '腰の高さ_脊柱長比': None if low is None else round(low, 3),
            '閉足立ち_除いた秒': round(float((closed & ~jump).sum()) / FPS, 1),
            '跳躍_除いた秒': round(float(jump.sum()) / FPS, 1),
            '上下動の少なさ_50点満点': None,
            '腰の低さ_50点満点': None,
            '速さの測り方': '3次元（床の上の移動＋関節の3次元推定）m/秒' if b3 is not None else '画面の上（体幹長/秒）',
            '速く動く時の速さ': round(fast, 3),
            '止まっている時の速さ': round(slow, 3),
            '速さの比_速い時対止まる時': round(float(ratio), 2),
            '緩急_素点': None if kan_raw is None else round(kan_raw, 4),
            '緩急_内訳': kan_part,
            '突の速度_m毎秒': None if p_speed is None else round(p_speed, 2),
            '突の速度_最速の1本_m毎秒': round(ev[0], 2) if ev else None,
            '突の数': len(pairs),
            '横向きの突の数': sum(1 for _, f in pairs if f <= PUNCH_SIDE_MAX),
            '突の速度_使った突': None if p_speed is None else ('横向きの突だけ' if punch_side else '全部の突（横向きの突が少ないため）'),
            '突_1本ごと_m毎秒と向きの補正': [[round(v, 2), round(f, 2)] for v, f in pairs],
            '突の測り方': punch_how,
            '移動の速度_m毎秒': None if move is None else round(move, 2),
            '移動の測り方': '動き始めから1秒の最高の速さ（速い方から5回の平均。止まるまで1.5秒を超える走り込みは除く）' if kind == 'kumite' else '速い方から2割の平均',
            '移動の動き始めの数': n_move,
            '方向転換の速さ_度毎秒': None if kind == 'kumite' or turn_v is None else round(turn_v, 1),
            '方向転換の数': None if kind == 'kumite' else turn_n,
            '体幹と脚の長さ_m': None if size_m is None else round(size_m, 3),
            '推定身長_m': None if size_m is None else round(size_m / 0.78, 2),
            '解析フレーム数': int(ok.sum()),
        },
    }
    return rescore(m, kind)


def _box_at(k, c, f):
    """フレーム f 付近の人物の枠（ソース画素 x0,y0,x1,y1）。前後に探す"""
    T = len(k)
    for d in range(0, T):
        for g in (f - d, f + d):
            if 0 <= g < T:
                m = c[g] > KP_TH
                if m.sum() >= 6:
                    p = k[g][m]
                    return [float(p[:, 0].min()), float(p[:, 1].min()),
                            float(p[:, 0].max()), float(p[:, 1].max())]
    return None


DECLARE_VERSION = 1


def _arm_up(kp, sc):
    """手首が肩より上（形の旗）"""
    if sc[[L_SH, R_SH, L_HIP, R_HIP]].min() < KP_TH:
        return False
    sh = (kp[L_SH, 1] + kp[R_SH, 1]) / 2
    tor = (kp[L_HIP, 1] + kp[R_HIP, 1]) / 2 - sh
    return tor > 0 and any(sc[w] > KP_TH and kp[w, 1] < kp[s, 1] - 0.25 * tor
                           for w, s in ((9, L_SH), (10, R_SH)))


def _referee_arm(kp, sc, glove):
    """グローブを着けていない人（主審）が腕を横へ伸ばして肩の高さ以上に上げている"""
    if sc[[L_SH, R_SH, L_HIP, R_HIP]].min() < KP_TH or glove.max() >= 0.05:
        return False
    shx = (kp[L_SH, 0] + kp[R_SH, 0]) / 2
    sh = (kp[L_SH, 1] + kp[R_SH, 1]) / 2
    tor = (kp[L_HIP, 1] + kp[R_HIP, 1]) / 2 - sh
    return tor > 0 and any(sc[w] > KP_TH and abs(kp[w, 0] - shx) > 0.8 * tor
                           and kp[w, 1] < kp[s, 1] + 0.15 * tor for w, s in ((9, L_SH), (10, R_SH)))


def declare_flags(item, s, e, info, cache_dir, cancel=lambda: False):
    """s〜e 秒の各フレームで勝ちの宣言の動作があるか (up[bool], fps)。キャッシュする"""
    kumite = item.kind == 'kumite'
    fps = 10 if kumite else 5
    crop = (2.0, item.cx, 0.5) if kumite else (1.0, 0.5, 0.5)   # 組手は主審のまわりを拡大
    key = [DECLARE_VERSION, os.path.basename(item.src), round(s, 2), round(e, 2), item.kind, list(crop)]
    h = hashlib.md5(json.dumps(key).encode()).hexdigest()[:12]
    path = os.path.join(cache_dir, f'decl_{os.path.splitext(os.path.basename(item.src))[0]}_{s:.1f}_{h}.npz')
    if os.path.exists(path):
        up = np.load(path)['up']
    else:
        m = model()
        flags = []
        for fr in read_frames(item.src, s, e, crop, info, fps=fps):
            if cancel():
                return None
            k, c = m(fr)
            k = np.asarray(k, np.float32).reshape(-1, 17, 2)
            c = np.asarray(c, np.float32).reshape(-1, 17)
            if kumite:
                g = glove_colors(fr, k, c)
                flags.append(any(_referee_arm(k[i], c[i], g[i]) for i in range(len(k))))
            else:
                flags.append(any(_arm_up(k[i], c[i]) for i in range(len(k))))
        up = np.array(flags, bool)
        np.savez_compressed(path, up=up)
    return up, fps


def declare_clusters(up, fps, kumite):
    """宣言の動作のまとまり [(開始 i, 終了 i)]（短すぎるものは除く）"""
    need = 3 if kumite else 4
    out, i = [], 0
    while i < len(up):
        if up[i]:
            j = i
            while j + 1 < len(up) and up[j + 1]:
                j += 1
            if j - i + 1 >= need:
                out.append((i, j))
            i = j + 1
        else:
            i += 1
    return out


def declare_time(item, info, cache_dir, until=None, cancel=lambda: False):
    """勝ちの宣言の直後の時刻（ソース秒）。見つからなければ None。
    試合の終わり 20 秒前から 8 秒後まで（次の試合の手前まで）を骨格検出し、
      組手: 主審が勝った側へ腕を上げる動作
      形  : 旗が上がる（判定）動作
    の最後のまとまりの、最後のフレーム（腕・旗がまだ上がっている）を返す"""
    s = max(item.start, item.end - 20.0)
    e = min(item.end + 8.0, info['duration'] - 0.1)
    if until is not None:
        e = min(e, until)
    if e - s < 1:
        return None
    s = max(item.start, item.end - 20.0)
    e = min(item.end + 8.0, info['duration'] - 0.1)
    if until is not None:
        e = min(e, until)
    if e - s < 1:
        return None
    r = declare_flags(item, s, e, info, cache_dir, cancel)
    if r is None:
        return None
    up, fps = r
    cl = declare_clusters(up, fps, item.kind == 'kumite')
    return s + cl[-1][1] / fps if cl else None


FLAG_LEAD = 1.5      # 形: 旗が上がり始めるこの秒数前に、拡大からワイド（判定の画面）に戻す


def kata_judge_start(item, info, cache_dir, cancel=lambda: False):
    """形の判定（ワイドの画面）を始める時刻（ソース秒）。旗が上がり始める FLAG_LEAD 秒前。
    映像の種類から 1 秒刻みで推定した判定開始（item.mid）は、旗が上がった後になっていることがある
    （2026.12.13 の大会で、最初の試合は旗が 60.2 秒に上がるのに 62 秒、7 試合目は 479.6 秒に上がるのに 487 秒で、
    旗が上がる所が拡大のままだった）。
    item.mid の 10 秒前から試合の終わり 8 秒後までの、最後の旗のまとまりを判定とみなす（演武中に腕を上げる動きは
    その前にあるので、最後のまとまりを使う）。見つからなければ None"""
    if item.kind != 'kata':
        return None
    s = max(item.start, item.end - 20.0)
    e = min(item.end + 8.0, info['duration'] - 0.1)
    if e - s < 1:
        return None
    r = declare_flags(item, s, e, info, cache_dir, cancel)
    if r is None:
        return None
    up, fps = r
    cl = [c for c in declare_clusters(up, fps, False) if s + c[0] / fps >= item.mid - 10.0]
    if not cl:
        return None
    return max(item.start + 1.0, s + cl[-1][0] / fps - FLAG_LEAD)


def standing_count(src, s, e, info, cache_dir, cancel=lambda: False):
    """区間の各秒に、立っている人（全身が映っていて、足首が腰より十分下）の数。中央値を返す"""
    r = _scene_stats(src, s, e, info, cache_dir, cancel)
    return None if r is None else r[0]


def _scene_stats(src, s, e, info, cache_dir, cancel=lambda: False):
    """(立っている人の数の中央値, グローブをはめた人が映っているコマの割合)。1 秒に 1 コマ"""
    key = [3, os.path.basename(src), round(s, 2), round(e, 2)]
    h = hashlib.md5(json.dumps(key).encode()).hexdigest()[:12]
    path = os.path.join(cache_dir, f'scene_{os.path.splitext(os.path.basename(src))[0]}_{s:.1f}_{h}.npz')
    if os.path.exists(path):
        d = np.load(path)
        cnt, glv = d['cnt'], d['glv']
    else:
        m = model()
        cnt, glv = [], []
        for fr in read_frames(src, s, e, (1.0, 0.5, 0.5), info, fps=1):
            if cancel():
                return None
            k, c = m(fr)
            k = np.asarray(k, np.float32).reshape(-1, 17, 2)
            c = np.asarray(c, np.float32).reshape(-1, 17)
            g = glove_colors(fr, k, c)
            glv.append(int((g.max(1) > 0.12).sum()) if len(g) else 0)   # グローブ（赤・青どちらでも）をはめた人の数
            n = 0
            for kp, sc in zip(k, c):
                if (sc[[L_SH, R_SH, L_HIP, R_HIP, 15, 16]] < KP_TH).any():
                    continue
                torso = np.linalg.norm(kp[[L_SH, R_SH]].mean(0) - kp[[L_HIP, R_HIP]].mean(0))
                if kp[[15, 16], 1].mean() - kp[[L_HIP, R_HIP], 1].mean() < 1.3 * torso:
                    continue                      # 座っている
                if kp[:, 1].max() - kp[:, 1].min() < 0.12 * AH:
                    continue                      # 遠くの小さい人
                n += 1
            cnt.append(n)
        cnt, glv = np.array(cnt, np.int16), np.array(glv, np.int16)
        np.savez_compressed(path, cnt=cnt, glv=glv)
    if not len(cnt):
        return 0.0, 0.0
    return float(np.median(cnt)), float((glv >= 1).mean())


def looks_like_match(item, info, cache_dir, until=None, cancel=lambda: False):
    """検出した区間が本当に試合かを骨格で確かめる: (試合らしいか, 理由)。
    試合: 最後に勝ちの宣言（組手は主審の腕・形は旗）があり、立っている人が 2〜4 人（選手 2 人＋主審）。
    練習（大勢が立って動く）・整列や正座（宣言がない）は試合ではない"""
    d = declare_time(item, info, cache_dir, until, cancel)
    r = _scene_stats(item.src, item.start, item.end, info, cache_dir, cancel)
    if r is None:
        return True, '中止'
    n, glv = r
    ok = d is not None and 1.5 <= n <= 4.5
    why = f'宣言 {"あり" if d is not None else "なし"}・立っている人 {n:.0f} 人'
    if item.kind == 'kumite':                 # 組手の選手はグローブをはめている（練習ではいない。両者同じ色の時もある）
        ok = ok and glv >= 0.3
        why += f'・グローブ {glv * 100:.0f}%'
    return ok, why


CAM_VERSION = 1                    # 検出のやり方を変えたら上げる（検出し直す）
CAM_ALGO = 9                       # 拡大の決め方を変えたら上げる（検出はそのまま）
CAM_FPS = 5


def cam_range(item):
    """選手を追って拡大する区間（形: 演武、組手: 試合全体）"""
    return (item.start, item.mid) if item.kind == 'kata' else (item.start, item.end)


def _standing(kp, sc, min_h=0.0):
    """立っている人か（肩・腰・足首が見えていて、足首が腰より体幹長の 1.3 倍以上下。座っている人を除く）"""
    if (sc[[L_SH, R_SH, L_HIP, R_HIP, 15, 16]] < KP_TH).any():
        return False
    torso = np.linalg.norm(kp[[L_SH, R_SH]].mean(0) - kp[[L_HIP, R_HIP]].mean(0))
    if kp[[15, 16], 1].mean() - kp[[L_HIP, R_HIP], 1].mean() < 1.3 * torso:
        return False
    ok = sc > KP_TH
    return kp[ok, 1].max() - kp[ok, 1].min() >= min_h


def _person_box(k, c):
    ok = c > KP_TH
    if ok.sum() < 5:
        return None
    p = k[ok]
    return np.array([p[:, 0].min(), p[:, 1].min(), p[:, 0].max(), p[:, 1].max()], np.float32)


def _fill_tracks(det, tracks):
    """選んだ選手の追跡が途切れたフレーム（入場直後・重なり・画面の端など）を、
    前後のフレームから位置をたどって、いちばん近い人物で埋める。
    追跡が始まる前・終わった後も同じようにたどる（途切れた所を補間でごまかさない）"""
    T, P = det['kp'].shape[:2]
    def cand_box(f, i):
        kp, sc = det['kp'][f, i], det['sc'][f, i]
        b = _person_box(kp, sc)
        if b is None:
            return None
        # 足首まで見えていて座っている人（旗の審判・観客）は候補にしない
        if (sc[[L_HIP, R_HIP, 15, 16]] >= KP_TH).all() and not _standing(kp, sc):
            return None
        return b
    boxes = [[cand_box(f, i) for i in range(P)] for f in range(T)]
    own = [dict(zip(tr[0].tolist(), tr[1].tolist())) for tr in tracks]

    def nearest(f, ref, taken):
        best, bi = None, None
        cx, cy, h = (ref[0] + ref[2]) / 2, (ref[1] + ref[3]) / 2, max(ref[3] - ref[1], 1)
        for i, b in enumerate(boxes[f]):
            if b is None or i in taken:
                continue
            d = np.hypot((b[0] + b[2]) / 2 - cx, (b[1] + b[3]) / 2 - cy) / h
            hs = (b[3] - b[1]) / h                   # 大きさが極端に違う人（遠くの観客など）は除く
            if d < 0.6 and 0.6 < hs < 1.6 and (best is None or d < best):
                best, bi = d, i
        return bi

    for _ in range(2):                               # 前向き → 後ろ向き
        for order in (range(T), range(T - 1, -1, -1)):
            refs = [None] * len(own)
            for f in order:
                for j, o in enumerate(own):
                    if f in o:
                        refs[j] = boxes[f][o[f]]
                        continue
                    if refs[j] is None:
                        continue
                    taken = {oo[f] for jj, oo in enumerate(own) if jj != j and f in oo}
                    i = nearest(f, refs[j], taken)
                    if i is not None:
                        o[f] = i
                        refs[j] = boxes[f][i]
    out = []
    for o in own:
        fs = np.array(sorted(o), int)
        out.append((fs, np.array([o[f] for f in fs], int)))
    return out


def _cam_det(item, info, cache_dir, cancel=lambda: False):
    """拡大用の骨格検出（画面全体, CAM_FPS）。元の映像（補正前）の画素で返す。戻り値 (det, key) または None"""
    s, e = cam_range(item)
    if e - s < 2:
        return None
    W, H = info['width'], info['height']
    key = [CAM_VERSION, os.path.basename(item.src), round(s, 2), round(e, 2), item.kind]
    h = hashlib.md5(json.dumps(key).encode()).hexdigest()[:12]
    path = os.path.join(cache_dir, f'cam_{os.path.splitext(os.path.basename(item.src))[0]}_{s:.1f}_{h}.npz')
    if os.path.exists(path):
        d = np.load(path)
        det = dict(t=d['t'], kp=d['kp'], sc=d['sc'], col=d['col'])
    else:
        m = model()
        kps, scs, cols = [], [], []
        for fr in read_frames(item.src, s, e, (1.0, 0.5, 0.5), info, fps=CAM_FPS):
            if cancel():
                return None
            k, c = m(fr)
            k = np.asarray(k, np.float32).reshape(-1, 17, 2)
            c = np.asarray(c, np.float32).reshape(-1, 17)
            cols.append(glove_colors(fr, k, c))
            k[..., 0] *= W / AW
            k[..., 1] *= H / AH
            kps.append(k)
            scs.append(c)
        T = len(kps)
        P = max([len(k) for k in kps] + [1])
        KP = np.full((T, P, 17, 2), np.nan, np.float32)
        SC = np.zeros((T, P, 17), np.float32)
        CO = np.zeros((T, P, 2), np.float32)
        for i, (k, c, co) in enumerate(zip(kps, scs, cols)):
            KP[i, :len(k)] = k
            SC[i, :len(c)] = c
            CO[i, :len(co)] = co
        det = dict(t=s + np.arange(T) / CAM_FPS, kp=KP, sc=SC, col=CO)
        np.savez_compressed(path, **det)
    return det, key


def _player_series(item, det, info):
    """選手 2 人（と組手でグローブをはめて立っている人）の骨格 [(フレーム, kp, sc)]。元の映像の画素"""
    T = len(det['t'])
    if T < 5:
        return None
    players = pick_players(det, T, use_gloves=item.kind == 'kumite')
    if not players:
        return None
    tracks = _fill_tracks(det, [tr for tr, _ in players])
    series = []
    for tr in tracks:
        k, c = _series(det, tr)
        series += [(f, k[f], c[f]) for f in range(T)]
    if item.kind == 'kumite':
        # 組手: 追跡とは別に、グローブをはめて立っている人（＝選手）はどのフレームでも必ず入れる
        # （追跡が別の人に乗り移っても選手が外れないように）
        H = info['height']
        for f in range(T):
            for i in range(det['kp'].shape[1]):
                kp, sc = det['kp'][f, i], det['sc'][f, i]
                if det['col'][f, i].max() < 0.12 or not _standing(kp, sc, 0.15 * H):
                    continue
                series.append((f, kp, sc))
    return series


def _series_box(series, T, geo=None):
    """各フレームの 2 人を囲む枠（頭の上・足の下に少し余白）。geo を渡すと補正後の画素で"""
    box = np.full((T, 4), np.nan)
    for f, kf, cf in series:
        if geo is not None:
            kf = geo.kp(kf)
        ok = (cf > KP_TH) & np.isfinite(kf).all(-1)
        if ok.sum() < 5:
            continue
        p = kf[ok]
        x0, y0, x1, y1 = p[:, 0].min(), p[:, 1].min(), p[:, 0].max(), p[:, 1].max()
        hh = y1 - y0
        b = [x0 - 0.25 * hh, y0 - 0.18 * hh, x1 + 0.25 * hh, y1 + 0.08 * hh]
        box[f] = b if np.isnan(box[f, 0]) else [min(box[f, 0], b[0]), min(box[f, 1], b[1]),
                                                 max(box[f, 2], b[2]), max(box[f, 3], b[3])]
    good = ~np.isnan(box[:, 0])
    if good.sum() < max(5, 0.3 * T):
        return None
    for j in range(4):                    # 見失ったフレームは前後から補う
        box[:, j] = np.interp(np.arange(T), np.flatnonzero(good), box[good, j])
    return box


def player_boxes(item, info, cache_dir, cancel=lambda: False, geo=None):
    """画面全体で選手 2 人を骨格検出して追い、フレームごとの 2 人を囲む枠（余白つき）を返す。
    検出は元の映像で行い（キャッシュ）、枠は補正後の画素（geo）で作る。
    戻り値 (t, box[T,4]（補正後）, key, box_src[T,4]（元の映像）) または None"""
    r = _cam_det(item, info, cache_dir, cancel)
    if r is None:
        return None
    det, key = r
    T = len(det['t'])
    series = _player_series(item, det, info)
    if not series:
        return None
    box_src = _series_box(series, T)
    if box_src is None:
        return None
    box = _series_box(series, T, geo) if geo is not None and geo.active() else box_src
    if box is None:
        return None
    return det['t'], box, key, box_src


def home_box(boxes):
    """スタート位置: 同じ素材・種目の全試合で、選手 2 人がいる範囲の中央値（試合は毎回ほぼ同じ場所で始まり、そこで行う）"""
    if not boxes:
        return None
    b = np.vstack(boxes)
    return np.median(b, 0)


def camera_path(item, info, cache_dir, zmax, cancel=lambda: False, home=None, geo=None):
    """選手 2 人がいつも画面に収まる拡大の動き（仮想カメラ）を作る。
    拡大率は 2 人の離れ具合に合わせてなめらかに変え（上限 zmax、どのフレームでも 2 人が収まる値）、
    中心は 2 人の位置をなめらかに追う。home（スタート位置の範囲）を渡すと、そこがいつも画面に入るようにする
    （スタート位置から大きく離れた所を映さない）。
    戻り値 dict(zoom=最大倍率, fps, keys=[[t, cx, cy, zoom], ...]（ソース秒・0〜1）, ana) または None"""
    r0 = player_boxes(item, info, cache_dir, cancel, geo)
    if r0 is None:
        return None
    t, box, key, box0 = r0                         # box: 補正後（拡大の枠）, box0: 元の映像（骨格解析の範囲）
    W, H = info['width'], info['height']
    T = len(t)
    if home is not None:
        box = np.stack([np.minimum(box[:, 0], home[0]), np.minimum(box[:, 1], home[1]),
                        np.maximum(box[:, 2], home[2]), np.maximum(box[:, 3], home[3])], 1)
    # 拡大率: 2 人がいちばん広がった時にも収まる値（1 フレームだけの誤検出は平均でならす）
    # 拡大率: フレームごとに 2 人が収まる最大の倍率 → 先回りして引く（前後 1 秒の最小）→ なめらかに
    zt = np.clip(np.minimum(W / (box[:, 2] - box[:, 0]), H / (box[:, 3] - box[:, 1])), 1.0, zmax)
    r = CAM_FPS                                    # 1 秒
    zmin = np.array([zt[max(0, i - r):i + r + 1].min() for i in range(T)])
    z = np.minimum(_movavg(zmin, 2 * r + 1), zt)  # なめらかにしても、収まらない倍率にはしない
    cw, ch = W / z, H / z
    # 中心: 2 人の中心をなめらかに追い、はみ出す時だけ寄せる（最後は必ず収まるように寄せる）
    cx = _movavg((box[:, 0] + box[:, 2]) / 2, 9)
    cy = _movavg((box[:, 1] + box[:, 3]) / 2, 9)

    def fit(cx, cy):
        lo, hi = box[:, 2] - cw / 2, box[:, 0] + cw / 2
        cx = np.where(lo <= hi, np.clip(cx, lo, hi), (lo + hi) / 2)
        lo, hi = box[:, 3] - ch / 2, box[:, 1] + ch / 2
        cy = np.where(lo <= hi, np.clip(cy, lo, hi), (lo + hi) / 2)
        return np.clip(cx, cw / 2, W - cw / 2), np.clip(cy, ch / 2, H - ch / 2)

    for _ in range(3):
        cx, cy = fit(cx, cy)
        cx, cy = _movavg(cx, 3), _movavg(cy, 3)
    cx, cy = fit(cx, cy)
    keys = [[round(float(t), 3), round(float(x / W), 4), round(float(y / H), 4), round(float(zz), 3)]
            for t, x, y, zz in zip(t, cx, cy, z)]
    zoom = float(z.max())
    # 骨格解析（動作指標）用: 試合中に選手 2 人が動いた全範囲を含む固定の範囲（さらに余白 10%）
    ux0, uy0 = box0[:, 0].min(), box0[:, 1].min()
    ux1, uy1 = box0[:, 2].max(), box0[:, 3].max()
    za = float(np.clip(min(W / ((ux1 - ux0) * 1.1), H / ((uy1 - uy0) * 1.1)), 1.0, 2.0))
    ana = [round(za, 3), round(float((ux0 + ux1) / 2 / W), 4), round(float((uy0 + uy1) / 2 / H), 4)]
    return dict(zoom=round(zoom, 3), fps=CAM_FPS, keys=keys, ana=ana, key=key + [round(zmax, 3)])


def det_key(item, geo_active=False):
    return [VERSION, os.path.basename(item.src), round(item.start, 2), round(item.mid, 2),
            round(item.end, 2), item.kind, list(analysis_crop(item, geo_active))]


def item_key(item, sig=None):
    k = det_key(item, sig is not None) + [SCORE_VERSION]
    if item.kind == 'kumite':
        k += ['app', APP_VERSION]       # 見た目で取り違えを直す（2026-12-19〜）
    return k + [sig] if sig is not None else k


SAME_PERSON_TOL = 0.12     # 試合の始めの推定身長からこの割合以上ずれた区間は、別の人に乗り移ったとみなす


def _same_person(k, c, geo, win=21):
    """追跡が途中で別の人（相手・審判など）に乗り移った区間を除く（そのコマの信頼度を 0 にする）。
    コマごとの推定身長（床の位置から求めた実際の大きさ）の前後 2 秒の中央値が、試合の始め（追跡の最初の 3 割）の
    その人の推定身長から SAME_PERSON_TOL 以上ずれたコマを、別の人とみなす"""
    yh = geo.horizon()
    ok = (c[:, [L_ANK, R_ANK]] > KP_TH).all(1)
    ay = np.where(ok, k[:, [L_ANK, R_ANK], 1].mean(1), np.nan)
    with np.errstate(all='ignore'), warnings.catch_warnings():
        warnings.simplefilter('ignore')
        hm = _local_height(k, c) / (ay - yh)          # 推定身長に比例する値（カメラの高さなどの定数を除く）
        hm[~(ay - yh > 5)] = np.nan
        idx = np.where(np.isfinite(hm))[0]
        if len(idx) < 30:
            return c
        h = win // 2
        med = np.array([np.nanmedian(hm[max(0, i - h):i + h + 1]) for i in range(len(hm))])
        ref = np.nanmedian(hm[idx[:max(10, int(len(idx) * 0.3))]])
        off = np.abs(med / ref - 1) > SAME_PERSON_TOL
    if not off.any():
        return c
    c = c.copy()
    c[off] = 0
    return c


def frame_trace(k, c, geo, Hh):
    """動画に重ねて表示する、コマごとの値（1 秒 10 コマ）。tilt: 体幹の傾き（度）、low: 腰の高さ（腰〜足首 ÷ 脊柱の長さ。倍）、
    move: 腰の床の上の速さ（m/秒。補正していない映像では None）、low_m: 腰の高さ（m。表示用。補正していない映像では None）"""
    ok = (c[:, [L_SH, R_SH, L_HIP, R_HIP]] > KP_TH).all(1)
    with np.errstate(all='ignore'), warnings.catch_warnings():
        warnings.simplefilter('ignore')
        sh, hp = k[:, [L_SH, R_SH]].mean(1), k[:, [L_HIP, R_HIP]].mean(1)
        tilt = np.where(ok, np.degrees(np.arctan2(np.abs(sh[:, 0] - hp[:, 0]), hp[:, 1] - sh[:, 1])), np.nan)
        Lt = _local_torso(k, c)
        okl = ok & (c[:, [L_ANK, R_ANK]] > KP_TH).all(1)
        low = np.where(okl, (k[:, [L_ANK, R_ANK], 1].mean(1) - hp[:, 1]) / Lt, np.nan)
    move = None
    ft = floor_track(k, c, Hh, geo) if geo is not None else None
    if ft is not None:
        X, Z = _movavg(ft['X'], 3), _movavg(ft['Z'], 3)
        with np.errstate(all='ignore'):
            v = np.r_[np.nan, np.hypot(np.diff(X), np.diff(Z)) * FPS]
        v[~ft['ok']] = np.nan
        v[v > MOVE_MAX] = np.nan
        move = v
    # 表示用の腰の高さ（m）: 腰〜足首の高さ（画素）÷ 見かけの体の長さ（体幹＋太もも＋すね）× その選手の実際の体の長さ（床の位置から求めた m）。
    # 点数は今までどおり脊柱の長さに対する倍率（low）で付ける
    low_m = None
    if ft is not None and ft.get('size_m'):
        with np.errstate(all='ignore'):
            low_m = np.where(okl, (k[:, [L_ANK, R_ANK], 1].mean(1) - hp[:, 1]) / Hh * ft['size_m'], np.nan)
    return dict(tilt=tilt, low=low, low_m=low_m, move=move)


def measure_players(item, info, det, players, n_eval, g, cache_dir, cancel=lambda: False, log=print, traces=None):
    """選んだ選手（players: [(追跡, グローブの色)]）の指標を計算する。g: 補正（geometry.Geo。補正しない時は None）。
    戻り値 (series [(k, c, glove)], 各選手の指標 m)。中止した時は None。
    traces: リストを渡すと、選手ごとに動画に重ねて表示する値（frame_trace と、元の画面の骨格 k0、見つけた突・技）を入れる。
    analyze_item（動画編集ツール）と clip.py（Colab の解析ツール）で共通"""
    series, pres, raw0 = [], [], []
    for tr, glove in players:
        k, c = _series(det, tr)
        raw0.append(k.copy())
        if g is not None:
            k = g.kp(k)
            c = np.where(np.isfinite(k).all(-1), c, 0)     # 補正後の画面に写らない点は使わない
        if g is not None:
            c = _same_person(k, c, g)
        series.append((k, c, glove))
        pres.append(prepare(k[:n_eval], c[:n_eval], g))
    # 突の場面だけ、元の動画を 1 秒 30 コマで読んで速さを測り直す（2 人分まとめて読む）
    speeds = [None] * len(series)
    meas = [i for i, p in enumerate(pres) if p['b3'] is not None and p['cands']]
    if meas:
        from . import punch_hifps
        try:
            r = punch_hifps.measure(item.src, info, g, [
                dict(t=det['t'][:n_eval], k=series[i][0][:n_eval], c=series[i][1][:n_eval], events=pres[i]['cands'],
                     D=pres[i]['b3']['D'], A=pres[i]['b3']['A'], size=pres[i]['b3']['size_m'], c2h=_c2h(), Hh=pres[i]['Hh']) for i in meas],
                cache_dir, CAM_HEIGHT - ANKLE_H, cancel)
        except Exception as e:
            log(f'  突の 1 秒 30 コマでの測り直しに失敗しました（1 秒 10 コマの値を使います）: {e}')
            r = None
        if r is None and cancel():
            return None
        if r is not None:
            for i, sp in zip(meas, r):
                speeds[i] = sp
    # 同じコマ（0.05 秒以内）で左右両方の手首に突の候補がある時は、1 本の突として数える（2 本とも測れていれば速さの平均）。
    # 映像で確かめると、ほとんどは片手の 1 本の突に、骨格検出が左右の手首を同じ手の上に付けていたため（2026.12.13 の形で 11 か所中 8 か所）。
    # 無効にすると本当の突まで消え、そのままだと 1 本を 2 本と数える（ユーザーの指示で 1 本に。2026-12-16）。
    # 0.1 秒以上離れた「右の突 → 左の突」の連続技は、それぞれ数える
    both = [0] * len(pres)
    for qi, pre in enumerate(pres):
        cs, sp = pre['cands'], speeds[qi]
        if sp is None:
            continue
        sp = list(sp)
        for e, (i, wr) in enumerate(cs):
            for e2 in range(e + 1, len(cs)):
                i2, w2 = cs[e2]
                if w2 == wr or abs(i2 - i) > TWIN_GAP * FPS + 1e-9:
                    continue
                xs = [x for x in (sp[e], sp[e2]) if isinstance(x, tuple) and np.isfinite(x[0])]
                sp[e] = (float(np.mean([x[0] for x in xs])), float(np.mean([x[1] for x in xs]))) if xs else np.nan
                sp[e2] = np.nan
                both[qi] += 1
        speeds[qi] = sp
    # 組手: 試合の全体を 1 秒 30 コマで検出し直し、技の引き度・技の連続性を測る（kumite_tech.py）
    tech = z30 = None
    from . import kumite_tech
    if item.kind == 'kumite' and len(series) == 2:
        try:
            z30 = kumite_tech.detect30(item, info, g, [(s_[0][:n_eval], s_[1][:n_eval]) for s_ in series],
                                       det['t'][:n_eval], cache_dir, cancel, log)
            tech = kumite_tech.features(z30) if z30 is not None else None
        except Exception as e:
            log(f'  組手の技の検出に失敗しました（技の引き度・技の連続性は「—」）: {e}')
            tech = None
        if tech is None and cancel():
            return None
    # 組手の突: 1 秒 10 コマの候補を 30 コマで測った突に、1 秒 30 コマの検出で見つけた技のうちの突を加える
    # （組手では相手と重なって 10 コマの候補が見つかりにくい。突の速度が測れる選手 43% → 80%、速い方が勝った試合 85%。2026-12-16）
    if item.kind == 'kumite' and tech is not None and z30 is not None:
        for qi, pre in enumerate(pres):
            if pre['b3'] is None:
                continue
            try:
                extra = kumite_tech.punch_speeds(z30, qi, pre['b3'], FPS, CAM_HEIGHT - ANKLE_H)
            except Exception as e:
                log(f'  組手の突の 30 コマでの検出に失敗しました: {e}')
                continue
            have = [i / FPS for (i, _), x in zip(pre['cands'], speeds[qi] or []) if isinstance(x, tuple) and np.isfinite(x[0])]
            add = [(v, f, t, e) for v, f, t, e in extra if all(abs(t - h) > 0.2 for h in have)]
            if add:
                speeds[qi] = list(speeds[qi] or []) + add
    ms = []
    for qi, ((k, c, glove), pre, sp) in enumerate(zip(series, pres, speeds)):
        m = metrics_of(k[:n_eval], c[:n_eval], g, pre=pre, punch=sp, kind=item.kind)
        if m is not None and item.kind != 'kumite':
            m['生データ']['突_左右同時を1本にした数'] = both[qi]
        if item.kind == 'kumite' and m is not None:
            f = tech[qi] if tech else None
            raw = m['生データ']
            raw['技の数'] = f['n'] if f else None
            raw['突_左右同時を1本にした数'] = both[qi]
            raw['技の数_1分あたり'] = round(f['per_min'], 2) if f else None
            raw['技の引き度_すばやく引いた技の割合'] = None if not f or f['ret_fast'] is None else round(f['ret_fast'], 3)
            raw['技の連続性_連続した技の割合'] = None if not f or f['cont'] is None else round(f['cont'], 3)
            raw['技_1本ごと_秒と種類と引くまでの秒'] = f['times'] if f else None
            # 前後の動き（相手の方向）。移動の速度の点は前への速さで付ける
            kd = None
            if len(series) == 2 and g is not None:
                o = series[1 - qi]
                try:
                    kd = kumite_dirs((k[:n_eval], c[:n_eval], pres[qi]['Hh']), (o[0][:n_eval], o[1][:n_eval], pres[1 - qi]['Hh']), g)
                except Exception as e:
                    log(f'  組手の前後の動きの計算に失敗しました: {e}')
            raw['移動の速度_全体_m毎秒'] = raw.get('移動の速度_m毎秒')
            raw['移動の速度_前_m毎秒'] = None if not kd or kd['fwd'] is None else round(kd['fwd'], 2)
            raw['移動の速度_後_m毎秒'] = None if not kd or kd['back'] is None else round(kd['back'], 2)
            raw['移動の動き始めの数_前と後'] = None if not kd else [kd['n_fwd'], kd['n_back']]
            raw['下がり度_後ろへ動いた割合'] = None if not kd or kd['ratio'] is None else round(kd['ratio'], 3)
            raw['移動の測り方'] = ('前後を合わせた動き。動き始めから1秒の最高の速さ（速い方から5回の平均。止まるまで1.5秒を超える走り込みは除く）。'
                               '前・後ろの速さは相手の方向の成分、下がり度は相手の方向の動きのうち後ろへ動いた割合')
            rescore(m, 'kumite')
        if traces is not None:
            tw = frame_trace(k[:n_eval], c[:n_eval], g, pre['Hh'])
            if item.kind == 'kumite':
                tw['move'] = kd['v'] if kd else None
            tt = det['t'][:n_eval]
            ev = []                                   # 見つけた突: (秒, 手首の点, 速さ m/秒)
            for (i, wr), x in zip(pre['cands'], sp or []):
                if isinstance(x, tuple) and np.isfinite(x[0]) and i < len(tt):
                    ev.append((float(tt[i]), int(wr), float(x[0])))
            if item.kind == 'kumite' and sp is not None:
                for x in sp[len(pre['cands']):]:      # 1 秒 30 コマで見つけた技の突（試合の始めからの秒）
                    if isinstance(x, tuple) and len(x) >= 4 and np.isfinite(x[0]):
                        ev.append((float(x[2]) + float(getattr(item, 'start', 0.0)), int(x[3]), float(x[0])))
            tw.update(t=np.asarray(tt, np.float64), k0=raw0[qi][:n_eval], c=c[:n_eval], punch=ev, tech=[],
                      kind=item.kind)
            if item.kind != 'kumite':                 # 方向転換: (回し始めの秒, 回し終わりの秒, 速さ 度/秒)
                try:
                    fi = np.arange(len(tt))
                    tw['turn'] = [(float(np.interp(a, fi, tt)), float(np.interp(b, fi, tt)), float(v), float(g_))
                                  for a, b, v, g_ in turn_events(pre['b3'])]
                except Exception:
                    tw['turn'] = []
            if item.kind != 'kumite':                 # 腰の上下動・低さの集計から外したコマ（metrics_of と同じ条件）
                kk_, cc_ = k[:n_eval], c[:n_eval]
                cl = closed_stance(kk_, cc_, pre['b3'])
                ju = jumps(kk_, cc_, g)
                tw['excl'] = np.where(ju, 2, np.where(cl, 1, 0)).astype(np.int8)    # 1 = 両足をそろえた, 2 = 跳躍
            if item.kind == 'kumite' and tech:
                f = tech[qi]
                tl = [(float(a) + float(getattr(item, 'start', 0.0)), str(b), float(r_)) for a, b, r_ in (f['times'] if f else [])]
                for n_, (a, b, r_) in enumerate(tl):     # 連続の何本目か（前の技から kumite_tech.GAP 秒以内なら続き）
                    run = 1
                    for m_ in range(n_ - 1, -1, -1):
                        if tl[m_ + 1][0] - tl[m_][0] <= kumite_tech.GAP:
                            run += 1
                        else:
                            break
                    tw['tech'].append((a, b, r_, run))
            traces.append(tw)
        ms.append(m)
    return series, ms


def analyze_item(item, red_side, info, cache_dir, cancel=lambda: False, log=print, until=None, geo=None):
    """1 試合を解析して item.metrics を設定。
    骨格の検出は元の映像で行い（キャッシュ）、指標・位置は補正後の座標（geo）で計算する"""
    ga = geo is not None and geo.active()
    crop = analysis_crop(item, ga)
    key = item_key(item, geo.sig() if ga else None)
    h = hashlib.md5(json.dumps(det_key(item, ga)).encode()).hexdigest()[:12]
    path = os.path.join(cache_dir, f'{os.path.splitext(os.path.basename(item.src))[0]}_{item.start:.1f}_{h}.npz')
    det = detect_range(item.src, item.start, item.end, crop, info, path, cancel)
    if det is None:
        return False
    T = len(det['t'])
    n_eval = T if item.kind != 'kata' else max(1, min(T, int(round((item.mid - item.start) * FPS))))
    players = pick_players(det, n_eval, use_gloves=item.kind == 'kumite')
    if item.kind == 'kumite' and len(players) == 2:
        # 組み合って重なった後の取り違えを、見た目（頭と胴の色）で直す
        try:
            A = appearance(item, info, det, crop, path[:-4] + f'_app{APP_VERSION}.npz', cancel)
            players, _ = fix_identity(det, players, A, log)
        except Exception as e:
            log(f'  見た目での取り違えの確かめに失敗しました（位置だけで追います）: {e}')
    res = {'key': key, 'players': []}
    # 試合後の数値表示の背景にする「勝ちの宣言の直後」の時刻と、その時の選手の位置
    ct = declare_time(item, info, cache_dir, until, cancel)
    if ct is None:
        log(f'  勝ちの宣言を見つけられませんでした。試合の最後のフレームを使います'
            f'（{os.path.basename(item.src)} {item.start:.0f}秒）')
        ct = max(item.start, item.end - 0.2)
    fc = int(np.clip(np.searchsorted(det['t'], ct), 0, max(0, T - 1)))
    g = geo if ga else None
    traces = []
    r = measure_players(item, info, det, players, n_eval, g, cache_dir, cancel, log, traces=traces)
    if r is None:
        return False
    series, ms = r
    for n_, ((k, c, glove), m) in enumerate(zip(series, ms)):
        x = float(np.nanmedian(np.nanmean(k[:n_eval, [L_SH, R_SH, L_HIP, R_HIP], 0], 1)))
        box = _box_at(k, c, fc)
        res['players'].append(dict(x=x, metrics=m, box=box, glove=[float(glove[0]), float(glove[1])], trace_i=n_))
    # 動画に重ねて表示する値（解析結果の動画用）。補正後の座標の骨格 k も入れる
    try:
        for tw, (k, c, _) in zip(traces, series):
            tw['k'] = k[:n_eval]
        import pickle
        with open(trace_path(cache_dir, item, key), 'wb') as fh:
            pickle.dump(dict(traces=traces, start=item.start), fh)
    except Exception as e:
        log(f'  表示用の値を保存できませんでした: {e}')
    # 試合の始めの立ち位置: 2 人とも写っている最初の 3 秒の横の位置（組手の赤・青はこれで決める）
    if len(series) == 2:
        xs = [np.nanmean(np.where(c[:n_eval, [L_SH, R_SH, L_HIP, R_HIP]] > KP_TH, k[:n_eval, [L_SH, R_SH, L_HIP, R_HIP], 0], np.nan), 1)
              for k, c, _ in series]
        idx = np.where(np.isfinite(xs[0]) & np.isfinite(xs[1]))[0][:3 * FPS]
        if len(idx):
            for pl_, x_ in zip(res['players'], xs):
                pl_['x0'] = float(np.median(x_[idx]))
    _assign(res, item, red_side)
    pl = res['players']
    if len(pl) == 2:
        pass
    elif len(pl) == 1:
        res['red'] = pl[0] if not item.swap else None
        res['blue'] = None if not item.swap else pl[0]
        log(f'  選手を 1 人しか検出できませんでした（{os.path.basename(item.src)} {item.start:.0f}秒）')
    else:
        log(f'  選手を検出できませんでした（{os.path.basename(item.src)} {item.start:.0f}秒）')
    res['card_t'] = float(ct)
    item.metrics = res
    return True


def trace_path(cache_dir, item, key=None):
    """動画に重ねて表示する値（measure_players の traces）の保存先"""
    key = key if key is not None else (item.metrics or {}).get('key')
    h = hashlib.md5(json.dumps(key).encode()).hexdigest()[:12]
    return os.path.join(cache_dir, f'trace_{os.path.splitext(os.path.basename(item.src))[0]}_{item.start:.1f}_{h}.pkl')


def load_traces(cache_dir, item):
    """保存した表示用の値（無ければ None）。dict(red=trace, blue=trace)"""
    import pickle
    m = item.metrics or {}
    p = trace_path(cache_dir, item)
    if not os.path.exists(p):
        return None
    try:
        with open(p, 'rb') as fh:
            tr = pickle.load(fh)['traces']
    except Exception:
        return None
    out = {}
    for side in ('red', 'blue'):
        q = m.get(side)
        if q and q.get('trace_i') is not None and q['trace_i'] < len(tr):
            out[side] = tr[q['trace_i']]
    return out or None


def _assign(m, item, red_side):
    """赤・青を左右の設定（形: 赤=右, 組手: 赤=左）で決める。最後に「入れ替え」を反映。
    形は試合中に左右が入れ替わらないので、試合全体の立ち位置で決める。組手は動き回って左右が入れ替わるので、
    試合の始め（2 人とも写っている最初の 3 秒）の立ち位置で決める。
    グローブの色は使わない（選手が自分のグローブを使い、赤・青の印にならないため。2026.12.13 の大会で
    28 試合中 10 試合の赤・青を取り違えていた）"""
    pl = m.get('players', [])
    if len(pl) != 2:
        return
    pos = 'x0' if item.kind == 'kumite' and all('x0' in p for p in pl) else 'x'
    left, right = sorted(pl, key=lambda p: p[pos])
    red, blue = (right, left) if red_side == 'right' else (left, right)
    m['by'] = 'start' if pos == 'x0' else 'side'
    if item.swap:
        red, blue = blue, red
    m['red'], m['blue'] = red, blue


def geo_sig(project, item):
    """この試合の素材の補正の見分け用の値（補正しない時は None）"""
    if project is None:
        return None
    a = project.geo_entry(item.src).get('auto') or {}
    g = project.geo_for(item.src, a.get('W', 3840), a.get('H', 2160))
    return g.sig()


def needs_analysis(item, project=None):
    return item.kind in ('kata', 'kumite') and (
        not item.metrics or item.metrics.get('key') != item_key(item, geo_sig(project, item)))


def refresh_sides(project):
    """赤青の入れ替え・左右設定の変更を、再解析せずに反映。
    赤・青は players のどちらかと同じものだが、保存して読み直すと別々の写しになる。赤・青の方を直した（点の付け直しなど）時に
    古い players で上書きしないよう、先に赤・青を players に戻す（同じ trace_i の人）。点は今の基準・重みで付け直す（2026-12-19）"""
    for it in project.items:
        m = it.metrics
        if it.kind not in ('kata', 'kumite') or not m or len(m.get('players', [])) != 2:
            continue
        pl = m['players']
        for sd in ('red', 'blue'):
            q = m.get(sd)
            if q and q.get('trace_i') is not None:
                for i, p_ in enumerate(pl):
                    if p_.get('trace_i') == q.get('trace_i'):
                        pl[i] = q
        for p_ in pl:
            if p_.get('metrics'):
                rescore(p_['metrics'], it.kind)
        _assign(m, it, project.kata_red_side if it.kind == 'kata' else project.kumite_red_side)


def cam_key(project, item):
    s, e = cam_range(item)
    z = project.kata_zoom if item.kind == 'kata' else project.kumite_zoom
    k = [CAM_VERSION, CAM_ALGO, os.path.basename(item.src), round(s, 2), round(e, 2), item.kind, round(z, 3)]
    sig = geo_sig(project, item)
    return k + [sig] if sig is not None else k


def geo_of(project, src, info):
    return project.geo_for(src, info['width'], info['height'])


GEO_POINTS_VERSION = 3


def level_text(a):
    """自動で求めた向きの説明（ログ・画面用）"""
    by = a.get('by')
    if by is None:
        return '柱などの縦の線も選手の脊柱線も足りず、傾きは直しません'
    t = f'上下の向き {a["pitch"]:+.1f} 度・回転 {a["roll"]:+.2f} 度'
    bal = '・'.join(f'{k}{v * 100:.0f}%' for k, v in zip('左中右', a.get('balance') or [0, 0, 0]))
    if by == 'lines':
        t += f'（柱など縦の線 {a["n_lines"]} 本が画面にバランスよくある［{bal}］ので線だけで決定'
    elif by == 'lines+spines':
        t += f'（柱など縦の線 {a["n_lines"]} 本が画面に偏っている［{bal}］ので、選手の脊柱線 {a["n_spines"]} コマも合わせて決定'
    else:
        t += f'（柱など縦の線が少ないので、選手の脊柱線 {a["n_spines"]} コマで決定'
    if a.get('lines_before') is not None:
        t += f'。縦の線 ±1 度以内 {a["lines_before"] * 100:.0f}% → {a["lines_after"] * 100:.0f}%'
    if a.get('spines_before') is not None:
        t += f'。脊柱線 ±2 度以内 {a["spines_before"] * 100:.0f}% → {a["spines_after"] * 100:.0f}%'
    return t + '）'


def ensure_geometry(project, log=print, cancel=lambda: False, infos=None):
    """歪曲補正・水平補正の値を、動画ファイルごとに（まだなら・試合の区間が変わったら）求める。
    向き: 試合中のコマ（10 コマ）から柱・扉の枠など建物の縦の線を拾い、それが最も多く垂直になる向き。
    写す範囲: 選手の骨格（拡大用の検出と同じもの）が収まる範囲"""
    from . import geometry as G
    if not (project.lens_correct or project.level_correct):
        return True
    infos = {} if infos is None else infos
    by_src = {}
    for it in project.items:
        if it.kind in ('kata', 'kumite') and it.src:
            by_src.setdefault(it.src, []).append(it)
    for src, items in by_src.items():
        name = os.path.basename(src)
        ent = project.geo.setdefault(name, {})
        key = [G.GEO_VERSION, GEO_POINTS_VERSION, CAM_VERSION,
               sorted([it.kind, round(cam_range(it)[0], 1), round(cam_range(it)[1], 1)] for it in items)]
        cdir = os.path.join(project.folder or os.path.dirname(src), '_karate_analysis', 'pose')
        os.makedirs(cdir, exist_ok=True)
        pts_path = os.path.join(cdir, f'geo_{os.path.splitext(name)[0]}.npz')
        a = ent.get('auto') or {}
        if a.get('key') != key or not os.path.exists(pts_path):
            if src not in infos:
                infos[src] = probe(src)
            info = infos[src]
            W, H = info['width'], info['height']
            log(f'補正の値を求めます: {name}（{len(items)} 試合の選手の骨格から）')
            model(log)
            hips, shs, allp = [], [], []
            for n, it in enumerate(items):
                if cancel():
                    return False
                r = _cam_det(it, info, cdir, cancel)
                if r is None:
                    continue
                series = _player_series(it, r[0], info)
                for f, kp, sc in series or []:
                    ok = sc > KP_TH
                    if ok.sum() >= 5:
                        allp.append(kp[ok])
                    if _standing(kp, sc):
                        hips.append(kp[[L_HIP, R_HIP]].mean(0))
                        shs.append(kp[[L_SH, R_SH]].mean(0))
            if len(hips) < 30:
                log(f'  {name}: 立っている選手を十分に見つけられないため、傾きは直しません')
                hips, shs = np.zeros((0, 2)), np.zeros((0, 2))
            hips, shs = np.array(hips, np.float64).reshape(-1, 2), np.array(shs, np.float64).reshape(-1, 2)
            allp = np.concatenate(allp) if allp else np.zeros((0, 2))
            # 建物の縦の線（試合中のコマを 10 枚。歪みだけ直した画像で直線を拾う）
            g0 = G.Geo(W, H, True, False, fo=G.lens_f(W) * 0.8)
            sw, sh_ = W // 2 // 2 * 2, H // 2 // 2 * 2
            tops, bots, lns = [], [], []
            for k in np.linspace(0, len(items) - 1, min(10, len(items))):
                if cancel():
                    return False
                it = items[int(round(k))]
                t = min(it.start + 2.0, (it.start + it.end) / 2)
                raw = subprocess.run(['ffmpeg', '-v', 'error', '-ss', f'{t:.2f}', '-i', src, '-frames:v', '1',
                                      '-vf', g0.vf() + f'scale={sw}:{sh_},format=gray', '-f', 'rawvideo', '-'],
                                     capture_output=True, creationflags=CREATE_NO_WINDOW).stdout
                if len(raw) != sw * sh_:
                    continue
                a_, b_, l_ = G.find_vertical_lines(np.frombuffer(raw, np.uint8).reshape(sh_, sw), g0, W / sw)
                tops.append(a_); bots.append(b_); lns.append(l_)
            top = np.concatenate(tops) if tops else np.zeros((0, 2))
            bot = np.concatenate(bots) if bots else np.zeros((0, 2))
            lns = np.concatenate(lns) if lns else np.zeros(0)
            np.savez_compressed(pts_path, hips=hips, shs=shs, pts=allp.astype(np.float32), W=W, H=H,
                                top=top, bot=bot, ln=lns)
            lv = G.estimate_level_auto(top, bot, lns, hips, shs, W, H)
            ent['auto'] = dict(key=key, W=W, H=H, roll_fisheye=lv['roll'], **lv)   # 魚眼のまま回す時もカメラの回転は同じ
            ent.pop('view', None)
            log(f'  {name}: ' + level_text(lv))
        update_view(project, src)
    return True


def update_view(project, src):
    """歪曲補正の写す範囲（選手が収まる範囲）を、今の向きに合わせて求め直す（値が同じなら何もしない）"""
    from . import geometry as G
    name = os.path.basename(src)
    ent = project.geo.get(name) or {}
    a = ent.get('auto')
    if not a or not project.lens_correct:
        return
    ang = project.geo_angles(src) if project.level_correct else (0.0, 0.0)
    want = [round(ang[0], 3), round(ang[1], 3)]
    v = ent.get('view')
    if v and v.get('angles') == want:
        return
    cdir = os.path.join(project.folder or os.path.dirname(src), '_karate_analysis', 'pose')
    pts_path = os.path.join(cdir, f'geo_{os.path.splitext(name)[0]}.npz')
    W, H = a['W'], a['H']
    if os.path.exists(pts_path) and len(np.load(pts_path)['pts']) >= 100:
        fo, dx, dy, inside = G.fit_view(np.load(pts_path)['pts'], W, H, ang[0], ang[1])
    else:
        fo, dx, dy, inside = G.lens_f(W), 0, 0, None
    ent['view'] = dict(angles=want, fo=round(fo, 1), dx=int(dx), dy=int(dy), players_inside=inside)


def home_of(project, item, cache_dir, infos, cancel=lambda: False):
    """同じ素材・種目の全試合から求めたスタート位置（キャッシュ）"""
    g = (item.src, item.kind)
    homes = project.__dict__.setdefault('_homes', {})
    if g not in homes:
        bx = []
        for it in project.items:
            if (it.src, it.kind) == g and it.follow:
                infos.setdefault(it.src, probe(it.src))
                r = player_boxes(it, infos[it.src], cache_dir, cancel, geo_of(project, it.src, infos[it.src]))
                if r is not None:
                    bx.append(r[1])
        homes[g] = home_box(bx)
    return homes[g]


def update_camera(project, item, info, cache_dir, cancel=lambda: False, log=print, infos=None):
    """選手を追う拡大（item.cam）を作る。区間が変わった時だけ作り直す"""
    if item.kind not in ('kata', 'kumite') or (item.cam and item.cam.get('key') == cam_key(project, item)):
        return
    z = project.kata_zoom if item.kind == 'kata' else project.kumite_zoom
    home = home_of(project, item, cache_dir, infos if infos is not None else {item.src: info}, cancel)
    cam = camera_path(item, info, cache_dir, z, cancel, home, geo_of(project, item.src, info))
    if cam is None:
        log(f'  選手を追えませんでした。固定の拡大を使います（{os.path.basename(item.src)} {item.start:.0f}秒）')
        item.cam = {'key': cam_key(project, item)}
    else:
        cam['key'] = cam_key(project, item)
        item.cam = cam


def update_cameras(project, progress=None, log=print, cancel=lambda: False):
    """選手を追う拡大を、まだ作っていない（区間が変わった）試合について作る"""
    project.__dict__.pop('_homes', None)            # スタート位置は毎回、今の試合の並びから求め直す
    infos = {}
    if not ensure_geometry(project, log, cancel, infos):
        return False
    items = [it for it in project.items if it.kind in ('kata', 'kumite') and it.follow
             and (not it.cam or it.cam.get('key') != cam_key(project, it))]
    if not items:
        return True
    cdir = os.path.join(project.folder or os.path.dirname(items[0].src), '_karate_analysis', 'pose')
    os.makedirs(cdir, exist_ok=True)
    log(f'選手を追う拡大: {len(items)} 試合')
    model(log)
    for n, it in enumerate(items):
        if cancel():
            return False
        if it.src not in infos:
            infos[it.src] = probe(it.src)
        update_camera(project, it, infos[it.src], cdir, cancel, log, infos)
        c = it.cam or {}
        log(f'  {n + 1}/{len(items)} {"形" if it.kind == "kata" else "組手"} {os.path.basename(it.src)} '
            f'{it.start:.0f}秒: ' + (f'拡大 {c["zoom"]:.2f} 倍' if c.get('keys') else '固定の拡大'))
        if progress:
            progress((n + 1) / len(items))
    return True


def analyze_project(project, progress=None, log=print, cancel=lambda: False, force=False):
    infos = {}
    if not ensure_geometry(project, log, cancel, infos):
        return False
    items = [it for it in project.items if it.kind in ('kata', 'kumite') and (force or needs_analysis(it, project))]
    if not items:
        refresh_sides(project)
        return True
    cdir = os.path.join(project.folder or os.path.dirname(items[0].src), '_karate_analysis', 'pose')
    os.makedirs(cdir, exist_ok=True)
    log(f'骨格解析: {len(items)} 試合')
    model(log)
    total = sum(it.end - it.start for it in items) or 1
    done = 0.0
    for n, it in enumerate(items):
        if cancel():
            return False
        if it.src not in infos:
            infos[it.src] = probe(it.src)
        side = project.kata_red_side if it.kind == 'kata' else project.kumite_red_side
        nxt = [j.start for j in project.items
               if j.kind in ('kata', 'kumite', 'clip') and j.src == it.src and j.start > it.start]
        analyze_item(it, side, infos[it.src], cdir, cancel, log, until=(min(nxt) - 1.0) if nxt else None,
                     geo=geo_of(project, it.src, infos[it.src]))
        done += it.end - it.start
        if progress:
            progress(done / total)
        r, b = it.metrics.get('red'), it.metrics.get('blue')
        fmt = lambda p: '-' if not p or not p.get('metrics') else \
            '/'.join(str(p['metrics'].get(k)) for k in (('突の速度', '移動の速度', '技の引き度', '技の連続性', '平均点') if it.kind == 'kumite' else
                                                       ('体幹の垂直性', '上下動の少なさ・腰の低さ', '緩急度', '突の速度', '移動の速度', '平均点')))
        log(f'  {n + 1}/{len(items)} {"形" if it.kind == "kata" else "組手"} '
            f'{os.path.basename(it.src)} {it.start:.0f}秒: 赤 {fmt(r)}  青 {fmt(b)}')
    return True
