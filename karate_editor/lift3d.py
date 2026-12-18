"""2 次元の骨格（COCO 17 点）の時系列から、3 次元の姿勢を推定する（VideoPose3D）

1 台のカメラの映像では、カメラに近づく・遠ざかる方向や斜めの動きが画面の上で短く写る。
関節の 3 次元の位置を推定して、どの向きの動きも実際の長さで測れるようにする（緩急度・突の速度）。

モデル: VideoPose3D（Pavllo ほか, CVPR 2019, Facebook Research）の
  pretrained_h36m_detectron_coco.bin（COCO 17 点の 2 次元の骨格 → Human3.6M 17 点の 3 次元、前後 243 コマ・50fps を見る）。
  ライセンス CC BY-NC 4.0（非営利）。重みは torch の形式から numpy（models/videopose3d_coco.npz）に変換して同梱し、
  推論は numpy だけで行う（torch は不要）。
出力: 腰の中点（骨盤）を原点とする 3 次元の位置（カメラの座標: x 右, y 下, z 奥。単位は学習データの m 相当）。
  骨盤そのものの移動は含まない（pose.floor_track の床の上の位置と組み合わせる）。
"""
import os
import numpy as np

MODEL = os.path.join(os.path.dirname(__file__), 'models', 'videopose3d_coco.npz')
FPS_IN = 50                  # モデルが学習した速さ。10fps の骨格は時間方向に補間して渡す
RF = 243                     # 1 コマの推定に使う前後のコマ数
DIL = [1, 3, 9, 27, 81]

# Human3.6M の 17 点
ROOT, R_HIP, R_KNEE, R_FOOT, L_HIP, L_KNEE, L_FOOT = 0, 1, 2, 3, 4, 5, 6
SPINE, THORAX, NOSE, HEAD = 7, 8, 9, 10
L_SH, L_EL, L_WR, R_SH, R_EL, R_WR = 11, 12, 13, 14, 15, 16
# COCO 17 点 → Human3.6M の同じ関節
COCO2H36 = {5: L_SH, 6: R_SH, 7: L_EL, 8: R_EL, 9: L_WR, 10: R_WR,
            11: L_HIP, 12: R_HIP, 13: L_KNEE, 14: R_KNEE, 15: L_FOOT, 16: R_FOOT}

_w = None


def _weights():
    global _w
    if _w is None:
        z = np.load(MODEL)
        w = {k: z[k] for k in z.files}

        def bn(p):
            s = w[p + '.weight'] / np.sqrt(w[p + '.running_var'] + 1e-5)
            return s.astype(np.float32), (w[p + '.bias'] - w[p + '.running_mean'] * s).astype(np.float32)
        _w = dict(
            exp=(w['expand_conv.weight'], *bn('expand_bn')),
            layers=[(w[f'layers_conv.{2 * i}.weight'], *bn(f'layers_bn.{2 * i}'),
                     w[f'layers_conv.{2 * i + 1}.weight'][:, :, 0], *bn(f'layers_bn.{2 * i + 1}')) for i in range(4)],
            shrink=(w['shrink.weight'][:, :, 0], w['shrink.bias']))
    return _w


def _conv3(x, W, d):
    """1 次元の畳み込み（幅 3・間隔 d・端は切る）。x:(C,T) W:(O,C,3) → (O,T-2d)"""
    T = x.shape[1] - 2 * d
    return W[:, :, 0] @ x[:, :T] + W[:, :, 1] @ x[:, d:d + T] + W[:, :, 2] @ x[:, 2 * d:2 * d + T]


def _net(x):
    """x:(34, T + 242) → (51, T)"""
    w = _weights()
    W, s, b = w['exp']
    x = np.maximum(_conv3(x, W, 1) * s[:, None] + b[:, None], 0)
    for i, (W1, s1, b1, W2, s2, b2) in enumerate(w['layers']):
        d = DIL[i + 1]
        res = x[:, d:x.shape[1] - d]
        y = np.maximum(_conv3(x, W1, d) * s1[:, None] + b1[:, None], 0)
        y = np.maximum((W2 @ y) * s2[:, None] + b2[:, None], 0)
        x = res + y
    W, b = w['shrink']
    return W @ x + b[:, None]


def available():
    return os.path.exists(MODEL)


SIZE_H36M = 0.62             # 学習データでの見かけの身長（体幹＋太もも＋すね）の、-1〜1 に直した画面での大きさ


def lift(k, W, H, fps=10, chunk=4000, norm=None):
    """k:(T,17,2) 画面の画素（COCO 順。写っていない点は nan）→ (T,17,3) 3 次元（Human3.6M 順、骨盤が原点）。
    写っていない点は時間方向に補間する。全部のコマで写っていない関節がある時は None"""
    T = len(k)
    k = np.asarray(k, np.float64).copy()
    t = np.arange(T)
    for j in range(17):
        for a in range(2):
            v = k[:, j, a]
            ok = np.isfinite(v)
            if ok.sum() == 0:
                # 顔の点（鼻・目・耳）が無い時は肩の中点で代用。それ以外は推定できない
                if j <= 4 and np.isfinite(k[:, 5:7, a]).any():
                    k[:, j, a] = np.nanmean(k[:, 5:7, a], 1)
                    v = k[:, j, a]
                    ok = np.isfinite(v)
                    if ok.sum() == 0:
                        return None
                else:
                    return None
            k[:, j, a] = np.interp(t, t[ok], v[ok])
    # 50fps に補間（モデルが学習した速さ）
    up = FPS_IN / fps                     # 10fps → 5 倍。30fps → 5/3 倍（整数でない時は、出力を元のコマの時刻へ補間して戻す）
    tt = np.arange(int(round((T - 1) * up)) + 1) / up
    ku = np.empty((len(tt), 17, 2))
    for j in range(17):
        for a in range(2):
            ku[:, j, a] = np.interp(tt, t, k[:, j, a])
    if norm is None:
        # 画面の座標を -1〜1 に（VideoPose3D の normalize_screen_coordinates）
        x = ku / W * 2 - np.array([1, H / W])
    else:
        # 選手の大きさ・位置を学習データ（Human3.6M: 画面の中央付近、身長が画面の幅の約 4 割）の写り方にそろえる。
        # norm = (中心 (T,2), 大きさ (T,))。中心はコマごとの骨盤（なめらかにしたもの）、大きさは見かけの身長
        cen, size = norm
        cu = np.stack([np.interp(tt, t, cen[:, a]) for a in range(2)], 1)
        su = np.interp(tt, t, size)
        x = (ku - cu[:, None]) / su[:, None, None] * SIZE_H36M
    x = x.reshape(len(x), 34).T.astype(np.float32)
    pad = (RF - 1) // 2
    xp = np.pad(x, ((0, 0), (pad, pad)), mode='edge')
    out = []
    n = x.shape[1]
    for s in range(0, n, chunk):
        e = min(n, s + chunk)
        out.append(_net(xp[:, s:e + 2 * pad]))
    y = np.concatenate(out, 1).T.reshape(n, 17, 3)
    if float(up).is_integer():
        return y[::int(up)][:T].astype(np.float32)
    yo = np.empty((T, 17, 3), np.float32)
    for j in range(17):
        for a in range(3):
            yo[:, j, a] = np.interp(t, tt, y[:, j, a])
    return yo
