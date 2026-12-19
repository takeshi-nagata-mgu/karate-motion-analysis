"""動作解析の結果を動画に重ねて描く（Colab の解析ツール clip.py と、動画編集ツールの解析結果の動画 render.py で共通）

描くもの（文字・線はすべて、その選手の骨格と同じ色。スマホで見ても読める大きさ）:
  共通 : 骨格（選手の色）
  形   : 頭の上に体幹の傾き（度）、腰の横に腰の高さ（腰〜足首 ÷ 脊柱の長さ。倍）、体の前に移動の速さ（m/秒）、
         突の瞬間は拳の先に突の速さ（m/秒）。下に、体幹の傾き・腰の高さ・移動の速さの折れ線グラフ（横軸は時間）
  組手 : 突の瞬間は拳の先に突の速さ、技ごとに引き（出しきってから半分戻すまでの秒）、連続技は何本目か、
         体の前（相手の方）に移動の速さ。下がった時は「下がり」と、向きの逆の矢印を色の帯で目立たせる。
         下に、移動の速さ（前が +・後ろが −）の折れ線グラフ
骨格・値は 1 秒 10 コマ（pose.measure_players の traces）を、動画のコマの時刻に合わせて補間する
"""
import os
import numpy as np
from PIL import Image, ImageDraw, ImageFont

SK = [(5, 7), (7, 9), (6, 8), (8, 10), (5, 6), (11, 12), (5, 11), (6, 12), (11, 13), (13, 15), (12, 14), (14, 16), (0, 5), (0, 6)]
RED, BLUE = (235, 50, 50), (45, 120, 255)            # 赤・青の選手（RGB）
KP_TH = 0.3
FPS10 = 10
EVENT_SHOW = 1.0                                    # 突・技の表示を続ける秒
GRAY = (150, 150, 150)                              # 腰の集計から外した時間（両足をそろえた・跳躍）の色
KATA_MOVE_SHOW = 0.15                               # 形: これより遅い移動（m/秒）は表示しない
MOVE_SHOW = 0.3                                     # これより遅い移動（m/秒）は「止」扱い（組手の前後の表示）

FONT_CANDIDATES = [
    r'C:\Windows\Fonts\YuGothB.ttc', r'C:\Windows\Fonts\meiryob.ttc', r'C:\Windows\Fonts\NotoSansJP-VF.ttf',
    r'C:\Windows\Fonts\meiryo.ttc', r'C:\Windows\Fonts\msgothic.ttc',
    '/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc', '/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc',
    '/usr/share/fonts/noto-cjk/NotoSansCJK-Bold.ttc', '/usr/share/fonts/truetype/fonts-japanese-gothic.ttf',
]
_fonts = {}


def font(size):
    size = int(max(8, size))
    if size not in _fonts:
        p = next((x for x in FONT_CANDIDATES if os.path.exists(x)), None)
        _fonts[size] = ImageFont.truetype(p, size) if p else ImageFont.load_default()
    return _fonts[size]


def _medf(x, n=5):
    """表示用に、前後 n コマの中央値でならす（nan は無視）"""
    if x is None:
        return None
    x = np.asarray(x, np.float64)
    h = n // 2
    out = np.full(len(x), np.nan)
    for i in range(len(x)):
        w = x[max(0, i - h):i + h + 1]
        w = w[np.isfinite(w)]
        if len(w):
            out[i] = np.median(w)
    return out


class Track:
    """1 人分の表示。tr: measure_players の traces の 1 つ。use: 骨格に使う座標（'k' = 補正後, 'k0' = 元の画面）"""

    def __init__(self, tr, color, use='k', t_shift=0.0):
        self.c = np.asarray(tr['c'], np.float64)
        self.k = np.asarray(tr.get(use) if tr.get(use) is not None else tr['k0'], np.float64)
        self.t = np.asarray(tr['t'], np.float64) + t_shift
        self.color = tuple(int(v) for v in color)
        self.kind = tr.get('kind', 'kata')
        self.tilt = _medf(tr.get('tilt'))
        lm = tr.get('low_m')                     # 腰の高さ: m で表示（無い時は脊柱の長さに対する倍率）
        self.low_unit = 'm' if lm is not None else '倍'
        self.low = _medf(lm if lm is not None else tr.get('low'))
        mv = tr.get('move')
        self.move = None if mv is None else _medf(mv, 3)
        ex = tr.get('excl')
        self.excl = None if ex is None else np.asarray(ex, np.int8)   # 腰の集計から外したコマ（1 = 両足をそろえた, 2 = 跳躍）
        self.punch = [(a + t_shift, int(w), float(v)) for a, w, v in tr.get('punch', [])]
        self.turn = [(e[0] + t_shift, e[1] + t_shift, float(e[2]), float(e[3]) if len(e) > 3 else None) for e in tr.get('turn', []) or []]   # 形の方向転換
        self.tech = [(a + t_shift, str(b), float(r), int(n)) for a, b, r, n in tr.get('tech', [])]
        self.face = 0                                # 最後に分かった体の前の向き（+1 = 画面の右）

    def frame(self, t):
        """時刻 t の骨格 (17,2) と信頼度 (17,)（補間。写っていなければ None）"""
        if len(self.t) == 0 or t < self.t[0] - 0.15 or t > self.t[-1] + 0.15:
            return None
        x = (t - self.t[0]) * FPS10
        T = len(self.t)
        i0 = int(np.clip(np.floor(x), 0, T - 1)); i1 = min(i0 + 1, T - 1); a = float(np.clip(x - i0, 0, 1))
        ok0, ok1 = self.c[i0] > KP_TH, self.c[i1] > KP_TH
        if ok0.sum() < 5 and ok1.sum() < 5:
            return None
        k0, k1 = self.k[i0], self.k[i1]
        both = ok0 & ok1 & np.isfinite(k0).all(-1) & np.isfinite(k1).all(-1)
        kk = np.where(both[:, None], (1 - a) * k0 + a * k1, np.where(ok0[:, None], k0, k1))
        cc = np.where(ok0 | ok1, np.maximum(self.c[i0], self.c[i1]), 0)
        cc = np.where(np.isfinite(kk).all(-1), cc, 0)
        return kk, cc

    def excl_at(self, t):
        if self.excl is None or len(self.t) == 0:
            return 0
        i = int(round((t - self.t[0]) * FPS10))
        return int(self.excl[i]) if 0 <= i < len(self.excl) else 0

    def val(self, name, t):
        x = getattr(self, name)
        if x is None or len(self.t) == 0:
            return None
        i = int(round((t - self.t[0]) * FPS10))
        if not 0 <= i < len(x):
            return None
        v = x[i]
        return float(v) if np.isfinite(v) else None


class Painter:
    """出力の大きさ (OW, OH) の動画のコマに描く。tracks: [Track]、kind: 'kata'/'kumite'。
    span: グラフの横軸の範囲（秒。tracks の時刻と同じ基準）。graph=False ならグラフを描かない"""

    def __init__(self, OW, OH, tracks, kind, span=None, graph=True):
        self.OW, self.OH, self.tracks, self.kind = OW, OH, tracks, kind
        ts = [tk.t for tk in tracks if len(tk.t)]
        self.span = span or ((min(t[0] for t in ts), max(t[-1] for t in ts)) if ts else (0.0, 1.0))
        self.fs = max(16, int(OH * 0.042))            # 選手の横の文字（1080 で 45 画素）
        self.gs = max(12, int(OH * 0.027))            # グラフの文字
        self.lw = max(2, int(OH / 300))
        self.panel = self._graph() if graph and tracks else None

    # ---------------------------------------------------------------- グラフ（静的な部分は 1 回だけ作る）
    def _rows(self):
        if self.kind == 'kumite':
            return [('move', '移動の速さ m/秒（＋前・−後ろ）', -2.0, 2.0)]
        m = all(getattr(tk, 'low_unit', '倍') == 'm' for tk in self.tracks) and self.tracks
        return [('tilt', '体幹の傾き 度', 0.0, 15.0),
                ('low', '腰の高さ m（低いほど低い構え）', 0.3, 1.1) if m else ('low', '腰の高さ 倍（低いほど低い構え）', 0.8, 2.0),
                ('move', '移動の速さ m/秒', 0.0, 2.5)]

    def _graph(self):
        rows = [r for r in self._rows() if any(getattr(tk, r[0]) is not None for tk in self.tracks)]
        if not rows:
            return None
        self.rows = rows
        rh = int(self.OH * (0.085 if len(rows) > 1 else 0.15))
        H = rh * len(rows) + int(self.OH * 0.01)
        W = self.OW
        self.gx0, self.gx1 = int(W * 0.02), int(W * 0.98)
        self.gy = self.OH - H
        self.rh = rh
        img = Image.new('RGBA', (W, H), (0, 0, 0, 150))
        d = ImageDraw.Draw(img)
        t0, t1 = self.span
        self._x = lambda t: self.gx0 + (self.gx1 - self.gx0) * (np.asarray(t) - t0) / max(t1 - t0, 1e-6)
        for r, (name, label, lo, hi) in enumerate(rows):
            y0 = r * rh + int(self.OH * 0.006)
            y1 = y0 + rh - int(self.OH * 0.006)
            yv = lambda v, y0=y0, y1=y1, lo=lo, hi=hi: y1 - (y1 - y0) * (np.clip(v, lo, hi) - lo) / (hi - lo)
            d.line([(self.gx0, y1), (self.gx1, y1)], fill=(255, 255, 255, 90), width=1)
            if lo < 0 < hi:
                d.line([(self.gx0, yv(0)), (self.gx1, yv(0))], fill=(255, 255, 255, 160), width=1)
                d.text((self.gx1 - 4, yv(0) - 2), '前 ↑', font=font(self.gs * 0.8), fill=(255, 255, 255, 200), anchor='rb')
                d.text((self.gx1 - 4, yv(0) + 2), '後ろ ↓', font=font(self.gs * 0.8), fill=(255, 255, 255, 200), anchor='rt')
            dashed_any = False
            for tk in self.tracks:
                v = getattr(tk, name)
                if v is None:
                    continue
                xs, ys = self._x(tk.t), yv(v)
                ok = np.isfinite(v)
                # 腰の高さ: 集計から外したコマ（両足をそろえた・跳躍）は灰色の線（ユーザー指定 2026-12-18）
                ex = (tk.excl > 0) if (name == 'low' and tk.excl is not None and len(tk.excl) == len(v)) else np.zeros(len(v), bool)
                dashed_any |= bool(ex.any())
                i = 0
                while i < len(v) - 1:
                    j = i
                    while j + 1 < len(v) and ok[j + 1] and ok[i] and ex[j + 1] == ex[i]:
                        j += 1
                    if ok[i] and j > i:
                        pts = [(float(xs[q]), float(ys[q])) for q in range(i, j + 1)]
                        if ex[i]:
                            d.line(pts, fill=GRAY + (255,), width=self.lw)
                        else:
                            d.line(pts, fill=tk.color + (255,), width=self.lw)
                    if j + 1 < len(v) and ok[j] and ok[j + 1] and ex[j] != ex[j + 1]:   # 実線と点線の継ぎ目
                        d.line([(float(xs[j]), float(ys[j])), (float(xs[j + 1]), float(ys[j + 1]))], fill=GRAY + (255,), width=self.lw)
                    i = j + 1
            if name == 'low' and dashed_any:
                label = f'腰の高さ {"m" if hi < 1.5 else "倍"}（灰色＝集計外: 立って構えた・礼・跳躍）' if self.OW > self.OH else '腰の高さ（灰色＝集計外）'
            d.text((self.gx0 + 6, y0 + 2), label, font=font(self.gs), fill=(255, 255, 255, 235), anchor='lt',
                   stroke_width=2, stroke_fill=(0, 0, 0, 200))
            r_ = (name, y0, y1, yv)
            setattr(self, f'_row_{name}', r_)
        return img

    def _dashed(self, d, pts, color):
        """点線の折れ線（線の長さに沿って、dash 画素描いて同じだけ空ける）"""
        dash = max(4, self.lw * 3)
        on, acc = True, 0.0
        for (xa, ya), (xb, yb) in zip(pts[:-1], pts[1:]):
            L = float(np.hypot(xb - xa, yb - ya))
            pos = 0.0
            while pos < L:
                step = min(dash - acc, L - pos)
                if on:
                    f0, f1 = pos / L if L else 0, (pos + step) / L if L else 1
                    d.line([(xa + (xb - xa) * f0, ya + (yb - ya) * f0), (xa + (xb - xa) * f1, ya + (yb - ya) * f1)], fill=color, width=self.lw)
                pos += step; acc += step
                if acc >= dash - 1e-6:
                    on, acc = not on, 0.0

    # ---------------------------------------------------------------- 1 コマ
    def draw(self, img, t, xf):
        """img: (OH, OW, 3) uint8 RGB。t: そのコマの時刻（tracks と同じ基準の秒）。
        xf: 骨格の座標 (N,2) → 出力の画素 (N,2) の関数。戻り値: 描いた画像"""
        import cv2
        frames = []
        for tk in self.tracks:
            f = tk.frame(t)
            if f is None:
                frames.append(None)
                continue
            kk, cc = f
            p = xf(kk)
            frames.append((p, cc))
            for a, b in SK:
                if cc[a] > KP_TH and cc[b] > KP_TH:
                    cv2.line(img, (int(p[a, 0]), int(p[a, 1])), (int(p[b, 0]), int(p[b, 1])), tk.color, self.lw + 1, cv2.LINE_AA)
            for j in np.where(cc > KP_TH)[0]:
                cv2.circle(img, (int(p[j, 0]), int(p[j, 1])), self.lw + 2, tk.color, -1, cv2.LINE_AA)
        pil = Image.fromarray(img)
        if self.panel is not None:
            pil.paste(self.panel, (0, self.gy), self.panel)
        d = ImageDraw.Draw(pil)
        self._placed = []                            # このコマに書いた文字の枠（重ならないようにずらす）
        self._t = float(t)
        if not hasattr(self, '_lab'):
            self._lab = {}                           # 文字ごとの前のコマの位置（なめらかに動かす）
        for n, (tk, f) in enumerate(zip(self.tracks, frames)):
            opp = None
            if self.kind == 'kumite':
                o = [g for m, g in enumerate(frames) if m != n and g is not None]
                opp = o[0] if o else None
            if f is not None:
                self._labels(d, tk, f, t, opp)
        self._lab = {k: v for k, v in self._lab.items() if v[2] == self._t}   # このコマに出なかった文字は忘れる（次に出る時はその場に置く）
        if self.panel is not None and self.span[0] - 0.5 <= t <= self.span[1] + 0.5:
            x = float(self._x(t))
            d.line([(x, self.gy), (x, self.OH)], fill=(255, 255, 255), width=max(1, self.lw - 1))
            for name, *_ in self.rows:
                _, y0, y1, yv = getattr(self, f'_row_{name}')
                for tk in self.tracks:
                    v = tk.val(name, t)
                    if v is not None:
                        y = float(yv(v)) + self.gy
                        r = self.lw + 3
                        col = GRAY if name == 'low' and tk.excl_at(t) else tk.color
                        d.ellipse([x - r, y - r, x + r, y + r], fill=col, outline=(255, 255, 255))
        return np.array(pil)

    LAB_TAU = 0.12      # 文字の位置をならす時間（秒）。選手の動きで、表示が急に跳ばないように（ユーザーの指示 2026-12-19）

    def _text(self, d, xy, s, color, size=None, anchor='mm', box=False, key=None):
        f = font(size or self.fs)
        x, y = float(xy[0]), float(xy[1])
        t = getattr(self, '_t', None)
        lab = getattr(self, '_lab', None)
        prev = lab.get(key) if (key is not None and lab is not None) else None
        # 文字が画面（グラフの上）からはみ出さないように、まるごと内側へずらす
        b = d.textbbox((x, y), s, font=f, anchor=anchor)
        pad = int((size or self.fs) * 0.25)
        ymax = (self.gy if self.panel is not None else self.OH) - pad
        x += max(0, pad - b[0]) - max(0, b[2] - (self.OW - pad))
        y += max(0, pad - b[1]) - max(0, b[3] - ymax)
        # ほかの文字（もう 1 人の選手の数値など）と重なる時は、上下にずらす（はみ出さない範囲で、近い方から）
        placed = getattr(self, '_placed', None)
        if placed is not None:
            b = d.textbbox((x, y), s, font=f, anchor=anchor)
            h = b[3] - b[1] + pad
            hit = lambda dy: any(not (b[2] < q[0] or b[0] > q[2] or b[3] + dy < q[1] or b[1] + dy > q[3]) for q in placed)
            if hit(0):
                for k in (1, -1, 2, -2, 3, -3):
                    dy = k * h
                    if b[1] + dy >= pad and b[3] + dy <= ymax and not hit(dy):
                        y += dy
                        break
        # 同じ文字（key）は、前のコマの位置からなめらかに動かす（重なりよけでずらした分も。試合の切り替わりなど
        # 0.3 秒以上あいた時と、前のコマに出ていなかった時は、その場に置く）。前も今も画面の中なので、間も画面の中
        if key is not None and lab is not None and t is not None:
            if prev is not None and 0 < t - prev[3] <= 0.3:
                a = 1 - np.exp(-(t - prev[3]) / self.LAB_TAU)
                x, y = prev[0] + a * (x - prev[0]), prev[1] + a * (y - prev[1])
            lab[key] = (x, y, t, t)
        if placed is not None:
            b = d.textbbox((x, y), s, font=f, anchor=anchor)
            e_ = pad * (1.2 if box else 0.5)            # 色の帯の分も広く
            placed.append((b[0] - e_, b[1] - e_, b[2] + e_, b[3] + e_))
        if box:                                  # 色の帯に白い文字（下がった時など、目立たせる）
            b = d.textbbox((x, y), s, font=f, anchor=anchor)
            pad = int((size or self.fs) * 0.18)
            d.rounded_rectangle([b[0] - pad, b[1] - pad, b[2] + pad, b[3] + pad], radius=pad, fill=color, outline=(255, 255, 255), width=2)
            d.text((x, y), s, font=f, fill=(255, 255, 255), anchor=anchor)
        else:
            d.text((x, y), s, font=f, fill=color, anchor=anchor, stroke_width=max(2, int((size or self.fs) / 12)), stroke_fill=(0, 0, 0))

    def _labels(self, d, tk, f, t, opp):
        p, cc = f
        ok = cc > KP_TH
        pts = p[ok]
        if len(pts) < 5:
            return
        x0, y0 = pts.min(0)
        x1, y1 = pts.max(0)
        hgt = max(y1 - y0, 1.0)
        hip_ok = ok[[11, 12]].all()
        hip = p[[11, 12]].mean(0) if hip_ok else np.array([(x0 + x1) / 2, (y0 + y1) / 2])
        sh = p[[5, 6]].mean(0) if ok[[5, 6]].all() else hip - [0, hgt * 0.3]
        # 体の前の向き（画面の左右）: 組手は相手の方。形は鼻が肩の中点より前にある方、分からなければ前の向き
        if opp is not None:
            op = opp[0][opp[1] > KP_TH]
            face = 1 if len(op) and op[:, 0].mean() > hip[0] else -1
        else:
            face = tk.face
            if ok[0] and ok[[5, 6]].all():
                dx = p[0, 0] - sh[0]
                if abs(dx) > 0.04 * hgt:
                    face = 1 if dx > 0 else -1
            if face == 0:
                face = 1
        tk.face = face
        fs = self.fs
        K = id(tk)
        # 頭の上の文字は、頭（目・耳・鼻）の位置に合わせる。骨格全体の枠の上端に合わせると、腕を上げた時に跳ぶ
        hd = [j for j in range(5) if ok[j]]
        head = np.array([p[hd, 0].mean(), p[hd, 1].min()]) if hd else np.array([sh[0], sh[1] - hgt * 0.12])
        top = head[1] - hgt * 0.07
        if self.kind != 'kumite':
            # 方向転換（腰・肩の向きを 70 度以上変える）の間と、その後 EVENT_SHOW 秒: 回した角度と回る速さ（ほかの数値と同じ表示）
            for a, b, sp, ang in [e for e in tk.turn if e[0] - 0.1 <= t <= e[1] + EVENT_SHOW][-1:]:
                s_ = f'回転 {ang:.0f}°（{sp:.0f} 度/秒）' if ang is not None else f'回転 {sp:.0f} 度/秒'
                self._text(d, (head[0], top - fs * 1.9), s_, tk.color, key=(K, 'turn'))
            v = tk.val('tilt', t)
            if v is not None:
                self._text(d, (head[0], top - fs * 0.8), f'傾き {v:.1f}°', tk.color, key=(K, 'tilt'))
            v = tk.val('low', t)
            if v is not None:
                side = -face                                     # 腰の横（体の後ろ側）
                ex = tk.excl_at(t)
                pos = (hip[0] + side * (hgt * 0.16 + fs * 1.5), hip[1])
                self._text(d, pos, f'腰 {v:.2f} m' if tk.low_unit == 'm' else f'腰 {v:.2f}', GRAY if ex else tk.color, key=(K, 'low'))
                if ex:                                           # 集計から外している時間（灰色）
                    why = '立って構えた' if ex == 1 else '跳躍'
                    self._text(d, (pos[0], pos[1] + fs * 1.0), f'集計外（{why}）', GRAY, size=fs * 0.7, key=(K, 'excl'))
        # 突（拳の先）
        shown = []
        live = [e for e in tk.punch if e[0] - 0.05 <= t <= e[0] + EVENT_SHOW]
        for te, wr, sp in live[-1:]:                     # 重ならないように、いちばん新しい突だけ
            if ok[wr]:
                w = p[wr]
                el = p[wr - 2] if ok[wr - 2] else sh
                dv = w - el
                n = np.linalg.norm(dv)
                dv = dv / n if n > 1e-6 else np.array([face, 0.0])
                pos = w + dv * fs * 2.2
                self._text(d, pos, f'突 {sp:.1f} m/s', tk.color, key=(K, 'punch', te))
                shown.append((te, pos))
        # 組手の技: 引き（秒）と連続の何本目か
        for te, kind, ret, run in [e for e in tk.tech if e[0] - 0.05 <= t <= e[0] + EVENT_SHOW][-1:]:   # いちばん新しい技だけ
            near = [q for q in shown if abs(q[0] - te) <= 0.25]
            if near:
                pos = near[0][1] + np.array([0, fs * 1.15])
            else:
                cand = [j for j in ((9, 10) if kind == 'punch' else (15, 16)) if ok[j]]
                if not cand:
                    continue
                j = max(cand, key=lambda j: face * (p[j, 0] - hip[0]))
                pos = p[j] + np.array([face * fs * 2.2, 0])
                if kind != 'punch':
                    self._text(d, pos - [0, fs * 1.15], '蹴り', tk.color, key=(K, 'kick', te))
            s = f'引き {ret:.2f}秒' if ret < 0.999 else '引き —'
            self._text(d, pos, s, tk.color, size=fs * 0.85, key=(K, 'hiki', te))
            if run >= 2:
                self._text(d, pos + np.array([0, fs * 1.05]), f'{run} 連続', tk.color, size=fs * 0.95, box=True, key=(K, 'run', te))
        # 移動（突・技の文字の後に置き、重なる時は移動の方をなめらかにずらす。先に置くと、動く移動の文字が突の文字に重なった）
        v = tk.val('move', t)
        if v is not None:
            mid = (sh + hip) / 2
            fx = mid[0] + face * (hgt * 0.25 + fs * 2.3)
            if self.kind == 'kumite':
                if v <= -MOVE_SHOW:
                    arr = '←' if face > 0 else '→'               # 相手から離れる向き
                    self._text(d, (fx, mid[1]), f'{arr} 下がり {abs(v):.1f} m/s', tk.color, box=True, key=(K, 'move'))
                elif v >= MOVE_SHOW:
                    arr = '→' if face > 0 else '←'
                    self._text(d, (fx, mid[1]), f'{arr} 前 {v:.1f} m/s', tk.color, key=(K, 'move'))
            elif v >= KATA_MOVE_SHOW:                   # 形: ほとんど動いていない時は出さない（画面をすっきりさせる）
                arr = '→' if face > 0 else '←'
                self._text(d, (fx, mid[1]), f'{arr} {v:.1f} m/s', tk.color, key=(K, 'move'))
