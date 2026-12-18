"""試合後に表示する動作指標の画面（勝ちの宣言直後のフレームの上に、赤・青の選手の横へ数値を表示）"""
from PIL import Image, ImageDraw, ImageEnhance
from .titles import _font

KEYS = ['体幹の垂直性', '上下動の少なさ・腰の低さ', '緩急度', '突の速度', '移動の速度', '方向転換の速さ']
KEYS_KUMITE = ['突の速度', '移動の速度', '技の引き度', '技の連続性', '下がり度']   # 組手の項目（2026-12-16〜。下がり度は 2026-12-19〜）
TOTAL = '平均点'
MS_KEYS = {'突の速度': '突の速度_m毎秒', '移動の速度': '移動の速度_m毎秒', '方向転換の速さ': '方向転換の速さ_度毎秒'}   # 点数の横に添える実際の値
MS_FMT = {'方向転換の速さ': '{:.0f} 度/秒'}
COLORS = {'red': (205, 30, 40), 'blue': (25, 85, 215)}
NAMES = {'red': '赤', 'blue': '青'}


def _panel(d, x, y, pw, ph, side, metrics, k, keys=KEYS):
    """1 人分の数値パネル（左上 x, y）。keys: 表示する項目（組手は緩急度を除く）"""
    col, name = (COLORS[side], NAMES[side]) if side in COLORS else (tuple(side[1]), side[0])   # side: 'red'/'blue' か (名前, 色)
    r = int(22 * k)
    d.rounded_rectangle([x, y, x + pw, y + ph], radius=r, fill=(15, 15, 15, 215),
                        outline=col + (255,), width=max(2, int(6 * k)))
    hh = int(120 * k)
    d.rounded_rectangle([x, y, x + pw, y + hh], radius=r, fill=col + (255,))
    d.rectangle([x, y + hh - r, x + pw, y + hh], fill=col + (255,))
    d.text((x + pw / 2, y + hh / 2), name, font=_font(int(88 * k)), fill='white', anchor='mm')
    fl = _font(int(52 * k))
    fn = _font(int(96 * k))
    pad = int(36 * k)
    row = (ph - hh - pad) / (len(keys) + 1)
    for i, key in enumerate(keys):
        ry = y + hh + pad / 2 + row * i
        d.text((x + pad, ry + row * 0.36), key, font=fl, fill=(235, 235, 235), anchor='lm')
        if metrics and metrics.get(key) is not None:
            v = int(metrics[key])
            d.text((x + pw - pad, ry + row * 0.36), str(v), font=fn, fill='white', anchor='rm')
            # 突・移動は実際の速さ（m/秒）も添える
            ms = (metrics.get('生データ') or {}).get(MS_KEYS.get(key)) if key in MS_KEYS else None
            if ms is not None:
                d.text((x + pw - pad - int(165 * k), ry + row * 0.40), MS_FMT.get(key, '{:.1f} m/秒').format(ms), font=_font(int(42 * k)),
                       fill=(190, 190, 190), anchor='rm')
            # 点数のバー
            by = ry + row * 0.78
            bw = pw - 2 * pad
            d.rounded_rectangle([x + pad, by, x + pad + bw, by + int(14 * k)], radius=int(7 * k),
                                fill=(70, 70, 70, 255))
            d.rounded_rectangle([x + pad, by, x + pad + max(int(14 * k), bw * v / 100), by + int(14 * k)],
                                radius=int(7 * k), fill=col + (255,))
        elif metrics:
            d.text((x + pw - pad, ry + row * 0.36), '—', font=fn, fill=(160, 160, 160), anchor='rm')
        elif i == 1:
            d.text((x + pw / 2, ry + row * 0.36), '検出できませんでした', font=fl, fill=(200, 200, 200),
                   anchor='mm')
    # 平均点（区切り線の下）
    if metrics and metrics.get(TOTAL) is not None:
        ry = y + hh + pad / 2 + row * len(keys)
        d.line([x + pad, ry - row * 0.05, x + pw - pad, ry - row * 0.05], fill=(150, 150, 150, 255),
               width=max(1, int(3 * k)))
        d.text((x + pad, ry + row * 0.45), TOTAL, font=_font(int(60 * k)), fill='white', anchor='lm')
        d.text((x + pw - pad - int(150 * k), ry + row * 0.45), str(int(metrics[TOTAL])), font=_font(int(108 * k)),
               fill='white', anchor='rm')
        d.text((x + pw - pad, ry + row * 0.52), '/ 100', font=_font(int(44 * k)),
               fill=(200, 200, 200), anchor='rm')


def card_keys(ms, kind):
    """表示する項目（古い解析に無い項目は出さない）"""
    ms = [m_ for m_ in ms if m_]
    if kind == 'kumite':
        return [x for x in KEYS_KUMITE if x != '下がり度' or any(x in m_ for m_ in ms)]
    return [x for x in KEYS if x not in ('緩急度', '方向転換の速さ') or not ms or any(x in m_ for m_ in ms)]


def render_score(frame, panels, kind, size):
    """Colab の解析ツールの動画の最後に出す点数の画面。frame: 最後のコマ（PIL・出力の大きさ）、
    panels: [(名前, 色 RGB, 指標 or None)]。パネルを横に並べる（縦長の画面で 3 人以上は 2 段）"""
    W, H = size
    img = ImageEnhance.Brightness(frame.convert('RGB')).enhance(0.45).convert('RGBA')
    ov = Image.new('RGBA', size, (0, 0, 0, 0))
    d = ImageDraw.Draw(ov)
    n = max(1, len(panels))
    cols = n if (W >= H or n <= 2) else 2
    rows = (n + cols - 1) // cols
    head = H * 0.09
    m = W * 0.025
    pw = (W - m * (cols + 1)) / cols
    ph = pw * 1180 / 820
    ph_max = (H - head - m * (rows + 1)) / rows
    if ph > ph_max:
        ph = ph_max
        pw = ph * 820 / 1180
    k = ph / 1180
    d.text((W / 2, head / 2), '動作解析　各 0〜100点・高いほど良い', font=_font(int(max(20, H * 0.032))),
           fill=(255, 255, 255, 240), anchor='mm')
    keys = card_keys([p[2] for p in panels], kind)
    x_all = cols * pw + (cols - 1) * m
    for i, (name, col, met) in enumerate(panels):
        r, c = divmod(i, cols)
        x = (W - x_all) / 2 + c * (pw + m)
        y = head + m + r * (ph + m)
        _panel(d, int(x), int(y), int(pw), int(ph), (name, col), met, k, keys)
    return Image.alpha_composite(img, ov).convert('RGB')


def render_card(frame, boxes, metrics, size, path=None):
    """frame: 勝ちの宣言直後のフレーム（PIL, 出力サイズ, 等倍）
    boxes: {'red': (x0,y0,x1,y1) or None, 'blue': ...}（出力画面の座標）
    metrics: {'red': {...} or None, 'blue': ...}"""
    W, H = size
    k = H / 2160
    # 組手（技の引き度・技の連続性の項目がある）は組手の 4 項目。古い解析の組手は緩急度の行を出さない
    ms = [m_ for m_ in (metrics or {}).values() if m_]
    if any('技の引き度' in m_ for m_ in ms):
        keys = [x for x in KEYS_KUMITE if x != '下がり度' or any(x in m_ for m_ in ms)]
    else:
        keys = [x for x in KEYS if x not in ('緩急度', '方向転換の速さ') or not ms or any(x in m_ for m_ in ms)]
    img = ImageEnhance.Brightness(frame.convert('RGB')).enhance(0.55).convert('RGBA')
    ov = Image.new('RGBA', size, (0, 0, 0, 0))
    d = ImageDraw.Draw(ov)
    pw, ph = int(820 * k), int(1180 * k)
    m = int(60 * k)
    # 見出し
    d.text((W / 2, int(110 * k)), '動作解析（骨格検出）　各 0〜100点・高いほど良い',
           font=_font(int(64 * k)), fill=(255, 255, 255, 235), anchor='mm')
    present = {s: b for s, b in boxes.items() if b}
    e = int(24 * k)
    for s, (x0, y0, x1, y1) in present.items():
        # 選手を枠で囲む
        d.rounded_rectangle([x0 - e, y0 - e, x1 + e, y1 + e], radius=int(30 * k),
                            outline=COLORS[s] + (255,), width=max(3, int(10 * k)))

    def overlap(r1, r2):
        return not (r1[2] <= r2[0] or r2[2] <= r1[0] or r1[3] <= r2[1] or r2[3] <= r1[1])

    obstacles = [(x0 - e, y0 - e, x1 + e, y1 + e) for x0, y0, x1, y1 in present.values()]
    slots = {}
    # 左にいる選手から順に、外側 → 内側 の順でパネルを置ける場所を探す
    order = sorted(present, key=lambda s: (present[s][0] + present[s][2]) / 2)
    for s in order:
        x0, y0, x1, y1 = present[s]
        cxp = (x0 + x1) / 2
        py = max(int(200 * k), min(H - m - ph, (y0 + y1) / 2 - ph / 2))
        left_x, right_x = x0 - e - m - pw, x1 + e + m
        prefs = [left_x, right_x] if cxp < W / 2 else [right_x, left_x]
        chosen = None
        for px in prefs:
            px = max(m, min(W - m - pw, px))
            r = (px, py, px + pw, py + ph)
            if not any(overlap(r, o) for o in obstacles):
                chosen = r
                break
        if chosen is None:
            # どうしても重なる場合は、選手の上か下の空いている方へ
            px = max(m, min(W - m - pw, cxp - pw / 2))
            above = (px, y0 - e - m - ph, px + pw, y0 - e - m)
            below = (px, y1 + e + m, px + pw, y1 + e + m + ph)
            chosen = above if above[1] >= int(160 * k) else below if below[3] <= H else \
                (px, py, px + pw, py + ph)
        slots[s] = chosen[:2]
        obstacles.append(chosen)
    # 選手が見つからなかった色は画面の端に出す
    for s in ('red', 'blue'):
        if s not in slots and metrics.get(s) is not None:
            other = [v for v in slots.values()]
            px = m if not other or other[0][0] + pw / 2 > W / 2 else W - m - pw
            slots[s] = (px, (H - ph) / 2)
    for s, (px, py) in slots.items():
        _panel(d, int(px), int(py), pw, ph, s, metrics.get(s), k, keys)
    out = Image.alpha_composite(img, ov).convert('RGB')
    if path:
        out.save(path)
    return out
