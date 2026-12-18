"""タイトル画像の生成（黒地・白文字・中央配置）"""
import os
from PIL import Image, ImageDraw, ImageFont

FONT_CANDIDATES = [
    r'C:\Windows\Fonts\YuGothM.ttc',
    r'C:\Windows\Fonts\NotoSansJP-VF.ttf',
    r'C:\Windows\Fonts\meiryo.ttc',
    r'C:\Windows\Fonts\msgothic.ttc',
    '/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc', '/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc',   # Colab（fonts-noto-cjk）
    '/usr/share/fonts/noto-cjk/NotoSansCJK-Regular.ttc',
]


def _font_path():
    for p in FONT_CANDIDATES:
        if os.path.exists(p):
            return p
    return None


def _font(size):
    p = _font_path()
    return ImageFont.truetype(p, size) if p else ImageFont.load_default()


def _fit(draw, text, max_w, size):
    while size > 20:
        f = _font(size)
        w = draw.textlength(text, font=f)
        if w <= max_w:
            return f
        size -= 8
    return _font(size)


def to_zenkaku_digits(s):
    return s.translate(str.maketrans('0123456789', '０１２３４５６７８９'))


def render_title(text, sub=None, size=(3840, 2160), path=None):
    """text: メイン文字列, sub: 下段の文字列（日付など）"""
    W, H = size
    img = Image.new('RGB', size, (0, 0, 0))
    d = ImageDraw.Draw(img)
    k = H / 2160
    if sub:
        f1 = _fit(d, text, W * 0.8, int(420 * k))
        f2 = _fit(d, sub, W * 0.8, int(175 * k))
        h1 = f1.size * 1.0
        h2 = f2.size * 1.0
        gap = 110 * k
        top = (H - (h1 + gap + h2)) / 2
        d.text((W / 2, top + h1 / 2), text, font=f1, fill='white', anchor='mm')
        d.text((W / 2, top + h1 + gap + h2 / 2), sub, font=f2, fill='white', anchor='mm')
    else:
        # 短い題名は大きく、長い題名（敗者トーナメント等）は自動縮小
        f = _fit(d, text, W * 0.62, int(400 * k))
        d.text((W / 2, H / 2), text, font=f, fill='white', anchor='mm')
    if path:
        img.save(path)
    return img
