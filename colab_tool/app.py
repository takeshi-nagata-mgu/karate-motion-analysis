"""空手の動作解析ツール（Google Colab 用の画面。Gradio）

左: 入力（① 動画・② 撮影の条件・③ 解析する範囲・④ 形/組手・⑥ 解析開始）
右: 画面（解析する人をクリックで選ぶ → 解析が終わると、骨格を重ねた動画が再生される。下に解析結果の文章）
解析の中身は karate_editor/clip.py（動画編集ツールと同じ計算）。解析部を更新したら、このツールも合わせて更新すること。
"""
import os, sys, threading, tempfile, time
import numpy as np
import gradio as gr

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from karate_editor import clip, punch_hifps

PREV_W = 1280
WORK = os.path.join(tempfile.gettempdir(), 'karate_motion')


def _show(st, t):
    """t 秒のコマに、写っている人の枠と、選んだ人の番号を描く"""
    info = st['info']
    t = float(np.clip(t, 0, max(0.0, info['duration'] - 0.1)))
    img = clip.frame(st['src'], t, info, PREV_W)
    if img is None:
        return None, st
    ppl = clip.people(st['src'], t, info)
    sc = img.shape[1] / info['width']
    picked = []
    for n, (tp, x, y) in enumerate(st['picks']):
        if abs(tp - t) < 0.05:
            i = clip.pick_at(ppl, x, y)
            if i is not None:
                picked.append(i)
    st.update(t=t, ppl=ppl, scale=sc)
    return clip.draw_people(img, ppl, picked, sc), st


def _picks_text(st):
    if not st or not st.get('picks'):
        return '**⑤ まだ選ばれていません。** 右の画面で、解析する人の**枠の中をクリック**してください（複数可。もう一度クリックすると外れます）。'
    return '**⑤ 選んだ人:** ' + '、'.join(f'{n + 1} 番（{tp:.1f} 秒の画面で選択）' for n, (tp, _, _) in enumerate(st['picks']))


def load_video(up, drive):
    path = (drive or '').strip() or up
    if not path:
        raise gr.Error('動画がありません。「① 動画」に動画ファイルをドラッグするか、クリックして選んでください')
    if not os.path.exists(path):
        raise gr.Error(f'動画が見つかりません: {path}　Google ドライブのパスは、Colab の左のフォルダの印から、ファイルの「︙」→「パスをコピー」で写せます')
    gpu = clip.use_gpu()
    try:
        info = clip.load(path)
    except Exception:
        raise gr.Error('この動画を読めませんでした。mp4・mov の動画を使ってください')
    d = float(info['duration'])
    st = dict(src=path, info=info, picks=[])
    img, st = _show(st, 0.0)
    msg = (f'読み込みました: **{os.path.basename(path)}**　{info["width"]}×{info["height"]}・{d:.1f} 秒'
           + ('' if gpu else '\n\n⚠ GPU が使えません。解析にとても時間がかかります。Colab の「ランタイム」→「ランタイムのタイプを変更」で GPU を選び、最初からやり直してください。'))
    dt = round(1.0 / punch_hifps._fps(info), 5)
    return (st, gr.update(maximum=round(d, 2), value=0.0, step=dt), gr.update(maximum=round(d, 2), value=round(d, 2), step=dt), gr.update(value=img, visible=True, label=VIEW_LABEL),
            gr.update(value=None, visible=False), msg, _picks_text(st), '',
            gr.update(value=None))      # ① の欄を空に戻す（ファイルが入ったままだと、次の動画をドラッグ・選択できなかった。2026-12-19）


VIEW_LABEL = '画面（⑤ 解析する人の枠の中をクリックして選ぶ）'


def _frame_dt(st):
    """1 コマの長さ（秒）"""
    from karate_editor import punch_hifps
    return 1.0 / punch_hifps._fps(st['info'])


def _snap(st, t):
    """コマの時刻にそろえる"""
    dt = _frame_dt(st)
    return float(np.clip(round(float(t) / dt) * dt, 0, st['info']['duration']))


def preview(st, t, which):
    """スライダーを動かしている間: その時刻のコマだけを素早く出す（人の検出はしない）"""
    if not st:
        return st, gr.update(), gr.update()
    t = float(np.clip(float(t), 0, max(0.0, st['info']['duration'] - 0.05)))
    img = clip.frame(st['src'], t, st['info'], 960)
    if img is None:
        return st, gr.update(), gr.update()
    st['ppl'] = []                                   # 人の枠が出るまで、クリックでは選ばない
    return (st, gr.update(value=img, visible=True, label=f'③ 解析する範囲の{which} {t:.2f} 秒のコマ（スライダーを離すと人の枠が出ます）'),
            gr.update(visible=False))


def seek(st, t, which=None):
    if not st:
        return st, gr.update(), gr.update()
    img, st = _show(st, t)
    lab = VIEW_LABEL if which is None else f'③ {which} {float(t):.2f} 秒のコマ — {VIEW_LABEL}'
    return st, gr.update(value=img, visible=True, label=lab), gr.update(visible=False)


def nudge(st, t, k, which):
    """1 コマ前・後へ"""
    if not st:
        return st, gr.update(), gr.update(), gr.update()
    t = _snap(st, float(t) + k * _frame_dt(st))
    st, v, o = seek(st, t, which)
    return st, gr.update(value=t), v, o


def click(st, evt: gr.SelectData):
    if not st or not st.get('ppl'):
        return st, gr.update(), _picks_text(st)
    x, y = evt.index[0] / st['scale'], evt.index[1] / st['scale']
    i = clip.pick_at(st['ppl'], x, y)
    if i is None:
        return st, gr.update(), _picks_text(st)
    b = st['ppl'][i]['box']
    same = [n for n, (tp, px, py) in enumerate(st['picks']) if abs(tp - st['t']) < 0.05 and clip.pick_at([st['ppl'][i]], px, py) == 0]
    if same:
        st['picks'].pop(same[0])                       # もう一度クリックすると外れる
    else:
        st['picks'].append((st['t'], (b[0] + b[2]) / 2, (b[1] + b[3]) / 2))
    img, st = _show(st, st['t'])
    return st, gr.update(value=img), _picks_text(st)


def clear(st):
    if st:
        st['picks'] = []
        img, st = _show(st, st.get('t', 0.0))
        return st, gr.update(value=img, visible=True), gr.update(value=None, visible=False), _picks_text(st)
    return st, gr.update(), gr.update(), _picks_text(st)


CAM_CHOICES = [(v[0], k) for k, v in clip.CAMERAS.items()]


def parse_heights(txt, n):
    """「170, 155」→ [1.70, 1.55]（選んだ人の番号の順。分からない人は「-」）。cm でも m でもよい"""
    import re
    t = (txt or '').translate(str.maketrans('０１２３４５６７８９．－，、　', '0123456789.-,, '))
    out = []
    for x in re.split(r'[,\s]+', t.strip()):
        if not x:
            continue
        x = re.sub(r'(cm|m)$', '', x.lower())
        if x in ('-', '?', '？'):
            out.append(None)
            continue
        try:
            v = float(x)
        except ValueError:
            raise gr.Error(f'身長「{x}」を数字として読めませんでした。「170, 155」のように、cm で入れてください')
        v = v / 100 if v > 3 else v
        if not (0.8 <= v <= 2.3):
            raise gr.Error(f'身長 {x} は範囲（80〜230 cm）の外です。cm で入れてください')
        out.append(v)
    if len(out) > n:
        raise gr.Error(f'身長が {len(out)} 人分入っていますが、選んだ人は {n} 人です。選んだ人の番号の順に入れてください')
    return out


def run(st, t0, t1, kind, camera, hfov, level, cam_h, hts=''):
    if not st:
        raise gr.Error('先に「① 動画」で動画を読み込んでください')
    if not st['picks']:
        raise gr.Error('解析する人が選ばれていません。右の画面で、その人の枠の中をクリックしてください')
    if t1 - t0 < 2:
        raise gr.Error('解析する範囲を 2 秒以上にしてください（「③ 解析する範囲」）')
    if hfov and not (20 <= float(hfov) <= 180):
        raise gr.Error('画角は 20〜180 度で入れてください（分からなければ空のままで大丈夫です）')
    heights = parse_heights(hts, len(st['picks']))
    if not any(heights) and (not cam_h or not (0.3 <= float(cam_h) <= 5)):
        raise gr.Error('カメラの高さを m（メートル）で入れるか、⑤ で選んだ人の身長を入れてください。例: 胸の高さなら 1.2、目の高さなら 1.5')
    cam_h = float(cam_h) if cam_h and 0.3 <= float(cam_h) <= 5 else 1.5
    out_rng = [n + 1 for n, (tp, _, _) in enumerate(st['picks']) if not (t0 <= tp <= t1)]
    if out_rng:
        raise gr.Error(f'人物 {"・".join(map(str, out_rng))} は解析範囲の外の時刻で選ばれています。範囲の中の画面で選び直してください')
    k = 'kumite' if kind == '組手' else 'kata'
    logs, box = [], {}
    work = os.path.join(WORK, time.strftime('%Y%m%d_%H%M%S'))
    os.makedirs(work, exist_ok=True)

    def job():
        try:
            box['r'] = clip.analyze(st['src'], float(t0), float(t1), k, list(st['picks']), float(cam_h), camera, bool(level),
                                    work, log=lambda *a: logs.append(' '.join(str(x) for x in a)), hfov=(float(hfov) if hfov else None), heights=heights)
        except Exception as e:
            box['e'] = e
    th = threading.Thread(target=job, daemon=True)
    th.start()
    t = time.time()
    while th.is_alive():
        time.sleep(1.0)
        yield gr.update(), gr.update(), (f'解析中です（{time.time() - t:.0f} 秒経過）。このまま待ってください。\n'
                                         f'目安: GPU で、解析する範囲 1 分につき 2〜5 分。\n\n' + '\n'.join(logs[-6:]))
    if 'e' in box:
        raise gr.Error(f'解析できませんでした: {box["e"]}')
    r = box['r']
    yield gr.update(visible=False), gr.update(value=r['video'], visible=True), (r['text'] + '\n\n'
        + '⏹ 使い終わったら: Colab の「ランタイム」→「ランタイムを接続解除して削除」を押してください。そのままにしておくと、'
          '計算していなくても無料の GPU の使用時間が減り続けます（骨格の動画は、先に右上の印から保存できます）。')


GUIDE = """
**はじめての方へ — 使い方（上から順に）**

1. **① 動画**: 解析したい動画を、枠にドラッグするか、枠をクリックして選びます（アップロードに少し時間がかかります）。右に動画の 1 コマが出ます。
2. **② 撮影の条件**: カメラの**床からの高さ**を m（メートル）で入れます。胸の高さなら 1.2 くらい、手持ちで目の高さに構えたなら 1.5 くらいです。
   **カメラの種類**を選びます（スマホのふつうの撮影ならそのまま。0.5 倍の広角で撮った時、アクションカメラで撮った時は選び直します）。
   この 2 つから、床の上の距離と速さ（m/秒）を求めるので、なるべく正しく入れてください。
3. **③ 解析する範囲**: 形や組手をしている部分だけになるよう、始めと終わりの秒を決めます。スライダーを動かすと、**右の画面がその時刻のコマに変わる**ので、見ながら決められます。「◀ 1 コマ」「1 コマ ▶」で 1 コマずつ動かせます（数字を入れてもかまいません）。
4. **④ 種目**: 形か組手かを選びます。
5. **⑤ 解析する人**: 右の画面で、**解析する人の枠の中をクリック**します。番号付きの色の枠になれば選べています。何人でも選べます（組手は 2 人とも選ぶと、技の引き度・連続性も測れます）。もう一度クリックすると外れます。
   **身長が分かれば**、「⑤ 選んだ人の身長」に cm で入れてください（例: 170, 155）。カメラの高さはそこから自動で決めるので、② のカメラの高さが分からなくても大丈夫です。
6. **⑥ 解析開始**を押して待ちます。終わると、右に**骨格を重ねた動画**が流れ、その下に**点数と測った値**が出ます。動画は右上の印から保存できます。

**うまく撮るこつ**: **手持ちでも大丈夫**（揺れや向きの変化は自動で打ち消します。その場に立ったまま・ズームしない）／**頭から足先まで**ずっと画面に入る距離（5〜10 m）／明るい場所で／**選手の横か斜め前から**（カメラに背中を向けて奥へ突く突は見つけられません。形は演武線の横から）。
**点数について**: 0〜100 点の目安です（誠和道場の大会の選手を基準にしています）。撮り方が違うと少しずれるので、**同じ撮り方の動画どうしで比べる**のがおすすめです。

**作者・お問い合わせ**: 明治学院大学 情報数理学部 教授　永田 毅（ながた たけし）　takeshi.nagata@mi.meijigakuin.ac.jp
"""


def build():
    with gr.Blocks(title='空手の動作解析', analytics_enabled=False) as demo:     # 使い方の統計も送らない
        st = gr.State(None)
        gr.Markdown('# 空手の動作解析\n骨格の検出で、形・組手の動き（姿勢・腰の上下動・緩急・突の速さ・移動の速さなど）を測ります。左の ①〜④ を設定 → 右の画面で ⑤ 解析する人をクリック → ⑥ 解析開始。\n\n**🔒 動画の取り扱い（安心してお使いください）**: アップロードした動画は、Google Colab の**あなた専用の一時的なコンピュータ**の中だけで処理され、作者やほかの人に送られることはありません。使い終わって「ランタイム」→「ランタイムを接続解除して削除」を押すと（押し忘れても、しばらく使わないと自動で）、そのコンピュータごと動画と結果が削除されます。ただし、画面を開く gradio.live のリンクは、知っている人なら開けてしまうので、**ほかの人に教えないでください**。\n\n**⏹ 使い終わったら、必ず終了してください**: 解析が終わっても、そのままにしておくと、Colab の無料の GPU の使用時間が減り続けます（計算していなくても、つながっている間は数えられます。使い切ると、しばらく GPU が使えなくなります）。Colab の上のメニューの「ランタイム」→「ランタイムを接続解除して削除」を押してください。動画と結果も一緒に消えます（骨格の動画は、先に右上の印から保存できます）。\n\n作者: 明治学院大学 情報数理学部 教授　永田 毅（ながた たけし）　takeshi.nagata@mi.meijigakuin.ac.jp')
        with gr.Accordion('はじめての方へ — 使い方・撮り方のこつ（クリックで開く／閉じる）', open=True):
            gr.Markdown(GUIDE)
        with gr.Row():
            with gr.Column(scale=1, min_width=320):
                # gr.Video は種類（MIME）が video/ の物しか受け付けない。Windows の Chrome などでは .MOV の種類が空になり、
                # 「Invalid file type」で弾かれた（2026.12.18）。拡張子で受け付けるファイル欄にする（大文字・小文字は区別されない）
                up = gr.File(label='① 動画（ここにドラッグ、またはクリックして選ぶ。mp4・mov など。続けて別の動画も選べます）', file_count='single', type='filepath', height=180,
                             file_types=['video', '.mp4', '.mov', '.m4v', '.avi', '.mkv', '.webm', '.mts', '.m2ts', '.3gp', '.wmv', '.mpg', '.mpeg'])
                with gr.Accordion('Google ドライブの動画を使う（大きい動画向け）', open=False):
                    drive = gr.Textbox(label='動画のパス', placeholder='/content/drive/MyDrive/空手/形.mp4',
                                       info='ノートブックで Google ドライブをつないだ時に使えます。Colab の左のフォルダの印から、動画の「︙」→「パスをコピー」')
                    load_b = gr.Button('この動画を読み込む', variant='secondary')
                info = gr.Markdown('')
                with gr.Group():
                    cam_h = gr.Number(value=1.5, label='② カメラの床からの高さ（m）', precision=2,
                                      info='速さを m/秒 で測るのに使います。胸の高さ 1.2・目の高さ 1.5 くらい。⑤ で選んだ人の身長を入れた時は、そちらから自動で決めます')
                    camera = gr.Radio(CAM_CHOICES, value='normal', label='② カメラの種類',
                                      info='スマホのふつうの撮影（1 倍）なら上のまま。0.5 倍で撮った時・アクションカメラの時は選び直します')
                    with gr.Accordion('くわしい設定（ふつうは変えなくて大丈夫）', open=False):
                        hfov = gr.Number(value=None, label='画角（度）', precision=0,
                                         info='カメラの画角が分かる時だけ。動画の長い辺の方向の画角。空なら、カメラの種類の目安の値（ふつう 66 度・0.5 倍 100 度）')
                        level = gr.Checkbox(value=True, label='カメラの傾きを直す（柱などの縦の線と、立っている人から求める。ふつうは ✓ のまま）')
                t0 = gr.Slider(0, 1, value=0, step=0.1, label='③ 解析する範囲の始め（秒）',
                               info='動かすと、右の画面がその時刻のコマに変わります。ボタンで 1 コマずつ動かせます')
                with gr.Row():
                    t0_m = gr.Button('◀ 1 コマ', size='sm', min_width=60)
                    t0_p = gr.Button('1 コマ ▶', size='sm', min_width=60)
                t1 = gr.Slider(0, 1, value=1, step=0.1, label='③ 解析する範囲の終わり（秒）')
                with gr.Row():
                    t1_m = gr.Button('◀ 1 コマ', size='sm', min_width=60)
                    t1_p = gr.Button('1 コマ ▶', size='sm', min_width=60)
                kind = gr.Radio(['形', '組手'], value='形', label='④ 種目')
                picks = gr.Markdown(_picks_text(None))
                hts = gr.Textbox(label='⑤ 選んだ人の身長（cm。分かれば）', placeholder='例: 170, 155（選んだ人の番号の順。分からない人は -）',
                                 info='入れると、カメラの高さはそこから自動で決めます（手持ちで高さがはっきりしない時に、こちらの方が確かです）。空なら ② のカメラの高さを使います')
                clear_b = gr.Button('⑤ 人の選択をやり直す')
                go = gr.Button('⑥ 解析開始', variant='primary', size='lg')
            with gr.Column(scale=2):
                view = gr.Image(label=VIEW_LABEL, interactive=False, height=560)
                out = gr.Video(label='骨格の検出結果（右上の印から保存できます）', visible=False, autoplay=True, height=560)
                text = gr.Textbox(label='解析結果', lines=22, max_lines=60)
        outs = [st, t0, t1, view, out, info, picks, text, up]
        load_b.click(lambda d: load_video(None, d), [drive], outs)       # ドライブの動画
        up.upload(lambda u: load_video(u, ''), [up], outs)               # アップロードした動画
        for sl, m_, p_, wh in ((t0, t0_m, t0_p, '始め'), (t1, t1_m, t1_p, '終わり')):
            sl.input(lambda s_, t, wh=wh: preview(s_, t, wh), [st, sl], [st, view, out],
                     trigger_mode='always_last', show_progress='hidden')               # 動かしている間
            sl.release(lambda s_, t, wh=wh: seek(s_, t, wh), [st, sl], [st, view, out])  # 離した時（人の枠も出す）
            m_.click(lambda s_, t, wh=wh: nudge(s_, t, -1, wh), [st, sl], [st, sl, view, out])
            p_.click(lambda s_, t, wh=wh: nudge(s_, t, 1, wh), [st, sl], [st, sl, view, out])
        view.select(click, [st], [st, view, picks])
        clear_b.click(clear, [st], [st, view, out, picks])
        go.click(run, [st, t0, t1, kind, camera, hfov, level, cam_h, hts], [view, out, text])
    return demo


if __name__ == '__main__':
    build().queue().launch(share='--share' in sys.argv, theme=gr.themes.Soft(), server_port=int(os.environ.get('PORT', 7860)))
