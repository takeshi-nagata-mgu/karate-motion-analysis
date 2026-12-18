"""ffmpeg による書き出し（NVIDIA GPU があれば NVENC / CUVID を使用）

各区間を同一パラメータの .mov（H.264 + PCM）に個別に書き出し、
最後に concat demuxer で連結しつつ音声のみ AAC に一括エンコードする。
（AAC を区間ごとに作ると連結時に音ズレが蓄積するため）
"""
import os, subprocess, json, shutil, tempfile, hashlib
from concurrent.futures import ThreadPoolExecutor, as_completed
from .titles import render_title

FPS_NUM, FPS_DEN = 30000, 1001
CREATE_NO_WINDOW = 0x08000000 if os.name == 'nt' else 0


def run(cmd, log=None):
    p = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                       creationflags=CREATE_NO_WINDOW)
    if p.returncode != 0:
        msg = p.stderr.decode('utf-8', 'ignore')[-2000:]
        raise RuntimeError('ffmpeg 失敗:\n' + ' '.join(cmd) + '\n' + msg)
    return p


def probe(path):
    p = run(['ffprobe', '-v', 'error', '-show_entries',
             'format=duration:stream=codec_type,codec_name,width,height,r_frame_rate',
             '-of', 'json', path])
    d = json.loads(p.stdout)
    v = next(s for s in d['streams'] if s['codec_type'] == 'video')
    return dict(duration=float(d['format']['duration']), width=v['width'], height=v['height'],
                codec=v['codec_name'], fps=v['r_frame_rate'])


_enc = None
_cuvid = None


def _try(cmd):
    try:
        run(cmd)
        return True
    except Exception:
        return False


def encoder():
    """使えるエンコーダ: nvenc（NVIDIA, ドライバ要件あり）→ qsv（Intel 内蔵GPU）→ x264（CPU）"""
    global _enc
    if _enc is None:
        _enc = 'x264'
        for name, codec in (('nvenc', 'h264_nvenc'), ('qsv', 'h264_qsv')):
            if _try(['ffmpeg', '-v', 'error', '-f', 'lavfi', '-i', 'color=black:s=1280x720:d=0.2',
                     '-c:v', codec, '-f', 'null', '-']):
                _enc = name
                break
    return _enc


def has_cuvid():
    """NVIDIA GPU デコード（NVDEC）が使えるか"""
    global _cuvid
    if _cuvid is None:
        _cuvid = _try(['ffmpeg', '-v', 'error', '-f', 'lavfi', '-i', 'testsrc2=s=1280x720:d=0.3',
                       '-c:v', 'libx264', '-f', 'h264', '-y', os.path.join(tempfile.gettempdir(), '_kt.h264')]) and \
            _try(['ffmpeg', '-v', 'error', '-c:v', 'h264_cuvid', '-i',
                  os.path.join(tempfile.gettempdir(), '_kt.h264'), '-f', 'null', '-'])
    return _cuvid



def frames(sec):
    return int(round(sec * FPS_NUM / FPS_DEN))


def enc_args(quality):
    e = encoder()
    if e == 'nvenc':
        return ['-c:v', 'h264_nvenc', '-preset', 'p5', '-rc', 'vbr', '-cq', str(quality),
                '-b:v', '0', '-maxrate', '120M', '-bufsize', '240M', '-profile:v', 'high',
                '-pix_fmt', 'yuv420p']
    if e == 'qsv':
        return ['-c:v', 'h264_qsv', '-preset', 'medium', '-global_quality', str(quality + 1),
                '-profile:v', 'high', '-pix_fmt', 'nv12']
    return ['-c:v', 'libx264', '-preset', 'medium', '-crf', str(quality), '-pix_fmt', 'yuv420p']


COMMON_OUT = ['-r', f'{FPS_NUM}/{FPS_DEN}', '-video_track_timescale', '30000',
              '-c:a', 'pcm_s16le', '-ar', '48000', '-ac', '2']


def crop_box(W, H, zoom, cx, cy):
    """拡大率と中心からソース上の切り出し矩形 (x, y, w, h) を返す"""
    w = int(round(W / zoom / 2)) * 2
    h = int(round(H / zoom / 2)) * 2
    x = int(round(cx * W - w / 2))
    y = int(round(cy * H - h / 2))
    x = max(0, min(W - w, x)) // 2 * 2
    y = max(0, min(H - h, y)) // 2 * 2
    return x, y, w, h


def render_segment(src, s, e, zoom, cx, cy, out, size, quality, info, geo=None):
    W, H = info['width'], info['height']
    OW, OH = size
    n = max(1, frames(e - s))
    dur = n * FPS_DEN / FPS_NUM
    cmd = ['ffmpeg', '-v', 'error', '-y']
    gpu = has_cuvid() and info['codec'] in ('h264', 'hevc')
    pre = geo.vf() if geo is not None else ''
    if pre:
        # 歪曲・傾きの補正をしてから切り出す（拡大の値は補正後の画面のもの）
        if gpu:
            cmd += ['-c:v', f"{info['codec']}_cuvid"]
        x, y, w, h = crop_box(W, H, zoom, cx, cy) if zoom > 1.001 else (0, 0, W, H)
        vf = pre + f'crop={w}:{h}:{x}:{y},scale={OW}:{OH}:flags=lanczos'
        tail = ['-ss', f'{s:.4f}', '-i', src, '-map', '0:v:0', '-map', '0:a:0', '-frames:v', str(n),
                '-t', f'{dur:.5f}', '-vf', vf] + enc_args(quality) + COMMON_OUT + [out]
        try:
            run(cmd + tail)
        except RuntimeError:
            if not gpu:
                raise
            run(['ffmpeg', '-v', 'error', '-y'] + tail)
        return
    if gpu:
        cmd += ['-c:v', f"{info['codec']}_cuvid"]
        if zoom > 1.001:
            x, y, w, h = crop_box(W, H, zoom, cx, cy)
            cmd += ['-crop', f'{y}x{H - y - h}x{x}x{W - x - w}']
        cmd += ['-resize', f'{OW}x{OH}']
        vf = None
    else:
        if zoom > 1.001:
            x, y, w, h = crop_box(W, H, zoom, cx, cy)
            vf = f'crop={w}:{h}:{x}:{y},scale={OW}:{OH}:flags=lanczos'
        else:
            vf = f'scale={OW}:{OH}:flags=lanczos'
    cmd += ['-ss', f'{s:.4f}', '-i', src, '-map', '0:v:0', '-map', '0:a:0', '-frames:v', str(n),
            '-t', f'{dur:.5f}']
    if vf:
        cmd += ['-vf', vf]
    cmd += enc_args(quality) + COMMON_OUT + [out]
    try:
        run(cmd)
    except RuntimeError:
        if not gpu:
            raise
        # GPU デコードに失敗した場合は CPU デコードで再試行
        vf = (f'crop={w}:{h}:{x}:{y},scale={OW}:{OH}:flags=lanczos' if zoom > 1.001
              else f'scale={OW}:{OH}:flags=lanczos')
        cmd = ['ffmpeg', '-v', 'error', '-y', '-ss', f'{s:.4f}', '-i', src, '-map', '0:v:0',
               '-map', '0:a:0', '-frames:v', str(n), '-t', f'{dur:.5f}', '-vf', vf] \
            + enc_args(quality) + COMMON_OUT + [out]
        run(cmd)


def render_follow(src, s, e, zoom, keys, out, size, quality, info, tmpdir, geo=None):
    """選手を追う拡大: 切り出しの位置と大きさをフレームごとに変える（sendcmd + crop → scale）。
    keys: [[t, cx, cy, zoom], ...]（ソース秒）"""
    import numpy as np
    W, H = info['width'], info['height']
    OW, OH = size
    n = max(1, frames(e - s))
    dur = n * FPS_DEN / FPS_NUM
    kt = np.array([k[0] for k in keys])
    kx = np.array([k[1] for k in keys])
    ky = np.array([k[2] for k in keys])
    kz = np.array([k[3] if len(k) > 3 else zoom for k in keys])
    lines = []
    first = None
    for i in range(n):
        t = i * FPS_DEN / FPS_NUM
        z = float(np.interp(s + t, kt, kz))
        box = crop_box(W, H, z, float(np.interp(s + t, kt, kx)), float(np.interp(s + t, kt, ky)))
        first = first or box
        x, y, w, h = box
        lines.append(f'{max(0.0, t - 0.001):.4f} crop@follow w {w}, crop@follow h {h}, crop@follow x {x}, crop@follow y {y};')
    cmdf = os.path.join(tmpdir, os.path.basename(out) + '.cmd')
    with open(cmdf, 'w', encoding='utf-8') as fh:
        fh.write('\n'.join(lines) + '\n')
    fpath = cmdf.replace('\\', '/').replace(':', '\\:')
    x, y, w, h = first
    pre = geo.vf() if geo is not None else ''       # 歪曲・傾きの補正（拡大の値は補正後の画面のもの）
    vf = pre + f"sendcmd=f='{fpath}',crop@follow={w}:{h}:{x}:{y},scale={OW}:{OH}:flags=lanczos,setsar=1"
    gpu = has_cuvid() and info['codec'] in ('h264', 'hevc')
    base = ['ffmpeg', '-v', 'error', '-y']
    tail = ['-ss', f'{s:.4f}', '-i', src, '-map', '0:v:0', '-map', '0:a:0', '-frames:v', str(n),
            '-t', f'{dur:.5f}', '-vf', vf] + enc_args(quality) + COMMON_OUT + [out]
    try:
        run(base + (['-c:v', f"{info['codec']}_cuvid"] if gpu else []) + tail)
    except RuntimeError:
        if not gpu:
            raise
        run(base + tail)          # GPU デコードに失敗した場合は CPU デコードで再試行
    finally:
        if os.path.exists(cmdf):
            os.remove(cmdf)


def render_title_clip(text, sub, dur, out, size, quality, tmpdir):
    png = os.path.join(tmpdir, os.path.basename(out) + '.png')
    render_title(text, sub or None, size=size, path=png)
    render_still(png, dur, out, size, quality)


def render_card_clip(job, out, size, quality, tmpdir, info, geo=None, box_geo=None):
    """box_geo: 選手の枠が補正後の座標で、背景は補正前の映像の時（形の旗の判定）。枠を元の映像の座標に直す"""
    """勝ちの宣言直後のフレーム（等倍）に動作指標を重ねた静止画区間"""
    from PIL import Image
    from .card import render_card
    _, src, t, zoom, cx, cy, dur, data = job
    data = json.loads(data)
    W, H = info['width'], info['height']
    OW, OH = size
    x, y, w, h = crop_box(W, H, zoom, cx, cy) if zoom > 1.001 else (0, 0, W, H)
    png0 = os.path.join(tmpdir, os.path.basename(out) + '.frame.png')
    run(['ffmpeg', '-v', 'error', '-y', '-ss', f'{t:.3f}', '-i', src, '-frames:v', '1',
         '-vf', (geo.vf() if geo is not None else '') + f'crop={w}:{h}:{x}:{y},scale={OW}:{OH}:flags=lanczos', png0])
    boxes, metrics = {}, {}
    for side in ('red', 'blue'):
        p = data.get(side)
        metrics[side] = p.get('metrics') if p else None
        b = p.get('box') if p else None
        if b and box_geo is not None and box_geo.active():
            import numpy as np
            t_ = np.linspace(0, 1, 9)
            edge = np.concatenate([np.c_[b[0] + (b[2] - b[0]) * t_, np.full(9, b[1])], np.c_[np.full(9, b[2]), b[1] + (b[3] - b[1]) * t_],
                                   np.c_[b[0] + (b[2] - b[0]) * t_, np.full(9, b[3])], np.c_[np.full(9, b[0]), b[1] + (b[3] - b[1]) * t_]])
            q = box_geo.to_src(edge)
            b = [float(q[:, 0].min()), float(q[:, 1].min()), float(q[:, 0].max()), float(q[:, 1].max())]
        if b:
            bx = [(b[0] - x) / w * OW, (b[1] - y) / h * OH, (b[2] - x) / w * OW, (b[3] - y) / h * OH]
            # 画面外に出ている選手は枠を描かない
            boxes[side] = bx if (bx[2] > 0 and bx[0] < OW and bx[3] > 0 and bx[1] < OH) else None
        else:
            boxes[side] = None
    png = os.path.join(tmpdir, os.path.basename(out) + '.png')
    render_card(Image.open(png0), boxes, metrics, size, png)
    os.remove(png0)
    render_still(png, dur, out, size, quality, fade_in=0.25)


def render_still(png, dur, out, size, quality, fade_in=None):
    n = max(1, frames(dur))
    d = n * FPS_DEN / FPS_NUM
    fade = min(0.4, d / 4)
    fi = fade if fade_in is None else fade_in
    vf = f'fade=t=in:st=0:d={fi:.2f},fade=t=out:st={d - fade:.3f}:d={fade:.2f},format=yuv420p'
    cmd = ['ffmpeg', '-v', 'error', '-y', '-loop', '1', '-framerate', f'{FPS_NUM}/{FPS_DEN}',
           '-i', png, '-f', 'lavfi', '-i', 'anullsrc=r=48000:cl=stereo',
           '-frames:v', str(n), '-t', f'{d:.5f}', '-vf', vf] + enc_args(quality) + COMMON_OUT + [out]
    run(cmd)


def card_job(project, it):
    """試合後の動作指標表示の区間（表示しない・解析結果がない場合は None）"""
    m = it.metrics or {}
    if not project.show_metrics or it.kind not in ('kata', 'kumite') or not (m.get('red') or m.get('blue')):
        return None
    pick = lambda p: None if not p else dict(metrics=p.get('metrics'), box=p.get('box'))
    data = json.dumps({'red': pick(m.get('red')), 'blue': pick(m.get('blue'))}, ensure_ascii=False,
                      sort_keys=True)
    # 背景は勝ちが宣言された直後のフレーム（pose.declare_time）を拡大せずに使う
    t = m.get('card_t')
    if t is None or t < it.start:
        t = max(it.start, it.end - 0.2)
    return ('card', it.src, round(t, 3), 1.0, 0.5, 0.5, project.metrics_dur, data)


def build_jobs(project, size, owners=None):
    """タイムラインを書き出し区間のリストに変換。
    owners を渡すと、各区間の (アイテム番号, 役割) を追加する（役割: title/video/card）"""
    jobs = []

    def add(job, i, role):
        jobs.append(job)
        if owners is not None:
            owners.append((i, role))

    for i, it in enumerate(project.items):
        if it.kind == 'title':
            add(('title', it.text, it.sub, it.dur), i, 'title')
        else:
            for seg in it.segments():
                src, s, e, z, cx, cy = seg
                if e - s > 0.05:
                    ck = it.cam_keys(s, e)
                    if ck and z > 1.001:
                        # 選手を追う拡大: この区間のキー（前後 1 つずつ含む）だけを持たせる
                        zc, keys = ck
                        a = max(0, max([n for n, k in enumerate(keys) if k[0] <= s] or [0]))
                        b = min(len(keys), min([n for n, k in enumerate(keys) if k[0] >= e] or [len(keys) - 1]) + 1)
                        add(('video', src, s, e, zc, cx, cy, keys[a:b]), i, 'video')
                    else:
                        add(('video', src, s, e, z, cx, cy), i, 'video')
            cj = card_job(project, it)
            if cj:
                add(cj, i, 'card')
    return jobs


def _style_version(name):
    # 画面のデザイン（titles.py / card.py）を変えたらその区間を作り直す
    with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), name), 'rb') as f:
        return hashlib.md5(f.read()).hexdigest()[:8]


def job_key(job, size, quality, geo_tag=None):
    extra = [_style_version('titles.py')] if job[0] in ('title', 'card') else []
    if job[0] == 'card':
        extra.append(_style_version('card.py'))
    if geo_tag is not None:
        extra.append(['geo', geo_tag])
    return hashlib.md5(json.dumps([job, size, quality] + extra, ensure_ascii=False).encode()).hexdigest()[:16]


def export(project, out_path, size=(3840, 2160), quality=21, workers=3,
           progress=None, log=print, cancel=lambda: False, work_dir=None):
    pr = progress or (lambda x: None)
    from . import pose
    # 選手を追う拡大（済んでいる試合は飛ばす）
    try:
        ok = pose.update_cameras(project, log=log, cancel=cancel)
    except Exception as e:
        log(f'選手を追う拡大を作れなかったため、固定の拡大で書き出します: {e}')
        ok = True
    if not ok or cancel():
        log('中止しました')
        return None
    if project.show_metrics:
        # 骨格解析（済んでいる試合は飛ばす）
        from . import pose
        try:
            ok = pose.analyze_project(project, progress=lambda x: pr(x * 0.3), log=log, cancel=cancel)
        except Exception as e:
            log(f'骨格解析に失敗したため、動作指標なしで書き出します: {e}')
            ok = True
        if not ok or cancel():
            log('中止しました')
            return None
        progress = lambda x: pr(0.3 + 0.7 * x)
    owners = []
    jobs = build_jobs(project, size, owners)
    work_dir = work_dir or os.path.join(os.path.dirname(out_path), '_karate_render_cache')
    os.makedirs(work_dir, exist_ok=True)
    infos = {}
    for j in jobs:
        if j[0] in ('video', 'card') and j[1] not in infos:
            infos[j[1]] = probe(j[1])
    try:
        pose.ensure_geometry(project, log=log, cancel=cancel, infos=infos)
    except Exception as e:
        log(f'補正の値を求められませんでした: {e}')
    geos = {src: pose.geo_of(project, src, info) for src, info in infos.items()}
    for src, g in geos.items():
        if g.active():
            log(f'補正: {os.path.basename(src)} '
                + ('歪曲補正' if g.lens else '') + (f'・上下 {g.pitch:+.1f} 度' if g.lens else '')
                + f'・回転 {g.roll:+.2f} 度')
    log(f'書き出し開始: {len(jobs)} 区間, エンコーダ={encoder()}, GPUデコード={"あり" if has_cuvid() else "なし"}')
    # 形の旗揚げ判定（拡大しない全体の画面）と、その後の指標表示の背景も、歪曲補正した後の画面（ユーザー指定 2026-12-15 改め）
    jgeo, jbox, jtag = [], [], []
    for j, (i, role) in zip(jobs, owners):
        g = geos.get(j[1]) if j[0] in ('video', 'card') else None
        jgeo.append(g)
        jbox.append(None)
        jtag.append(g.sig() if g is not None else None)
    files = [os.path.join(work_dir, job_key(j, size, quality, t) + '.mov') for j, t in zip(jobs, jtag)]
    weights = [(j[3] if j[0] == 'title' else j[6] if j[0] == 'card' else j[3] - j[2]) for j in jobs]
    total = sum(weights) or 1
    done = [0.0]

    def work(i):
        if cancel():
            return i
        j, f = jobs[i], files[i]
        if os.path.exists(f) and os.path.getsize(f) > 0:
            return i  # キャッシュ済み（再書き出し時は変更区間だけ作り直す）
        tmp = f + '.part.mov'
        if j[0] == 'title':
            render_title_clip(j[1], j[2], j[3], tmp, size, quality, work_dir)
        elif j[0] == 'card':
            render_card_clip(j, tmp, size, quality, work_dir, infos[j[1]], jgeo[i], jbox[i])
        else:
            if len(j) > 7:
                render_follow(j[1], j[2], j[3], j[4], j[7], tmp, size, quality, infos[j[1]], work_dir, jgeo[i])
            else:
                render_segment(j[1], j[2], j[3], j[4], j[5], j[6], tmp, size, quality, infos[j[1]], jgeo[i])
        # 途中で切れた区間（メモリ不足などで ffmpeg が最後まで書けなかった）を、そのまま使わない
        if j[0] == 'video':
            got = probe(tmp)['duration']
            if got < (j[3] - j[2]) - 0.5:
                os.remove(tmp)
                raise RuntimeError(f'区間の書き出しが途中で切れました（{got:.1f} 秒 / {j[3] - j[2]:.1f} 秒）')
        os.replace(tmp, f)
        return i

    # 同じ内容の区間（形と組手の両方にある「一回戦」タイトル等）は 1 回だけ作る
    first = {}
    for i, f in enumerate(files):
        first.setdefault(f, i)
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(work, i) for i in sorted(set(first.values()))]
        for fu in as_completed(futs):
            i = fu.result()
            done[0] += sum(w for f, w in zip(files, weights) if f == files[i])
            if progress:
                progress(done[0] / total * 0.95)
    if cancel():
        log('中止しました')
        return None
    lst = os.path.join(work_dir, 'concat.txt')
    with open(lst, 'w', encoding='utf-8') as fh:
        for f in files:
            fh.write("file '" + f.replace('\\', '/').replace("'", "'\\''") + "'\n")
    log('連結中...')
    run(['ffmpeg', '-v', 'error', '-y', '-f', 'concat', '-safe', '0', '-i', lst,
         '-c:v', 'copy', '-c:a', 'aac', '-b:a', '256k', '-movflags', '+faststart', out_path])
    try:
        rep = write_report(project, out_path, files, owners)
        log(f'試合一覧: {rep}')
    except Exception as e:
        log(f'試合一覧の書き出しに失敗: {e}')
    if getattr(project, 'analysis_video', True) and not cancel():
        try:
            ap = export_analysis(project, out_path, jobs, files, owners, infos, geos, log=log, cancel=cancel)
            if ap:
                log(f'動作解析の結果を重ねた動画: {ap}')
        except Exception as e:
            log(f'動作解析の結果を重ねた動画を作れませんでした: {e}')
    if progress:
        progress(1.0)
    log(f'完成: {out_path}')
    return out_path


ANALYSIS_SIZE = (1920, 1080)          # 動作解析の結果を重ねた動画の大きさ（スマホで見る・YouTube に上げる。ユーザー指定 2026-12-18）


def analysis_path(out_path):
    return os.path.splitext(out_path)[0] + '_動作解析.mp4'


def export_analysis(project, out_path, jobs, files, owners, infos, geos, log=print, cancel=lambda: False, size=ANALYSIS_SIZE):
    """書き出した編集動画（out_path）と全く同じコマに、動作解析の結果（骨格・数値・グラフ。overlay.py）を重ねた動画を、
    別のファイル（…_動作解析.mp4）に書く。タイトル・指標の表示などのコマはそのまま。音声は編集動画のものをそのまま使う。
    時刻は編集動画と同じなので、試合一覧の時刻（YouTube の開始秒など）はどちらの動画にも使える"""
    import numpy as np
    from . import pose, overlay as OV
    OW, OH = size
    cdir = os.path.join(project.folder or os.path.dirname(project.items[0].src), '_karate_analysis', 'pose')
    # 試合ごとの表示用の値（無ければ、その試合だけ解析し直して作る。骨格の検出はキャッシュを使う）
    painters = {}
    for j, (i, role) in zip(jobs, owners):
        if role != 'video' or i in painters:
            continue
        it = project.items[i]
        if it.kind not in ('kata', 'kumite'):
            continue
        tr = pose.load_traces(cdir, it)
        if tr is None:
            log(f'  表示用の値を作っています: {os.path.basename(it.src)} {it.start:.0f}秒')
            side = project.kata_red_side if it.kind == 'kata' else project.kumite_red_side
            nxt = [x.start for x in project.items if x.kind in ('kata', 'kumite', 'clip') and x.src == it.src and x.start > it.start]
            pose.model(log)
            pose.analyze_item(it, side, infos[it.src], cdir, cancel, log, until=(min(nxt) - 1.0) if nxt else None,
                              geo=geos.get(it.src))
            tr = pose.load_traces(cdir, it)
        if not tr:
            painters[i] = None
            continue
        tracks = [OV.Track(tr[sd], OV.RED if sd == 'red' else OV.BLUE, use='k') for sd in ('red', 'blue') if sd in tr]
        painters[i] = OV.Painter(OW, OH, tracks, it.kind)
    # 編集動画のコマ → (区間, その区間の中のコマの番号)
    fps = FPS_NUM / FPS_DEN
    nfr = {f: int(round(probe(f)['duration'] * fps)) for f in set(files)}
    segs, n0 = [], 0
    for j, f, (i, role) in zip(jobs, files, owners):
        segs.append((n0, n0 + nfr[f], j, i, role))
        n0 += nfr[f]
    total = n0
    ap = analysis_path(out_path)
    tmp = ap + '.part.mp4'
    rd = subprocess.Popen(['ffmpeg', '-v', 'error', '-i', out_path, '-an', '-vf', f'scale={OW}:{OH}:flags=bicubic,format=rgb24',
                           '-f', 'rawvideo', '-'], stdout=subprocess.PIPE, creationflags=CREATE_NO_WINDOW)
    wr = subprocess.Popen(['ffmpeg', '-v', 'error', '-y', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', f'{OW}x{OH}',
                           '-r', f'{FPS_NUM}/{FPS_DEN}', '-i', '-', '-i', out_path, '-map', '0:v', '-map', '1:a?']
                          + enc_args(21) + ['-c:a', 'copy', '-movflags', '+faststart', tmp],
                          stdin=subprocess.PIPE, creationflags=CREATE_NO_WINDOW)
    si, n, fsz = 0, 0, OW * OH * 3
    log(f'動作解析の結果を重ねた動画を作っています（{total / fps / 60:.0f} 分）...')
    try:
        while True:
            if cancel():
                return None
            buf = rd.stdout.read(fsz)
            if len(buf) < fsz:
                break
            while si < len(segs) - 1 and n >= segs[si][1]:
                si += 1
            a, b, j, i, role = segs[si]
            img = np.frombuffer(buf, np.uint8).reshape(OH, OW, 3)
            pt = painters.get(i) if role == 'video' else None
            if pt is not None:
                src, s0 = j[1], j[2]
                W, H = infos[src]['width'], infos[src]['height']
                tl = (n - a) * FPS_DEN / FPS_NUM               # 区間の中の秒（render_segment・render_follow と同じ）
                if len(j) > 7:
                    keys = j[7]
                    kt = [k[0] for k in keys]
                    z = float(np.interp(s0 + tl, kt, [k[3] if len(k) > 3 else j[4] for k in keys]))
                    x, y, w, h = crop_box(W, H, z, float(np.interp(s0 + tl, kt, [k[1] for k in keys])),
                                          float(np.interp(s0 + tl, kt, [k[2] for k in keys])))
                elif j[4] > 1.001:
                    x, y, w, h = crop_box(W, H, j[4], j[5], j[6])
                else:
                    x, y, w, h = 0, 0, W, H
                xf = lambda p, x=x, y=y, w=w, h=h: (p - [x, y]) * [OW / w, OH / h]
                img = pt.draw(img.copy(), s0 + tl, xf)
            wr.stdin.write(np.ascontiguousarray(img).tobytes())
            n += 1
    finally:
        rd.stdout.close(); rd.wait()
        wr.stdin.close(); wr.wait()
    if n < total - 2:
        raise RuntimeError(f'途中で切れました（{n} / {total} コマ）')
    os.replace(tmp, ap)
    return ap


def _hms(sec):
    h = int(sec // 3600)
    m = int(sec % 3600 // 60)
    return f'{h:02d}:{m:02d}:{sec % 60:06.3f}'


def report_path(out_path):
    return os.path.splitext(out_path)[0] + '_試合一覧.json'


def write_report(project, out_path, files, owners):
    """書き出した動画の各試合について、出力動画での時刻と動作指標を JSON に書く"""
    dur = {}
    for f in set(files):
        dur[f] = probe(f)['duration']
    t = 0.0
    span = {}                      # item 番号 -> dict(start, end, card_start, card_end)
    for f, (i, role) in zip(files, owners):
        d = dur[f]
        if role in ('video', 'card'):
            sp = span.setdefault(i, {})
            if role == 'video':
                sp.setdefault('start', t)
                sp['end'] = t + d
            else:
                sp['card_start'], sp['card_end'] = t, t + d
        t += d
    items = project.items
    matches = [i for i, it in enumerate(items) if it.kind in ('kata', 'kumite')]
    src_order = {s: n for n, s in enumerate(project.sources)}
    chrono = sorted(matches, key=lambda i: (src_order.get(items[i].src, 999), items[i].src, items[i].start))
    real_no = {i: n + 1 for n, i in enumerate(chrono)}
    kind_name = {'kata': '形', 'kumite': '組手'}

    def player(p):
        if not p or not p.get('metrics'):
            return None
        m = p['metrics']
        from .card import KEYS, KEYS_KUMITE, TOTAL
        keys = KEYS + [k for k in KEYS_KUMITE if k not in KEYS]     # 組手の 技の引き度・技の連続性 も
        return {**{k: m.get(k) for k in keys}, TOTAL: m.get(TOTAL), '生データ': m.get('生データ')}

    rows = []
    for n, i in enumerate(matches):
        it = items[i]
        sp = span.get(i, {})
        m = it.metrics or {}
        row = {
            '試合番号1_出力動画での順序': n + 1,
            '試合番号2_実際の試合の順序': real_no[i],
            '種目': kind_name[it.kind],
            '回戦': project.round_of(i),
            '出力動画_開始時間': _hms(sp['start']) if 'start' in sp else None,
            '出力動画_終了時間': _hms(sp['end']) if 'end' in sp else None,
            '出力動画_開始秒': round(sp['start'], 3) if 'start' in sp else None,
            '出力動画_終了秒': round(sp['end'], 3) if 'end' in sp else None,
            '赤': player(m.get('red')),
            '青': player(m.get('blue')),
            '元動画': os.path.basename(it.src),
            **({'試合管理アプリの実施番号': it.app_no} if getattr(it, 'app_no', 0) else {}),
            **({'試合名': it.match_name} if getattr(it, 'match_name', '') else {}),
            **({'青_選手': it.blue_name, '赤_選手': it.red_name} if getattr(it, 'blue_name', '') else {}),
            '元動画_開始秒': round(it.start, 2),
            '元動画_終了秒': round(it.end, 2),
        }
        if it.kind == 'kata':
            row['元動画_判定開始秒'] = round(it.mid, 2)
        if 'card_start' in sp:
            row['動作指標の表示_開始時間'] = _hms(sp['card_start'])
            row['動作指標の表示_終了時間'] = _hms(sp['card_end'])
        if m.get('by'):
            row['赤青の判定方法'] = {'glove': 'グローブの色', 'side': '立ち位置（左右）', 'start': '始めの立ち位置（左右）'}.get(m['by'], m['by'])
            if it.swap:
                row['赤青の判定方法'] += '（手動で入れ替え）'
        rows.append(row)
    from . import pose, kumite_tech

    def fml(key, name, half=False):
        top, k = (pose.TOP_PTS / 2, pose.SD_PTS / 2) if half else (pose.TOP_PTS, pose.SD_PTS)
        sg = '-' if key in pose.LOWER_BETTER else '+'
        return (f'{top:g} {sg} {k:g} x ({name} - {pose.SCORE_REF[key]:g}) / {pose.SCORE_SD[key]:g}'
                f'（1 位の値 {pose.SCORE_REF[key]:g}、道場のばらつき {pose.SCORE_SD[key]:g}。{"0〜50" if half else "0〜100"} 点）')
    doc = {
        '出力動画': os.path.basename(out_path),
        '大会': f'{project.dojo}大会',
        '日付': project.date,
        '動画の長さ': _hms(t),
        '指標の説明': {
            '体幹の垂直性': '形だけ。肩の中点と腰の中点を結ぶ線（体幹）が鉛直からどれだけ傾いているか。演武中の各コマの傾きの中央値［度］'
                       '（回る・蹴る瞬間の大きな傾きに引っぱられないよう、平均ではなく中央値）。' + fml('tilt', '傾き'),
            '上下動の少なさ・腰の低さ': '形だけ。上下動の少なさ（50 点満点）＋腰の低さ（50 点満点）。'
                        '上下動 = 腰の高さの 1 秒より短い周期の上下の揺れ（その時々の体幹の長さに対する %。子供と大人を同じ基準で比べるため割合で測る）。'
                        f'腰の高さ = 腰の中点から両足首の中点までの高さ ÷ 脊柱（肩の中点〜腰の中点）の長さ の、低い方から {pose.LOW_Q} % の値（深く構えた時の低さ。普通に立つと約 1.7）。'
                        f'どちらも、両足をそろえて膝を伸ばして立っている間（閉足立ち・結び立ち・八字立ち・礼など。両膝が {pose.CLOSED_KNEE:g} 度より伸び、両足の間が脚の長さの {pose.CLOSED_FEET:g} 倍より狭い状態が {pose.CLOSED_MIN:g} 秒以上続いた時）と、'
                        f'その {pose.CLOSED_PRE:g} 秒前から {pose.CLOSED_POST:g} 秒後までは外す（腰が必ず高くなるため）。'
                        'それぞれ ' + fml('bob', '上下動', True) + '、' + fml('low', '腰の高さ', True),
            '緩急度': '形だけ。静と動のコントラスト。両肩・肘・手首・腰・膝・足首の画面の上の速さ（足元の 1 画素の長さで m/秒 に直す）を 0.3 秒の中央値でならし、'
                   f'速い動きの山（その人の最高の速さの 5 割以上で、前後 {pose.KAN_WIN / 10:g} 秒の中で一番速いコマ）ごとに、山の後 {pose.KAN_WIN / 10:g} 秒の間の一番遅い速さとの比をとる。'
                   f'コントラスト = log10(山の速さ ÷ その後の一番遅い速さ) の平均（速く動いてぴたりと止まるほど大きい）。'
                   f'素点 = コントラスト + {pose.KAN_FAST_W:g} x 速く動く時の速さ（関節の 3 次元の速さの上位 20% の平均、m/秒）。' + fml('kan', '素点'),
            '突の速度': '手を水平に突き出した時の手首の速さ（m/秒）。形: 突の瞬間を 1 秒 10 コマの解析で見つけ、その前後だけ元の動画の 1 秒 30 コマで骨格を検出し直して測る'
                    '（腕が伸びている最中・水平から 30 度以内の動き・腕の長さの範囲内のコマだけ。カメラの方へ向かう突は写る長さの短さを補正）。'
                    '組手: それに加えて、1 秒 30 コマの検出で見つけた技（技の引き度と同じ）のうちの突も、伸びきるまでの 0.3 秒の拳の速さで測る。'
                    f'腕が画面に対してほぼ横に伸びた突（向きの補正が {pose.PUNCH_SIDE_MAX:g} 倍以下）が {pose.PUNCH_MIN} 本以上あれば、それだけで測る（奥行きの向きの突は速さの推定が不確かなため）。'
                    f'速い {pose.PUNCH_TOP} 本の平均。' + fml('punch', '速さ') + f'。突が {pose.PUNCH_MIN} 本より少ない時は点を付けない（—）',
            '移動の速度': '腰の床の上の移動の速さ（m/秒。奥行き方向・斜めの動きも実際の長さで測る）。'
                     f'形: 速く動く {1 - pose.MOVE_KATA_Q:.0%} の時間の平均。'
                     f'組手: 止まった状態（{pose.MOVE_REST:g} m/秒未満が 0.2 秒以上）からの動き始めごとに、1 秒の間の最高の速さを取り、速い方から {pose.MOVE_TOP} 回の平均'
                     f'（止まるまでが {pose.MOVE_RUN:g} 秒を超える動きは走り込みとして除く。{pose.MOVE_MIN:g} m/秒に届かない小さな動きは数えない）。' + fml('move', '速さ'),
            '技の引き度': '組手だけ。試合の全体を元の動画の 1 秒 30 コマで骨格を検出し直し、技（突・蹴り）を見つける'
                     '（拳・足が急に伸び、相手の近くで相手の方へ、腕・脚がまっすぐ伸び、相手の頭・肩・腰の近くまで届いたもの。2 人の体が重なった瞬間は除く）。'
                     f'見つけた技のうち、伸びきってから出した量の半分まで {kumite_tech.RET_FAST:g} 秒以内に戻した技の割合。'
                     + fml('hiki', '割合') + f'。技が {kumite_tech.MIN_TECH} 本より少ない時は点を付けない（—）',
            '技の連続性': f'組手だけ。見つけた技（技の引き度と同じ）のうち、前後 {kumite_tech.GAP:g} 秒以内に別の技がある技（連続技の中の技）の割合。'
                     + fml('ren', '割合') + f'。技が {kumite_tech.MIN_TECH} 本より少ない時は点を付けない（—）',
            '平均点': '測った項目の点数の重み付き平均（0〜100 点）。形: ' + '・'.join(f'{k} {w:g}' for k, w in pose.KATA_W.items())
                   + '。組手: ' + '・'.join(f'{k} {w:g}' for k, w in pose.KUMITE_W.items())
                   + '（2026.12.13 の大会の順位の上位と最もよく合う重み。どの項目も 0 にはしない）。測れない項目は除き、残りの重みで割る。',
            '点数の基準': f'速さは身長で割らず実際の速さ（m/秒）で測る。どの項目も、道場の 1 位（2026.12.13 の大会。選手ごとの、形・組手それぞれの試合の平均。形と組手を合わせた中の 1 位）が {pose.TOP_PTS:g} 点、'
                     f'道場のばらつき（選手ごとの平均の標準偏差）1 つ分が {pose.SD_PTS:g} 点になるように決めた（項目による点の開き方の違いをそろえ、重みがそのまま効くように）。'
                     '1 位の人の平均点が 80 点。それより良ければ 100 点まで。大会ごとには変えないので、大会をまたいで比べられる。',
            '実際の長さ': f'床の上の位置は、足首の点が地平線から下がった量と、カメラの高さ {pose.CAM_HEIGHT:g} m（足首の高さ {pose.ANKLE_H:g} m を引く）から求める。'
                     '選手の体の大きさもここから求め、関節の 3 次元の推定を m に直す。',
            '共通': '0〜100 点、高いほど良い。形は演武区間、組手は試合区間全体で計算。'
                  '骨格検出 RTMO-l（10 コマ/秒）、突は RTMPose-m（30 コマ/秒）。カメラ映像からの推定値のため目安として利用。',
            '映像の補正': ('魚眼レンズの歪曲と、カメラの傾き（柱など建物の縦の線が垂直になる向き。線が画面に偏る時は選手の脊柱線も使用。動画ファイルごと）を補正した映像で計算'
                       if (project.lens_correct or project.level_correct) else '補正なし（元の映像で計算）'),
        },
        '補正の値': {k: {'上下の向き_度': (v.get('manual') or v.get('auto') or {}).get('pitch'),
                       '回転_度': (v.get('manual') or v.get('auto') or {}).get('roll'),
                       '手で直した値': bool(v.get('manual'))}
                   for k, v in project.geo.items()} if (project.lens_correct or project.level_correct) else {},
        '試合': rows,
    }
    path = report_path(out_path)
    with open(path, 'w', encoding='utf-8') as fh:
        json.dump(doc, fh, ensure_ascii=False, indent=1)
    return path


def clear_cache(out_path):
    d = os.path.join(os.path.dirname(out_path), '_karate_render_cache')
    shutil.rmtree(d, ignore_errors=True)
