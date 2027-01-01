#!/usr/bin/python3
"""Recipe: x11grab screen recording with a big MM:SS timer and a live caption file."""
import os, subprocess, sys, time
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'lib'))
from rec import chk

VERSION = 1
DESCRIPTION = "Record screen with ffmpeg x11grab + big timer + live caption; verify with ffprobe"
OUT_DIR = os.path.expanduser("~/bigz-work/recipes")
OUTPUT = os.path.join(OUT_DIR, "last_record.mp4")
INPUTS = {"out": OUTPUT,
          "secs": "4", "caption": "Big Z recipe: screen record", "fps": "12"}

FFMPEG = os.path.expanduser('~/.hermes/tools/ffmpeg-9.0.1-linux-x64/bin/ffmpeg')
FFPROBE = os.path.expanduser('~/.hermes/tools/ffmpeg-9.0.1-linux-x64/bin/ffprobe')
FONT = '/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf'
CAP = os.path.join(OUT_DIR, "live_caption.txt")


def run(out=OUTPUT, secs='4',
        caption='Big Z recipe: screen record', fps='12'):
    secs = float(secs); fps = int(fps)
    open(CAP, 'w').write(caption)
    vf = ("scale=1600:900,"
          f"drawtext=fontfile={FONT}:text='%{{pts\\:gmtime\\:0\\:%M\\\\\\:%S}}':fontsize=64:fontcolor=white:"
          "box=1:boxcolor=red@0.85:boxborderw=12:x=30:y=24,"
          f"drawtext=fontfile={FONT}:textfile={CAP}:reload=1:fontsize=28:fontcolor=white:"
          "box=1:boxcolor=black@0.75:boxborderw=10:x=(w-text_w)/2:y=h-70:line_spacing=4,"
          f"drawtext=fontfile={FONT}:text='BIG Z live':fontsize=22:fontcolor=white@0.85:x=w-text_w-24:y=24")
    cmd = [FFMPEG, '-y', '-loglevel', 'error', '-f', 'x11grab', '-draw_mouse', '1',
           '-video_size', '3840x2160', '-framerate', str(fps), '-i', ':0.0',
           '-t', str(secs), '-vf', vf, '-c:v', 'libx264', '-preset', 'ultrafast',
           '-crf', '30', '-pix_fmt', 'yuv420p', out]
    t0 = time.time()
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=secs + 60)
    elapsed = time.time() - t0
    chk(r.returncode == 0, f'ffmpeg failed: {r.stderr[-200:]}')
    chk(os.path.exists(out) and os.path.getsize(out) > 5000, 'recording missing or tiny')
    pr = subprocess.run([FFPROBE, '-v', 'error', '-show_entries', 'format=duration',
                         '-of', 'default=nw=1:nk=1', out], capture_output=True, text=True, timeout=30)
    try:
        dur = float(pr.stdout.strip())
    except Exception:
        dur = 0.0
    chk(dur >= secs - 1.2, f'duration too short: {dur}s want {secs}s')
    return {'out': out, 'seconds': round(dur, 2), 'bytes': os.path.getsize(out), 'wall': round(elapsed, 2)}
