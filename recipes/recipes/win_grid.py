#!/usr/bin/python3
"""Recipe: tile the windows on a desktop into a grid using the WM's own snap
shortcut (Cinnamon Super+Left / Super+Right), verified by geometry."""
import sys, time, os
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'lib'))
import xdo
from rec import chk

VERSION = 4
DESCRIPTION = "Tile windows by snapping with Super+Left/Right, verify width <= half screen"
INPUTS = {"desktop": "1"}
SCREEN_W = 3840


def run(desktop='1'):
    xdo.switch_desktop(int(desktop))
    desk = int(desktop)
    wins = [w for w in xdo.list_windows() if w['desk'] == desk and w['w'] > 200 and w['h'] > 200
            and 'nemo-desktop' not in w['title']]
    chk(len(wins) > 0, 'no windows to arrange')
    out = []
    for i, w in enumerate(wins):
        xdo.activate(w['id'])
        # snap the opposite way first so a previously snapped window is released
        xdo.chord(['Super_L', 'Right' if i % 2 == 0 else 'Left'], hold=0.04)
        time.sleep(0.5)
        xdo.chord(['Super_L', 'Left' if i % 2 == 0 else 'Right'], hold=0.04)
        time.sleep(0.9)
        cur = [q for q in xdo.list_windows() if q['id'] == w['id']]
        chk(bool(cur), f'window disappeared during tiling: {w["title"]}')
        c = cur[0]
        chk(c['w'] <= SCREEN_W // 2 + 90,
            f'window did not snap: {w["title"][:40]} is {c["w"]}x{c["h"]} at {c["x"]},{c["y"]}')
        out.append((w['title'][:24], c['x'], c['y'], c['w'], c['h']))
    return {'snapped': out}
