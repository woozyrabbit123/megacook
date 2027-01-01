#!/usr/bin/python3
"""Recipe: launch an app through the desktop's own search (Super key), GUI only."""
import sys, time, os
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'lib'))
import xdo
from rec import chk

VERSION = 1
DESCRIPTION = "Launch any app via Super-key desktop search and verify its window appears"
INPUTS = {"query": "calculator", "expect": "Calculator", "desktop": "1"}


def run(query='calculator', expect='Calculator', desktop='1'):
    desk = int(desktop)
    xdo.switch_desktop(desk)
    xdo.chord(['Super_L'], hold=0.1); time.sleep(0.9)
    xdo.type_text(query, per_char=0.05); time.sleep(0.9)
    xdo.chord(['Return'])
    w = None
    for _ in range(25):
        time.sleep(0.6)
        for q in xdo.list_windows():
            if q['desk'] == desk and expect.lower() in q['title'].lower():
                w = q; break
        if w:
            break
    chk(w is not None, f'no window matching {expect!r} on desktop {desk} after launching {query!r}')
    return {'window': w['wid'], 'title': w['title'][:80]}
