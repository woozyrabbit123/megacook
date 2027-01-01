#!/usr/bin/python3
"""Recipe: open the Big Z Firefox window (launch via desktop search if needed),
navigate to a URL, select-all copy the page text and return it — GUI only."""
import sys, time, os
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'lib'))
import xdo
from rec import chk

VERSION = 2
DESCRIPTION = "Launch/find BigZ Firefox (Super search), open URL, select-all copy page text"
OUT_DIR = os.path.expanduser("~/bigz-work/recipes")
OUTPUT = os.path.join(OUT_DIR, "last_page.txt")
INPUTS = {"url": "https://example.com", "out": OUTPUT}


def find_ff():
    for w in xdo.list_windows():
        if w['desk'] == 1 and ('BigZ' in w['title'] or 'Mozilla Firefox' in w['title']):
            return w
    return None


def run(url='https://example.com', out=OUTPUT):
    xdo.switch_desktop(1)
    w = find_ff()
    if w is None:
        xdo.chord(['Super_L'], hold=0.1); time.sleep(1.0)
        xdo.type_text('bigz', per_char=0.05); time.sleep(0.8)
        xdo.chord(['Return'])
        for _ in range(25):
            time.sleep(0.6)
            w = find_ff()
            if w:
                break
        chk(w is not None, 'BigZ Firefox window did not appear after launcher search')
    xdo.wm('-i', '-r', w['wid'], '-b', 'add,maximized_vert,maximized_horz')
    time.sleep(0.4)
    xdo.activate(w['id'])
    before = [q['title'] for q in xdo.list_windows() if q['id'] == w['id']]
    xdo.chord(['ctrl', 'l']); time.sleep(0.2); xdo.chord(['ctrl', 'a'])
    xdo.type_text(url, per_char=0.004)
    xdo.chord(['Return'])
    # check: title changed OR (same URL reloaded) still leaves a real page title
    loaded = False
    for _ in range(30):
        time.sleep(0.6)
        cur = [q['title'] for q in xdo.list_windows() if q['id'] == w['id']]
        if cur and 'about:blank' not in cur[0].lower() and 'New Tab' not in cur[0]:
            loaded = True
            break
    chk(loaded, 'navigation left a blank/new-tab window (' + str([q['title'] for q in xdo.list_windows() if q['id'] == w['id']]) + ')')
    time.sleep(1.2)
    xdo.click(1800, 1300); time.sleep(0.3)
    xdo.chord(['ctrl', 'a']); xdo.chord(['ctrl', 'c']); time.sleep(0.6)
    text = xdo.get_clip()
    chk(len(text) > 300, f'copied page text too short ({len(text)} chars)')
    open(out, 'w').write(text)
    return {'chars': len(text), 'file': out, 'title': [q['title'] for q in xdo.list_windows() if q['id'] == w['id']][0][:80]}
