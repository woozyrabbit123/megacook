#!/usr/bin/python3
"""Recipe: in the existing BigZ Firefox window, open a new tab, read the page via
select-all copy, then close the tab — and prove every step."""
import sys, time, os
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'lib'))
import xdo
from rec import chk

VERSION = 1
DESCRIPTION = "New tab in existing BigZ Firefox, copy page text, close the tab (checked)"
OUT_DIR = os.path.expanduser("~/bigz-work/recipes")
OUTPUT = os.path.join(OUT_DIR, "last_tab.txt")
INPUTS = {"url": "https://example.com", "out": OUTPUT}


def find_ff():
    for w in xdo.list_windows():
        if w['desk'] == 1 and ('BigZ' in w['title'] or 'Mozilla Firefox' in w['title']):
            return w
    return None


def tab_count_title(wid):
    return [q['title'] for q in xdo.list_windows() if q['id'] == wid]


def run(url='https://example.com', out=OUTPUT):
    xdo.switch_desktop(1)
    w = find_ff()
    chk(w is not None, 'BigZ Firefox window not found — run open_url_read first')
    xdo.activate(w['id'])
    t_before = tab_count_title(w['id'])[0]
    xdo.chord(['ctrl', 't']); time.sleep(0.4)
    xdo.chord(['ctrl', 'l']); time.sleep(0.2)
    xdo.type_text(url, per_char=0.004)
    xdo.chord(['Return'])
    ok = False
    for _ in range(30):
        time.sleep(0.6)
        cur = tab_count_title(w['id'])[0]
        if cur != t_before and 'New Tab' not in cur:
            ok = True; break
    chk(ok, f'new tab title never changed (title={tab_count_title(w["id"])})')
    xdo.click(1800, 1300); time.sleep(0.3)
    xdo.chord(['ctrl', 'a']); xdo.chord(['ctrl', 'c']); time.sleep(0.6)
    text = xdo.get_clip()
    chk(len(text) > 300, f'copied text too short ({len(text)})')
    open(out, 'w').write(text)
    xdo.chord(['ctrl', 'w']); time.sleep(0.6)
    after = tab_count_title(w['id'])[0]
    chk(after == t_before, f'tab did not close (title now {after})')
    return {'chars': len(text), 'file': out, 'title': after[:80]}
