#!/usr/bin/python3
"""Recipe: trusted-input round trip — type a sentinel into a real field with XTEST,
copy it back and compare. Proves synthetic typing actually landed (no JS-set text)."""
import sys, time, os
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'lib'))
import xdo
from rec import chk

VERSION = 1
DESCRIPTION = "Type a sentinel via XTest into the Firefox address bar, copy it back, compare"
INPUTS = {"sentinel": "bigz-roundtrip-token"}


def run(sentinel='bigz-roundtrip-token'):
    xdo.switch_desktop(1)
    w = None
    for q in xdo.list_windows():
        if q['desk'] == 1 and ('BigZ' in q['title'] or 'Mozilla Firefox' in q['title']):
            w = q; break
    chk(w is not None, 'BigZ Firefox window not found')
    xdo.activate(w['id'])
    xdo.chord(['ctrl', 'l']); time.sleep(0.25)
    xdo.chord(['ctrl', 'a'])
    xdo.type_text(sentinel, per_char=0.01)
    time.sleep(0.2)
    xdo.chord(['ctrl', 'a']); xdo.chord(['ctrl', 'c']); time.sleep(0.4)
    got = xdo.get_clip().strip()
    xdo.chord(['Escape'])
    chk(sentinel in got, f'typed text did not round-trip (clipboard={got!r})')
    return {'sentinel': sentinel, 'roundtrip': got[:80]}
