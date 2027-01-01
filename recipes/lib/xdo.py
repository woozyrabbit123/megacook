#!/usr/bin/python3
"""Big Z demo input library: XTEST key/click + Gtk clipboard + wmctrl helpers."""
import subprocess
import time

from Xlib import X, XK, display
from Xlib.ext import xtest

_d = display.Display(':0')


def _sync(s=0.02):
    _d.sync()
    if s:
        time.sleep(s)


def keycode(keysym_name):
    ks = XK.string_to_keysym(keysym_name)
    kc = _d.keysym_to_keycode(ks)
    return kc, ks


def chord(parts, hold=0.0, after=0.03):
    """parts like ['ctrl','shift','t'] or ['Super_L'] or ['Return']."""
    codes = []
    for p in parts:
        name = {'ctrl': 'Control_L', 'shift': 'Shift_L', 'alt': 'Alt_L',
                'super': 'Super_L'}.get(p.lower(), p)
        kc, ks = keycode(name)
        if not kc:
            raise ValueError(f'no keycode for {p}')
        shift = _d.keycode_to_keysym(kc, 0) != ks
        codes.append((kc, shift))
    for kc, shift in codes:
        if shift:
            xtest.fake_input(_d, X.KeyPress, _d.keysym_to_keycode(XK.string_to_keysym('Shift_L')))
        xtest.fake_input(_d, X.KeyPress, kc)
        _sync(0.012)
    if hold:
        time.sleep(hold)
    for kc, shift in reversed(codes):
        xtest.fake_input(_d, X.KeyRelease, kc)
        if shift:
            xtest.fake_input(_d, X.KeyRelease, _d.keysym_to_keycode(XK.string_to_keysym('Shift_L')))
        _sync(0.012)
    _sync(after)


SHIFTED = {'!': '1', '@': '2', '#': '3', '$': '4', '%': '5', '^': '6', '&': '7',
           '*': '8', '(': '9', ')': '0', '_': 'minus', '+': 'equal', ':': 'semicolon',
           '"': 'apostrophe', '<': 'comma', '>': 'period', '?': 'slash', '|': 'backslash',
           '{': 'bracketleft', '}': 'bracketright'}
PLAIN = {' ': 'space', '-': 'minus', '=': 'equal', '[': 'bracketleft', ']': 'bracketright',
         ';': 'semicolon', "'": 'apostrophe', ',': 'comma', '.': 'period', '/': 'slash',
         '\\': 'backslash', '`': 'grave', '\n': 'Return'}


def type_text(text, per_char=0.008, after=0.05):
    shift_kc = _d.keysym_to_keycode(XK.string_to_keysym('Shift_L'))
    for ch in text:
        shift = False
        if ch in SHIFTED:
            name = SHIFTED[ch]; shift = True
        elif ch in PLAIN:
            name = PLAIN[ch]
        elif ch.isupper():
            name = ch.lower(); shift = True
        elif ch.isalnum():
            name = ch
        else:
            continue
        ks = XK.string_to_keysym(name)
        kc = _d.keysym_to_keycode(ks)
        if not kc:
            continue
        if shift:
            xtest.fake_input(_d, X.KeyPress, shift_kc)
        xtest.fake_input(_d, X.KeyPress, kc)
        xtest.fake_input(_d, X.KeyRelease, kc)
        if shift:
            xtest.fake_input(_d, X.KeyRelease, shift_kc)
        _d.sync()
        time.sleep(per_char)
    time.sleep(after)


def click(x, y, button=1, after=0.1, double=False):
    xtest.fake_input(_d, X.MotionNotify, x=int(x), y=int(y))
    _sync(0.05)
    for _ in range(2 if double else 1):
        xtest.fake_input(_d, X.ButtonPress, button)
        _sync(0.02)
        xtest.fake_input(_d, X.ButtonRelease, button)
        _sync(0.05)
    _sync(after)


def set_clip(text):
    import gi
    gi.require_version('Gtk', '3.0')
    from gi.repository import Gtk, Gdk
    cb = Gtk.Clipboard.get(Gdk.SELECTION_CLIPBOARD)
    cb.set_text(text, -1)
    cb.store()
    for _ in range(30):
        while Gtk.events_pending():
            Gtk.main_iteration()
        time.sleep(0.01)


def get_clip():
    import gi
    gi.require_version('Gtk', '3.0')
    from gi.repository import Gtk, Gdk
    cb = Gtk.Clipboard.get(Gdk.SELECTION_CLIPBOARD)
    return cb.wait_for_text() or ''


def wm(*args):
    return subprocess.run(['wmctrl'] + list(args), capture_output=True, text=True).stdout


def list_windows():
    out = []
    for ln in wm('-l', '-G').splitlines():
        p = ln.split(None, 8)
        if len(p) < 8:
            continue
        wid, desk, x, y, w, h, host, rest = p[0], p[1], int(p[2]), int(p[3]), int(p[4]), int(p[5]), p[6], p[7] if len(p) > 8 else ''
        title = ln.split(None, 7)[-1] if len(p) >= 8 else ''
        # recompute title
        parts = ln.split(None, 7)
        title = parts[7] if len(parts) > 7 else ''
        out.append(dict(id=int(wid, 16), wid=wid, desk=int(desk), x=x, y=y, w=w, h=h, title=title, host=parts[6] if len(parts) > 6 else ''))
    return out


def activate(wid):
    wm('-i', '-a', hex(wid) if isinstance(wid, int) else wid)
    time.sleep(0.25)


def move_resize(wid, x, y, w, h, desk=1):
    wm('-i', '-r', hex(wid) if isinstance(wid, int) else wid,
       '-e', f'0,{x},{y},{w},{h}', '-t', str(desk))
    time.sleep(0.25)


def switch_desktop(n):
    wm('-s', str(n))
    time.sleep(0.4)


def window_geometry(wid):
    wid_s = hex(wid) if isinstance(wid, int) else wid
    for w in list_windows():
        if hex(w['id']) == wid_s:
            return w
    return None


if __name__ == '__main__':
    import sys
    cmd = sys.argv[1]
    if cmd == 'test-super':
        switch_desktop(1)
        chord(['Super_L'], hold=0.1)
        time.sleep(1.0)
        type_text('firefox', per_char=0.05)
        time.sleep(0.8)
        print('windows before enter:', [w['title'] for w in list_windows() if w['desk'] == 1])
        chord(['Return'])
        time.sleep(5)
        print('after:', [(w['wid'], w['title'], w['x'], w['y'], w['w'], w['h']) for w in list_windows() if w['desk'] == 1])
