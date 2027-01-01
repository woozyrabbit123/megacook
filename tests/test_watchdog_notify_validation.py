"""notify() must refuse forged/multi-field sd_notify datagrams.

A single datagram carrying several newline-separated fields lets any
caller that interpolates untrusted text into a message forge
READY/WATCHDOG/STOPPING and defeat the health gating in
start_watchdog.  Validation is fail-closed: return False, create no
socket, send nothing.
"""
import socket

import pytest

from megacook import watchdog


class FakeSock:
    instances = []

    def __init__(self, *args, **kwargs):
        self.addr = None
        self.sent = []
        self.closed = False
        FakeSock.instances.append(self)

    def settimeout(self, value):
        self.timeout = value

    def connect(self, addr):
        self.addr = addr

    def sendall(self, data):
        self.sent.append(data)

    def close(self):
        self.closed = True


@pytest.fixture
def fake_socket(monkeypatch):
    FakeSock.instances = []
    monkeypatch.setattr(socket, "socket", FakeSock)
    return FakeSock


GOOD_ENV = {"NOTIFY_SOCKET": "@/run/systemd/notify"}


@pytest.mark.parametrize("message", [
    "READY=1\nWATCHDOG=1\nSTOPPING=1",   # forged extra fields
    "STATUS=ok\nREADY=1",
    "READY=1\r\nWATCHDOG=1",
    "READY=1\rWATCHDOG=1",
    "READY=1\x00WATCHDOG=1",
    "STATUS=bad\x07bell",
    "STATUS=bad\x1b[31mred",
    "STATUS=bad\x7fdel",
    "STATUS=bad\x85nel",
    "READY=1\n",                          # trailing newline: empty 2nd field
    "\nREADY=1",
    "",                                   # empty datagram
    "READY",                              # no value separator
    "=1",                                 # empty key
    "ready=1",                            # sd_notify keys are uppercase
    "READY 1=1",
    " READY=1",
    "1READY=1",
    "READY-=1",
    "READY=1\x0bWATCHDOG=1",              # vertical tab is a control char
    "K" * 65 + "=1",                      # absurd key length
    "STATUS=" + "x" * 4096,               # over the total-size bound
    "STATUS=" + "é" * 2048,               # bound is bytes, not characters
])
def test_notify_refuses_forged_or_malformed_messages(fake_socket, message):
    assert watchdog.notify(message, env=GOOD_ENV) is False
    assert fake_socket.instances == []  # no socket created, nothing sent


@pytest.mark.parametrize("addr", [
    "@",                                  # empty abstract name
    "\x00",                               # empty abstract name, NUL form
    "\x00bad\nname",
    "\x00" + "x" * 108,
    "@bad\nname",
    "@bad\x00name",
    "@bad\x07name",
    "/run/systemd/notify\nREADY=1",
    "/run/systemd/\x00notify",
    "relative/notify.sock",               # systemd gives absolute or @abstract
    "./notify.sock",
    " " + "/run/systemd/notify",
    "/" + "x" * 107,                      # over sun_path (108 incl. NUL)
    "@" + "x" * 108,                      # abstract name over sun_path
    "/" + "é" * 54,                       # bound is bytes, not characters
    "/run/\ud800notify",                  # unencodable
])
def test_notify_refuses_malformed_socket_address(fake_socket, addr):
    assert watchdog.notify("READY=1", env={"NOTIFY_SOCKET": addr}) is False
    assert fake_socket.instances == []


@pytest.mark.parametrize("message,addr,wire_addr", [
    ("READY=1", "@/run/systemd/notify", "\0/run/systemd/notify"),
    ("WATCHDOG=1", "@wd", "\0wd"),
    ("STOPPING=1", "/run/systemd/notify", "/run/systemd/notify"),
    ("STATUS=plain text", "@wd", "\0wd"),
    ("STATUS=phase 2: a=b, c=d", "@wd", "\0wd"),   # '=' allowed in value
    ("STATUS=", "@wd", "\0wd"),                    # empty value, single field
    ("X_CUSTOM_1=on", "@wd", "\0wd"),
    ("STATUS=" + "x" * (4096 - len("STATUS=")), "@wd", "\0wd"),  # at bound
    ("READY=1", "/" + "x" * 106, "/" + "x" * 106),                # at bound
    ("READY=1", "@" + "x" * 107, "\0" + "x" * 107),               # at bound
    ("WATCHDOG=1", "\0wd", "\0wd"),  # leading-NUL abstract form (existing callers)
])
def test_notify_sends_well_formed_field_byte_identically(
        fake_socket, message, addr, wire_addr):
    assert watchdog.notify(message, env={"NOTIFY_SOCKET": addr}) is True
    assert len(fake_socket.instances) == 1
    sock = fake_socket.instances[0]
    assert sock.addr == wire_addr
    assert sock.sent == [message.encode()]
    assert sock.closed is True
