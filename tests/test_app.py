"""The program as an application of its own: what a double click does, and how it ends."""
import json
import re
import threading
import time
import urllib.error
import urllib.request

import pytest

from aperiodic import app, gui
from aperiodic.__main__ import parser


@pytest.fixture
def at_home(tmp_path, monkeypatch):
    monkeypatch.setattr(app.Path, "home", classmethod(lambda cls: tmp_path))
    return tmp_path


def test_the_folder_is_made_once_with_the_examples(at_home):
    folder = app.home()
    job = folder / "examples" / "pbso4" / "xray.yaml"
    assert folder == at_home / "Aperiodic" and job.exists()
    job.unlink()
    assert app.home() == folder and not job.exists()            # what is deleted stays deleted


def test_what_it_was_started_with(at_home, monkeypatch, capsys):
    opened = []
    monkeypatch.setattr(app.gui, "main", lambda target, p, **k: opened.append((target, k)) or 0)
    assert app.main([]) == 0 and opened[-1] == (at_home / "Aperiodic", {"may_quit": True})
    job = str(at_home / "Aperiodic" / "examples" / "modulated_magnet" / "job.yaml")
    assert app.main([job]) == 0 and opened[-1][0] == job        # dropped on the icon
    assert app.main(["check", job]) == 0 and len(opened) == 2
    assert "R1" in capsys.readouterr().out


def asked(address, name, **given):
    base, key = re.match(r"(http://[^/]+)/\?key=(.+)", address).groups()
    q = urllib.request.Request(f"{base}/api/{name}", json.dumps(given).encode(), {"X-Key": key})
    with urllib.request.urlopen(q, timeout=10) as r:
        return json.load(r)


@pytest.mark.parametrize("may", [True, False])
def test_quit_ends_only_the_application(at_home, monkeypatch, may):
    address = []
    monkeypatch.setattr(gui.webbrowser, "open", address.append)
    held = {}
    monkeypatch.setattr("socket.getfqdn", lambda *a: time.sleep(60))   # as on some Macs
    make = gui.server
    monkeypatch.setattr(gui, "server", lambda *a: held.setdefault("server", make(*a)))
    t = threading.Thread(target=gui.main, args=(app.home(), parser()), kwargs={"may_quit": may},
                         daemon=True)
    t.start()
    for _ in range(100):
        if address:
            break
        time.sleep(.05)
    assert asked(address[0], "begin")["may_quit"] is may
    with urllib.request.urlopen(address[0].replace("/?", "/manual?"), timeout=10) as r:
        assert b"<title>Aperiodic: the manual</title>" in r.read()
    if may:
        asked(address[0], "quit")
        t.join(5)
        assert not t.is_alive()
        return
    with pytest.raises(urllib.error.HTTPError):
        asked(address[0], "quit")
    assert t.is_alive()
    held["server"].shutdown()
    t.join(5)
