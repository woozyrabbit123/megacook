from megacook.backup import backup, list_backups
from megacook.config import DEFAULT_TEMPLATE, validate


def write_config(cfg, tmp_path, keep):
    path = tmp_path / "config.toml"
    text = DEFAULT_TEMPLATE.read_text().replace(
        'state_dir = "~/.local/state/megacook"', f'state_dir = "{cfg["server"]["state_dir"]}"')
    text = text.replace('dir = "~/.local/state/megacook/backups"', f'dir = "{tmp_path / "backups"}"')
    path.write_text(text)
    cfg["backup"] = {"dir": str(tmp_path / "backups"), "keep": keep}
    return path


STAMP = 1700000000.0


def make_backups(cfg, tmp_path, keep, count):
    config_path = write_config(cfg, tmp_path, keep)
    cfg = validate(cfg)
    made = []
    for _ in range(count):
        made.append(backup(cfg, config_path, clock=lambda: STAMP))
    return cfg, made


def test_keep_one_same_second_prune_keeps_newest(cfg, store, tmp_path):
    cfg, made = make_backups(cfg, tmp_path, keep=1, count=3)
    newest = made[-1]
    assert newest.is_dir()
    listed = list_backups(cfg)
    assert listed == [newest]
    assert len(listed) == 1


def test_keep_two_same_second_prune_keeps_newest_two(cfg, store, tmp_path):
    cfg, made = make_backups(cfg, tmp_path, keep=2, count=4)
    newest, second = made[-1], made[-2]
    assert newest.is_dir()
    assert second.is_dir()
    listed = list_backups(cfg)
    assert listed == [second, newest]
    assert len(listed) == 2
    assert not made[0].exists()
    assert not made[1].exists()


def test_keep_ten_same_second_positive_control(cfg, store, tmp_path):
    cfg, made = make_backups(cfg, tmp_path, keep=10, count=3)
    assert [p.name for p in made] == [
        "20231114T221320Z", "20231114T221320Z-000", "20231114T221320Z-001"]
    assert all(p.is_dir() for p in made)
    assert list_backups(cfg) == made
