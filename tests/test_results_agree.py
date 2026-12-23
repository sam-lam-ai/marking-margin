"""The settings and the results in git must describe the same model and the same rules.

Parity and the bad inputs can't see this: both of their sides read web/settings.json.
"""
import json

from marker.config import RESULTS, ROOT
from marker.textrules import RULES


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


SETTINGS = read(ROOT / "web" / "settings.json")


def test_the_exported_run_is_the_sites_run():
    assert read(RESULTS / "eight_bit.json")["run"] == read(ROOT / "eval" / "newtopic_settings.json")["site_run"]


def test_every_result_is_about_the_file_in_the_settings():
    found = {name: read(RESULTS / f"{name}.json")["model_sha256"] for name in ("eight_bit", "parity", "bad_inputs")}
    trained = read(RESULTS / "browser_speed.json")["trained"]
    found |= {f"browser_speed, headed={row['headed']}": row["model_sha256"] for row in trained}
    assert found == dict.fromkeys(found, SETTINGS["model"]["sha256"])


def test_the_settings_hold_the_rules_of_the_code():
    assert SETTINGS["rules"] == RULES
