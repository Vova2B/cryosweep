"""0.8.0 schema/discovery contract (D14): every probe has a schema name, `analyze:hc` is a
deprecated alias, every need carries a unit (or an explicit unitless marker), and the
not-computed fit fields say so in the schema instead of looking like missing data."""
import io, json
from contextlib import redirect_stdout, redirect_stderr

import pytest

from cryosweep_cli.__main__ import main
from cryosweep_core.schema import get_schema, SCHEMA_NAMES


def _cli(*args):
    out, err = io.StringIO(), io.StringIO()
    with redirect_stdout(out), redirect_stderr(err):
        code = main(list(args))
    return code, out.getvalue(), err.getvalue()


@pytest.mark.parametrize("name", ["analyze:acms", "analyze:tto", "analyze:heatcapacity"])
def test_every_probe_has_a_schema(name):
    assert name in SCHEMA_NAMES
    code, out, _ = _cli("schema", name)
    assert code == 0
    assert "properties" in json.loads(out)


def test_hc_alias_warns_and_matches_heatcapacity():
    code, out, err = _cli("schema", "analyze:hc")
    assert code == 0
    assert json.loads(out) == get_schema("analyze:heatcapacity")
    assert "deprecated" in err and "analyze:heatcapacity" in err


def test_needs_carry_units():
    code, out, _ = _cli("probes")
    probes = json.loads(out)["data"]["probes"] if "data" in json.loads(out) else json.loads(out)["probes"]
    needs = [n for p in probes for n in p["needs"]]
    assert needs
    missing = [n["key"] for n in needs if n.get("units") is None]
    assert not missing, missing


def test_fit_fields_not_computed_are_documented():
    props = get_schema("fit")["properties"]
    assert "not computed" in props["chi2_red"]["description"]
    assert "covariance" in props and "description" in props["covariance"]
