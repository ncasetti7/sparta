"""Batch CLI: per-row ``atropisomer_axes`` column."""

import importlib.util
from pathlib import Path

import pytest

_SPEC = importlib.util.spec_from_file_location(
    "process_reactions_from_file",
    Path(__file__).parent.parent / "workflows" / "process_reactions_from_file.py",
)
cli = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(cli)


class TestParseAtropisomerAxes:
    def test_labelled_and_unlabelled_axes(self):
        assert cli._parse_atropisomer_axes("25-26:R; 40-41 ;8-9:s") == {
            (25, 26): "R",
            (40, 41): None,
            (8, 9): "S",
        }

    @pytest.mark.parametrize("raw", [None, "", "  "])
    def test_empty_cell_means_no_axes(self, raw):
        assert cli._parse_atropisomer_axes(raw) is None

    @pytest.mark.parametrize(
        "raw", ["25", "25-26:X", "a-b", "25-26-27", "25-26:R:S", "8-9:R; 8-9:S", "8-9:R; 9-8"]
    )
    def test_malformed_entries_are_refused(self, raw):
        with pytest.raises(ValueError):
            cli._parse_atropisomer_axes(raw)


# Open-chain biaryl (maps 1-16, axis 8-9) next to HBr addition to ethylene.
BIARYL = (
    "[Cl:1][c:2]1[cH:3][cH:4][cH:5][c:6]([CH3:7])[c:8]1-[c:9]1[c:10]([Cl:11])"
    "[cH:12][cH:13][cH:14][c:15]1[CH3:16]"
)
REACTANT = BIARYL + ".[CH2:17]=[CH2:18].[H:19][Br:20]"
PRODUCT = BIARYL + ".[H:19][CH2:17][CH2:18][Br:20]"

CFG = dict(
    n_conformers=2, n_seeds=1, stretch_factors=1.5, top_k=1, n_images=3,
    catalyst_bias=0.0, tether_mode="center", diversity_rmsd=0.5,
    selection="coverage", score_cap=3.0,
)
ALIGN = dict(neb_steps=2, max_iterations=1, n_workers=1)


def _run(row, cfg=CFG):
    save_conformers, conformer_dir = False, None
    find_optimal_stretch, stretch_start, stretch_step, max_stretch = False, 1.0, 0.1, 3.0
    n_workers, total = 1, 1
    task = (
        0, row, cfg, ALIGN, save_conformers, conformer_dir,
        find_optimal_stretch, stretch_start, stretch_step, max_stretch,
        n_workers, total,
    )
    _, out, _ = cli._process_reaction(task)
    return out


class TestRowAxes:
    def test_row_axes_reach_the_reaction(self):
        # Axis 1-2 (Cl-C) is not an atropisomer axis: refused only if passed on.
        row = dict(reactant_smiles=REACTANT, product_smiles=PRODUCT, atropisomer_axes="1-2:R")
        out = _run(row)
        assert out["status"].startswith("error:") and "atropisomer_axes" in out["status"]

    def test_labelled_axis_row_runs(self):
        row = dict(reactant_smiles=REACTANT, product_smiles=PRODUCT, atropisomer_axes="8-9:R")
        assert _run(row)["status"] == "ok"

    def test_malformed_cell_is_a_row_error(self):
        row = dict(reactant_smiles=REACTANT, product_smiles=PRODUCT, atropisomer_axes="8:R")
        assert _run(row)["status"].startswith("error:")


class TestConfigDefaultAxes:
    def _cfg(self, argv):
        return cli._merge_config(cli._build_parser().parse_args(["in.csv", *argv]))

    def test_flag_sets_default_and_row_column_overrides_it(self):
        cfg = self._cfg(["--atropisomer-axes", "1-2:R"])
        assert cfg["atropisomer_axes"] == "1-2:R"
        bad_default = dict(reactant_smiles=REACTANT, product_smiles=PRODUCT)
        assert _run(bad_default, {**CFG, **cfg})["status"].startswith("error:")
        overridden = dict(bad_default, atropisomer_axes="8-9:R")
        assert _run(overridden, {**CFG, **cfg})["status"] == "ok"

    def test_config_file_key_is_read(self, tmp_path):
        config = tmp_path / "c.json"
        config.write_text('{"atropisomer_axes": "8-9:S"}')
        assert self._cfg(["--config", str(config)])["atropisomer_axes"] == "8-9:S"
        assert self._cfg([])["atropisomer_axes"] is None
