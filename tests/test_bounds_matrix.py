"""Tests for sparta.initial_generation.bounds_matrix."""

import numpy as np
import pytest
from rdkit import Chem

from sparta import Reaction
from sparta.initial_generation.bounds_matrix import (
    _generate_reaction_conformers_single,
    _select_coverage,
    _subset_rmsd,
    generate_initial_conformers,
)

REACTANT_SMILES = "[F:1][F:2].[Cl:3][Cl:4]"
PRODUCT_SMILES = "[F:1][Cl:3].[F:2][Cl:4]"


def test_subset_rmsd_removes_rigid_translation_and_rotation():
    coords = np.array([
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [1.0, 1.0, 0.0],
        [4.0, 5.0, 6.0],
    ])
    rotation = np.array([
        [0.0, -1.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0],
    ])
    moved = coords @ rotation + np.array([7.0, -3.0, 2.0])

    assert _subset_rmsd(coords, moved, [0, 1, 2]) < 1.0e-12


def test_coverage_rmsd_uses_only_connectivity_changing_atoms():
    base = np.array([
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [1.0, 1.0, 0.0],
        [0.0, 0.0, 1.0],
    ])
    peripheral_change = base.copy()
    peripheral_change[3] = [10.0, 10.0, 10.0]
    center_change = base.copy()
    center_change[2] = [2.0, 0.0, 0.0]

    records = [
        {"id": "anchor", "reactant_coords": base, "product_coords": base},
        {"id": "peripheral", "reactant_coords": peripheral_change,
         "product_coords": peripheral_change},
        {"id": "center", "reactant_coords": center_change,
         "product_coords": center_change},
    ]
    mol = Chem.MolFromSmiles("CCCC")

    selected = _select_coverage(
        records, 2, 0.1, mol, mol, rmsd_atom_indices=[0, 1, 2])

    assert [record["id"] for record in selected] == ["anchor", "center"]


def test_coverage_backfills_near_duplicates_by_score():
    base = np.array([
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [1.0, 1.0, 0.0],
    ])
    duplicate = base.copy()
    distinct = base.copy()
    distinct[2] = [2.0, 0.0, 0.0]
    records = [
        {"id": "anchor", "reactant_coords": base, "product_coords": base},
        {"id": "best_duplicate", "reactant_coords": duplicate,
         "product_coords": duplicate},
        {"id": "distinct", "reactant_coords": distinct,
         "product_coords": distinct},
    ]
    mol = Chem.MolFromSmiles("CCC")

    selected = _select_coverage(
        records, 3, 0.1, mol, mol, rmsd_atom_indices=[0, 1, 2])

    assert [record["id"] for record in selected] == [
        "anchor", "distinct", "best_duplicate",
    ]


@pytest.fixture(scope="module")
def rxn():
    return Reaction(
        reactant_smiles=REACTANT_SMILES,
        product_smiles=PRODUCT_SMILES,
        n_conformers=2,
        n_seeds=1,
        stretch_factors=1.5,
        top_k=2,
        n_images=3,
    )


# ---------------------------------------------------------------------------
# _generate_reaction_conformers_single
# ---------------------------------------------------------------------------

class TestGenerateSingle:
    def test_returns_four_values(self, rxn):
        result = _generate_reaction_conformers_single(rxn, stretch_factor=1.5, seed=0)
        assert len(result) == 4

    def test_mols_are_rdkit_mol(self, rxn):
        reac_mol, prod_mol, _, _ = _generate_reaction_conformers_single(
            rxn, stretch_factor=1.5, seed=0
        )
        assert isinstance(reac_mol, Chem.Mol)
        assert isinstance(prod_mol, Chem.Mol)

    def test_reactant_has_conformers(self, rxn):
        reac_mol, _, _, _ = _generate_reaction_conformers_single(
            rxn, stretch_factor=1.5, seed=0
        )
        assert reac_mol.GetNumConformers() >= 1

    def test_product_has_conformers(self, rxn):
        _, prod_mol, _, _ = _generate_reaction_conformers_single(
            rxn, stretch_factor=1.5, seed=0
        )
        assert prod_mol.GetNumConformers() >= 1

    def test_conformer_counts_match(self, rxn):
        reac_mol, prod_mol, _, _ = _generate_reaction_conformers_single(
            rxn, stretch_factor=1.5, seed=0
        )
        assert reac_mol.GetNumConformers() == prod_mol.GetNumConformers()

    def test_bounds_matrices_correct_shape(self, rxn):
        _, _, reac_bm, prod_bm = _generate_reaction_conformers_single(
            rxn, stretch_factor=1.5, seed=0
        )
        n = rxn.reactant_mol.GetNumAtoms()
        assert reac_bm.shape == (n, n)
        assert prod_bm.shape == (n, n)

    def test_bounds_matrix_not_all_zeros(self, rxn):
        _, _, reac_bm, _ = _generate_reaction_conformers_single(
            rxn, stretch_factor=1.5, seed=0
        )
        assert np.any(reac_bm != 0)

    def test_uses_cached_base_bm(self, rxn):
        """Two calls should use the same base BM (reactant_base_bm is unchanged)."""
        _, _, bm1, _ = _generate_reaction_conformers_single(rxn, stretch_factor=1.5, seed=0)
        _, _, bm2, _ = _generate_reaction_conformers_single(rxn, stretch_factor=1.5, seed=0)
        # The returned BMs should be identical across calls with same parameters
        np.testing.assert_array_equal(bm1, bm2)

    def test_different_stretch_factors_give_different_bm(self, rxn):
        _, _, bm_1_5, _ = _generate_reaction_conformers_single(rxn, stretch_factor=1.5, seed=0)
        _, _, bm_2_0, _ = _generate_reaction_conformers_single(rxn, stretch_factor=2.0, seed=0)
        # Bounds matrices should differ because target lengths differ
        assert not np.allclose(bm_1_5, bm_2_0)

    def test_coords_are_finite(self, rxn):
        reac_mol, prod_mol, _, _ = _generate_reaction_conformers_single(
            rxn, stretch_factor=1.5, seed=0
        )
        for conf in reac_mol.GetConformers():
            pos = conf.GetPositions()
            assert np.all(np.isfinite(pos))
        for conf in prod_mol.GetConformers():
            pos = conf.GetPositions()
            assert np.all(np.isfinite(pos))


# ---------------------------------------------------------------------------
# generate_initial_conformers
# ---------------------------------------------------------------------------

class TestGenerateInitialConformers:
    @pytest.fixture(scope="class")
    def rxn_with_conformers(self):
        r = Reaction(
            reactant_smiles=REACTANT_SMILES,
            product_smiles=PRODUCT_SMILES,
            n_conformers=1,
            n_seeds=1,
            stretch_factors=1.5,
            top_k=1,
            n_images=3,
        )
        return generate_initial_conformers(r)

    def test_returns_reaction(self, rxn_with_conformers):
        assert isinstance(rxn_with_conformers, Reaction)

    def test_all_conformers_populated(self, rxn_with_conformers):
        assert len(rxn_with_conformers.all_conformers) > 0

    def test_top_k_conformers_populated(self, rxn_with_conformers):
        assert len(rxn_with_conformers.top_k_conformers) > 0

    def test_top_k_leq_total(self, rxn_with_conformers):
        assert len(rxn_with_conformers.top_k_conformers) <= len(
            rxn_with_conformers.all_conformers
        )

    def test_top_k_leq_k(self, rxn_with_conformers):
        assert len(rxn_with_conformers.top_k_conformers) <= rxn_with_conformers.top_k

    def test_conformer_dicts_have_required_keys(self, rxn_with_conformers):
        required = {
            "reactant_coords", "product_coords",
            "reactant_bounds_matrix", "product_bounds_matrix",
            "stretch_factor", "seed", "score",
        }
        for c in rxn_with_conformers.all_conformers:
            assert required.issubset(c.keys())

    def test_conformer_scores_are_finite(self, rxn_with_conformers):
        for c in rxn_with_conformers.all_conformers:
            assert np.isfinite(c["score"])

    def test_conformers_sorted_by_score(self, rxn_with_conformers):
        scores = [c["score"] for c in rxn_with_conformers.all_conformers]
        assert scores == sorted(scores)

    def test_bounds_matrices_stored_in_conformer(self, rxn_with_conformers):
        c = rxn_with_conformers.all_conformers[0]
        n = rxn_with_conformers.reactant_mol.GetNumAtoms()
        assert c["reactant_bounds_matrix"].shape == (n, n)
        assert c["product_bounds_matrix"].shape == (n, n)

    def test_parallel_generation_populates_conformers(self):
        r = Reaction(
            reactant_smiles=REACTANT_SMILES,
            product_smiles=PRODUCT_SMILES,
            n_conformers=1,
            n_seeds=2,
            stretch_factors=1.5,
            top_k=2,
            n_images=3,
        )

        generate_initial_conformers(r, n_workers=2)

        assert len(r.all_conformers) > 0
        assert len(r.top_k_conformers) > 0


# ---------------------------------------------------------------------------
# Pairwise distance windows in the base bounds matrices
# ---------------------------------------------------------------------------

# Water is a spectator: atom 4 = O (map 5), atoms 5, 6 = its H (maps 6, 7).
CAT_REACTANT_SMILES = "[F:1][F:2].[Cl:3][Cl:4].[O:5]([H:6])[H:7]"
CAT_PRODUCT_SMILES = "[F:1][Cl:3].[F:2][Cl:4].[O:5]([H:6])[H:7]"
F_O_WINDOW = (0, 4, 2.6, 3.0)


def _windowed(**kwargs):
    defaults = dict(
        reactant_smiles=CAT_REACTANT_SMILES,
        product_smiles=CAT_PRODUCT_SMILES,
        n_conformers=2,
        n_seeds=1,
        stretch_factors=1.5,
        top_k=2,
        n_images=3,
    )
    defaults.update(kwargs)
    return Reaction(**defaults)


def _upper(bm, i, j):
    return bm[min(i, j), max(i, j)]


def _lower(bm, i, j):
    return bm[max(i, j), min(i, j)]


class TestDistanceWindows:
    def test_window_present_in_both_smoothed_matrices(self):
        r = _windowed(distance_windows=[F_O_WINDOW])
        i, j, lo, hi = F_O_WINDOW
        for bm in r.base_bms_for_config(0):
            assert lo <= _lower(bm, i, j) <= _upper(bm, i, j) <= hi

    def test_window_order_of_atoms_does_not_matter(self):
        forward = _windowed(distance_windows=[F_O_WINDOW])
        backward = _windowed(distance_windows=[(4, 0, 2.6, 3.0)])
        for a, b in zip(forward.base_bms_for_config(0), backward.base_bms_for_config(0)):
            np.testing.assert_array_equal(a, b)

    def test_windows_stack_with_the_catalyst_leash(self):
        leashed = _windowed(catalyst_bias=1.0, catalyst_atoms=[4], tether_anchor=4)
        both = _windowed(catalyst_bias=1.0, catalyst_atoms=[4], tether_anchor=4,
                         distance_windows=[(1, 5, 2.0, 2.5)])
        ((anchor, target),) = both._tether_configs()[0]
        radius = Reaction._LEASH_R_NEAR
        for plain_bm, bm in zip(leashed.base_bms_for_config(0), both.base_bms_for_config(0)):
            assert _upper(plain_bm, anchor, target) <= radius
            assert _upper(bm, anchor, target) <= radius
            assert 2.0 <= _lower(bm, 1, 5) <= _upper(bm, 1, 5) <= 2.5

    def test_windows_apply_to_every_tether_config(self):
        r = _windowed(catalyst_bias=0.5, catalyst_atoms=[4], tether_anchor=[4, 5],
                      distance_windows=[F_O_WINDOW])
        assert r.n_tether_configs == 2
        i, j, lo, hi = F_O_WINDOW
        for config_idx in range(2):
            for bm in r.base_bms_for_config(config_idx):
                assert lo <= _lower(bm, i, j) <= _upper(bm, i, j) <= hi

    def test_lower_only_window_keeps_the_existing_upper_bound(self):
        plain = _windowed()
        r = _windowed(distance_windows=[(0, 4, 3.5, None)])
        for plain_bm, bm in zip(plain.base_bms_for_config(0), r.base_bms_for_config(0)):
            assert _lower(bm, 0, 4) >= 3.5
            assert _upper(bm, 0, 4) == _upper(plain_bm, 0, 4)

    def test_infeasible_window_is_refused_by_name(self):
        # F1...O within 2.1 A but F1...H6 at least 5 A: O-H is ~1 A, so the
        # triangle inequality cannot hold. The second window is the one to blame.
        with pytest.raises(ValueError, match=r"\(0, 5, 5\.0, 5\.5\)"):
            _windowed(distance_windows=[(0, 4, 2.0, 2.1), (0, 5, 5.0, 5.5)])

    @pytest.mark.parametrize("window", [
        (0, 0, 1.0, 2.0),       # same atom
        (0, 7, 1.0, 2.0),       # out of range
        (-1, 2, 1.0, 2.0),      # negative index
        (0, 4, 3.0, 2.0),       # lower above upper
        (0, 4, -1.0, 2.0),      # negative lower
        (0, 4, 1.0, float("inf")),
    ])
    def test_malformed_window_is_refused(self, window):
        with pytest.raises(ValueError, match="distance_windows"):
            _windowed(distance_windows=[window])

    def test_no_windows_leave_the_base_matrices_untouched(self):
        for windows in (None, []):
            r = _windowed(distance_windows=windows)
            reac_bm, prod_bm = r.base_bms_for_config(0)
            assert reac_bm is r.reactant_base_bm
            assert prod_bm is r.product_base_bm
            assert r.n_tether_configs == 1

    def test_no_windows_leave_the_leashed_matrices_unchanged(self):
        default = _windowed(catalyst_bias=0.5, catalyst_atoms=[4], tether_anchor=4)
        empty = _windowed(catalyst_bias=0.5, catalyst_atoms=[4], tether_anchor=4,
                          distance_windows=[])
        for a, b in zip(default.base_bms_for_config(0), empty.base_bms_for_config(0)):
            np.testing.assert_array_equal(a, b)

    def test_embedded_pairs_satisfy_the_windows(self):
        r = _windowed(distance_windows=[F_O_WINDOW])
        generate_initial_conformers(r)
        i, j, lo, hi = F_O_WINDOW
        assert r.all_conformers
        tol = 0.15
        for record in r.all_conformers:
            for coords in (record["reactant_coords"], record["product_coords"]):
                d = float(np.linalg.norm(coords[i] - coords[j]))
                assert lo - tol <= d <= hi + tol
