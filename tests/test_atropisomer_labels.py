"""Atropisomer axes: R/S labels on the bond, and references signed from the label.

The R/S <-> P/M mapping (Ra = M, Sa = P) is checked against published crystal
structures of enantiopure BINOL. Each was co-crystallised with
(R,R)-1,2-cyclohexanediamine, whose two known stereocentres confirm that the
coordinates are in the correct hand.
"""

from pathlib import Path

import numpy as np
import pytest
from rdkit import Chem
from rdkit.Chem import AllChem, rdDetermineBonds

from sparta import cheminformatics
from sparta.stereochemistry import (
    atropisomer_axis_value,
    atropisomer_stereo_matches,
    atropisomer_stereo_references,
    label_atropisomer_axes,
    parse_atropisomer_axes,
)

DATA = Path(__file__).parent / "data"

# Axis = maps 11-12 (C1-C1').  Ortho atoms: O-bearing C2 (map 2 / 13) and C8a (10 / 21).
BINOL = "[OH:1][c:2]1[cH:3][cH:4][c:5]2[cH:6][cH:7][cH:8][cH:9][c:10]2[c:11]1-[c:12]1[c:13]([OH:14])[cH:15][cH:16][c:17]2[cH:18][cH:19][cH:20][cH:21][c:22]12"
BINOL_AXIS = (11, 12)
DACH = "NC1CCCCC1N"


def _mirror(coords):
    mirrored = np.array(coords, dtype=float)
    mirrored[:, 0] *= -1.0
    return mirrored


def _crystal_fragments(path):
    """Return the crystal's heavy-atom fragments with bond orders from templates."""
    raw = Chem.MolFromXYZFile(str(path))
    rdDetermineBonds.DetermineConnectivity(raw)
    templates = [Chem.MolFromSmiles(BINOL), Chem.MolFromSmiles(DACH)]
    out = {}
    for frag in Chem.GetMolFrags(raw, asMols=True, sanitizeFrags=False):
        heavy = Chem.RemoveHs(frag, sanitize=False)
        for name, template in zip(("binol", "dach"), templates):
            if template.GetNumAtoms() == heavy.GetNumAtoms():
                out[name] = AllChem.AssignBondOrdersFromTemplate(template, heavy)
    return out


def _binol_crystal_coords(path):
    """Crystal coordinates of BINOL, in the atom order of the mapped BINOL SMILES."""
    frags = _crystal_fragments(path)
    dach = Chem.Mol(frags["dach"])
    Chem.AssignStereochemistryFrom3D(dach)
    labels = [a.GetProp("_CIPCode") for a in dach.GetAtoms() if a.HasProp("_CIPCode")]
    assert labels == ["R", "R"], "co-crystallised (R,R)-diamine fixes the hand"

    template = Chem.MolFromSmiles(BINOL)
    binol = frags["binol"]
    match = binol.GetSubstructMatch(template)
    assert len(match) == template.GetNumAtoms()
    positions = binol.GetConformer().GetPositions()
    return np.array([positions[match[i]] for i in range(template.GetNumAtoms())])


def _labelled(smiles, axis, label):
    return label_atropisomer_axes(Chem.MolFromSmiles(smiles), {axis: label})


class TestCrystalStructureMapping:
    """Gate for Ra = M / Sa = P: real (R)- and (S)-BINOL geometries."""

    @pytest.mark.parametrize(
        "path, label, other",
        [
            (DATA / "cod_2008095_R_binol.xyz", "R", "S"),
            (DATA / "cod_2008096_S_binol.xyz", "S", "R"),
        ],
    )
    def test_label_matches_published_geometry_and_not_its_mirror(self, path, label, other):
        coords = _binol_crystal_coords(path)
        refs = atropisomer_stereo_references(_labelled(BINOL, BINOL_AXIS, label), coords)
        wrong = atropisomer_stereo_references(_labelled(BINOL, BINOL_AXIS, other), coords)

        assert len(refs) == 1
        # Independent CIP check: Ra is M (negative high-priority torsion), Sa is P.
        a, b = (i - 1 for i in BINOL_AXIS)
        torsion = _oxygen_ortho_torsion(Chem.MolFromSmiles(BINOL), coords, a, b)
        assert (torsion < 0.0) == (label == "R")
        assert atropisomer_stereo_matches(coords, refs)
        assert not atropisomer_stereo_matches(_mirror(coords), refs)
        assert not atropisomer_stereo_matches(coords, wrong)

    def test_label_gives_cip_helicity(self):
        """Ra is reported by RDKit's CIP labeler as M, Sa as P."""
        r = _labelled(BINOL, BINOL_AXIS, "R")
        s = _labelled(BINOL, BINOL_AXIS, "S")
        bond_r = r.GetBondBetweenAtoms(10, 11)
        bond_s = s.GetBondBetweenAtoms(10, 11)
        assert bond_r.GetStereo() != bond_s.GetStereo()
        from rdkit.Chem import rdCIPLabeler

        for mol, expected in ((r, "M"), (s, "P")):
            copy = Chem.Mol(mol)
            for atom in copy.GetAtoms():
                atom.SetAtomMapNum(0)
            rdCIPLabeler.AssignCIPLabels(copy)
            assert copy.GetBondBetweenAtoms(10, 11).GetProp("_CIPCode") == expected


def _mapped(smiles):
    mol = Chem.MolFromSmiles(smiles)
    for atom in mol.GetAtoms():
        atom.SetAtomMapNum(atom.GetIdx() + 1)
    return Chem.MolToSmiles(mol, canonical=False)


def _oxygen_ortho_torsion(mol, coords, a, b):
    """sin of the torsion between the O-bearing ortho carbons on each axis end.

    In BINOL-type axes the ortho carbon carrying oxygen (O,C,C) outranks the ring
    fusion carbon (C,C,C) by CIP, so this is the high-priority torsion: > 0 is P.
    """

    def top(atom_idx, partner):
        others = [n for n in mol.GetAtomWithIdx(atom_idx).GetNeighbors() if n.GetIdx() != partner]
        with_o = [n.GetIdx() for n in others if any(x.GetSymbol() == "O" for x in n.GetNeighbors())]
        assert len(with_o) == 1
        return with_o[0]

    return atropisomer_axis_value(coords, a, b, top(a, b), top(b, a))


# 3,3'-Ph2-BINOL phosphoric acid: the axis sits inside the 7-membered O-P-O ring.
CPA = _mapped("OP1(=O)Oc2c(-c3ccccc3)cc3ccccc3c2-c2c(O1)c(-c1ccccc1)cc1ccccc21")
CPA_AXIS = (20, 21)


class TestRingAxis:
    def test_cpa_axis_is_the_binaphthyl_bond(self):
        mol = Chem.MolFromSmiles(CPA)
        a, b = (i - 1 for i in CPA_AXIS)
        bond = mol.GetBondBetweenAtoms(a, b)
        assert bond is not None and bond.IsInRingSize(7)
        assert {n.GetSymbol() for n in mol.GetAtomWithIdx(a).GetNeighbors()} == {"C"}

    def test_labels_give_opposite_signs_independent_of_embedding(self):
        r = Chem.AddHs(_labelled(CPA, CPA_AXIS, "R"))
        s = _labelled(CPA, CPA_AXIS, "S")
        cids = AllChem.EmbedMultipleConfs(r, 20, randomSeed=7)
        a, b = (i - 1 for i in CPA_AXIS)

        expected = []
        for cid in cids:
            coords = r.GetConformer(cid).GetPositions()
            ref_r = atropisomer_stereo_references(r, coords)
            ref_s = atropisomer_stereo_references(s, coords[: s.GetNumAtoms()])
            assert len(ref_r) == len(ref_s) == 1
            assert ref_r[0].sign == -ref_s[0].sign
            assert ref_r[0].sign == atropisomer_stereo_references(r, r.GetConformer(cids[0]).GetPositions())[0].sign
            is_m = _oxygen_ortho_torsion(r, coords, a, b) < 0.0
            assert atropisomer_stereo_matches(coords, ref_r) == is_m
            expected.append(is_m)

        # ETKDG does not honour a ring axis, so both atropisomers turn up.
        assert any(expected) and not all(expected)


OPEN_CHAIN = {
    "BINOL": (BINOL, BINOL_AXIS),
    "dichloro-dimethylbiphenyl": (_mapped("Clc1cccc(C)c1-c1c(Cl)cccc1C"), (8, 9)),
    "BINOL mono-methyl ether": (_mapped("COc1ccc2ccccc2c1-c1c(O)ccc2ccccc12"), (12, 13)),
}


class TestOpenChainAxes:
    """ETKDG honours an open-chain label, so the label sign equals the old coords sign."""

    @pytest.mark.parametrize("name", sorted(OPEN_CHAIN))
    def test_references_match_label_embeddings_only(self, name):
        smiles, axis = OPEN_CHAIN[name]
        for label, other in (("R", "S"), ("S", "R")):
            mol = Chem.AddHs(_labelled(smiles, axis, label))
            wrong = Chem.AddHs(_labelled(smiles, axis, other))
            cids = list(AllChem.EmbedMultipleConfs(mol, 20, randomSeed=11))
            assert len(cids) == 20
            for cid in cids:
                coords = mol.GetConformer(cid).GetPositions()
                (ref,) = atropisomer_stereo_references(mol, coords)
                (wrong_ref,) = atropisomer_stereo_references(wrong, coords)
                # Same as deriving the sign from the (label-honouring) conformer.
                assert ref.sign == np.sign(ref.value)
                assert ref.axis == tuple(i - 1 for i in axis)
                assert atropisomer_stereo_matches(coords, [ref])
                assert not atropisomer_stereo_matches(coords, [wrong_ref])


class TestLabelling:
    def test_unmapped_mol_falls_back_to_index_plus_one(self):
        unmapped = Chem.MolFromSmiles(BINOL)
        for atom in unmapped.GetAtoms():
            atom.SetAtomMapNum(0)
        by_index = label_atropisomer_axes(unmapped, {BINOL_AXIS: "R"})
        by_map = _labelled(BINOL, BINOL_AXIS, "R")
        a, b = (i - 1 for i in BINOL_AXIS)
        assert by_index.GetBondBetweenAtoms(a, b).GetStereo() == by_map.GetBondBetweenAtoms(a, b).GetStereo()

    def test_make_mol_with_explicit_hs_is_labelled_by_map(self):
        mol = cheminformatics.make_mol(Chem.MolToSmiles(Chem.AddHs(Chem.MolFromSmiles(BINOL)), canonical=False))
        labelled = label_atropisomer_axes(mol, {BINOL_AXIS: "R"})
        (ref,) = atropisomer_stereo_references(labelled, np.zeros((mol.GetNumAtoms(), 3)))
        assert ref.axis == (10, 11)

    def test_unlabelled_axis_is_left_alone_and_input_not_mutated(self):
        mol = Chem.MolFromSmiles(BINOL)
        out = label_atropisomer_axes(mol, {BINOL_AXIS: None})
        for m in (mol, out):
            assert m.GetBondBetweenAtoms(10, 11).GetStereo() == Chem.BondStereo.STEREONONE
        label_atropisomer_axes(mol, {BINOL_AXIS: "S"})
        assert mol.GetBondBetweenAtoms(10, 11).GetStereo() == Chem.BondStereo.STEREONONE

    def test_missing_map_in_mapped_mol_is_refused_not_guessed(self):
        partly_mapped = Chem.MolFromSmiles(BINOL)
        partly_mapped.GetAtomWithIdx(11).SetAtomMapNum(0)  # map 12 is gone
        with pytest.raises(ValueError):
            label_atropisomer_axes(partly_mapped, {BINOL_AXIS: "R"})

    @pytest.mark.parametrize(
        "axes",
        [
            {(1, 2): "R"},  # O-C: terminal O
            {BINOL_AXIS: "X"},
            {(11, 99): "R"},
            {(2, 11): "R"},  # aromatic ring bond
        ],
    )
    def test_bad_axes_are_refused(self, axes):
        with pytest.raises(ValueError):
            label_atropisomer_axes(Chem.MolFromSmiles(BINOL), axes)

    def test_coords_disagreeing_with_label_are_logged_and_label_wins(self, capsys, monkeypatch):
        coords = _binol_crystal_coords(DATA / "cod_2008095_R_binol.xyz")
        mol = _labelled(BINOL, BINOL_AXIS, "R")
        monkeypatch.setenv("SPARTA_STEREO_DEBUG", "1")
        (ref,) = atropisomer_stereo_references(mol, _mirror(coords))
        assert "using the label" in capsys.readouterr().out
        assert ref.margin > 0.0
        assert atropisomer_stereo_matches(coords, [ref], require_margin=True)
        assert not atropisomer_stereo_matches(_mirror(coords), [ref])


# A CPA spectator next to HBr addition to ethylene (substrate maps 38-41).
CPA_RXN_REACTANT = CPA + ".[CH2:38]=[CH2:39].[H:40][Br:41]"
CPA_RXN_PRODUCT = CPA + ".[H:40][CH2:38][CH2:39][Br:41]"


def _cpa_reaction(axes):
    from sparta import Reaction

    return Reaction(CPA_RXN_REACTANT, CPA_RXN_PRODUCT, atropisomer_axes=axes)


class TestReactionAxes:
    """``Reaction(atropisomer_axes=...)`` labels every mol it builds from SMILES."""

    def test_labelled_cpa_axis_gives_declared_reference_on_both_sides(self):
        r = _cpa_reaction({CPA_AXIS: "R"})
        s = _cpa_reaction({CPA_AXIS: "S"})
        axis = tuple(i - 1 for i in CPA_AXIS)
        for rxn in (r, s):
            assert [ref.axis for ref in rxn.reactant_atropisomer_refs] == [axis]
            assert [ref.axis for ref in rxn.product_atropisomer_refs] == [axis]
        assert r.reactant_atropisomer_refs[0].sign == r.product_atropisomer_refs[0].sign
        assert r.reactant_atropisomer_refs[0].sign == -s.reactant_atropisomer_refs[0].sign

        # Ra = M: the reference matches exactly the embeddings with a negative
        # high-priority (O-bearing ortho) torsion, whatever conformer 0 was.
        cpa = Chem.AddHs(Chem.MolFromSmiles(CPA))
        cids = AllChem.EmbedMultipleConfs(cpa, 12, randomSeed=3)
        n = r.reactant_mol.GetNumAtoms()
        seen = set()
        for cid in cids:
            coords = np.zeros((n, 3))
            coords[:37] = cpa.GetConformer(cid).GetPositions()[:37]
            is_m = _oxygen_ortho_torsion(cpa, coords, *axis) < 0.0
            seen.add(is_m)
            for refs in (r.reactant_atropisomer_refs, r.product_atropisomer_refs):
                assert atropisomer_stereo_matches(coords, refs) == is_m
            assert atropisomer_stereo_matches(coords, s.reactant_atropisomer_refs) == (not is_m)
        assert seen == {True, False}

    def test_unlabelled_axis_gives_no_reference(self):
        rxn = _cpa_reaction({CPA_AXIS: None})
        assert rxn.reactant_atropisomer_refs == []
        assert rxn.product_atropisomer_refs == []

    def test_no_axes_keeps_smiles_labels_unchanged(self):
        from sparta import Reaction

        biaryl = Chem.MolFromSmiles(OPEN_CHAIN["dichloro-dimethylbiphenyl"][0])
        biaryl.GetBondBetweenAtoms(7, 8).SetStereo(Chem.BondStereo.STEREOATROPCW)
        cx = Chem.MolToCXSmiles(biaryl)
        # Recorded from faa169d, before atropisomer_axes existed. (1, 9) are the
        # C-Cl ortho carbons, so the CIP descriptor choice left these unchanged.
        before = dict(axis=(7, 8), descriptor_atoms=(1, 9), label="CW", sign=1.0)
        for axes in (None, {}):
            rxn = Reaction(cx, cx, atropisomer_axes=axes)
            for refs in (rxn.reactant_atropisomer_refs, rxn.product_atropisomer_refs):
                (ref,) = refs
                assert {k: getattr(ref, k) for k in before} == before
        assert _cpa_reaction(None).reactant_atropisomer_refs == []

    def test_axis_missing_on_one_side_is_refused_naming_the_side(self):
        from sparta import Reaction

        with pytest.raises(ValueError, match="product side"):
            Reaction(BIARYL, BIARYL.replace("-", "."), atropisomer_axes={BIARYL_AXIS: "R"})


class TestMakeMolAxes:
    def test_make_mol_labels_declared_axis_after_renumbering(self):
        # Written out of map order: make_mol must renumber before labelling.
        smiles = Chem.MolToSmiles(Chem.MolFromSmiles(BINOL), rootedAtAtom=15)
        assert not smiles.startswith("[OH:1]")
        r = cheminformatics.make_mol(smiles, {BINOL_AXIS: "R"})
        s = cheminformatics.make_mol(smiles, {BINOL_AXIS: "S"})
        coords = _binol_crystal_coords(DATA / "cod_2008095_R_binol.xyz")
        assert atropisomer_stereo_matches(coords, atropisomer_stereo_references(r, coords))
        assert not atropisomer_stereo_matches(coords, atropisomer_stereo_references(s, coords))
        assert atropisomer_stereo_references(cheminformatics.make_mol(smiles), coords) == []


# Open-chain biaryl (maps 1-16, axis 8-9) next to HBr addition to ethylene.
BIARYL, BIARYL_AXIS = OPEN_CHAIN["dichloro-dimethylbiphenyl"]
BIARYL_RXN_REACTANT = BIARYL + ".[CH2:17]=[CH2:18].[H:19][Br:20]"
BIARYL_RXN_PRODUCT = BIARYL + ".[H:19][CH2:17][CH2:18][Br:20]"


class TestOpenChainAxisInReaction:
    @pytest.mark.parametrize("label", ["R", "S"])
    def test_reference_conformer_and_ts_guesses_carry_declared_axis(self, label):
        from sparta import Reaction

        rxn = Reaction(
            BIARYL_RXN_REACTANT,
            BIARYL_RXN_PRODUCT,
            atropisomer_axes={BIARYL_AXIS: label},
            n_conformers=4,
            n_images=3,
            top_k=4,
        )
        (ref,) = rxn.reactant_atropisomer_refs
        # The per-fragment re-parse in generate_conformer keeps the label, so
        # ETKDG embeds the declared atropisomer for the reference conformer.
        assert atropisomer_stereo_matches(rxn.reac_ref_coords, rxn.reactant_atropisomer_refs)
        assert atropisomer_stereo_matches(rxn.prod_ref_coords, rxn.product_atropisomer_refs)

        # Independent of SPARTA's sign rule: Ra = M, i.e. the Cl-Cl torsion
        # (Cl ortho outranks CH3 ortho) is negative for R.
        a, b = (i - 1 for i in BIARYL_AXIS)
        cl = [i for i in range(16) if rxn.reactant_mol.GetAtomWithIdx(i).GetSymbol() == "Cl"]
        cl_a = next(n.GetIdx() for n in rxn.reactant_mol.GetAtomWithIdx(a).GetNeighbors()
                    if any(x.GetIdx() in cl for x in n.GetNeighbors()))
        cl_b = next(n.GetIdx() for n in rxn.reactant_mol.GetAtomWithIdx(b).GetNeighbors()
                    if any(x.GetIdx() in cl for x in n.GetNeighbors()))

        rxn.generate_initial_conformers()
        assert rxn.top_k_conformers
        for pair in rxn.top_k_conformers:
            assert atropisomer_stereo_matches(pair["reactant_coords"], rxn.reactant_atropisomer_refs)
            assert atropisomer_stereo_matches(pair["product_coords"], rxn.product_atropisomer_refs)
            torsion = atropisomer_axis_value(pair["reactant_coords"], a, b, cl_a, cl_b)
            assert (torsion < 0.0) == (label == "R")


class TestParseAtropisomerAxes:
    def test_labelled_and_unlabelled_axes(self):
        assert parse_atropisomer_axes("25-26:R; 40-41 ;8-9:s") == {
            (25, 26): "R",
            (40, 41): None,
            (8, 9): "S",
        }

    @pytest.mark.parametrize("raw", [None, "", "  "])
    def test_empty_cell_means_no_axes(self, raw):
        assert parse_atropisomer_axes(raw) is None

    @pytest.mark.parametrize(
        "raw", ["25", "25-26:X", "a-b", "25-26-27", "25-26:R:S", "8-9:R; 8-9:S", "8-9:R; 9-8"]
    )
    def test_malformed_entries_are_refused(self, raw):
        with pytest.raises(ValueError):
            parse_atropisomer_axes(raw)


class TestAxisAwayFromReaction:
    """An axis whose atoms or ortho neighbours change bonds is refused."""

    # Ortho carbon c2 (axis end 8) swaps its Cl:1 for Br:17.
    ORTHO_REACTANT = BIARYL + ".[Br:17][Br:18]"
    ORTHO_PRODUCT = BIARYL.replace("[Cl:1][c:2]", "[Br:17][c:2]") + ".[Cl:1][Br:18]"
    # Meta carbon c3 swaps its H:17 for Br:18; c2's own bonds are unchanged.
    META_BIARYL = BIARYL.replace("[cH:3]", "[c:3]([H:17])")
    META_REACTANT = META_BIARYL + ".[Br:18][Br:19]"
    META_PRODUCT = BIARYL.replace("[cH:3]", "[c:3]([Br:18])") + ".[H:17][Br:19]"

    @pytest.mark.parametrize("label", ["R", None])
    def test_ortho_neighbour_bond_change_is_refused(self, label):
        from sparta import Reaction

        with pytest.raises(ValueError, match="8-9"):
            Reaction(self.ORTHO_REACTANT, self.ORTHO_PRODUCT, atropisomer_axes={BIARYL_AXIS: label})

    def test_change_further_away_is_accepted(self):
        from sparta import Reaction

        rxn = Reaction(self.META_REACTANT, self.META_PRODUCT, atropisomer_axes={BIARYL_AXIS: "R"})
        assert rxn.changing_bonds
        assert len(rxn.reactant_atropisomer_refs) == 1


# Small 6,6'-dimethyl-3,3'-diphenyl biphenol phosphoric acid (autocats Stage 2 catalyst).
SMALL_CPA = "O=P1(O)Oc2c(-c3ccccc3)ccc(C)[c:1]2-[c:2]2c(C)ccc(-c4ccccc4)c2O1"


# Legacy CIP ranks put propenyl above CH(CH3)CH=CH2 on axis end 13; true CIP
# (duplicate atoms rank below H) reverses that. Axis maps 13-14.
LEGACY_CIP_DISAGREES = (_mapped("C(C)=Cc1cccc(C(C)C=C)c1-c1c(C(C)=C)cccc1C(C)C=C"), (13, 14))


def _axis_case(name):
    if name == "CPA":
        return CPA, CPA_AXIS
    if name == "legacy CIP disagrees":
        return LEGACY_CIP_DISAGREES
    return OPEN_CHAIN[name]


class TestCanonicalDescriptor:
    """A reference's (descriptor_atoms, sign) depends only on the molecule, not on its neighbours."""

    @pytest.mark.parametrize("name", ["BINOL", "dichloro-dimethylbiphenyl", "CPA", "legacy CIP disagrees"])
    @pytest.mark.parametrize("label", ["R", "S"])
    def test_same_reference_alone_and_after_combine_mols(self, name, label):
        smiles, axis = _axis_case(name)
        mol = _labelled(smiles, axis, label)
        (alone,) = atropisomer_stereo_references(mol, np.zeros((mol.GetNumAtoms(), 3)))
        for other in (Chem.MolFromSmiles(SMALL_CPA), Chem.MolFromSmiles("C=C.Br")):
            combined = Chem.CombineMols(other, mol)
            off = other.GetNumAtoms()
            (ref,) = atropisomer_stereo_references(combined, np.zeros((combined.GetNumAtoms(), 3)))
            assert tuple(i - off for i in ref.axis) == alone.axis
            assert tuple(i - off for i in ref.descriptor_atoms) == alone.descriptor_atoms
            assert ref.sign == alone.sign

    @pytest.mark.parametrize(
        "name", ["BINOL", "dichloro-dimethylbiphenyl", "BINOL mono-methyl ether", "CPA", "legacy CIP disagrees"]
    )
    def test_ra_is_always_negative_whatever_the_atom_order(self, name):
        """Sign is the high-priority torsion's: Ra = M = -1, Sa = P = +1 (crystal-gated above)."""
        smiles, axis = _axis_case(name)
        base = Chem.MolFromSmiles(smiles)
        rng = np.random.default_rng(0)
        for _ in range(8):
            # Atom maps travel with the atoms, so the label still names the same axis.
            order = [int(i) for i in rng.permutation(base.GetNumAtoms())]
            shuffled = Chem.RenumberAtoms(base, order)
            for label, expected in (("R", -1.0), ("S", 1.0)):
                mol = label_atropisomer_axes(shuffled, {axis: label})
                (ref,) = atropisomer_stereo_references(mol, np.zeros((mol.GetNumAtoms(), 3)))
                assert ref.sign == expected
