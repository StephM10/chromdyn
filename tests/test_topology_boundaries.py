import pytest

from chromdyn import TopologyGenerator


@pytest.mark.parametrize(
    "lengths,per_res,sizes,bond_count",
    [
        ([2], 3, [2], 1),
        ([3, 2], 3, [3, 2], 3),
        ([8], 3, [3, 3, 2], 7),
        ([6], 3, [3, 3], 5),
    ],
)
def test_short_and_remainder_residues_preserve_chain_bonds(
    lengths, per_res, sizes, bond_count
):
    gen = TopologyGenerator()
    gen.gen_top(lengths, atoms_per_residue=per_res)
    assert [len(list(r.atoms())) for r in gen.topology.residues()] == sizes
    assert gen.topology.getNumBonds() == bond_count
    for a, b in gen.topology.bonds():
        assert a is not None and b is not None
        assert a.residue.chain is b.residue.chain
    for chain in gen.topology.chains():
        names = [r.name for r in chain.residues()]
        assert len(set(names)) == len(names)


def test_arbitrary_single_type_name_is_preserved():
    gen = TopologyGenerator()
    gen.gen_top([2], types="long chromatin type")
    assert gen.atom_types == ["long chromatin type"] * 2


def test_nonpositive_residue_size_is_rejected():
    with pytest.raises(ValueError, match="atoms_per_residue"):
        TopologyGenerator().gen_top([2], atoms_per_residue=0)


def test_single_row_type_file_keeps_full_label(tmp_path):
    types = tmp_path / "types.txt"
    types.write_text("1 domainABC\n")
    gen = TopologyGenerator()
    gen.gen_top([1], types=str(types))
    assert gen.atom_types == ["domainABC"]
    assert next(gen.topology.atoms()).element == "domainABC"


def test_self_avoiding_walk_accepts_fractional_lattice_spacing():
    import numpy as np
    from chromdyn import config_generator

    path, _ = config_generator().get_config("saw3d", 20, step_size=0.25)
    assert np.unique(path, axis=0).shape == (20, 3)
    np.testing.assert_allclose(np.linalg.norm(np.diff(path, axis=0), axis=1), 0.25)


def test_regeneration_and_failed_validation_preserve_existing_topologies():
    gen = TopologyGenerator()
    gen.gen_top([3])
    first = gen.topology
    gen.gen_top([4], isRing=[1])
    assert first.getNumAtoms() == 3 and first.getNumBonds() == 2
    assert gen.topology.getNumAtoms() == gen.topology.getNumBonds() == 4
    with pytest.raises(ValueError, match="isRing"):
        gen.gen_top([3, 2], isRing=[1])
    assert gen.topology.getNumAtoms() == 4
