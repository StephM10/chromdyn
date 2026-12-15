import numpy as np
from chromdyn.topology import TopologyGenerator
from chromdyn.chromatin_dynamics import ChromatinDynamics

def test_hetero_mass_radius(tmp_path):
    # 1. Generate topology
    top_gen = TopologyGenerator()
    chain_lens = [10]
    top_gen.gen_top(chain_lens=chain_lens, types="A")

    # 2. Setup masses and radii
    num_particles = sum(chain_lens)
    rng = np.random.default_rng(2026)
    masses = rng.uniform(1.0, 2.0, size=num_particles)
    radii = rng.uniform(0.5, 1.0, size=num_particles)
    sigmas = radii * 2.0  # Just an example
    
    # 3. Initialize Dynamics
    # This should work after our modification
    sim = ChromatinDynamics(
        topology=top_gen.topology,
        name="test_hetero",
        output_dir=str(tmp_path),
        mass=masses,
        platform_name="Reference",
        console_stream=False
    )
    
    # 4. Add forcefield with varying radii
    # This should work after our modification
    sim.force_field_manager.add_self_avoidance(radii=radii)
    sim.force_field_manager.add_LJ_repulsion(radii=sigmas)
    
    # 5. Setup simulation to test if OpenMM accepts the custom parameters
    sim.simulation_setup(
        integrator="langevin",
        temperature=120.0,
        timestep=0.01,
        friction=0.1,
        save_pos=False,
        save_energy=False,
        save_forcefield=True,
        stability_check=False
    )
    
    # Take 1 step to ensure everything compiles and runs
    sim.run(n_steps=1, verbose=True, report=False)
    positions = sim.simulation.context.getState(getPositions=True).getPositions(asNumpy=True)
    assert np.all(np.isfinite(positions._value))
    
    print("Test passed! Heterogeneous mass and radius correctly executed.")

if __name__ == "__main__":
    import tempfile
    with tempfile.TemporaryDirectory() as tmp_path:
        test_hetero_mass_radius(tmp_path)


def test_mass_quantities_and_scalar_arrays(tmp_path):
    from openmm import unit

    gen = TopologyGenerator()
    gen.gen_top([2])
    for value, expected in [(1.5 * unit.amu, [1.5, 1.5]), (np.array(2.), [2., 2.]),
                            (np.array([1., 3.]) * unit.dalton, [1., 3.])]:
        sim = ChromatinDynamics(gen.topology, mass=value, platform_name="Reference",
                                output_dir=tmp_path, write_logs=False)
        try:
            actual = [sim.system.getParticleMass(i).value_in_unit(unit.dalton) for i in range(2)]
            np.testing.assert_array_equal(actual, expected)
        finally:
            sim.close()


def test_original_positional_force_groups(tmp_path):
    gen = TopologyGenerator()
    gen.gen_top([2])
    sim = ChromatinDynamics(gen.topology, platform_name="Reference", output_dir=tmp_path,
                            write_logs=False)
    try:
        ff = sim.force_field_manager
        ff.add_self_avoidance(4., 5., 1., 3)
        ff.add_LJ_repulsion(1., 7)
        assert [f.getForceGroup() for f in sim.system.getForces()] == [3, 7]
    finally:
        sim.close()


def test_heterogeneous_force_report(tmp_path):
    from openmm import CustomExternalForce

    gen = TopologyGenerator()
    gen.gen_top([2])
    sim = ChromatinDynamics(gen.topology, platform_name="Reference", output_dir=tmp_path,
                            write_logs=False)
    try:
        ff = sim.force_field_manager
        ff.add_self_avoidance(radii=[.4, .7])
        sim.simulation_setup(init_struct=np.array([[0., 0., 0.], [1., 0., 0.]]),
                             save_energy=False, save_pos=False, stability_check=False)
        report = (tmp_path / "ChromatinDynamics_forcefield.txt").read_text()
        assert "full_r_rep_array: [0.4, 0.7]" in report
        assert "Cutoff (nm)" in report and "5.0000" in report
        ext = CustomExternalForce("x*k")
        ext.addPerParticleParameter("k")
        ext.addParticle(1, [7.])
        lines = sim.reporters["forcefield"]._force_block(ext, "external")
        assert "Per-particle param: k = 7.0" in "\n".join(lines)
    finally:
        sim.close()
