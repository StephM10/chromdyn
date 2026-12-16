import os

import numpy as np
import pytest
from openmm import Context, Platform, System, Vec3

from chromdyn import ChromatinDynamics, TopologyGenerator
from chromdyn.integrators import MultiTemperatureActiveBrownianIntegrator


@pytest.mark.parametrize("temperature", [[], [[1]], [1, -1], [np.nan], [np.inf]])
def test_invalid_temperatures(temperature):
    with pytest.raises(ValueError, match="Temperature"):
        MultiTemperatureActiveBrownianIntegrator(temperature)


def simulation(tmp_path):
    gen = TopologyGenerator()
    gen.gen_top([2])
    return ChromatinDynamics(gen.topology, platform_name="Reference", write_logs=False,
                             console_stream=False, output_dir=tmp_path)


@pytest.mark.parametrize("temperature", [[120.], [120., 240., 360.]])
def test_temperature_count_checked_before_context(tmp_path, temperature):
    sim = simulation(tmp_path)
    try:
        with pytest.raises(ValueError, match="Temperature sequence length"):
            sim.simulation_setup(init_struct=np.zeros((2, 3)),
                                 integrator="multi-temperature-active-brownian",
                                 temperature=temperature)
        assert sim.simulation is None
    finally:
        sim.close()


@pytest.mark.parametrize("temperature", [120., [0., 240.], [0., 0.]])
def test_simulation_with_stability_and_activity(tmp_path, temperature):
    sim = simulation(tmp_path)
    try:
        sim.simulation_setup(init_struct=np.zeros((2, 3)),
                             integrator="multi-temperature-active-brownian",
                             temperature=temperature, stability_report_interval=1,
                             save_pos=False, save_forcefield=False, save_energy=False)
        sim.set_activity([0, 1], [1, 2])
        sim.simulation.step(2)
        it = sim.simulation.integrator
        kbT = np.asarray(it.getPerDofVariableByName("kbT"))
        expected = np.broadcast_to(temperature, (2,)) * .008314
        np.testing.assert_allclose(kbT, np.repeat(expected[:, None], 3, axis=1))
        it.setStepSize(.02)
        it.setPerDofVariableByName("kbT", [Vec3(1, 1, 1), Vec3(4, 4, 4)])
        noise = np.asarray(it.getPerDofVariableByName("bd_noise"))
        np.testing.assert_allclose(noise[:, 0]**2, 2 * np.array([1., 4.]) * .02 / .1)
    finally:
        sim.close()


@pytest.mark.parametrize("cached", [True, False])
@pytest.mark.parametrize("platform", ["Reference", "CUDA"])
def test_thermal_variance_per_population(cached, platform):
    if platform == "CUDA" and os.environ.get("CHROMDYN_TEST_GPU") != "1":
        pytest.skip("optional local GPU parity")
    n = 4096
    temperatures = np.repeat([0., 100., 400.], n)
    it = MultiTemperatureActiveBrownianIntegrator(
        temperatures, collision_rate=2., timestep=.01, precompute_coefficients=cached,
        store_thermal_kick=True,
    )
    it.setRandomNumberSeed(123)
    system = System()
    for _ in temperatures:
        system.addParticle(1.)
    it.validate_particle_count(system.getNumParticles())
    context = Context(system, it, Platform.getPlatformByName(platform))
    context.setPositions(np.zeros((len(temperatures), 3)))
    it.step(1)
    kicks = np.asarray(it.getPerDofVariableByName("thermal_kick")).reshape(3, -1)
    # Each population has 3*n independent components, relative SD sqrt(2/(3*n)).
    np.testing.assert_allclose(np.mean(kicks**2, axis=1),
                               2 * .008314 * np.array([0., 100., 400.]) * .01 / 2, rtol=.08)
