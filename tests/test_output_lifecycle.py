import logging

import numpy as np
import pytest

from chromdyn import ChromatinDynamics, TopologyGenerator
from chromdyn.utilities import LogManager


def simulation(path, write_logs=False):
    gen = TopologyGenerator()
    gen.gen_top([2])
    return ChromatinDynamics(
        gen.topology,
        name="same",
        platform_name="Reference",
        output_dir=str(path),
        write_logs=write_logs,
        console_stream=False,
    )


def setup(sim, **kwargs):
    settings = dict(
        init_struct=np.array([[0.0, 0, 0], [1, 0, 0]]),
        save_pos=False,
        save_energy=False,
        save_forcefield=False,
        stability_check=False,
    )
    settings.update(kwargs)
    sim.simulation_setup(**settings)


@pytest.mark.parametrize("report", ["save_pos", "save_energy", "stability_check"])
def test_reports_can_be_saved_without_log_file(tmp_path, report):
    sim = simulation(tmp_path / "out")
    try:
        setup(sim, **{report: True})
        sim.run(1, verbose=False)
        sim.save_reports()
        assert sim.output_dir.is_dir()
        assert not list(sim.output_dir.glob("*.log"))
    finally:
        sim.save_reports()


def test_no_output_run_does_not_create_output_directory(tmp_path):
    output = tmp_path / "unused"
    sim = simulation(output)
    setup(sim)
    sim.run(1, verbose=False)
    assert not output.exists()


@pytest.mark.parametrize("raises", [False, True])
def test_report_false_restores_all_reporters_and_pause_state(
    tmp_path, monkeypatch, raises
):
    sim = simulation(tmp_path)
    setup(sim, stability_check=True, save_pos=True, save_energy=True)
    sim.reporters["position"].pause()

    class External:
        is_paused = True

    external = External()
    sim.simulation.reporters.append(external)
    before = sim.simulation.reporters

    def step(n):
        assert sim.simulation.reporters == [sim.reporters["stability"], external]
        if raises:
            raise RuntimeError("expected step failure")

    monkeypatch.setattr(sim.simulation, "step", step)
    try:
        if raises:
            with pytest.raises(RuntimeError, match="expected step"):
                sim.run(1, report=False, verbose=False)
        else:
            assert sim.run(1, report=False, verbose=False) is None
        assert sim.simulation.reporters is before
        assert external.is_paused
        assert sim.reporters["position"].is_paused
        assert not sim.reporters["energy"].is_paused
    finally:
        sim.save_reports()


def test_save_reports_closes_all_owned_files_and_detaches_them(tmp_path):
    sim = simulation(tmp_path)
    setup(sim, save_pos=True, save_energy=True, stability_check=True)
    reporters = list(sim.reporters.values())
    external = object()
    sim.simulation.reporters.append(external)
    sim.save_reports()
    sim.save_reports()
    assert all(
        r.saveFile.closed if hasattr(r.saveFile, "closed") else not r.saveFile.id.valid
        for r in reporters
    )
    assert sim.simulation.reporters == [external]


def test_simulation_logs_are_isolated_and_closed_explicitly(tmp_path):
    a = simulation(tmp_path / "a", write_logs=True)
    b = simulation(tmp_path / "b", write_logs=True)
    a.logger.info("only-in-A")
    b.logger.info("only-in-B")
    handlers = [*a.logger.handlers, *b.logger.handlers]
    a.close()
    b.close()
    text_a = (tmp_path / "a" / "same.log").read_text()
    text_b = (tmp_path / "b" / "same.log").read_text()
    assert "only-in-A" in text_a and "only-in-B" not in text_a
    assert "only-in-B" in text_b and "only-in-A" not in text_b
    assert all(h.stream is None for h in handlers if isinstance(h, logging.FileHandler))


def test_module_logger_configuration_is_not_replaced():
    logger = logging.getLogger("chromdyn.audit.logger")
    handler = logging.NullHandler()
    logger.addHandler(handler)
    logger.setLevel(logging.WARNING)
    try:
        assert LogManager().get_logger(logger.name) is logger
        assert handler in logger.handlers
        assert logger.level == logging.WARNING
    finally:
        logger.removeHandler(handler)


def test_energy_report_counts_shared_force_group_once(tmp_path):
    sim = simulation(tmp_path)
    sim.force_field_manager.add_harmonic_trap(kr=2., group=1)
    sim.force_field_manager.add_flat_bottom_harmonic(k=2., r0=0., group=1)
    try:
        setup(sim, save_energy=True, energy_report_interval=1)
        sim.run(1)
        sim.close()
        header, row = (tmp_path / "same_energy_report.txt").read_text().splitlines()[:2]
        assert len(row.split()) == 6
        assert "HarmonicTrap" in header and "FlatBottomHarmonic" in header
        assert float(row.split()[-1]) == pytest.approx(float(row.split()[4]), abs=1e-4)
    finally:
        sim.close()


def test_installation_smoke_preserves_existing_output(tmp_path, monkeypatch):
    from chromdyn.check_install import _run_minimal_simulation

    monkeypatch.chdir(tmp_path)
    path = tmp_path / "output" / "test_forcefield.txt"
    path.parent.mkdir()
    path.write_text("existing result")
    _run_minimal_simulation()
    assert path.read_text() == "existing result"


@pytest.mark.parametrize("save_forcefield", [False, True])
@pytest.mark.parametrize("mode", ["quiet", "paused", "normal"])
def test_equilibration_keeps_energy_detection(tmp_path, save_forcefield, mode):
    from openmm import CustomExternalForce

    sim = simulation(tmp_path)
    force = CustomExternalForce("1000")
    force.addParticle(0, [])
    sim.system.addForce(force)
    try:
        setup(sim, save_pos=True, save_energy=True, save_forcefield=save_forcefield,
              stability_check=True, force_reinitialize=False, stability_report_interval=1,
              energy_report_interval=1, pos_report_interval=1)
        if mode == "paused":
            sim.pause_reporters()
        sim.run(2, verbose=False, report=mode != "quiet")
        assert sim.reporters["position"].savestep == (2 if mode == "normal" else 0)
        energy = tmp_path / "same_energy_report.txt"
        assert len(energy.read_text().splitlines()) == (3 if mode == "normal" else 0)
        assert (tmp_path / "same_stability_report.txt").read_text().count("INSTABILITY") == 2
        assert (tmp_path / "same_forcefield.txt").exists() == save_forcefield
        sim.resume_reporters()
        sim.run(1, verbose=False)
        assert sim.reporters["position"].savestep == (3 if mode == "normal" else 1)
        assert len(energy.read_text().splitlines()) == (4 if mode == "normal" else 2)
    finally:
        sim.close()


def test_unknown_integrator_rejected_before_setup_creates_output(tmp_path):
    from openmm import VerletIntegrator

    sim = simulation(tmp_path / "missing")
    integrator = VerletIntegrator(.001)
    try:
        with pytest.raises(ValueError, match="stability_reference_energy.*stability_check=False"):
            setup(sim, integrator=integrator, stability_check=True, save_pos=True)
        assert sim.simulation is None and not sim.output_dir.exists()
        setup(sim, integrator=integrator, stability_check=True, stability_reference_energy=1.)
        sim.run(1, report=False)
    finally:
        sim.close()


def test_save_pdb_creates_directory_when_all_output_is_disabled(tmp_path):
    from chromdyn.traj_utils import save_pdb

    sim = simulation(tmp_path / "no_reports")
    try:
        setup(sim)
        save_pdb(sim)
        assert (sim.output_dir / "same_0.pdb").is_file()
        save_pdb(sim, filename=tmp_path / "nested" / "structure.pdb")
        assert (tmp_path / "nested" / "structure.pdb").is_file()
    finally:
        sim.close()
