#  * --------------------------------------------------------------------------- *
#  *                                  chromdyn                                   *
#  * --------------------------------------------------------------------------- *
#  * This is part of the chromdyn simulation toolkit released under MIT License. *
#  *                                                                             *
#  * Author: Sumitabha Brahmachari                                               *
#  * --------------------------------------------------------------------------- *

import time
from contextlib import ExitStack
import numpy as np
from pathlib import Path
from openmm import System, Vec3
from openmm.app import Simulation, Topology
import openmm.unit as unit
from numpy.typing import NDArray
from importlib import metadata
from .platforms import PlatformManager
from .integrators import IntegratorManager, MultiTemperatureActiveBrownianIntegrator
from .forcefield import ForceFieldManager
from .utilities import config_generator, LogManager
from .reporters import SaveStructure, StabilityReporter, EnergyReporter, ForceFieldReporter
from typing import Optional, Tuple, List, Dict, Union, Any


class ChromatinDynamics:
    """
    Chromatin Dynamics simulation using OpenMM with modular managers:
    - System setup, forces, integrators, analysis, and logging.
    """

    def __init__(
        self,
        topology: Topology,
        name: str = "ChromatinDynamics",
        platform_name: str = "CUDA",
        output_dir: str = "output",
        console_stream: bool = True,
        mass: Union[float, List[float], NDArray] = 1.0,
        write_logs: bool = True,
    ) -> None:

        self.name = name
        self.version = _get_version()
        self.output_dir = Path(output_dir)
        self._log_manager = LogManager(
            log_file=self.output_dir/f"{name}.log" if write_logs else None
        )
        self.logger = self._log_manager.get_logger(
            __name__, console=console_stream, isolated=True
        )

        self.logger.info("*" * 60)
        self.logger.info(f"{f'chromdyn v{self.version} : Chromatin Dynamics':^60}")
        # self.logger.info(f"{'':^60}")
        self.logger.info("*" * 60)

        self.topology = topology
        self.system = System()
        self.num_particles = topology.getNumAtoms()
        
        if unit.is_quantity(mass):
            mass = mass.value_in_unit(unit.dalton)
        self.masses = np.asarray(mass, dtype=float)
        if self.masses.ndim == 0:
            self.masses = np.full(self.num_particles, self.masses.item())
        elif self.masses.shape != (self.num_particles,):
            raise ValueError(f"Expected a scalar mass or one mass per particle ({self.num_particles})")

        # Optional: check mass consistency for atom types in topology
        atom_types_dict = {}
        for idx, atom in enumerate(self.topology.atoms()):
            atype = atom.element
            if atype not in atom_types_dict:
                atom_types_dict[atype] = []
            atom_types_dict[atype].append(self.masses[idx])

        for atype, m_list in atom_types_dict.items():
            if len(set(m_list)) > 1:
                self.logger.warning(
                    f"Atom type '{atype}' has inconsistent masses: {np.unique(m_list)}"
                )

        # Add particles to the system
        for m in self.masses:
            self.system.addParticle(float(m))

        self.logger.info(
            f"System initialized with {self.num_particles} particles. Output directory: {self.output_dir}"
        )

        self.platform_manager = PlatformManager(logger=self.logger)
        self.platform_manager.set_platform(platform_name)

        self.force_field_manager = ForceFieldManager(
            self.topology, self.system, logger=self.logger, Nonbonded_cutoff=5.0
        )
        self.logger.info(
            "force_field_manager initialized. Use this to add forces before running setup."
        )

        self.simulation = None
        self.reporters: dict[str, object] = {}

    def simulation_setup(
        self,
        init_struct: Union[str, NDArray] = "randomwalk",
        PBC: bool = False,
        box_vectors: Optional[
            Tuple[
                Tuple[float, float, float],
                Tuple[float, float, float],
                Tuple[float, float, float],
            ]
        ] = None,
        integrator: str = "langevin",
        temperature: Union[float, List[float], NDArray] = 120.0,
        timestep: float = 0.01,
        friction: float = 0.1,
        save_pos: bool = True,
        save_energy: bool = True,
        save_forcefield: bool = True,
        stability_check: bool = True,
        stability_report_interval: int = 500,
        energy_report_interval: int = 1000,
        pos_report_interval: int = 1000,
        force_reinitialize: bool = True,
        advance_time: bool = False,
        store_unconstrained_positions: bool = False,
        precompute_coefficients: bool = True,
        store_thermal_kick: bool = False,
        stability_reference_energy: Optional[float] = None,
        stability_seed: int = 42,
    ) -> None:
        """Sets up the integrator, platform, context, and attaches reporters.

        For active Brownian dynamics, ``store_unconstrained_positions`` saves
        pre-constraint positions in the integrator's ``x1`` variable. It is off
        by default to avoid an extra GPU update kernel.
        ``precompute_coefficients`` enables cached active Brownian coefficients
        by default; explicit activity and integrator parameter setters refresh
        them automatically. Set store_thermal_kick to retain the applied per-DOF
        thermal displacement of the last active-Brownian step in thermal_kick.
        Both active Brownian integrators use physical drag g=m*gamma.
        For ``integrator="multi-temperature-active-brownian"``, supply one
        temperature in kelvin or a sequence in system particle order, e.g.
        ``temperature=[100., 200.]`` for two beads. Each Cartesian thermal
        increment has variance 2*kB*T_i*dt/g before constraints. The default
        stability scale is 1.5 times the mean thermal energy kB*T_i.
        ``stability_reference_energy`` optionally supplies the positive energy
        per particle (kJ/mol) used by dimensionless stability thresholds.
        ``stability_seed`` seeds velocity resets only. Use a distinct seed per replica.
        ``save_forcefield`` controls the parameter file. ``stability_check``
        controls monitoring during both equilibration and production.
        """

        # ---- Periodic boundary conditions (optional) ----
        if PBC:
            assert (
                box_vectors is not None
            ), "When PBC=True, supply box_vectors=((Lx,0,0),(0,Ly,0),(0,0,Lz)) in nanometers."
            a = Vec3(*box_vectors[0])
            b = Vec3(*box_vectors[1])
            c = Vec3(*box_vectors[2])
            # Set the periodic box on the System BEFORE creating the Context
            self.system.setDefaultPeriodicBoxVectors(a, b, c)
            # Ensure all existing/future nonbonded forces use CutoffPeriodic
            self.force_field_manager.set_nonbonded_method("Periodic")
        else:
            self.force_field_manager.set_nonbonded_method("NonPeriodic")

        self.integrator_manager = IntegratorManager(
            integrator=integrator,
            temperature=temperature,
            friction=friction,
            logger=self.logger,
            timestep=timestep,
            advance_time=advance_time,
            store_unconstrained_positions=store_unconstrained_positions,
            precompute_coefficients=precompute_coefficients,
            store_thermal_kick=store_thermal_kick,
        )

        dynamics = self.integrator_manager.integrator
        if isinstance(dynamics, MultiTemperatureActiveBrownianIntegrator):
            dynamics.validate_particle_count(self.system.getNumParticles())

        if stability_check:
            StabilityReporter.validate_reference(
                dynamics, stability_reference_energy
            )

        self.simulation = Simulation(
            self.topology,
            self.system,
            dynamics,
            self.platform_manager.get_platform(),
        )

        self.logger.info("Setting up simulation context...")
        if isinstance(init_struct, str):
            gen_config = config_generator()
            positions, msg = gen_config.get_config(
                mode=init_struct, num_steps=self.num_particles
            )

        else:
            assert init_struct.shape == (
                self.num_particles,
                3,
            ), "init_struct shape != (num_particles,3)"
            positions, msg = init_struct, "User defined initial configuration loaded"

        # Wrap initial coordinates into the primary cell (keeps bonds near minimum image)
        if PBC:
            # Get box lengths from the System (nm)
            a_vec, b_vec, c_vec = self.system.getDefaultPeriodicBoxVectors()
            # Lx, Ly, Lz = a_vec.x, b_vec.y, c_vec.z

            pos = np.asarray(positions, dtype=float)
            # pos[:, 0] = pos[:, 0] % Lx
            # pos[:, 1] = pos[:, 1] % Ly
            # pos[:, 2] = pos[:, 2] % Lz
            positions = pos

        self.simulation.context.setPositions(positions)

        self.logger.info(msg)
        self.logger.info("Simulation context initialized.")
        self.print_force_info()

        if save_pos or save_energy or stability_check or save_forcefield:
            self.output_dir.mkdir(parents=True, exist_ok=True)

        if save_pos:
            path = self.output_dir / f"{self.name}_positions.cndb"
            self.reporters["position"] = SaveStructure(
                path,
                reportInterval=pos_report_interval,
                topology=self.topology,
                PBC=PBC,
            )
            self.simulation.reporters.append(self.reporters["position"])
            self.logger.info(f"Position reporter created: {path}")

        if save_energy:
            path = self.output_dir / f"{self.name}_energy_report.txt"
            self.reporters["energy"] = EnergyReporter(
                path,
                self.force_field_manager,
                reportInterval=energy_report_interval,
                reportForceGrp=True,
            )
            self.simulation.reporters.append(self.reporters["energy"])
            self.logger.info(f"Energy reporter created: {path}")

        if stability_check:
            path = self.output_dir / f"{self.name}_stability_report.txt"
            self.reporters["stability"] = StabilityReporter(
                path,
                reportInterval=stability_report_interval,
                logger=self.logger,
                kinetic_threshold=5.0,
                potential_threshold=5.0,
                force_reinitialize=force_reinitialize,
                reference_energy=stability_reference_energy,
                seed=stability_seed,
            )
            self.simulation.reporters.append(self.reporters["stability"])
            self.logger.info(f"Stability reporter created: {path}")

        if save_forcefield and self.output_dir is not None:
            path = self.output_dir / f"{self.name}_forcefield.txt"
            self.reporters["forcefield"] = ForceFieldReporter(
                path,
                force_field_manager=self.force_field_manager,
                integrator_manager=self.integrator_manager,
                system_info={
                    "name": self.name,
                    "num_particles": self.num_particles,
                    "mass": self.masses,
                    "PBC": PBC,
                    "box_vectors": box_vectors,
                },
            )
            self.logger.info(f"Force-field reporter created: {path}")

    def set_activity(self, F_seq: List, tau_seq: List):
        """Set finite per-particle activity amplitudes and positive correlation times."""
        if self.simulation is None:
            raise RuntimeError("Call simulation_setup() before setting activity")
        if not self.integrator_manager.is_active:
            raise ValueError("Activity requires an active-brownian or active-langevin integrator")
        F_seq = np.asarray(F_seq, dtype=float)
        tau_seq = np.asarray(tau_seq, dtype=float)
        expected_shape = (self.num_particles,)
        if F_seq.shape != expected_shape or tau_seq.shape != expected_shape:
            raise ValueError(f"Activity and correlation times must each have shape {expected_shape}")
        if not np.all(np.isfinite(F_seq)):
            raise ValueError("Active force amplitudes must be finite")
        if not np.all(np.isfinite(tau_seq)) or np.any(tau_seq <= 0):
            raise ValueError("Active correlation times must be finite and positive")

        integrator = self.integrator_manager.integrator
        if hasattr(integrator, "set_activity"):
            integrator.set_activity(F_seq, tau_seq)
        else:
            integrator.setPerDofVariableByName(
                "t_corr", [Vec3(t, t, t) for t in tau_seq]
            )
            integrator.setPerDofVariableByName(
                "F_act", [Vec3(xx, xx, xx) for xx in F_seq]
            )

        self.logger.info(
            f"Added active force and correlation times for {len(F_seq)} particles."
        )

        if "forcefield" in self.reporters:
            self.reporters["forcefield"].update_activity(F_seq, tau_seq)

    def get_active_params(self, mono_id: int = None) -> Dict[str, Any]:
        assert (
            self.integrator_manager.is_active
        ), "Activity not present in the simulation."
        ret = {}
        if mono_id is None:
            ret["t_corr"] = self.integrator_manager.integrator.getPerDofVariableByName(
                "t_corr"
            )
            ret["F_act"] = self.integrator_manager.integrator.getPerDofVariableByName(
                "F_act"
            )
        else:
            assert (
                mono_id < self.num_particles
            ), f"inconsistent mono_id, system has {self.num_particles} particles"
            ret["t_corr"] = self.integrator_manager.integrator.getPerDofVariableByName(
                "t_corr"
            )[mono_id]
            ret["F_act"] = self.integrator_manager.integrator.getPerDofVariableByName(
                "F_act"
            )[mono_id]
        return ret

    def _output_reporters(self):
        """Only our trajectory and energy writers participate in output controls."""
        return [self.reporters[key] for key in ("position", "energy") if key in self.reporters]

    def run(self, n_steps: int, verbose: bool = True, report: bool = True) -> None:
        """Run steps. report=False suppresses trajectory and energy output only."""
        if not self.simulation:
            raise RuntimeError(
                "Simulation not initialized. Call simulation_setup() first."
            )

        if verbose:
            self.logger.info("-" * 60)
            self.logger.info(f"Running simulation for {n_steps} steps...")

        saved_reporters = self.simulation.reporters
        if not report:
            outputs = self._output_reporters()
            self.simulation.reporters = [r for r in saved_reporters if r not in outputs]

        start = time.perf_counter()
        try:
            self.simulation.step(n_steps)
        except Exception as e:
            self.logger.error(f"Simulation error: {e}")
            raise
        finally:
            if not report:
                self.simulation.reporters = saved_reporters

        elapsed = max(time.perf_counter() - start, np.finfo(float).eps)
        steps_per_sec = n_steps / elapsed

        if verbose:
            self.logger.info(
                f"Completed {n_steps} steps in {elapsed:.2f}s ({steps_per_sec:.0f} steps/s)"
            )
            self.logger.info("-" * 60)

    def pause_reporters(self) -> None:
        """Pause trajectory and energy writes while monitoring continues."""
        for reporter in self._output_reporters():
            reporter.pause()

    def resume_reporters(self) -> None:
        """Resume trajectory and energy writes."""
        for reporter in self._output_reporters():
            reporter.resume()

    def save_reports(self) -> None:
        """Finalize and detach all owned report files; external reporters stay open."""
        owned = [r for r in self.reporters.values() if hasattr(r, "close")]
        if self.simulation is not None:
            self.simulation.reporters[:] = [
                r for r in self.simulation.reporters
                if not any(r is own for own in owned)
            ]
        with ExitStack() as stack:
            for reporter in owned:
                stack.callback(reporter.close)

    def close(self) -> None:
        """Finalize reports and release this instance's log file handlers."""
        try:
            self.save_reports()
        finally:
            self._log_manager.close()

    def print_force_info(self) -> None:
        """Logs a formatted summary of forces and per-particle energy."""
        context = self.simulation.context
        system = self.simulation.system
        num_particles = system.getNumParticles()

        self.logger.info("-" * 120)
        self.logger.info(
            f"{'Index':<6} {'Force Class':<30} {'Force Name':<20} {'Group':<8} "
            f"{'Particles':<12} {'Bonds':<12} {'Exclusions':<12} {'Group P.E./Particle':<20}"
        )
        self.logger.info("-" * 120)

        for i, force in enumerate(system.getForces()):
            group = force.getForceGroup()
            force_class = force.__class__.__name__
            force_name = self.force_field_manager.force_name_map.get(i, "Unnamed")
            state = context.getState(getEnergy=True, groups={group})
            pot_energy = state.getPotentialEnergy().value_in_unit(
                unit.kilojoules_per_mole
            )
            per_particle_energy = pot_energy / num_particles if num_particles else 0.0

            num_particles_force = getattr(force, "getNumParticles", lambda: "N/A")()
            num_bonds_force = getattr(force, "getNumBonds", lambda: "N/A")()
            num_exclusions = getattr(force, "getNumExclusions", lambda: "N/A")()

            self.logger.info(
                f"{i:<6} {force_class:<30} {force_name:<20} {group:<8} "
                f"{num_particles_force:<12} {num_bonds_force:<12} {num_exclusions:<12} {per_particle_energy:<20.3f}"
            )

        total_state = context.getState(getEnergy=True)
        pot_energy = total_state.getPotentialEnergy().value_in_unit(
            unit.kilojoules_per_mole
        )
        kin_energy = total_state.getKineticEnergy().value_in_unit(
            unit.kilojoules_per_mole
        )

        self.logger.info("-" * 120)
        self.logger.info(
            f"Total particles: {num_particles} | K.E./particle: {kin_energy/num_particles:.3f} | P.E./particle: {pot_energy/num_particles:.3f}"
        )
        self.logger.info("-" * 120)

    def __repr__(self) -> str:
        return f"<ChromatinDynamics(name={self.name}, particles={self.num_particles}, output_dir={self.output_dir})>"


def _get_version() -> str:
    try:
        return metadata.version("chromdyn")
    except metadata.PackageNotFoundError:
        return "0.0.0+unknown"
