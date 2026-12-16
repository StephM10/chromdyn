#  * --------------------------------------------------------------------------- *
#  *                                  chromdyn                                   *
#  * --------------------------------------------------------------------------- *
#  * This is part of the chromdyn simulation toolkit released under MIT License. *
#  *                                                                             *
#  * Author: Sumitabha Brahmachari                                               *
#  * --------------------------------------------------------------------------- *
import numpy as np
import h5py
from openmm.app import Simulation
from openmm import System, State
from openmm.app import Topology
import openmm.unit as unit
from openmm import CMMotionRemover, BrownianIntegrator, CustomExternalForce
from .integrators import (
    ActiveBrownianIntegrator, ActiveBrownianIntegratorLegacy, ActiveLangevinIntegrator,
    MultiTemperatureActiveBrownianIntegrator,
)
import os
from datetime import datetime
from .utilities import LogManager
from pathlib import Path
from typing import Union, Optional, Tuple
from .traj_utils import Analyzer
from .topology import _atom_type_label


class SaveStructure:
    def __init__(
        self,
        report_file: Union[str, Path],
        PBC: bool,
        topology: Topology,
        reportInterval: int = 1000,
    ):
        self.filename: str = str(report_file)
        self.reportInterval: int = reportInterval
        self.topology = topology
        self.PBC = PBC
        mode: str = self.filename.split(".")[-1].lower()
        if mode not in ["cndb"]:
            raise ValueError(
                f"Unsupported file format: {mode}. Supported formats are 'cndb'."
            )
        self.mode: str = mode
        self.savestep: int = 0
        self.is_paused: bool = False

        if os.path.exists(self.filename):
            os.replace(self.filename, self.filename + ".bkp")
        self.saveFile = h5py.File(self.filename, "w")
        try:
            labels = [_atom_type_label(atom) for atom in self.topology.atoms()]
            self.saveFile.create_dataset("types", data=labels, dtype=h5py.string_dtype("utf-8"))
            self._save_full_topology()
        except BaseException:
            self.saveFile.close()
            raise

    def _save_full_topology(self):
        """
        Saves the OpenMM Topology directly to HDF5 datasets without using JSON.
        """
        if "topology" in self.saveFile:
            del self.saveFile["topology"]
        top_grp = self.saveFile.create_group("topology")

        # Keep fixed-width compound fields readable by older CNDB consumers.

        chain_list = list(self.topology.chains())
        res_list = list(self.topology.residues())
        chain_to_idx = {c: i for i, c in enumerate(chain_list)}
        res_to_idx = {r: i for i, r in enumerate(res_list)}

        atoms_data = []
        for atom in self.topology.atoms():
            elem = _atom_type_label(atom)
            atoms_data.append(
                (
                    atom.name.encode("utf-8"),
                    elem.encode("utf-8"),
                    res_to_idx[atom.residue],
                    chain_to_idx[atom.residue.chain],
                )
            )
        name_width = max(20, max((len(row[0]) for row in atoms_data), default=0))
        type_width = max(5, max((len(row[1]) for row in atoms_data), default=0))
        atom_dtype = [("name", f"S{name_width}"), ("element", f"S{type_width}"),
                      ("res_idx", "i4"), ("chain_idx", "i4")]
        top_grp.create_dataset("atoms", data=np.array(atoms_data, dtype=atom_dtype))

        # 2. extract bond data
        atom_to_idx = {a: i for i, a in enumerate(self.topology.atoms())}
        bonds_data = [
            [atom_to_idx[b.atom1], atom_to_idx[b.atom2]] for b in self.topology.bonds()
        ]
        if bonds_data:
            top_grp.create_dataset("bonds", data=np.array(bonds_data, dtype="i4"))

        # 3. store metadata
        dt_str = h5py.special_dtype(vlen=str)
        chain_ids = [c.id for c in chain_list]
        res_names = [r.name for r in res_list]
        top_grp.create_dataset("chain_ids", data=np.array(chain_ids, dtype=dt_str))
        top_grp.create_dataset("res_names", data=np.array(res_names, dtype=dt_str))

    def close(self) -> None:
        self.saveFile.close()

    def pause(self) -> None:
        self.is_paused = True

    def resume(self) -> None:
        self.is_paused = False

    def describeNextReport(
        self, simulation: Simulation
    ) -> tuple[int, bool, bool, bool, bool]:
        """Get information about the next report this object will generate."""
        steps: int = self.reportInterval - simulation.currentStep % self.reportInterval
        return (
            steps,
            True,
            False,
            False,
            False,
        )  # positions, velocities, forces, energies

    def report(self, simulation: Simulation, state: State) -> None:
        """Generate a report."""
        if not self.is_paused:
            data: np.ndarray = state.getPositions(asNumpy=True).value_in_unit(
                unit.nanometer
            )
            if self.mode == "cndb":
                self.saveFile[str(self.savestep)] = np.array(data)

                if self.PBC:
                    box = state.getPeriodicBoxVectors(asNumpy=True).value_in_unit(
                        unit.nanometer
                    )  # Parameter enforcePeriodicbox in integrators is set to False by default
                    self.saveFile[str(self.savestep)].attrs["box"] = box

            else:
                raise ValueError(f"Unsupported mode: {self.mode}")
            self.saveFile.flush()
            self.savestep += 1


class StabilityReporter:
    _ACTIVE_INTEGRATORS = (ActiveBrownianIntegrator, ActiveBrownianIntegratorLegacy, ActiveLangevinIntegrator)

    @classmethod
    def validate_reference(cls, integrator, reference_energy):
        """Validate at setup and for callers that attach this reporter directly."""
        if reference_energy is not None:
            if unit.is_quantity(reference_energy):
                reference_energy = reference_energy.value_in_unit(unit.kilojoule_per_mole)
            if not np.isfinite(reference_energy) or reference_energy <= 0:
                raise ValueError("reference_energy must be finite and positive")
        elif integrator is not None and not (
            hasattr(integrator, "getTemperature") or isinstance(integrator, cls._ACTIVE_INTEGRATORS)
        ):
            raise ValueError(
                "Integrator has no known thermal scale. Set stability_reference_energy "
                "in kJ/mol per particle or use stability_check=False."
            )
        return reference_energy

    def __init__(
        self,
        filename: Union[str, Path],
        reportInterval: int = 100,
        logger: Optional[object] = None,
        kinetic_threshold: float = 5.0,
        potential_threshold: float = 1000.0,
        scale: float = 1.0,
        force_reinitialize: bool = True,
        reference_energy: Optional[float] = None,
        seed: int = 42,
    ):
        """Monitor energy per particle in kJ/mol.

        Dimensionless thresholds use 1.5*kBT, or the explicitly supplied positive
        reference_energy. At T=0 without a reference, only finiteness is checked.
        Overdamped integrators never use kinetic thresholds or velocity resets.
        Unknown custom integrators must supply reference_energy; their velocities
        are not reset without a known thermostat temperature.
        """
        self.reference_energy = self.validate_reference(None, reference_energy)
        self._reset_rng = np.random.default_rng(seed)
        self.is_paused = False
        self.saveFile = open(filename, "w")
        self.interval: int = reportInterval
        self.kinetic_threshold: float = kinetic_threshold
        self.potential_threshold: float = potential_threshold
        self.scale: float = scale
        self.force_reinitialize: bool = force_reinitialize
        self.logger = logger or LogManager().get_logger(__name__)
        self.logger.info(
            f"StabilityReporter initialized with thresholds: K.E. = {self.kinetic_threshold}, P.E. = {self.potential_threshold}, force_reinitialize={self.force_reinitialize}"
        )

    def describeNextReport(
        self, simulation: Simulation
    ) -> Tuple[int, bool, bool, bool, bool]:
        """
        Required by OpenMM Reporter interface. Specifies when the next report should occur.
        """
        steps_to_next_report = self.interval - simulation.currentStep % self.interval
        return (
            steps_to_next_report,
            False,
            False,
            False,
            True,
        )  # positions, velocities, forces, energies

    def close(self) -> None:
        self.saveFile.close()

    def pause(self) -> None:
        self.is_paused = True

    def resume(self) -> None:
        self.is_paused = False

    def report(self, simulation: Simulation, state: State) -> None:
        if self.is_paused:
            return
        integrator = simulation.integrator
        overdamped = isinstance(integrator, (BrownianIntegrator, ActiveBrownianIntegrator, ActiveBrownianIntegratorLegacy))
        num_particles = simulation.system.getNumParticles()
        e_kinetic = state.getKineticEnergy().value_in_unit(unit.kilojoule_per_mole)/num_particles
        e_potential = state.getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole)/num_particles
        if not np.isfinite(e_potential) or (not overdamped and not np.isfinite(e_kinetic)):
            message = f"Non-finite energy at step {simulation.currentStep}: KE={e_kinetic}, PE={e_potential}"
            self.saveFile.write(f"<<INSTABILITY | {message}>>\n")
            self.saveFile.flush()
            self.logger.error(message)
            raise FloatingPointError(message)

        temperature = None
        kbT = None
        if hasattr(integrator, "getTemperature"):
            temperature = integrator.getTemperature().value_in_unit(unit.kelvin)
            kbT = 0.008314*temperature
        elif isinstance(integrator, MultiTemperatureActiveBrownianIntegrator):
            # Potential energy is monitored per particle, so average over
            # particles and Cartesian components. Explicit scales skip this read.
            if self.reference_energy is None:
                kbT = np.mean(integrator.getPerDofVariableByName("kbT"))
        elif isinstance(integrator, self._ACTIVE_INTEGRATORS):
            kbT = integrator.getGlobalVariableByName("kbT")
            temperature = kbT/0.008314
        else:
            self.validate_reference(integrator, self.reference_energy)

        reference = self.reference_energy
        if reference is None and kbT is not None and kbT > 0:
            reference = 1.5*kbT
        if reference is None:
            return
        unstable = abs(e_potential)/reference > self.potential_threshold
        if not overdamped:
            unstable |= e_kinetic/reference > self.kinetic_threshold
        if not unstable:
            return
        action = "Detected"
        if self.force_reinitialize and not overdamped and temperature is not None:
            # OpenMM treats seed zero as a request for a unique random seed.
            seed = int(self._reset_rng.integers(1, 2**31))
            simulation.context.setVelocitiesToTemperature(temperature, seed)
            action = "Reinitialized velocities"
        message = f"<<INSTABILITY | {action}>> Step {simulation.currentStep}: K.E. = {e_kinetic:.2f} | P.E. = {e_potential:.2f}"
        self.saveFile.write(message+"\n")
        self.saveFile.flush()
        if simulation.currentStep % (self.interval*100) == 0:
            self.logger.warning(message)


class EnergyReporter:
    def __init__(
        self,
        report_file: Union[str, Path],
        force_field_manager,
        reportInterval: int = 1000,
        reportForceGrp: bool = False,
    ):
        self.filename: str = str(report_file)
        self.saveFile = open(report_file, "w")
        self.interval: int = reportInterval
        self.ff_man = force_field_manager
        self.report_force_grp: bool = reportForceGrp
        self.is_initialized: bool = False
        self.is_paused: bool = False

    def close(self) -> None:
        self.saveFile.close()

    def pause(self) -> None:
        self.is_paused = True

    def resume(self) -> None:
        self.is_paused = False

    def _make_header(self, simulation: Simulation) -> None:
        system: System = simulation.system
        self.saveFile.write(
            f"{'Step':<10} {'Temperature':<12} {'RG':<10} {'K.E./particle':<15} {'P.E./particle':<15}"
        )
        if self.report_force_grp:
            names = {}
            for i, force in enumerate(system.getForces()):
                group = force.getForceGroup()
                names.setdefault(group, []).append(self.ff_man.force_name_map.get(i, "Unnamed"))
            self._reported_groups = tuple(names)
            for group, members in names.items():
                label = f"{'+'.join(members)}({group})"
                self.saveFile.write(f" {label:<19}")
        self.saveFile.write("\n")
        self.saveFile.flush()

    def _initialize_constants(self, simulation: Simulation) -> None:
        system: System = simulation.system
        dof: int = 0
        for i in range(system.getNumParticles()):
            if system.getParticleMass(i) > 0 * unit.dalton:
                dof += 3
        for i in range(system.getNumConstraints()):
            p1, p2, distance = system.getConstraintParameters(i)
            if (
                system.getParticleMass(p1) > 0 * unit.dalton
                or system.getParticleMass(p2) > 0 * unit.dalton
            ):
                dof -= 1
        if any(
            isinstance(system.getForce(i), CMMotionRemover)
            for i in range(system.getNumForces())
        ):
            dof -= 3
        self._dof: int = dof
        self.is_initialized = True

    def describeNextReport(
        self, simulation: Simulation
    ) -> tuple[int, bool, bool, bool, bool]:
        steps_to_next_report: int = (
            self.interval - simulation.currentStep % self.interval
        )
        return (steps_to_next_report, True, False, False, True)

    def report(self, simulation: Simulation, state: State) -> None:
        if self.is_paused:
            return
        if not self.is_initialized:
            self._initialize_constants(simulation)
            self._make_header(simulation)

        system: System = simulation.system
        context = simulation.context
        num_particles: int = system.getNumParticles()
        positions = state.getPositions(asNumpy=True).value_in_unit(unit.nanometers)
        Rg: float = Analyzer.compute_RG(positions, print_choice=False)

        integrator = simulation.context.getIntegrator()
        if hasattr(integrator, "computeSystemTemperature"):
            temperature: float = (
                integrator.computeSystemTemperature().value_in_unit(unit.kelvin)
            )
        else:
            temperature = (
                2
                * state.getKineticEnergy()
                / (self._dof * unit.MOLAR_GAS_CONSTANT_R)
            ).value_in_unit(unit.kelvin)

        ke_per_particle: float = (
            state.getKineticEnergy().value_in_unit(unit.kilojoules_per_mole)
            / num_particles
        )
        pe_per_particle: float = (
            state.getPotentialEnergy().value_in_unit(unit.kilojoules_per_mole)
            / num_particles
        )
        self.saveFile.write(
            f"{simulation.currentStep:<10} {temperature:<12.3f} {Rg:<10.4f} {ke_per_particle:<15.4f} {pe_per_particle:<15.4f}"
        )

        if self.report_force_grp:
            for group in self._reported_groups:
                state_grp = context.getState(getEnergy=True, groups={group})
                pot_energy: float = state_grp.getPotentialEnergy().value_in_unit(
                    unit.kilojoules_per_mole
                )
                pe_grp_per_particle: float = pot_energy / num_particles
                self.saveFile.write(f" {pe_grp_per_particle:<19.4f}")

        self.saveFile.write("\n")
        self.saveFile.flush()


class ForceFieldReporter:
    """
    Write-once reporter that records the complete force-field configuration
    (energy expressions, all parameters, integrator settings, system metadata)
    to a plain-text file at the time of simulation setup.

    Call ``update_activity(F_seq, tau_seq)`` after ``set_activity()`` to append
    the per-particle activity parameters to the same file.
    """

    def __init__(
        self,
        report_file: Union[str, Path],
        force_field_manager,
        integrator_manager,
        system_info: dict,
    ):
        """
        Parameters
        ----------
        report_file       : path to the output ``.txt`` file.
        force_field_manager : the ``ForceFieldManager`` instance attached to the simulation.
        integrator_manager  : the ``IntegratorManager`` instance attached to the simulation.
        system_info         : dict with keys ``name``, ``num_particles``, ``mass``,
                              ``PBC``, and optionally ``box_vectors``.
        """
        self.filename = str(report_file)
        self.ff_man = force_field_manager
        self.im = integrator_manager
        self.system_info = system_info
        self._write()

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _nb_method_name(method_int: int) -> str:
        names = {
            0: "NoCutoff",
            1: "CutoffNonPeriodic",
            2: "CutoffPeriodic",
            3: "Ewald",
            4: "PME",
            5: "LJPME",
        }
        return names.get(method_int, str(method_int))

    def _force_block(self, force_obj, force_name: str) -> list:
        """Return a list of formatted lines describing one OpenMM force."""
        lines = []
        lines.append(f"  Name              : {force_name}")
        lines.append(f"  Class             : {force_obj.__class__.__name__}")
        lines.append(f"  Group             : {force_obj.getForceGroup()}")

        if hasattr(force_obj, "getEnergyFunction"):
            lines.append(f"  Energy expression : {force_obj.getEnergyFunction()}")

        if hasattr(force_obj, "getNumGlobalParameters") and force_obj.getNumGlobalParameters() > 0:
            lines.append("  Global parameters :")
            for i in range(force_obj.getNumGlobalParameters()):
                pname = force_obj.getGlobalParameterName(i)
                pval = force_obj.getGlobalParameterDefaultValue(i)
                lines.append(f"    {pname} = {pval}")

        if hasattr(force_obj, "getNumPerParticleParameters") and force_obj.getNumPerParticleParameters() > 0:
            pp = [force_obj.getPerParticleParameterName(i) for i in range(force_obj.getNumPerParticleParameters())]
            lines.append(f"  Per-particle params: {', '.join(pp)}")
            values = []
            for index in range(force_obj.getNumParticles()):
                params = force_obj.getParticleParameters(index)
                if isinstance(force_obj, CustomExternalForce):
                    _, params = params
                values.append(params)
            if values:
                for name, column in zip(pp, np.asarray(values).T):
                    if np.all(column == column[0]):
                        lines.append(f"  Per-particle param: {name} = {column[0]}")
                    else:
                        lines.append(f"  Per-particle param: {name} (Heterogeneous array)")
                        lines.append(f"  full_{name}_array: {column.tolist()}")

        if hasattr(force_obj, "getNumPerBondParameters") and force_obj.getNumPerBondParameters() > 0:
            pb = [force_obj.getPerBondParameterName(i) for i in range(force_obj.getNumPerBondParameters())]
            lines.append(f"  Per-bond params   : {', '.join(pb)}")

        if hasattr(force_obj, "getCutoffDistance"):
            cutoff = force_obj.getCutoffDistance().value_in_unit(unit.nanometer)
            lines.append(f"  Cutoff (nm)       : {cutoff:.4f}")

        if hasattr(force_obj, "getNonbondedMethod"):
            lines.append(f"  Nonbonded method  : {self._nb_method_name(force_obj.getNonbondedMethod())}")

        for getter, label in [
            ("getNumParticles", "Num particles     "),
            ("getNumBonds",     "Num bonds         "),
            ("getNumAngles",    "Num angles        "),
            ("getNumExclusions","Num exclusions    "),
        ]:
            if hasattr(force_obj, getter):
                lines.append(f"  {label}: {getattr(force_obj, getter)()}")

        if hasattr(force_obj, "getFrequency"):
            lines.append(f"  Removal frequency : {force_obj.getFrequency()}")

        return lines

    def _write(self) -> None:
        """Write the full force-field report to disk."""
        si = self.system_info
        im = self.im
        sep = "-" * 62
        header = "=" * 62

        with open(self.filename, "w") as fh:
            fh.write(header + "\n")
            fh.write("  chromdyn : Force-field Configuration\n")
            fh.write(f"  Simulation : {si.get('name', '')}\n")
            fh.write(f"  Created    : {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
            fh.write(header + "\n\n")

            fh.write("[SYSTEM]\n")
            fh.write(f"  num_particles     : {si['num_particles']}\n")
            
            mass_data = si.get("mass", 1.0)
            if hasattr(mass_data, '__iter__'):
                import numpy as np
                mass_arr = np.array(mass_data)
                if len(np.unique(mass_arr)) > 1:
                    fh.write("  particle_mass (Da): Heterogeneous array\n")
                    fh.write(f"  full_mass_array   : {mass_arr.tolist()}\n")
                else:
                    fh.write(f"  particle_mass (Da): {mass_arr[0]}\n")
            else:
                fh.write(f"  particle_mass (Da): {mass_data}\n")
            fh.write(f"  PBC               : {si['PBC']}\n")
            bv = si.get("box_vectors")
            if bv is not None:
                fh.write(
                    f"  box_vectors (nm)  : {tuple(bv[0])} | {tuple(bv[1])} | {tuple(bv[2])}\n"
                )
            fh.write("\n")

            # ---- INTEGRATOR ----
            fh.write("[INTEGRATOR]\n")
            fh.write(f"  type              : {getattr(im, 'integrator_name', 'unknown')}\n")
            fh.write(f"  temperature       : {getattr(im, 'temperature', 'N/A')}\n")
            fh.write(f"  friction          : {getattr(im, 'friction', 'N/A')}\n")
            fh.write(f"  timestep          : {getattr(im, 'timestep', 'N/A')}\n")
            fh.write("\n")

            # ---- FORCES ----
            fh.write("[FORCES]\n")
            for fname, fobj in self.ff_man.forceDict.items():
                fh.write(sep + "\n")
                for line in self._force_block(fobj, fname):
                    fh.write(line + "\n")
            fh.write(sep + "\n")

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def update_activity(self, F_seq, tau_seq) -> None:
        """
        Append per-particle activity parameters to the existing report file.
        Call this after ``ChromatinDynamics.set_activity()``.
        """
        with open(self.filename, "a") as fh:
            fh.write("\n[ACTIVITY]\n")
            fh.write(f"  F_seq   : {[float(x) for x in F_seq]}\n")
            fh.write(f"  tau_seq : {[float(x) for x in tau_seq]}\n")
