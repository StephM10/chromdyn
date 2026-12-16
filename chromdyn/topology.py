#  * --------------------------------------------------------------------------- *
#  *                                  chromdyn                                   *
#  * --------------------------------------------------------------------------- *
#  * This is part of the chromdyn simulation toolkit released under MIT License. *
#  *                                                                             *
#  * Author: Sumitabha Brahmachari                                               *
#  * --------------------------------------------------------------------------- *
import json
import re
from pathlib import Path
from openmm.app import Topology
import numpy as np
from typing import List, Optional, Union


def _atom_type_label(atom):
    """Return the stored chromdyn label or an OpenMM element's symbol."""
    if atom.element is None:
        return "X"
    return atom.element if isinstance(atom.element, str) else atom.element.symbol


_CONTOUR_MARKER = "# chromdyn contours "


def _topology_contours(topology):
    """Ordered bead indices and explicit end-to-end closure for each chain."""
    bonds = {tuple(sorted((a.index, b.index))) for a, b in topology.bonds()}
    contours = []
    for chain in topology.chains():
        beads = [atom.index for atom in chain.atoms()]
        if beads:
            closed = len(beads) > 2 and (beads[0], beads[-1]) in bonds
            contours.append((beads, closed))
    return contours


def _read_contour_table(path, size):
    """Read save_top's current and historical five-column topology tables."""
    # Chain labels in old tables used the writer's local encoding. Exact label
    # equality suffices for grouping, even when a byte is outside UTF-8.
    with Path(path).open(encoding="utf-8-sig", errors="surrogateescape") as stream:
        if int(stream.readline()) != size:
            raise ValueError("Topology bead count must match the contact matrix")
        if stream.readline().split() != ["ID", "Name", "Type", "Loci", "Chain"]:
            raise ValueError("Expected topology columns ID, Name, Type, Loci, Chain")
        rows = {}
        layout = None
        for line in stream:
            line = line.strip()
            if line.startswith(_CONTOUR_MARKER):
                if layout is not None:
                    raise ValueError("Duplicate topology contour record")
                layout = json.loads(line[len(_CONTOUR_MARKER):])
                if not isinstance(layout, list):
                    raise ValueError("Expected a list of chain lengths and ring flags")
            elif line and not line.startswith("#"):
                fields = line.split()
                if len(fields) < 5:
                    raise ValueError("Expected five fields in a topology bead row")
                bead = int(fields[0])
                if bead in rows:
                    raise ValueError(f"Duplicate topology bead ID {bead}")
                rows[bead] = line

    offset = 0 if 0 in rows else 1
    if set(rows) != set(range(offset, size + offset)):
        raise ValueError("Topology bead IDs must cover 0..N-1 or 1..N exactly once")
    if layout is not None:
        contours = []
        start = 0
        for record in layout:
            if not isinstance(record, list) or len(record) != 2:
                raise ValueError("Expected a chain length and ring flag in topology")
            length, closed = record
            if type(length) is not int or length < 1 or type(closed) is not bool:
                raise ValueError("Invalid chain length or ring flag in topology")
            contours.append((range(start, start + length), closed))
            start += length
        if start != size:
            raise ValueError("Topology contour lengths must cover all beads")
        return contours

    by_chain = {}
    for i in range(size):
        row = rows[i + offset]
        fields = row.split()
        if len(fields) == 5:
            chain = fields[-1]
        else:
            # Historical native names repeat the chain label before '-L<res>-<atom>'.
            match = re.fullmatch(r"\d+\s+(.+?)-L\d+-\d+\s+.+\s+L\d+\s+\1", row)
            if not match:
                raise ValueError("Ambiguous chain label in legacy text topology; use its CNDB")
            chain = match[1]
        by_chain.setdefault(chain, []).append(i)
    return [(indices, False) for indices in by_chain.values()]


class TopologyGenerator:
    def __init__(self) -> None:
        """
        Initialize a new TopologyGenerator with an empty OpenMM Topology object.
        """
        self.topology: Topology = Topology()  # OpenMM Topology container
        self.atom_types: Optional[List[str]] = (
            None  # Will hold atom type names after topology generation
        )

    def gen_top(
        self,
        chain_lens: List[int],
        types: Union[str, List[str]] = "A",
        chain_names: Optional[List[str]] = None,
        isRing: Optional[List[int]] = None,
        **kwargs,
    ) -> None:
        """
        Generate a molecular topology with chains, residues, atoms, and bonds.

        Parameters:
        - chain_lens (List[int]): Number of atoms in each chain.
        - types (str | List[str]): Atom type assignment. Can be a single type, a list, 'unique', or a filename.
        - chain_names (List[str], optional): Names for each chain. Defaults to ['C1', 'C2', ...].
        - isRing (List[int], optional): Marks chains that should be closed with a bond from last to first atom.
        - kwargs:
            - atoms_per_residue (int): Number of atoms per residue. Default is 1.
        """
        # Number of atoms in each residue
        atoms_per_residue: int = int(kwargs.get("atoms_per_residue", 1))
        if atoms_per_residue < 1:
            raise ValueError("atoms_per_residue must be positive")

        # Default chain names if not provided
        if chain_names is None:
            chain_names = [f"C{xx}" for xx in range(1, len(chain_lens) + 1)]

        # Default isRing flag as 0 (non-cyclic) if not provided
        if isRing is None:
            isRing = [0] * len(chain_lens)

        atom_types: List[str] = []

        # Determine atom types from input
        if isinstance(types, str):
            type_file = Path(types)
            if type_file.exists():
                # Load from file if it exists
                atom_types = np.loadtxt(type_file, usecols=[1], dtype=str, ndmin=1).tolist()
            elif types == "unique":
                # Assign unique types for each atom
                atom_types = [f"M{xx}" for xx in range(1, sum(chain_lens) + 1)]
            else:
                # Use single type for all atoms
                atom_types = [types] * sum(chain_lens)
        elif isinstance(types, list):
            atom_types = types

        if len(chain_names) != len(chain_lens) or len(isRing) != len(chain_lens):
            raise ValueError("chain_names and isRing must have one entry per chain")
        if any(not isinstance(n, (int, np.integer)) or n < 0 for n in chain_lens):
            raise ValueError("chain_lens must contain nonnegative integers")
        if any(ring and n == 0 for n, ring in zip(chain_lens, isRing)):
            raise ValueError("Cannot close an empty ring")
        if len(atom_types) != sum(chain_lens):
            raise ValueError("types must have one label per particle")

        topology = Topology()

        kk: int = 0  # Atom counter across all chains

        for cid, chain_len in enumerate(chain_lens):
            chain = topology.addChain(chain_names[cid])  # Add a new chain
            previous_atom = None
            for local_index in range(chain_len):
                resid, aid = divmod(local_index, atoms_per_residue)
                if aid == 0:
                    residue = topology.addResidue(f"L{resid+1}", chain)
                atom = topology.addAtom(
                    f"{chain_names[cid]}-L{resid+1}-{aid+1}",
                    f"{atom_types[kk]}",
                    residue,
                    f"{kk}",
                )
                if previous_atom is not None:
                    topology.addBond(previous_atom, atom)
                previous_atom = atom
                kk += 1

        # If marked as ring, connect last atom to first atom in each such chain
        for idx, chain in enumerate(topology.chains()):
            if isRing[idx] > 0:
                first_atom = list(chain.atoms())[0]
                last_atom = list(chain.atoms())[-1]
                topology.addBond(first_atom, last_atom)

        self.topology = topology
        self.atom_types = atom_types

    def print_top(self) -> None:
        """
        Print the generated topology to stdout with formatted fields:
        Atom ID, Name, Type, Residue (Loci), and Chain ID.
        """
        atom_count: int = sum(1 for _ in self.topology.atoms())  # Total atom count
        print(f"{atom_count}\n")
        print(f"{'ID':<10} {'Name':<20} {'Type':<10} {'Loci':<10} {'Chain':<10}\n")

        for chain in self.topology.chains():
            for residue in chain.residues():
                for atom in residue.atoms():
                    print(
                        f"{atom.id:<10} {atom.name:<20} {atom.element:<10} "
                        f"{residue.name:<10} {chain.id:<10}\n"
                    )

    def save_top(self, filename: str = "topology.txt") -> None:
        """
        Save the generated topology to a file with formatted fields:
        Atom ID, Name, Type, Residue (Loci), and Chain ID.
        A trailing comment records chain lengths and ring flags when the
        five-column table alone cannot distinguish the contours.

        Parameters:
        - filename (str): Output file path. Defaults to 'topology.txt'.
        """
        atom_count: int = sum(1 for _ in self.topology.atoms())
        with open(filename, "w", encoding="utf-8") as f:
            f.write(f"{atom_count}\n")
            f.write(
                f"{'ID':<10} {'Name':<20} {'Type':<10} {'Loci':<10} {'Chain':<10}\n"
            )
            for chain in self.topology.chains():
                for residue in chain.residues():
                    for atom in residue.atoms():
                        f.write(
                            f"{atom.id:<10} {atom.name:<20} {atom.element:<10} "
                            f"{residue.name:<10} {chain.id:<10}\n"
                        )
            contours = _topology_contours(self.topology)
            names = [chain.id for chain in self.topology.chains()]
            if len(set(names)) != len(names) or any(closed for _, closed in contours) or any(
                len(name.split()) != 1 for name in names
            ):
                layout = [(len(beads), closed) for beads, closed in contours]
                f.write(_CONTOUR_MARKER + json.dumps(layout, separators=(",", ":")) + "\n")
