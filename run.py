#
#  This file is based on an interfacing script written by Dmitry Morozov
#  and contains modifications by the VeloxChem developers.
#
#  SPDX-License-Identifier: BSD-3-Clause
#
#  Copyright 2026 Dmitry Morozov
#  Copyright 2026 VeloxChem developers
#
#  Redistribution and use in source and binary forms, with or without modification,
#  are permitted provided that the following conditions are met:
#
#  1. Redistributions of source code must retain the above copyright notice, this
#     list of conditions and the following disclaimer.
#  2. Redistributions in binary form must reproduce the above copyright notice,
#     this list of conditions and the following disclaimer in the documentation
#     and/or other materials provided with the distribution.
#  3. Neither the name of the copyright holder nor the names of its contributors
#     may be used to endorse or promote products derived from this software without
#     specific prior written permission.
#
#  THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS" AND
#  ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE IMPLIED
#  WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
#  DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
#  FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
#  DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
#  SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION)
#  HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT
#  LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT
#  OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.

import sys
import numpy as np
from typing import List, Tuple

import mpi4py
mpi4py.rc.initialize = False
mpi4py.rc.finalize = False
from mpi4py import MPI

from veloxchem.molecule import Molecule
from veloxchem.molecularbasis import MolecularBasis
from veloxchem.scfrestdriver import ScfRestrictedDriver
from veloxchem.scfunrestdriver import ScfUnrestrictedDriver
from veloxchem.scfgradientdriver import ScfGradientDriver
from veloxchem.oneeints import compute_electric_field_values
from veloxchem.veloxchemlib import bohr_in_angstrom, mpi_master, hartree_in_kjpermol


# User Settings
# QM density functional (e.g., "b3lyp", "pbe0", etc., or None for Hartree-Fock)
xcfun = None
use_dispersion = False # flag for using DFT-D4 dispersion correction
# QM basis set name
basis_set = "sto-3g"
# QM filename for checkpointing/restarting
filename = "vlx_qmmm_gmx"
# SCF settings
scf_max_iter = 100
scf_conv_thresh = 1.0e-6 # the default in vlx
scf_restart = True

# Global state used by the GROMACS-Python QM/MM interface.
# GROMACS calls the functions below every MD step.
_state = {
    "positions_nm": None,  # full-system coordinates in nm (from GROMACS)
    "positions_ang": None, # same coordinates in Angstrom (for convenience)
    "charges": None,       # MM point charges (e)
    "box": None,           # periodic box (nm)
    "atom_numbers": [],    # atomic numbers for all atoms
    "qm_indices": [],      # global atom indices in QM region
    "mm_indices": [],      # global atom indices used as MM point charges
    "link_indices": [],    # link atom metadata (provided by GROMACS)
    "qm_charge": 0,        # QM net charge
    "qm_multiplicity": 1,  # QM spin multiplicity
    "scf_drv": None,       # VeloxChem SCF driver
    "step": 0,             # MD step counter (for optional logging/debug)
    "mpi_initialized_here": False, # True when this module owns MPI finalization
}

# Unit conversions
ANGSTROM_PER_NM = 10.0
BOHR_IN_ANGSTROM = bohr_in_angstrom()
BOHR_TO_NM = BOHR_IN_ANGSTROM * 0.1
HARTREE_TO_KJMOL = hartree_in_kjpermol()
FORCE_CONV = HARTREE_TO_KJMOL / BOHR_TO_NM  # (hartree/bohr) -> (kJ/mol/nm)


def _build_qm_molecule() -> Molecule:
    """
    Build a VeloxChem Molecule containing only QM atoms.

    GROMACS passes coordinates for the full system. We subset by qm_indices and
    set the QM total charge/multiplicity requested in grompp.mdp.
    """
    qm_indices = _state["qm_indices"]
    qm_coords_ang = _state["positions_ang"][qm_indices]
    qm_atom_numbers = [_state["atom_numbers"][i] for i in qm_indices]

    molecule = Molecule(qm_atom_numbers, qm_coords_ang, "angstrom")
    molecule.set_charge(int(_state["qm_charge"]))
    molecule.set_multiplicity(int(_state["qm_multiplicity"]))

    return molecule


def _build_mm_point_charges() -> np.ndarray | None:
    """
    Build point-charge array expected by VeloxChem SCF driver.

    Shape is (6, N):
    - rows 0:3 = x,y,z in bohr
    - row 3 = charge
    - rows 4,5 reserved (vdW params), left as zero here
    """
    mm_indices = np.asarray(_state["mm_indices"], dtype=int)
    if mm_indices.size == 0:
        return None

    mm_charges = _state["charges"][mm_indices]
    nonzero_charge_mask = (mm_charges != 0.0)
    if not np.any(nonzero_charge_mask):
        return None

    nonzero_charge_mm_indices = mm_indices[nonzero_charge_mask]
    nonzero_mm_charges = mm_charges[nonzero_charge_mask]
    mm_coords_bohr = _state["positions_ang"][nonzero_charge_mm_indices] / BOHR_IN_ANGSTROM

    point_charges = np.zeros((6, nonzero_charge_mm_indices.size), dtype=float)
    point_charges[0:3, :] = mm_coords_bohr.T
    point_charges[3, :] = nonzero_mm_charges

    return point_charges


def _compute_mm_forces_au(molecule: Molecule, basis, density_matrix: np.ndarray) -> np.ndarray:
    """
    Compute forces on MM point charges (hartree/bohr).

    Total MM force = electronic field contribution + QM nuclear Coulomb contribution.

    The electronic field computation is parallelized over MM sites across MPI ranks.
    """
    mm_indices = _state["mm_indices"]
    n_mm = len(mm_indices)
    if n_mm == 0:
        return np.zeros((0, 3), dtype=float)

    mm_charges = _state["charges"][mm_indices]
    mm_coords_bohr = np.array(_state["positions_ang"][mm_indices] / BOHR_IN_ANGSTROM)

    comm = _state["scf_drv"].comm
    rank = comm.Get_rank()
    nodes = comm.Get_size()

    # Parallelize electronic field computation across MPI ranks
    ave, res = divmod(n_mm, nodes)
    counts_n_mm = [ave + 1 if p < res else ave for p in range(nodes)]
    start = sum(counts_n_mm[:rank])
    end = start + counts_n_mm[rank]
    local_mm_coords_bohr = mm_coords_bohr[start:end, :]

    # Electronic contribution to electric field at MM sites
    if local_mm_coords_bohr.shape[0] > 0:
        efield_elec_local = compute_electric_field_values(
            molecule, basis, local_mm_coords_bohr, density_matrix)
    else:
        efield_elec_local = np.zeros((0, 3))

    # Nuclear contribution to electric field at MM sites
    # E_nuc(r_i) = sum_A Z_A * (r_i - R_A) / |r_i - R_A|^3
    # F_i,nuc = q_i * E_nuc(r_i)
    qm_indices = _state["qm_indices"]
    qm_coords_bohr = _state["positions_ang"][qm_indices] / BOHR_IN_ANGSTROM
    # Use effective nuclear charges (necessary for ECP)
    qm_nuc_charges = np.asarray(molecule.get_effective_nuclear_charges(basis), dtype=float)
    efield_nuc_local = np.zeros((counts_n_mm[rank], 3), dtype=float)
    for idx in range(len(qm_nuc_charges)):
        rvec = local_mm_coords_bohr - qm_coords_bohr[idx]
        r2 = np.sum(rvec * rvec, axis=1)
        inv_r3 = np.zeros_like(r2)
        np.divide(1.0, np.sqrt(r2) * r2, out=inv_r3, where=(r2 > 1.0e-20))
        efield_nuc_local += qm_nuc_charges[idx] * inv_r3[:, None] * rvec

    # Gather combined (electronic + nuclear) fields from all ranks to every rank
    efield = np.concatenate(comm.allgather(efield_elec_local + efield_nuc_local), axis=0)

    # Total MM forces
    forces = mm_charges[:, None] * efield

    return forces


def init_qm_calculator(positions: List[List[float]],
                       point_charges: List[float],
                       qm_indices: List[int],
                       mm_indices: List[int],
                       link_indices: List[Tuple[int, int, int]],
                       qm_charge: int,
                       qm_multiplicity: int,
                       pbc: int,
                       box: List[List[float]],
                       atom_numbers: List[int],
                       mpicomm: int = -1,
                       mpimultisimcomm: int = -1) -> None:
    """
    Called once by GROMACS at startup.

    We store initial system data and construct/configure VeloxChem SCF driver.
    """
    _state["positions_nm"] = np.asarray(positions, dtype=float)
    _state["positions_ang"] = _state["positions_nm"] * ANGSTROM_PER_NM
    _state["charges"] = np.asarray(point_charges, dtype=float)
    _state["box"] = np.asarray(box, dtype=float)
    _state["atom_numbers"] = list(atom_numbers)
    _state["qm_indices"] = list(qm_indices)
    _state["mm_indices"] = list(mm_indices)
    _state["link_indices"] = list(link_indices)
    _state["qm_charge"] = int(qm_charge)
    _state["qm_multiplicity"] = int(qm_multiplicity)

    if pbc:
        raise RuntimeError("VeloxChem does not yet support periodic boundary condition.")

    # Choose RHF vs UHF automatically from multiplicity/parity.
    qm_electrons = sum(_state["atom_numbers"][i] for i in _state["qm_indices"]) - _state["qm_charge"]
    use_restricted = (_state["qm_multiplicity"] == 1 and qm_electrons % 2 == 0)

    if mpicomm != -1:
        # GROMACS passed an MPI communicator
        comm = MPI.Comm.f2py(mpicomm)
    else:
        # No MPI communicator passed: initialize MPI as needed
        if not MPI.Is_initialized():
            MPI.Init()
            _state["mpi_initialized_here"] = True
        comm = MPI.COMM_WORLD

    if use_restricted:
        _state["scf_drv"] = ScfRestrictedDriver(comm=comm)
    else:
        _state["scf_drv"] = ScfUnrestrictedDriver(comm=comm)

    init_info = "[init_qm_calculator] "
    init_info += f"natoms={len(positions)}, "
    init_info += f"qm={len(qm_indices)}, "
    init_info += f"mm={len(mm_indices)}, "
    init_info += f"links={len(link_indices)}, "
    init_info += f"qm_charge={qm_charge}, "
    init_info += f"mult={qm_multiplicity}, "
    init_info += f"scf_type={'restricted' if use_restricted else 'unrestricted'}, "
    init_info += f"pbc={pbc}, "
    init_info += f"mpicomm={mpicomm}, "
    init_info += f"mpimultisimcomm={mpimultisimcomm}"

    if _state["scf_drv"].rank == mpi_master():
        print(f"{init_info}\n")
        sys.stdout.flush()


def update_calculator(positions: List[List[float]],
                      point_charges: List[float],
                      box: List[List[float]]) -> None:
    """
    Called every step before energy/force evaluation.
    Updates geometry, charges, and box from current MD state.
    """
    _state["positions_nm"] = np.asarray(positions, dtype=float)
    _state["positions_ang"] = _state["positions_nm"] * ANGSTROM_PER_NM
    _state["charges"] = np.asarray(point_charges, dtype=float)
    _state["box"] = np.asarray(box, dtype=float)


def calculate_energy_and_forces():
    """
    Called by GROMACS every QM/MM step.

    Returns:
    - total QM/MM energy contribution in kJ/mol
    - full-system force array (kJ/mol/nm), with non-QM/MM atoms left as zeros
    """
    # uncomment if you do not want veloxchem output
    # _state["scf_drv"].ostream.mute()

    # Molecule
    molecule = _build_qm_molecule()

    # Basis set
    basis = MolecularBasis.read(molecule, basis_set, ostream=_state["scf_drv"].ostream)

    _state["scf_drv"].xcfun = xcfun
    _state["scf_drv"].dispersion = use_dispersion
    _state["scf_drv"].max_iter = scf_max_iter
    _state["scf_drv"].conv_thresh = scf_conv_thresh
    _state["scf_drv"].restart = scf_restart
    _state["scf_drv"].filename = filename

    # Include MM point charges in the QM Hamiltonian.
    _state["scf_drv"].point_charges = _build_mm_point_charges()

    # Run SCF for current MD geometry.
    _state["scf_drv"].compute(molecule, basis)
    if not _state["scf_drv"].is_converged:
        raise RuntimeError("VeloxChem SCF did not converge.")

    # VeloxChem stores full scf_results only on MPI master rank.
    # Broadcast required quantities, so all ranks can proceed safely.
    comm = _state["scf_drv"].comm

    if _state["scf_drv"].rank == mpi_master():
        scf_results = _state["scf_drv"].scf_results
        energy_hartree = scf_results["scf_energy"]
        density_matrix = scf_results["D_alpha"] + scf_results["D_beta"]
    else:
        energy_hartree = None
        density_matrix = None

    energy_hartree = comm.bcast(energy_hartree, root=mpi_master())
    density_matrix = comm.bcast(density_matrix, root=mpi_master())

    # QM nuclear gradients from analytic SCF gradient driver:
    # grad_A = dE_tot/dR_A
    grad_drv = ScfGradientDriver(_state["scf_drv"])
    # grad_drv.ostream.mute() # Uncomment this line if you do not want SCF output each step
    grad_drv.compute(molecule, basis, _state["scf_drv"].scf_results)
    grad_qm = grad_drv.get_gradient()

    # MM point-charge forces computed from embedding fields:
    #  F_i^MM = q_i * (E_elec(r_i) + E_nuc(r_i))
    forces_mm_au = _compute_mm_forces_au(molecule, basis, density_matrix)

    # Gradients are dE/dR; forces are -dE/dR
    # Convert gradients to forces: F_A^QM = -dE_tot/dR_A
    forces_qm_au = -grad_qm

    # Assemble full-system forces.
    forces = np.zeros((len(_state["positions_nm"]), 3), dtype=float)

    # Unit conversion:
    # hartree/bohr -> kJ/mol/nm
    forces_qm = forces_qm_au * FORCE_CONV
    forces_mm = forces_mm_au * FORCE_CONV

    # Scatter local QM/MM arrays to global atom indexing expected by GROMACS
    for local_idx, global_idx in enumerate(_state["qm_indices"]):
        forces[global_idx] = forces_qm[local_idx]

    for local_idx, global_idx in enumerate(_state["mm_indices"]):
        forces[global_idx] = forces_mm[local_idx]

    _state["step"] += 1

    # Energy conversion:
    # hartree -> kJ/mol
    return energy_hartree * HARTREE_TO_KJMOL, forces.tolist()


def finalize_qm_calculator():
    """
    Optional cleanup hook called by GROMACS at the end.
    """
    _state["positions_nm"] = None
    _state["positions_ang"] = None
    _state["charges"] = None
    _state["box"] = None
    _state["atom_numbers"] = []
    _state["qm_indices"] = []
    _state["mm_indices"] = []
    _state["link_indices"] = []
    _state["scf_drv"] = None

    if (_state["mpi_initialized_here"] and
            MPI.Is_initialized() and not MPI.Is_finalized()):
        MPI.Finalize()
        _state["mpi_initialized_here"] = False
