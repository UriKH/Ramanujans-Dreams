"""
Conditioning of a shard's recession cone for lattice sampling: split the cone rows into equalities and
inequalities, take the integer lattice of the equalities' solutions, reduce it (LLL, then BKZ) and express the
inequalities in the reduced basis.
"""
import numpy as np
import scipy.optimize as opt
import sympy as sp
from dreamer.utils.logger import Logger
from typing import Tuple

IMPORT_SUCCESS = False
try:
    from fpylll import IntegerMatrix, LLL, BKZ
    IMPORT_SUCCESS = True
except ImportError as e:
    Logger(
        '[IMPORTANT!] This project works only on Linux/MacOS (current OS: Windows), '
        f'please see instruction manual ({e})',
        Logger.Levels.warning
    ).log()


#: BKZ settings of the lattice walkers (``pt`` / ``discrete`` samplers). The shard record's ``orthogonality_defect``
#: is the defect of the basis conditioned with these settings (docs/math ch. 3).
LATTICE_WALKER_MAX_BETA = 25
LATTICE_WALKER_DEFECT_TOLERANCE = 5.0


class HyperSpaceConditioner:
    """
    Conditions a high-dimensional constrained space by finding the integer
    nullspace and applying LLL and BKZ lattice reduction to minimize basis skewness.

    The cone is ``{v : A v <= 0}``; rows that vanish on the whole cone are its equalities ``E``. Every integer
    ``v`` with ``E v = 0`` is ``Z z`` for an integer ``z`` (``Z`` the reduced basis), and ``v`` is in the cone iff
    ``B_reduced z <= 0``.
    """
    def __init__(self, A, max_beta=10, defect_tolerance=5.0, tol=1e-9):
        """
        :param A: ``(rows, d_orig)`` cone matrix (rows ``r`` mean ``r·v <= 0``).
        :param max_beta: Largest BKZ block size tried.
        :param defect_tolerance: Orthogonality defect at which the BKZ escalation stops.
        :param tol: Stored numerical tolerance (currently unused by the methods).
        """
        self.A = np.array(A, dtype=np.float64)
        self.d_orig = self.A.shape[1]
        self.max_beta = max_beta
        self.defect_tolerance = defect_tolerance
        self.tol = tol

    def process(self):
        """
        Main orchestrator: returns the conditioned basis and transformed bounds.
        :raises ValueError: If the equalities leave a 0-dimensional lattice.
        :return: ``(Z_reduced, B_reduced, U)``: the ``(d_orig, d_flat)`` reduced integer basis, the ``(k, d_flat)``
            inequality matrix in that basis (``B_reduced z <= 0``), and the unimodular transformation matrix.
        """
        Logger("[Conditioning] Extracting hyperplanes...", Logger.Levels.debug).log()
        E, B_orig = self._extract_constraints()

        Logger(f"[Conditioning] Computing raw integer nullspace (Equalities: {len(E)})...", Logger.Levels.debug).log()
        Z = self._compute_integer_basis(E)

        if Z.shape[1] == 0:
            raise ValueError("The equality constraints result in a 0-dimensional space.")

        Logger(f"[Conditioning] Flatland Dimension: {Z.shape[1]}D. Initiating Reduction Ratchet...", Logger.Levels.debug).log()
        Z_reduced, U_transform = self._ratchet_lattice_reduction(Z)

        Logger("[Conditioning] Transforming inequality bounds to new conditioned space...", Logger.Levels.debug).log()
        B_reduced = self._transform_bounds(B_orig, Z, U_transform)

        return Z_reduced, B_reduced, U_transform

    def _extract_constraints(self) -> Tuple[np.ndarray, np.ndarray]:
        """
        Separates ``A`` into equality (``E``) and inequality (``B``) rows: row ``i`` is an equality when
        ``A_i v`` cannot leave 0 on the cone (box-bounded LP, tolerance ``1e-7``).
        :return: The equality (space reduction matrix), inequality matrix (bounds matrix).
        """
        # The LP runs on the mirrored cone {A v >= 0} and maximises A_i v there; by the symmetry v -> -v this is
        # -min over the true cone {A v <= 0}, so it is 0 exactly when A_i v == 0 on the whole cone.
        eq_rows, ineq_rows = [], []
        m = self.A.shape[0]

        for i in range(m):
            c = -self.A[i]
            res = opt.linprog(c, A_ub=-self.A, b_ub=np.zeros(m),
                              bounds=(-1, 1), method='highs')
            if res.success and -res.fun < 1e-7:
                eq_rows.append(self.A[i])
            else:
                ineq_rows.append(self.A[i])

        E = np.array(eq_rows, dtype=np.float64) if eq_rows else np.empty((0, self.d_orig))
        B = np.array(ineq_rows, dtype=np.float64) if ineq_rows else np.empty((0, self.d_orig))
        return E, B

    def _compute_integer_basis(self, E: np.ndarray) -> np.ndarray:
        """
        Finds the gapless integer basis for the equality hyperplanes: a basis of ALL integer solutions of ``E·v = 0``.

        Scaling the rational nullspace to integers can give a sub-lattice (``E = (3, 1, 1)``: ``(−1, 3, 0)``,
        ``(−1, 0, 3)``, index 3, never reaching ``(0, 1, −1)``).  The row Hermite normal form ``U·[Eᵀ | I] = H``
        (``U`` unimodular) instead gives the lattice itself: the rows of ``U`` whose ``Eᵀ`` part vanishes.  One HNF of
        a ``d × (m + d)`` integer matrix (python-flint), once per shard.
        :param E: equality matrix (its nullspace is the space we wish to search in)
        :return: The gapless integer basis matrix, ``(d, d − rank E)``.
        """
        if len(E) == 0:
            return np.eye(self.d_orig, dtype=np.int64)
        from flint import fmpz_mat

        rows = []
        for r in sp.Matrix(E).applyfunc(sp.nsimplify).tolist():
            den = sp.ilcm(*[sp.Rational(x).q for x in r])
            rows.append([int(sp.Rational(x) * den) for x in r])
        m, d = len(rows), self.d_orig
        aug = fmpz_mat([[rows[i][j] for i in range(m)] + [int(j == k) for k in range(d)] for j in range(d)])
        h = aug.hnf()
        basis = [[int(h[r, m + k]) for k in range(d)] for r in range(d)
                 if all(h[r, i] == 0 for i in range(m))]
        if not basis:
            return np.zeros((d, 0), dtype=np.int64)
        return np.array(basis, dtype=np.int64).T

    def _calculate_defect(self, Z: np.ndarray):
        """
        Calculates the Orthogonality Defect.
        :param Z: representative matrix of the search space
        :return: the Orthogonality Defect.
        """
        # Z columns are the basis vectors
        norms = np.linalg.norm(Z, axis=0)
        prod_norms = np.prod(norms)

        # Volume of the fundamental parallelepiped
        det_L = np.sqrt(np.abs(np.linalg.det(Z.T @ Z)))
        if det_L < 1e-9:
            return float('inf')
        return prod_norms / det_L

    def _ratchet_lattice_reduction(self, Z: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        Dynamically applies LLL and BKZ to orthogonalize the space, retaining strictly the best reduction found.
        :param Z: The integer basis matrix
        :return: Best reduced basis matrix, unimodular transformation matrix
        """
        M_fpylll = IntegerMatrix.from_matrix(Z.T.tolist())  # fpylll uses row-matrices
        U_fpylll = IntegerMatrix.identity(M_fpylll.nrows)

        # Baseline: Standard LLL
        LLL.reduction(M_fpylll, U_fpylll)
        Z_current = np.array([list(row) for row in M_fpylll]).T
        U_current = np.array([list(row) for row in U_fpylll])
        defect = self._calculate_defect(Z_current)
        Logger(f"\t\tLLL applied. Orthogonality Defect: {defect:.2f}", Logger.Levels.debug).log()

        # Escalation Ratchet: BKZ
        beta = 4
        best_Z = Z_current.copy()
        best_U = U_current.copy()
        best_defect = defect

        while defect > self.defect_tolerance and beta <= self.max_beta:
            Logger(f"\t\tDefect too high. Escalating to BKZ (Block Size: {beta})...", Logger.Levels.debug).log()
            param = BKZ.Param(block_size=beta, strategies=BKZ.DEFAULT_STRATEGY, auto_abort=True)
            BKZ.reduction(M_fpylll, param, U=U_fpylll)
            Z_current = np.array([list(row) for row in M_fpylll]).T
            U_current = np.array([list(row) for row in U_fpylll])
            defect = self._calculate_defect(Z_current)
            Logger(f"\t\tBKZ-{beta} applied. New Defect: {defect:.2f}", Logger.Levels.debug).log()
            beta += 2

            if defect < best_defect:
                best_defect = defect
                best_Z = Z_current.copy()
                best_U = U_current.copy()
        Logger(f"\t\tFinal defect is {best_defect}", Logger.Levels.debug).log()
        return best_Z, best_U

    def _transform_bounds(self, B_orig: np.ndarray, Z: np.ndarray, U_transform: np.ndarray):
        """
        Applies the transformation matrix U to the inequality bounds.
        :param B_orig: Original inequality matrix (``(k, d_orig)``).
        :param Z: The unreduced integer basis matrix of the search space.
        :param U_transform: Unimodular transformation matrix from the reduction.
        :return: The ``(k, d_flat)`` inequality matrix in the reduced basis, ``B_orig @ Z @ U^T``.
        """
        if len(B_orig) == 0:
            return np.empty((0, Z.shape[1]))

        # In fpylll: M_new = U * M_old.
        # Since M represents Z^T, this means Z_new = Z_old * U^T.
        # So flatland constraints are B * Z_old * U^T
        B_flat_raw = B_orig @ Z
        B_reduced = B_flat_raw @ U_transform.T
        return B_reduced
