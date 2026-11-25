import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from scipy import sparse

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import build_te_v4 as te


class RidgeSolverTest(unittest.TestCase):
    def test_ridge_solver_uses_jacobi_preconditioner(self):
        gram = sparse.csr_matrix(
            np.array(
                [
                    [4.0, 1.0, 0.0],
                    [1.0, 3.0, 1.0],
                    [0.0, 1.0, 2.0],
                ]
            )
        )
        penalties = np.array([3.0, 10.0, 20.0])
        rhs = np.arange(21, dtype=np.float64).reshape(3, 7) / 10.0
        expected_preconditioner = 1.0 / (gram.diagonal() + penalties)
        captured = []
        real_cg = te.cg

        def capture_cg(matrix, vector, **kwargs):
            captured.append(kwargs)
            return real_cg(matrix, vector, **kwargs)

        with patch.object(te, "cg", side_effect=capture_cg):
            solution = te.solve_ridge_system(gram, rhs, penalties)

        self.assertEqual(len(captured), te.N_CLASSES)
        for kwargs in captured:
            self.assertEqual(kwargs["rtol"], 1e-5)
            self.assertEqual(kwargs["maxiter"], 150)
            self.assertIsNotNone(kwargs.get("M"))
            np.testing.assert_allclose(
                kwargs["M"].diagonal(), expected_preconditioner, rtol=1e-12
            )

        system = gram + sparse.diags(penalties, format="csr")
        np.testing.assert_allclose(system @ solution, rhs, rtol=1e-5, atol=1e-12)


if __name__ == "__main__":
    unittest.main()
