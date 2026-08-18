import importlib.util
import os
import sys
import unittest

import numpy as np


PACKAGE_NAME = 'NearFieldOptics'
REPOSITORY_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _load_checkout():
    """Load this checkout even when another NearFieldOptics copy is on sys.path."""

    for module_name in list(sys.modules):
        if module_name == PACKAGE_NAME or module_name.startswith(PACKAGE_NAME + '.'):
            del sys.modules[module_name]

    package_path = os.path.join(REPOSITORY_ROOT, '__init__.py')
    spec = importlib.util.spec_from_file_location(
        PACKAGE_NAME,
        package_path,
        submodule_search_locations=[REPOSITORY_ROOT],
    )
    package = importlib.util.module_from_spec(spec)
    sys.modules[PACKAGE_NAME] = package
    spec.loader.exec_module(package)
    return package


_load_checkout()

from NearFieldOptics import Materials as Mat
from NearFieldOptics.Materials.TransferMatrixMedia.Calculator import (
    _surface_conductivity,
)


class QAwareSurface(Mat.Surface):

    def __init__(self):
        Mat.Surface.__init__(self)
        self.received_q = None

    def conductivity(self, freq, q=0):
        self.received_q = np.asarray(q).copy()
        return np.asarray(q, dtype=float) * 1e-2


class LegacySurface(Mat.Surface):

    def __init__(self):
        Mat.Surface.__init__(self)
        self.calls = 0

    def conductivity(self, freq):
        self.calls += 1
        return np.zeros_like(np.asarray(freq), dtype=float)


class EnhancementSurface(Mat.Surface):

    def __init__(self):
        Mat.Surface.__init__(self, sigma0=1.0)
        self.received_enhancement = None

    def conductivity(self, freq, enhancement=1):
        self.received_enhancement = enhancement
        return self.sigma0 * enhancement + np.zeros_like(np.asarray(freq))


class FailingQAwareSurface(object):

    def __init__(self):
        self.calls = 0

    def conductivity(self, freq, q=0):
        self.calls += 1
        raise TypeError('q-aware conductivity failure')


class TestTransferMatrixSurfaceConductivity(unittest.TestCase):

    @staticmethod
    def _stack_with_surface(surface):
        return Mat.LayeredMediaTM(
            (Mat.SiO2_300nm, 285e-7),
            surface,
            exit=Mat.Si,
        )

    def test_q_dependent_surface_receives_momentum_grid(self):
        surface = QAwareSurface()
        freq = np.linspace(800, 900, 3)
        q = np.linspace(1e4, 2e5, 4)

        rp = self._stack_with_surface(surface).reflection_p(freq, q)

        np.testing.assert_allclose(np.asarray(surface.received_q).reshape(-1), q)
        self.assertEqual(np.asarray(rp).shape, (3, 4))
        self.assertTrue(np.all(np.isfinite(np.asarray(rp))))

    def test_legacy_surface_remains_frequency_only(self):
        surface = LegacySurface()
        freq = np.linspace(800, 900, 3)
        q = np.linspace(1e4, 2e5, 4)

        rp = self._stack_with_surface(surface).reflection_p(freq, q)

        self.assertEqual(surface.calls, 1)
        self.assertTrue(np.all(np.isfinite(np.asarray(rp))))

    def test_legacy_enhancement_parameter_does_not_receive_q(self):
        surface = EnhancementSurface()
        freq = np.linspace(800, 900, 3)
        q = np.linspace(1e4, 2e5, 4)

        rp = self._stack_with_surface(surface).reflection_p(freq, q)

        self.assertEqual(surface.received_enhancement, 1)
        self.assertTrue(np.all(np.isfinite(np.asarray(rp))))

    def test_q_aware_errors_are_not_retried_as_legacy_calls(self):
        surface = FailingQAwareSurface()

        with self.assertRaisesRegex(TypeError, 'q-aware conductivity failure'):
            _surface_conductivity(surface, np.array([800.0]), np.array([1e4]))

        self.assertEqual(surface.calls, 1)

    def test_standard_layered_media_smoke_is_finite(self):
        freq = np.linspace(800, 900, 5)
        q = np.linspace(1e4, 2e5, 7)
        stack = Mat.LayeredMediaTM(
            (Mat.BN_Caldwell, 10e-7),
            (Mat.SiO2_300nm, 285e-7),
            exit=Mat.Si,
        )

        rp = stack.reflection_p(freq, q)

        self.assertEqual(np.asarray(rp).shape, (5, 7))
        self.assertTrue(np.all(np.isfinite(np.asarray(rp))))


if __name__ == '__main__':
    unittest.main()
