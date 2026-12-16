"""Verificações físicas independentes; execute python -m unittest -v."""
import unittest
import numpy as np
from gas_lj.config import Config
from gas_lj.physics import LennardJones, verlet_step, thermal_velocities
from gas_lj.observables import component_pdf, speed_pdf
from gas_lj.simulation import simulate


class PhysicsTests(unittest.TestCase):
    def test_force_is_negative_potential_gradient(self):
        model = LennardJones(2, 10., 2.5)
        for distance in (1.05, 1.5, 2.49):
            positions = np.array([[distance, 0., 0.], [0., 0., 0.]])
            force, _ = model.evaluate(positions)
            plus, minus = positions.copy(), positions.copy()
            plus[0, 0] += 1e-6
            minus[0, 0] -= 1e-6
            derivative = (model.evaluate(plus)[1] - model.evaluate(minus)[1]) / 2e-6
            self.assertAlmostEqual(force[0, 0], -derivative, places=6)
            np.testing.assert_allclose(force.sum(axis=0), 0, atol=1e-12)

    def test_periodic_invariance_and_cutoff(self):
        model = LennardJones(2, 10., 2.5)
        positions = np.array([[1.3, 0., 0.], [0., 0., 0.]])
        expected = model.evaluate(positions)
        positions[0, 0] += 10.
        actual = model.evaluate(positions)
        np.testing.assert_allclose(actual[0], expected[0], atol=1e-12)
        self.assertAlmostEqual(actual[1], expected[1])
        positions[0, 0] = 2.5
        force, energy = model.evaluate(positions)
        np.testing.assert_allclose(force, 0.)
        self.assertEqual(energy, 0.)

    def test_energy_convergence_fixed_physical_time(self):
        def error(dt):
            model = LennardJones(2, 10., 2.5)
            p = np.array([[4.4, 5., 5.], [5.6, 5., 5.]])
            v = np.array([[0., .1, 0.], [0., -.1, 0.]])
            f, u = model.evaluate(p)
            e0 = .5 * np.sum(v*v) + u
            errors = []
            for _ in range(round(1. / dt)):
                p, v, f, u = verlet_step(p, v, f, model, dt)
                errors.append(abs(.5 * np.sum(v*v) + u - e0))
            return max(errors)
        self.assertLess(error(.0025), error(.005) / 3.)

    def test_distribution_normalization_and_initial_momentum(self):
        x = np.linspace(-12., 12., 20001)
        speed = np.linspace(0., 12., 20001)
        self.assertAlmostEqual(np.trapezoid(component_pdf(x, 2.), x), 1., places=10)
        self.assertAlmostEqual(np.trapezoid(speed_pdf(speed, 2.), speed), 1., places=10)
        v = thermal_velocities(np.random.default_rng(42), 125, 2.)
        np.testing.assert_allclose(v.sum(axis=0), 0., atol=1e-12)

    def test_simulation_reproducibility(self):
        c = Config(particles=27, equilibration_steps=20, production_steps=30)
        a, b = simulate(c, 1.), simulate(c, 1.)
        np.testing.assert_array_equal(a['velocities'], b['velocities'])
        self.assertEqual(a['velocities'].shape, (3, 27, 3))
        np.testing.assert_allclose(a['velocities'].sum(axis=1), 0., atol=1e-12)


if __name__ == '__main__':
    unittest.main()
