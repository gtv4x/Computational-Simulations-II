"""Forças de pares, condições periódicas e um passo de Velocity-Verlet."""
import numpy as np


class LennardJones:
    """LJ com força deslocada: U e F são contínuos no corte.

    U_sf(r) = U_LJ(r) - U_LJ(rc) + (r-rc) F_LJ(rc), r < rc.
    F_sf(r) = F_LJ(r) - F_LJ(rc). Sem correções de cauda.
    Avaliação vetorizada O(N²), contando cada par uma única vez.
    """
    def __init__(self, particles, box, cutoff):
        self.i, self.j = np.triu_indices(particles, 1)
        self.box, self.cutoff = box, cutoff
        self.uc = 4 * (cutoff ** -12 - cutoff ** -6)
        self.fc = 24 * (2 * cutoff ** -13 - cutoff ** -7)

    def evaluate(self, positions):
        delta = positions[self.i] - positions[self.j]
        delta -= self.box * np.rint(delta / self.box)
        r2 = np.einsum('ij,ij->i', delta, delta)
        if np.any(r2 == 0):
            raise FloatingPointError('Partículas sobrepostas.')
        active = r2 < self.cutoff ** 2
        r = np.sqrt(r2[active])
        inv6 = r ** -6
        potential = np.sum(4 * (inv6 ** 2 - inv6) - self.uc + (r - self.cutoff) * self.fc)
        radial_force = 24 * (2 * inv6 ** 2 - inv6) / r - self.fc
        pairs = delta[active] * (radial_force / r)[:, None]
        forces = np.zeros_like(positions)
        np.add.at(forces, self.i[active], pairs)
        np.add.at(forces, self.j[active], -pairs)
        if not np.isfinite(forces).all() or not np.isfinite(potential):
            raise FloatingPointError('Força não finita: reduza dt ou verifique as posições.')
        return forces, float(potential)


def verlet_step(positions, velocities, forces, model, dt):
    """Uma nova avaliação de força; massa unitária."""
    velocities = velocities + 0.5 * dt * forces
    positions = (positions + dt * velocities) % model.box
    forces, potential = model.evaluate(positions)
    velocities = velocities + 0.5 * dt * forces
    return positions, velocities, forces, potential


def initial_positions(particles, box):
    """Rede cúbica diluída: evita sobreposições na configuração inicial."""
    side = int(np.ceil(particles ** (1 / 3)))
    grid = np.indices((side, side, side)).reshape(3, -1).T
    return (grid[:particles] + 0.5) * box / side


def thermal_velocities(rng, particles, temperature):
    """Gaussiana canônica condicionada a momento total nulo, sem reescala."""
    velocities = rng.normal(0, np.sqrt(temperature), (particles, 3))
    return velocities - velocities.mean(axis=0)
