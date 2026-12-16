"""Equilibração com banho térmico, seguida por produção microcanônica."""
import numpy as np
from .physics import LennardJones, initial_positions, thermal_velocities, verlet_step
from .observables import kinetic_energy, kinetic_temperature


def simulate(config, temperature, seed_sequence=None):
    config.validate()
    if not np.isfinite(temperature) or temperature <= 0:
        raise ValueError('A temperatura deve ser finita e positiva.')
    rng = np.random.default_rng(config.seed if seed_sequence is None else seed_sequence)
    positions = initial_positions(config.particles, config.box)
    velocities = thermal_velocities(rng, config.particles, temperature)
    model = LennardJones(config.particles, config.box, config.cutoff)
    forces, potential = model.evaluate(positions)
    equil_t = []
    for step in range(1, config.equilibration_steps + 1):
        positions, velocities, forces, potential = verlet_step(positions, velocities, forces, model, config.dt)
        if step % config.sample_every == 0:
            equil_t.append(kinetic_temperature(velocities))
        if step % config.refresh_every == 0:
            # Atualização global de momentos por Gibbs: banho térmico canônico.
            # Só na equilibração; não impõe histogramas na produção NVE.
            velocities = thermal_velocities(rng, config.particles, temperature)

    initial_energy = kinetic_energy(velocities) + potential
    samples, times, kinetic, potentials, temperatures = [], [], [], [], []
    for step in range(1, config.production_steps + 1):
        positions, velocities, forces, potential = verlet_step(positions, velocities, forces, model, config.dt)
        if step % config.sample_every == 0:
            samples.append(velocities.copy())
            times.append(step * config.dt)
            kinetic.append(kinetic_energy(velocities))
            potentials.append(potential)
            temperatures.append(kinetic_temperature(velocities))
    return dict(velocities=np.array(samples), time=np.array(times), kinetic=np.array(kinetic),
                potential=np.array(potentials), temperature=np.array(temperatures),
                equilibration_temperature=np.array(equil_t), initial_energy=initial_energy,
                target_temperature=temperature)
