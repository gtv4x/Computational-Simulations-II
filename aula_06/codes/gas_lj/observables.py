"""Temperatura cinética e distribuições analíticas tridimensionais."""
import numpy as np


def kinetic_energy(velocities):
    return float(0.5 * np.sum(velocities ** 2))


def kinetic_temperature(velocities):
    # Três graus de liberdade removidos pela fixação do centro de massa.
    return 2 * kinetic_energy(velocities) / (3 * (len(velocities) - 1))


def component_pdf(v, temperature):
    return np.exp(-v ** 2 / (2 * temperature)) / np.sqrt(2 * np.pi * temperature)


def speed_pdf(v, temperature):
    return np.sqrt(2 / np.pi) * v ** 2 / temperature ** 1.5 * np.exp(-v ** 2 / (2 * temperature))


def block_mean_error(values, blocks=10):
    """Erro padrão aproximado por blocos; exige blocos maiores que a correlação.

    O valor não constitui teste automático de independência das amostras.
    """
    chunks = np.array_split(values, min(blocks, len(values)))
    means = np.array([np.mean(chunk) for chunk in chunks])
    return float(np.std(means, ddof=1) / np.sqrt(len(means))) if len(means) > 1 else float('nan')


def summarize(result, config):
    velocities = result['velocities']
    speeds = np.linalg.norm(velocities, axis=-1)
    temperature = result['temperature'].mean()
    # Variância de uma partícula com momento total fixado: (1 - 1/N) T.
    effective_t = temperature * (1 - 1 / config.particles)
    energy = result['kinetic'] + result['potential']
    return {
        'target_temperature': float(result['target_temperature']),
        'measured_temperature': float(temperature),
        'temperature_block_standard_error': block_mean_error(result['temperature']),
        'component_means': velocities.mean(axis=(0, 1)).tolist(),
        'component_variances': velocities.var(axis=(0, 1)).tolist(),
        'canonical_component_variance_com_corrected': float(effective_t),
        'mean_speed': float(speeds.mean()),
        'maxwell_mean_speed_com_corrected': float(np.sqrt(8 * effective_t / np.pi)),
        'rms_speed': float(np.sqrt(np.mean(speeds ** 2))),
        'maxwell_rms_speed_com_corrected': float(np.sqrt(3 * effective_t)),
        'max_energy_deviation_per_particle': float(np.max(np.abs(energy - result['initial_energy'])) / config.particles),
        'energy_slope_per_particle': float(np.polyfit(result['time'], energy, 1)[0] / config.particles) if len(energy) > 1 else None,
        'samples': len(velocities),
    }
