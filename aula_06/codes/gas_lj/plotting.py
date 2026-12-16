"""Figuras de distribuições e diagnósticos; backend sem interface gráfica."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from .observables import component_pdf, speed_pdf


def plot_results(result, summary, config, destination, bins=60):
    plt.rcParams.update({'font.family': 'serif', 'mathtext.fontset': 'cm'})
    velocities = result['velocities'].reshape(-1, 3)
    speeds = np.linalg.norm(velocities, axis=1)
    target = float(result['target_temperature'])
    measured = summary['measured_temperature']
    correction = 1 - 1 / config.particles
    fig, axes = plt.subplots(2, 2, figsize=(10, 7), constrained_layout=True)
    grid = np.linspace(-1.1 * abs(velocities).max(), 1.1 * abs(velocities).max(), 500)
    for index, ax in enumerate(axes.flat[:3]):
        ax.hist(velocities[:, index], bins=bins, density=True, alpha=.55, label='Simulação NVE')
        ax.plot(grid, component_pdf(grid, target * correction), '--', label='MB: T alvo, CM fixo')
        ax.plot(grid, component_pdf(grid, measured * correction), label='MB: T medida, CM fixo')
        ax.set(xlabel=rf'$v_{"xyz"[index]}^*$', ylabel='Densidade de probabilidade')
    ax = axes.flat[3]
    grid = np.linspace(0, speeds.max() * 1.1, 500)
    ax.hist(speeds, bins=bins, density=True, alpha=.55, label='Simulação NVE')
    ax.plot(grid, speed_pdf(grid, target * correction), '--', label='MB: T alvo, CM fixo')
    ax.plot(grid, speed_pdf(grid, measured * correction), label='MB: T medida, CM fixo')
    ax.set(xlabel=r'$|\mathbf{v}^*|$', ylabel='Densidade de probabilidade')
    for ax in axes.flat:
        ax.legend(fontsize=8)
        ax.grid(alpha=.2)
    fig.suptitle(rf'Gás de Lennard-Jones: $T_{{alvo}}^*={target:g}$, $\rho^*={config.density:g}$')
    fig.savefig(destination / 'distribuicoes.png', dpi=180)
    plt.close(fig)

    fig, axes = plt.subplots(3, 1, figsize=(9, 8), constrained_layout=True)
    eq_time = np.arange(1, len(result['equilibration_temperature']) + 1) * config.sample_every * config.dt
    axes[0].plot(eq_time, result['equilibration_temperature'], lw=.8)
    axes[0].axhline(target, ls='--', color='black', label='T alvo')
    axes[0].set(xlabel='Tempo de equilibração', ylabel=r'$T^*$')
    axes[0].legend()
    axes[1].plot(result['time'], result['temperature'], lw=.8)
    axes[1].axhline(target, ls='--', color='black')
    axes[1].set(xlabel='Tempo de produção NVE', ylabel=r'$T^*$')
    energy = result['kinetic'] + result['potential']
    axes[2].plot(result['time'], (energy - result['initial_energy']) / config.particles)
    axes[2].set(xlabel='Tempo de produção NVE', ylabel=r'$(E-E_0)/N$')
    for ax in axes:
        ax.grid(alpha=.2)
    fig.savefig(destination / 'diagnosticos.png', dpi=180)
    plt.close(fig)


def plot_comparison(results, destination, bins=60):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), constrained_layout=True)
    for result in results:
        velocities = result['velocities'].reshape(-1, 3)
        label = rf'$T_{{alvo}}^*={float(result["target_temperature"]):g}$'
        axes[0].hist(velocities[:, 0], bins=bins, density=True, histtype='step', label=label)
        axes[1].hist(np.linalg.norm(velocities, axis=1), bins=bins, density=True, histtype='step', label=label)
    axes[0].set(xlabel=r'$v_x^*$', ylabel='Densidade de probabilidade')
    axes[1].set(xlabel=r'$|\mathbf{v}^*|$', ylabel='Densidade de probabilidade')
    for ax in axes:
        ax.legend()
        ax.grid(alpha=.2)
    fig.savefig(destination / 'comparacao_temperaturas.png', dpi=180)
    plt.close(fig)
