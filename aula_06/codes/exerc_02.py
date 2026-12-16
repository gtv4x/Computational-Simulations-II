"""Entrada CLI do exercício computacional 2 da aula 6. Consulte README.md."""
import argparse
import json
from pathlib import Path
import numpy as np
from gas_lj.config import Config
from gas_lj.simulation import simulate
from gas_lj.observables import summarize


def main():
    defaults = Config()
    parser = argparse.ArgumentParser(description='Gás LJ 3D: histogramas e Maxwell–Boltzmann.')
    parser.add_argument('--temperatures', type=float, nargs='+', default=[1., 2., 3.])
    for field in ('particles', 'density', 'dt', 'cutoff', 'equilibration_steps',
                  'production_steps', 'sample_every', 'refresh_every', 'seed'):
        default = getattr(defaults, field)
        parser.add_argument('--' + field.replace('_', '-'), type=type(default), default=default)
    parser.add_argument('--bins', type=int, default=60)
    parser.add_argument('--output', type=Path, default=Path(__file__).resolve().parent.parent / 'results' / 'exerc_02')
    parser.add_argument('--no-plots', action='store_true', help='Salva dados sem importar Matplotlib.')
    args = parser.parse_args()
    config = Config(**{field: getattr(args, field) for field in vars(defaults)})
    config.validate()
    if args.bins < 2 or any(not np.isfinite(t) or t <= 0 for t in args.temperatures):
        parser.error('Use bins >= 2 e temperaturas finitas positivas.')
    # Subpastas numeradas evitam colisões entre temperaturas ou valores repetidos.
    args.output.mkdir(parents=True, exist_ok=True)
    metadata = {'config': config.as_dict(), 'temperatures': args.temperatures,
                'numpy_version': np.__version__, 'summaries': []}
    results = []
    seeds = np.random.SeedSequence(config.seed).spawn(len(args.temperatures))
    for index, (temperature, seed) in enumerate(zip(args.temperatures, seeds), start=1):
        print(f'[{index}/{len(seeds)}] T*={temperature:g}', flush=True)
        result = simulate(config, temperature, seed)
        summary = summarize(result, config)
        destination = args.output / f'{index:02d}_T_{temperature:g}'
        destination.mkdir(exist_ok=True)
        np.savez_compressed(destination / 'dados.npz', **result)
        (destination / 'resumo.json').write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding='utf-8')
        np.savetxt(destination / 'observaveis.csv', np.column_stack([result[k] for k in ('time', 'temperature', 'kinetic', 'potential')]),
                   delimiter=',', header='time,temperature,kinetic,potential', comments='')
        if not args.no_plots:
            from gas_lj.plotting import plot_results
            plot_results(result, summary, config, destination, args.bins)
        metadata['summaries'].append(summary)
        results.append(result)
        print(f'  T medida={summary["measured_temperature"]:.5f}; máximo |E-E0|/N={summary["max_energy_deviation_per_particle"]:.3e}', flush=True)
    if not args.no_plots:
        from gas_lj.plotting import plot_comparison
        plot_comparison(results, args.output, args.bins)
    (args.output / 'execucao.json').write_text(json.dumps(metadata, indent=2, ensure_ascii=False), encoding='utf-8')
    print(f'Resultados: {args.output.resolve()}')


if __name__ == '__main__':
    main()
