"""Parâmetros em unidades reduzidas: massa = sigma = epsilon = k_B = 1."""
from dataclasses import dataclass, asdict
import math


@dataclass(frozen=True)
class Config:
    particles: int = 125
    density: float = 0.05
    dt: float = 0.005
    cutoff: float = 2.5
    equilibration_steps: int = 4000
    production_steps: int = 8000
    sample_every: int = 10
    refresh_every: int = 50
    seed: int = 42

    @property
    def box(self):
        return (self.particles / self.density) ** (1 / 3)

    def validate(self):
        if self.particles < 2:
            raise ValueError('São necessárias pelo menos duas partículas.')
        for name in ('density', 'dt', 'cutoff'):
            value = getattr(self, name)
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f'{name} deve ser finito e positivo.')
        for name in ('equilibration_steps', 'production_steps', 'sample_every', 'refresh_every'):
            if getattr(self, name) < 1:
                raise ValueError(f'{name} deve ser positivo.')
        if self.production_steps < self.sample_every:
            raise ValueError('A produção deve incluir pelo menos uma amostra.')
        if self.cutoff >= self.box / 2:
            raise ValueError('O cutoff deve ser menor que L/2 para a mínima imagem.')
        if self.seed < 0:
            raise ValueError('A semente deve ser não negativa.')

    def as_dict(self):
        return {**asdict(self), 'box': self.box, 'units': 'm = sigma = epsilon = k_B = 1'}
