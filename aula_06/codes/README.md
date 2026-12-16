# Gás de Lennard-Jones: distribuições de Maxwell–Boltzmann

Implementação do exercício computacional 2 da aula 06 de **Simulações Computacionais II — UNESP**. O programa simula um gás clássico tridimensional em baixa densidade, para diferentes temperaturas, e compara histogramas das três componentes da velocidade e de seu módulo com as distribuições de Maxwell–Boltzmann.

## Instalação

Requer Python 3.10 ou superior, NumPy e Matplotlib. Não utiliza GPU, Numba ou serviços externos.

A partir desta pasta (`aula_06/codes`):

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

No Windows, ative o ambiente com `.venv\Scripts\activate`.

## Execução

```bash
python exerc_02.py
```

O padrão simula 125 partículas em densidade reduzida 0,05 nas temperaturas reduzidas 1, 2 e 3. Para cada temperatura, executa 4.000 passos de equilibração e 8.000 de produção. O tempo de execução depende do computador; a avaliação das forças é quadrática no número de partículas.

Exemplo com parâmetros explícitos:

```bash
python exerc_02.py --temperatures 1 2 3 --particles 125 --density 0.05 --dt 0.005 --equilibration-steps 4000 --production-steps 8000 --sample-every 10 --seed 42
```

Execução curta para conferir instalação e geração dos arquivos (não serve para conclusões físicas):

```bash
python exerc_02.py --temperatures 1 2 --particles 27 --equilibration-steps 100 --production-steps 200 --output /tmp/gas-lj-teste
```

Use `python exerc_02.py --help` para consultar todas as opções. `--no-plots` executa sem importar Matplotlib. O backend gráfico é `Agg`: as imagens são gravadas sem abrir janelas.

## Parâmetros

| Opção | Padrão | Significado |
|---|---:|---|
| `--temperatures` | `1 2 3` | Temperaturas alvo de equilibração |
| `--particles` | `125` | Número de partículas |
| `--density` | `0.05` | Densidade numérica $\rho = N/L^3$ |
| `--dt` | `0.005` | Passo de integração |
| `--cutoff` | `2.5` | Raio de corte do potencial |
| `--equilibration-steps` | `4000` | Passos com banho térmico |
| `--production-steps` | `8000` | Passos NVE para coleta |
| `--sample-every` | `10` | Intervalo entre amostras |
| `--refresh-every` | `50` | Intervalo entre sorteios dos momentos na equilibração |
| `--seed` | `42` | Semente mestre |
| `--bins` | `60` | Classes dos histogramas |
| `--output` | `../results/exerc_02` | Diretório de saída, relativo ao script no padrão |

Para `--output` fornecido explicitamente, caminhos relativos são interpretados a partir do diretório de execução. Reexecutar na mesma pasta substitui arquivos de nomes coincidentes. Use uma pasta diferente para cada estudo. O código exige $r_c < L/2$; aumentar a densidade ou reduzir $N$ pode violar essa condição.

## Organização

```text
codes/
├── exerc_02.py             # CLI, execução por temperatura e exportação
├── gas_lj/
│   ├── __init__.py
│   ├── config.py           # Parâmetros e validação
│   ├── physics.py          # Forças, mínima imagem e Velocity-Verlet
│   ├── simulation.py       # Inicialização, equilibração e produção
│   ├── observables.py      # Temperatura, PDFs e resumo estatístico
│   └── plotting.py         # Histogramas e diagnósticos
├── test_gas_lj.py          # Testes físicos e numéricos
├── requirements.txt
└── README.md
```

## Modelo físico

Usamos unidades reduzidas, com $m = \sigma = \varepsilon = k_B = 1$. A unidade de tempo é $\sigma\sqrt{m/\varepsilon}$, a de velocidade é $\sqrt{\varepsilon/m}$ e a temperatura reduzida é $T^* = k_B T/\varepsilon$. As três dimensões têm condições periódicas. A caixa cúbica possui lado $L = (N/\rho)^{1/3}$.

O potencial original é $U_{\mathrm{LJ}}(r) = 4(r^{-12} - r^{-6})$. Para evitar descontinuidade da força no corte, implementamos a versão **shifted-force**:

$$
U_{\mathrm{sf}}(r) =
\begin{cases}
U_{\mathrm{LJ}}(r) - U_{\mathrm{LJ}}(r_c) + (r-r_c)F_{\mathrm{LJ}}(r_c), & r < r_c, \\
0, & r \geq r_c.
\end{cases}
$$

$$
F_{\mathrm{sf}}(r) =
\begin{cases}
F_{\mathrm{LJ}}(r) - F_{\mathrm{LJ}}(r_c), & r < r_c, \\
0, & r \geq r_c,
\end{cases}
\qquad
F_{\mathrm{LJ}}(r) = 24(2r^{-13} - r^{-7}).
$$

Assim, potencial e força tendem a zero em $r_c$. Esse procedimento modifica ligeiramente a interação original dentro do corte; não são adicionadas correções de cauda. Cada par é contado uma vez, e as forças são adicionadas com sinais opostos, respeitando a terceira lei de Newton. A separação usa a mínima imagem: $\Delta\mathbf{r} \leftarrow \Delta\mathbf{r} - L\,\operatorname{round}(\Delta\mathbf{r}/L)$.

## Etapas da simulação

1. **Inicialização:** posições em uma rede cúbica diluída para evitar sobreposições; velocidades gaussianas de variância $T$ alvo. Subtrai-se a velocidade do centro de massa, fixando o momento total em zero. Não se reescala a energia cinética para um valor exato.
2. **Equilibração:** integração Velocity-Verlet e renovação global das velocidades em intervalos regulares, a partir da distribuição canônica condicionada a momento total nulo. É um banho térmico por atualização dos momentos, que não preserva a dinâmica física durante essa etapa. A integração com passo finito introduz erro de discretização na amostragem.
3. **Produção NVE:** desliga-se o banho; posições e velocidades evoluem exclusivamente pelas forças. Os histogramas usam somente essa etapa.
4. **Análise:** registra-se temperatura, energias cinética e potencial e amostras completas das velocidades. Os histogramas têm área unitária (`density=True`).

Velocity-Verlet atualiza primeiro meia etapa de velocidade, depois a posição, recalcula a força e completa a velocidade. O método tem erro global de segunda ordem e precisa de uma nova avaliação de força por passo.

A temperatura cinética é $T = 2K/[3(N-1)]$, porque três graus de liberdade foram removidos com a fixação do centro de massa. Na produção, $T$ flutua e sua média pode diferir da temperatura alvo: o banho já foi desligado e a energia de cada execução é fixa.

## Comparação com Maxwell–Boltzmann

Para massa unitária, as previsões no limite termodinâmico são:

$$
p(v_\alpha) = \frac{1}{\sqrt{2\pi T}}\exp\left(-\frac{v_\alpha^2}{2T}\right),
\qquad \alpha \in \{x,y,z\}.
$$

$$
p(v) = \sqrt{\frac{2}{\pi}}\,\frac{v^2}{T^{3/2}}\exp\left(-\frac{v^2}{2T}\right),
\qquad v \geq 0.
$$

$$
\langle v\rangle = \sqrt{\frac{8T}{\pi}},
\qquad
\sqrt{\langle v^2\rangle} = \sqrt{3T}.
$$

Com momento total fixado, a marginal canônica de uma partícula tem variância $\theta = (1-1/N)T$. As curvas e os momentos teóricos exportados usam $\theta$ em lugar de $T$. São desenhadas duas referências: uma com a temperatura alvo e outra com a média medida em NVE. Isso permite distinguir diferenças de temperatura de diferenças de forma da distribuição.

**Limite da comparação:** em um sistema NVE finito, a marginal exata não é rigorosamente gaussiana, pois a energia total também está fixada. A correção de centro de massa não elimina esse efeito. Maxwell–Boltzmann é a referência aproximada para $N$ suficientemente grande. Além disso, as velocidades de partículas e instantes diferentes são correlacionadas.

Ao aumentar $T$, esperamos componentes centradas em zero com maior largura, e a distribuição do módulo deslocada para velocidades maiores. A distribuição dos momentos clássicos não depende da forma do potencial no ensemble canônico, embora as interações controlem a dinâmica e os tempos de relaxação.

## Arquivos de saída

Na pasta escolhida:

- `execucao.json`: configuração, temperaturas, versão do NumPy e resumos;
- `comparacao_temperaturas.png`: histogramas sobrepostos de $v_x$ e do módulo;
- uma subpasta numerada por temperatura, contendo:
  - `dados.npz`: velocidades com formato `(amostras, partículas, 3)`, tempo de produção, temperaturas, energias, temperatura na equilibração e energia inicial NVE;
  - `observaveis.csv`: tempo, temperatura e energias totais cinética e potencial;
  - `resumo.json`: momentos das distribuições, temperatura média, erro padrão aproximado por blocos, desvio máximo da energia por partícula e inclinação de sua série temporal;
  - `distribuicoes.png`: histogramas das três componentes e do módulo, com curvas teóricas;
  - `diagnosticos.png`: temperatura na equilibração, temperatura na produção e desvio da energia por partícula.

A primeira amostra NVE ocorre após `sample_every` passos; a energia inicial é armazenada separadamente como referência. Em modo `--no-plots`, apenas os arquivos numéricos são gravados.

Exemplo de leitura:

```python
import numpy as np

data = np.load('../results/exerc_02/01_T_1/dados.npz')
velocities = data['velocities']
speeds = np.linalg.norm(velocities, axis=-1)
print(velocities.shape, speeds.mean())
```

## Validação e uso científico

Execute os testes a partir de `codes`:

```bash
python -m unittest -v
```

Os testes verificam a força pelo gradiente numérico do potencial, ação e reação, invariância periódica, valor no corte, normalização das PDFs, momento total nulo, reprodutibilidade e redução do erro de energia ao dividir o passo por dois para um mesmo tempo físico.

Os parâmetros padrão são um ponto de partida. Antes de apresentar conclusões:

- Confira se a temperatura de equilibração estabilizou e se os histogramas são semelhantes entre segmentos da produção.
- Repita com mais tempo de equilibração e produção; um gás diluído pode apresentar poucas colisões em trajetórias curtas.
- Reduza $\Delta t$ mantendo o mesmo tempo físico (duplique as contagens de passos ao dividir $\Delta t$ por dois) e compare os diagnósticos de energia.
- Compare sementes diferentes e aumente $N$ para avaliar flutuações e efeitos finitos.
- Confira as séries temporais antes de interpretar um histograma visualmente próximo da teoria como evidência de equilíbrio.

O erro padrão de temperatura usa até dez blocos consecutivos. É uma estimativa exploratória: blocos precisam ser maiores que o tempo de correlação. O código não estima automaticamente esse tempo nem fornece intervalos de confiança dos histogramas. As amostras não devem ser tratadas como observações independentes.

As sementes de cada temperatura são derivadas por `SeedSequence.spawn`; a mesma configuração e ordem de temperaturas reproduzem os resultados no mesmo ambiente numérico. Alterar a ordem modifica a associação entre temperatura e sequência aleatória.

O algoritmo de pares usa memória e tempo $\mathcal{O}(N^2)$; esta versão privilegia clareza para sistemas pequenos. Sistemas grandes exigem listas de vizinhos/células. Valores arbitrários de densidade e temperatura não garantem fase gasosa. O programa não identifica fases automaticamente.

## Referências

- Material da aula 06, *Dinâmica Molecular*, Simulações Computacionais II, UNESP, exercício computacional 2.
- N. J. Giordano e H. Nakanishi, *Computational Physics*, capítulo 9.

O código e esta documentação não geram nem editam o relatório LaTeX.
