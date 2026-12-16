# t-SNE early exaggeration

Compare three attraction schedules in a small, exact NumPy t-SNE implementation:
no exaggeration, ordinary uniform early exaggeration, and an illustrative
threshold-based variant. The same synthetic 75-point, six-dimensional dataset,
joint affinities, initialization and optimizer settings feed every run. A JSON
file records the embeddings and optimization history; an SVG shows the results.

Early exaggeration temporarily strengthens attraction between nearby points.
The selective variant strengthens only pairs with `P[i,j] > threshold` and
multiplies all remaining pairs by an explicit `understate` factor. This is an
experiment, not a promise that selective exaggeration improves every dataset.
Labels color the plot only and never enter affinity calculation or optimization.

## Run

Use Python 3.10 or newer. Installing NumPy may need network access.
The experiment itself runs locally on a CPU with synthetic data.

```bash
python -m venv .venv
source .venv/bin/activate  # PowerShell users can run .\.venv\Scripts\Activate.ps1 instead
python -m pip install -r requirements.txt
python demo.py
python demo.py --threshold 0.0002 --exaggeration 8 --understate 0.3
python -B -m unittest discover -s tests -v
```

Outputs are
`artifacts/comparison.json` and `artifacts/comparison.svg`; open the SVG in a
browser or image viewer. `--output PATH` selects another directory. Generated
artifacts are ignored by Git. CLI errors return a nonzero exit code.

## Code map

| File | Responsibility and connections |
| --- | --- |
| `affinities.py` | Validates inputs, computes exact pairwise distances, fits one Gaussian precision per row by entropy search, and symmetrizes the probabilities. |
| `optimizer.py` | Defines validated settings, chooses early-phase attraction weights, computes Student-t repulsion and the exact gradient, and runs seeded momentum updates. Receives `P` from `affinities.py`. |
| `demo.py` | Creates seeded synthetic inputs, runs all three schedules, writes comparison JSON and a standalone SVG. Imports the affinity and optimizer functions. |
| `tests/test_tsne.py` | Checks affinity normalization/perplexity, finite-difference gradients for all three schedules, threshold equality, phase transitions, deterministic centered optimization and CLI artifacts. |
| `requirements.txt` | Declares the NumPy dependency. |
| `.gitignore` | Excludes environments, Python caches and generated artifacts. |

![t-SNE early exaggeration · Architecture and data flow](docs/architecture.svg)

## Mathematics and phase changes

Each row of $`C`$ contains Gaussian conditional probabilities with a zero
diagonal. Binary search adjusts each row's precision to target the requested
perplexity. With $`n`$ input points, the symmetric joint probabilities are

```math
P = \frac{C+C^\top}{2n}.
```

Duplicate points can make a target perplexity unattainable, but the
probability matrix stays finite and sums to one. This exact algorithm
uses quadratic storage and work per iteration.

For embedded points $`y_i`$, define $`\nu_{ii}=0`$. For distinct points, use

```math
\nu_{ij} = \frac{1}{1+\lVert y_i-y_j\rVert^2}, \qquad Z=\sum_{i,j}\nu_{ij}, \qquad Q_{ij}=\frac{\nu_{ij}}{Z}.
```

During early iterations, let $`a`$ be `exaggeration` and $`b`$ be `understate`.

| Mode | Early attraction weight $`W_{ij}`$ |
| --- | --- |
| `none` | $`P_{ij}`$ |
| `standard` | $`aP_{ij}`$ |
| `selective` | $`aP_{ij}`$ when $`P_{ij}`$ exceeds the threshold, otherwise $`bP_{ij}`$ |

At iteration `exaggeration_steps` all modes restore $`W=P`$. Renormalizing
$`W`$ during early iterations would cancel uniform exaggeration. For symmetric
$`W`$, the optimizer computes the following energy and gradient.

```math
E = \sum_{i,j} W_{ij} \log(1+\lVert y_i-y_j\rVert^2) + \log Z.
```

```math
\nabla_{y_i} E = 4 \sum_j (W_{ij}-Q_{ij}) \nu_{ij} (y_i-y_j).
```

When $`W=P`$, this energy differs from the KL divergence by a constant.
That equivalence breaks when the weights have nonunit mass. Each logged
`kl_original_p` uses the original normalized $`P`$ for every schedule,
including during the early phase.

The optimizer uses adaptive gains, momentum and recentering. This exact example
does not implement Barnes-Hut trees, FFT acceleration or a transform for unseen
points. The objective is nonconvex; seeds, perplexity and learning rate matter.
Panel scales are independent, and apparent cluster area or distance is not a
quantitative comparison of original high-dimensional distances.

## References

- [Original t-SNE paper, equations 4–5 and early exaggeration](https://jmlr.org/papers/volume9/vandermaaten08a/vandermaaten08a.pdf)
- [scikit-learn TSNE parameter documentation](https://scikit-learn.org/stable/modules/generated/sklearn.manifold.TSNE.html)
- [Open-source scikit-learn t-SNE implementation](https://github.com/scikit-learn/scikit-learn/blob/main/sklearn/manifold/_t_sne.py)

The thresholded schedule is an explicitly labeled experimental extension. The
references describe standard t-SNE and ordinary early exaggeration; they are
not evidence that this selective schedule is universally better.
