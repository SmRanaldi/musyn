# NMF internals (`musyn.decomposition`)

The building blocks behind {func}`musyn.extract_synergies`. See
{doc}`../../user_guide/synergies` for the narrative version.

## Initialization strategies

```{eval-rst}
.. automodule:: musyn.decomposition.init_strategies
   :members:
```

## Multiplicative update rules

```{eval-rst}
.. automodule:: musyn.decomposition.updates
   :members:
```

## Fused update kernels

The element-wise steps of the multiplicative updates, with the Cython >
Numba > NumPy backend pattern (bit-identical results).
`MUSYN_NMF_BACKEND=cython|numba|numpy` forces a backend.

```{eval-rst}
.. automodule:: musyn.decomposition._nmf_kernels
   :members: mult_update_delta, mult_update_window, available_backends, set_backend
```

## NMF loop and multi-run

```{eval-rst}
.. automodule:: musyn.decomposition.nnmf
   :members:
```
