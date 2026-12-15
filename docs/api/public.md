# Top-level API (`musyn`)

These seven names, plus the `preprocessing` subpackage, make up
`musyn.__all__` — everything reachable directly from `import musyn`.

## Envelope extraction

```{eval-rst}
.. autofunction:: musyn.extract_envelope
```

## Synergy extraction

```{eval-rst}
.. autofunction:: musyn.extract_synergies
```

## Synergy number selection

```{eval-rst}
.. autofunction:: musyn.select_synergy_number
```

Legacy criterion (Ranaldi et al. 2021 as published, event-based):

```{eval-rst}
.. autofunction:: musyn.select_synergy_number_legacy
```

## Quality metrics

```{eval-rst}
.. autofunction:: musyn.quality_ratio
```

```{eval-rst}
.. autofunction:: musyn.vaf
```

```{eval-rst}
.. autofunction:: musyn.r_squared
```
