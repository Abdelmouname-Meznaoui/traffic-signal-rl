# Network asset

`single-intersection.net.xml` is copied unmodified from the
[`sumo-rl`](https://github.com/LucasAlegre/sumo-rl) repository's
`sumo_rl/nets/2way-single-intersection/single-intersection.net.xml`.

- Source licence: MIT, Copyright (c) 2018 Lucas Alegre.
- The network is a four-way signalised intersection with one incoming lane per
  approach and four green phases (plus yellow phases).
- Route/demand files are **not** copied; `src/scenarios.py` generates them
  deterministically from the experiment config.
