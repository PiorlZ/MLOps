# T-2.3: пересчёт минимума отметок (must 7)

`calc.py` — симуляция ширины интервала и мощности для критериев выпуска (`docs/ml/RELEASE_CRITERIA.md`). Данных МГТС не читает: только синтетическая модель кластеров (Dirichlet), seed 20261024.

```bash
OMP_NUM_THREADS=4 python ml_common/loro/t2_3/calc.py   # numpy, scipy; пишет calc_out.txt рядом
```

`calc_out.txt` — вывод прогона (numpy 2.5.4, scipy 1.18.1). Обоснование порогов — раздел «Источники» в `docs/ml/RELEASE_CRITERIA.md` и [PR #301](https://github.com/werd0y45/haklolarp/pull/301).
