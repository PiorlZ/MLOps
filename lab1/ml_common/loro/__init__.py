# ruff: noqa: E701, E702
"""T-LORO: харнесс честной оценки моделей детекции аномалий DTS на реальных записях МГТС.

Модули:
- matching — события (боксы x×t), матчинг 1:1, метрики, bootstrap;
- marks — фильтр отметок (без `unclear` и рамок T-ZAK), перевод оси времени;
- folds — leave-one-recording-out, пометка in/out-of-sample, защита от утечки в train_fn;
- gold — источники эталона на записи (псевдометки Spatial Z, справочно fiber_nn, синтетика);
- harness — CLI: конфиг → отчёт JSON (`dts-loro-report/1`) + markdown.

Данные и веса в git не попадают: пути — параметры конфига.
"""
