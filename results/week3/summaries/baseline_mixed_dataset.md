# Baseline Dataset Mezclado (UCI + MS)

- Model: LogisticRegression(max_iter=1000), sin escalat
- Validación: Split original Train / Test (ventanas mezcladas)
- Features: 98 características

| Métrica | Valor |
|---|---|
| Accuracy | 0.8823 |
| F1 macro | 0.8807 |

## Matriu de confusió

            walking  upstairs  downstairs  sitting  standing
walking        1750        91          59        1         5
upstairs         93      1024          20        0         5
downstairs       57        87         862        0         1
sitting           0         1           0     1557       141
standing          1         0           2      308      1346
