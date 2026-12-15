# Baseline UCI HAR (561 features)

- Model: LogisticRegression(max_iter=1000), sense escalat
- Validació: split original train (21 persones) / test (9 persones)

| Mètrica | Valor |
|---|---|
| Accuracy | 0.9610 |
| F1 macro | 0.9609 |

## Matriu de confusió

                    WALKING  WALKING_UPSTAIRS  WALKING_DOWNSTAIRS  SITTING  STANDING  LAYING
WALKING                 493                 0                   3        0         0       0
WALKING_UPSTAIRS         25               445                   1        0         0       0
WALKING_DOWNSTAIRS        3                12                 405        0         0       0
SITTING                   0                 3                   0      431        57       0
STANDING                  0                 0                   0       11       521       0
LAYING                    0                 0                   0        0         0     537
