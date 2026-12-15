# A4. Resultats per persona (UCI HAR, LOSO, 561 features)

- Model: LogisticRegression dins d'un Pipeline amb StandardScaler
- Validació: LeaveOneGroupOut (30 folds, groups=subject)

- Accuracy global OOF: 0.9580
- F1 macro global OOF: 0.9579
- Per persona: accuracy 0.957 ± 0.046, F1 macro 0.955 ± 0.052

- 3 pitjors (subject): [14, 6, 16]
- 3 millors (subject): [30, 22, 15]

## Matriu de confusió global

                    WALKING  WALKING_UPSTAIRS  WALKING_DOWNSTAIRS  SITTING  STANDING  LAYING
WALKING                1646                62                  14        0         0       0
WALKING_UPSTAIRS         40              1485                  19        0         0       0
WALKING_DOWNSTAIRS       11                38                1355        0         2       0
SITTING                   0                 2                   0     1656       110       9
STANDING                  0                 0                   0      121      1785       0
LAYING                    0                 0                   0        5         0    1939
