# B2: Comparativa de 4 Models (Dataset Mezclat)

## Resultats Globals

              Model  Accuracy  F1 Macro  Temps (s)
Logistic Regression  0.873162  0.872199   9.660093
      Random Forest  0.892727  0.890765  19.253282
          SVM (RBF)  0.858454  0.861833  12.263543
K-Nearest Neighbors  0.819323  0.820342   0.623490

**Millor model:** Random Forest (F1 Macro: 0.8908)

## Matriu de confusió (Millor model)

            walking  upstairs  downstairs  sitting  standing
walking        1535       306          64        0         1
upstairs         64      1053          25        0         0
downstairs       30        66         910        0         1
sitting           0         0           0     1559       140
standing          2         0           0       96      1559
