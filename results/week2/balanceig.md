# A5. Balanceig de classes UCI HAR

- Model: SVM_RBF (millor d'A3), Pipeline(StandardScaler + model)
- Validació: GroupKFold(n_splits=5) per persona, mateixos folds abans/després
- Balanceig: class_weight='balanced' (NB: sample_weight calculat amb el train del fold)

## Recomptes per activitat

WALKING               1722
WALKING_UPSTAIRS      1544
WALKING_DOWNSTAIRS    1406
SITTING               1777
STANDING              1906
LAYING                1944

## Resum (mitjana ± std entre folds)

         configuracio  accuracy_mean  accuracy_std  f1_macro_mean  f1_macro_std
      sense balanceig         0.9384        0.0249         0.9360        0.0278
class_weight=balanced         0.9389        0.0245         0.9365        0.0274

## Diferència F1 macro per fold

0    0.0007
1   -0.0004
2    0.0004
3    0.0010
4    0.0010

## Per classe (out-of-fold)

                       abans                        despres                       delta       
                   precision recall     f1 suport precision recall     f1 suport recall     f1
WALKING                0.985  0.905  0.943   1722     0.985  0.905  0.943   1722  0.000  0.000
WALKING_UPSTAIRS       0.907  0.957  0.932   1544     0.908  0.957  0.932   1544  0.000  0.001
WALKING_DOWNSTAIRS     0.888  0.937  0.912   1406     0.889  0.940  0.914   1406  0.003  0.002
SITTING                0.922  0.911  0.917   1777     0.920  0.915  0.917   1777  0.004  0.001
STANDING               0.926  0.929  0.927   1906     0.929  0.926  0.927   1906 -0.003  0.000
LAYING                 0.992  0.989  0.991   1944     0.993  0.989  0.991   1944 -0.001 -0.000
