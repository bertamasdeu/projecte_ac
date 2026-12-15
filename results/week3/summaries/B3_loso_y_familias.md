# B3: LOSO y Ablación por Familias

## 1. Resultados LOSO (Por persona)

**Media Global Accuracy:** 0.9060
**Media Global F1 Macro:** 0.8993

Sujeto Dataset  Accuracy  F1 Macro
 uci_1     uci  0.892256  0.877253
 uci_3     uci  0.870968  0.867619
 uci_5     uci  0.860000  0.858111
 uci_6     uci  0.783582  0.769671
 uci_7     uci  0.894531  0.894055
 uci_8     uci  0.859031  0.863410
uci_11     uci  0.972973  0.972787
uci_14     uci  0.823529  0.825476
uci_15     uci  0.945312  0.945831
uci_16     uci  0.908784  0.925858
uci_17     uci  0.925926  0.927468
uci_19     uci  0.801444  0.773172
uci_21     uci  0.889937  0.917792
uci_22     uci  0.895582  0.875480
uci_23     uci  0.880000  0.882842
uci_25     uci  0.809524  0.751114
uci_26     uci  0.920886  0.930465
uci_27     uci  0.930464  0.942955
uci_28     uci  0.956954  0.958568
uci_29     uci  0.923636  0.927492
uci_30     uci  0.821086  0.825387
  ms_1      ms  0.919109  0.915103
 ms_11      ms  0.960714  0.959811
 ms_12      ms  0.966713  0.961760
 ms_13      ms  0.954930  0.958350
 ms_14      ms  0.961686  0.945892
 ms_15      ms  0.908323  0.886554
 ms_16      ms  0.928889  0.909926
 ms_17      ms  0.951344  0.945735
 ms_19      ms  0.846614  0.804844
  ms_2      ms  0.953271  0.947796
 ms_20      ms  0.869221  0.866266
 ms_22      ms  0.906456  0.897113
 ms_24      ms  0.969444  0.947851
  ms_3      ms  0.922633  0.883109
  ms_4      ms  0.921053  0.915960
  ms_5      ms  0.911081  0.897257
  ms_7      ms  0.895981  0.898497
  ms_9      ms  0.890841  0.818217
 uci_2     uci  0.897638  0.895044
 uci_4     uci  0.961977  0.961197
 uci_9     uci  0.903361  0.905558
uci_10     uci  0.966102  0.966976
uci_12     uci  0.900000  0.900252
uci_13     uci  0.916981  0.915574
uci_18     uci  0.919732  0.918667
uci_20     uci  0.954545  0.954329
uci_24     uci  0.961165  0.962144
 ms_10      ms  0.854369  0.831502
 ms_18      ms  0.911188  0.910766
 ms_21      ms  0.948148  0.944708
 ms_23      ms  0.760811  0.787536
  ms_6      ms  0.939470  0.943342
  ms_8      ms  0.921875  0.892472

## 2. Ablación por Familias de Features

          Familia  Nº Features  Accuracy  F1 Macro
       Todas (98)           98  0.888949  0.886297
  Solo Giroscopio           49  0.872892  0.865880
      Espectrales           30  0.866145  0.858132
       Temporales           68  0.859938  0.857393
    Solo Vertical           34  0.855890  0.847233
    Solo Magnitud           32  0.758332  0.756593
  Solo Horizontal           34  0.751451  0.750928
Solo Acelerómetro           49  0.744029  0.742785
