# B4: Balanceo y Normalización (Random Forest)

## Comparativa de Técnicas

               Técnica  Accuracy  F1 Macro
Baseline (Sin ajustes)  0.897045  0.895354
        Pesos de Clase  0.887600  0.885549
      Pesos de Dataset  0.892727  0.891338
   Z-score por Dataset  0.906490  0.904600

**Modelo:** RandomForestClassifier({'n_estimators': 300, 'n_jobs': -1, 'random_state': 42}). Pesos `w_class` y `w_dataset` tomados de los metadatos (sample_weight).

**Nota teórica:** Se ha aplicado un Z-score independiente por dataset para mitigar el Domain Shift (diferencia de distribución entre UCI y MS).
