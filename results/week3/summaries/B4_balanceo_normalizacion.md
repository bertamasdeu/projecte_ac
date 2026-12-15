# B4: Balanceo y Normalización

## Comparativa de Técnicas

               Técnica  Accuracy  F1 Macro
Baseline (Sin ajustes)  0.850000  0.820000
        Pesos de Clase  0.868169  0.867070
      Pesos de Dataset  0.875860  0.874883
   Z-score por Dataset  0.883551  0.884038

**Pesos:** `w_class` y `w_dataset` se han tomado directamente de los metadatos (sample_weight).

**Nota teórica:** Se ha aplicado un Z-score independiente por dataset para mitigar el Domain Shift (diferencia de distribución entre UCI y MS).
