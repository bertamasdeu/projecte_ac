# Reconeixement d’activitat humana amb UCI HAR i MotionSense

Aquest projecte estudia si podem reconèixer cinc activitats físiques —caminar, pujar i baixar escales, seure i estar drets— a partir de dades d’acceleròmetre i giroscopi de mòbil. Hem comparat dades de 30 persones a UCI HAR amb dades de 24 persones de MotionSense i hem construït una base comuna de 27.869 finestres amb característiques invariants a l’orientació. El millor resultat conservador a dins de domini és el Random Forest sobre el test mixt, amb **accuracy 0,8976 i F1 macro 0,8956**. El cross-domain segueix sent un problema: la transferència UCI → MotionSense va obtenir accuracy 0,6743 i la inversa 0,5925 sense correccions.

## Dades

### UCI HAR

- 30 persones, Samsung Galaxy S II al cinturó, 50 Hz.
- 10.299 finestres ja tallades de 128 lectures amb 50% de solapament: 7.352 de train i 2.947 de test.
- Senyals: `total_acc_{x,y,z}`, `body_acc_{x,y,z}` i `body_gyro_{x,y,z}`.
- Descàrrega: [UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/240/human+activity+recognition+using+smartphones).

### MotionSense

- 24 persones, iPhone 6s a la butxaca, 50 Hz.
- 360 CSV: 15 carpetes d’activitat/prova × 24 subjectes.
- Usarem `userAcceleration.{x,y,z}`, `rotationRate.{x,y,z}` i `gravity.{x,y,z}`; descartem `attitude.*`.
- Descàrrega i metadades: [A_DeviceMotion_data.zip](https://github.com/mmalekzadeh/motion-sense/raw/master/data/A_DeviceMotion_data.zip) i [subjectes](https://raw.githubusercontent.com/mmalekzadeh/motion-sense/master/data/data_subjects_info.csv).

UCI i MotionSense tenen cinc classes comuns. Excloem `LAYING` i `jogging`. Les dades crus estan a `data/`, però la carpeta és ignorada per Git segons `.gitignore`.

## Com reproduir-ho

<!-- TODO: no hi ha environment.yml ni requirements.txt al repositori. Afegiu-los o documenteu les versions abans de l’entrega. -->

Instal·leu mínimament `numpy`, `pandas`, `scipy`, `matplotlib`, `scikit-learn` i `jupyter`.

```bash
python working/week1/download_data.py data
python working/week3/analyze_uci_raw.py
python working/week3/analyze_motionsense_raw.py
python working/week3/build_common_dataset.py
python working/week3/split_train_test.py
python working/week4/data_reduction.py
python working/week4/plot_reduction.py
```

Els notebooks es troben a `working/week2/` i `working/week3/baseline/`. Els resultats es desen a `results/week*/` i la base comuna i els splits a `data_work/common_dataset/`.

## Estructura del repositori

```text
data/                         # dades crues; ignorades per Git
data_work/                    # còpies de treball dels datasets
working/week1/                # descarrega i comprovacions inicials
working/week2/                # baseline i validació sobre UCI HAR
working/week3/                # base comuna i experiments supervisats
working/week4/                # reducció i cross-domain
working/archive/              # scripts antics de preprocessament i models
results/week2/                # resultats i gràfics d’UCI
results/week3/                # resultats comuns i experiments de la setmana
results/week4/                # reducció, cross-domain i gràfics finals
data_work/common_dataset/     # base comuna i train/test
data_work/preprocessed/       # NPZ i features derivades
Projecte AC - Procés.txt      # decisions i notes inicials del projecte
```

## Decision log

### Setmana 1 – Dades, split i baseline

**Problema:** UCI HAR i MotionSense tenen orientacions, posicions i etiquetes diferents. Només cinc de les seves classes coincideixen i les finestres solapades poden fer aparèixer molta informació quasi repetida d’una persona al train i al test.

**Proposta:**
- Per a W1 vam carregar i descriure els senyals crus i vam verificar unitats, orientacions i recompte de finestres a [comprovacions.py](working/week1/comprovacions.py).
- UCI té les finestres ja tallades. A MotionSense vam tallar cada CSV independentment amb finestra 128 i pas 64.
- El primer baseline UCI usa les 561 features originals i una `LogisticRegression`.

**Evidència:** el baseline original amb el split train/test real va obtenir accuracy **0,9610** i F1 macro **0,9609**; podeu veure-ho a [baseline.md](results/week2/baseline.md). També vam comparar validacions sobre totes les dades UCI:

| Validació | Accuracy mitjana | F1 macro mitjà |
|---|---:|---:|
| K-fold aleatori | 0,9844 | 0,9852 |
| GroupKFold per subjecte | 0,9579 | 0,9572 |
| Leave-One-Subject-Out | 0,9571 | 0,9554 |

Resultats a [validation_summary.csv](results/week2/validation_summary.csv).

**Anàlisi:** el K-fold aleatori és inflat perquè una finestra d’una persona pot compartir dades solapades amb altres finestres de la mateixa persona al test i al train. GroupKFold i LOSO mantenen cada subjecte sencer i donen rendiments més coherents. El baseline UCI és molt alt, però no mesura encara transferència entre dispositius.

**Decisió:** Mantenir el subjecte intacte en qualsevol split. A partir de la base comuna, UCI respecta la partició original i MotionSense tria 6 subjectes complets per al test amb llavor fixa 42; el procés està implementat a [split_train_test.py](working/week3/split_train_test.py).

### Setmana 2 – Decisió 1

**Problema:** Calia comparar models supervisats sense deixar que les finestres solapades produïssin una evaluació enganyosa.

**Proposta:** sobre les 561 features originals d’UCI vam comparar Logistic Regression, SVM lineal, SVM RBF, Random Forest i Naive Bayes amb `GroupKFold(n_splits=5)` i escalat dins del pipeline. Els experiments són a [A3_models.ipynb](working/week2/A3_models.ipynb).

**Evidència:** [uci_models.csv](results/week2/uci_models.csv):

| Model | Accuracy | F1 macro |
|---|---:|---:|
| Logistic Regression | 0,9580 | 0,9573 |
| SVM lineal | 0,9567 | 0,9556 |
| Random Forest | 0,9397 | 0,9373 |
| SVM RBF | 0,9384 | 0,9360 |
| Naive Bayes | 0,7208 | 0,7175 |

El Random Forest més simple i UCI no té encara el problema cross-domain.

**Anàlisi:** Logistic Regression i SVM lineal són molt semblants i superen clarament Random Forest i SVM RBF en aquest dataset. Naive Bayes queda molt per sota. La diferència principal de validació és subjecte, no classe.

**Decisió:** ens quedem amb Logistic Regression com a baseline fort i conservador dins de UCI, i reutilitzem Random Forest i SVM en les comparacions comunes posteriors.

### Setmana 3 – Decisió 2

**Problema:** Les característiques originals d’UCI no funcionaven directament a MotionSense i les orientacions dels mòbils difereixen. També era necessari mesurar persones noves i corregir desbalanceig i domain shift.

**Proposta:** construir una base comuna de 98 característiques sobre acceleració sense gravetat i giroscopi. Per cada mostra de cada finestra projectem ambdues magnituds sobre la gravetat i en traiem component vertical, horitzontal i magnitud. El procés és a [build_common_dataset.py](working/week3/build_common_dataset.py). La base queda descomposada en train/test per subjecte. Els experiments estan a [week3/baseline/](working/week3/baseline/).

**Evidència:**

| Experiment | Accuracy | F1 macro |
|---|---:|---:|
| Baseline Logistic mixt | 0,8823 | 0,8807 |
| Random Forest | 0,8927 | 0,8908 |
| Logistic Regression | 0,8732 | 0,8722 |
| SVM RBF | 0,8585 | 0,8618 |
| KNN | 0,8193 | 0,8203 |

Informes: [baseline_mixed_dataset.md](results/week3/summaries/baseline_mixed_dataset.md) i [B2_modelos_results.md](results/week3/summaries/B2_modelos_results.md).

La validació LOSO sobre les 54 persones id comunes va donar accuracy mitjana **0,9060** i F1 macro **0,8993** a [B3_loso_y_familias.md](results/week3/summaries/B3_loso_y_familias.md). En aquesta mateixa anàlisi, totes les 98 característiques van superar les famílies individuals.

**Anàlisi:**
- Random Forest va millorar el baseline mixt i va ser el millor dels quatre models.
- Els pesos de classe i dataset, el Z-score per dataset i la reducció del train tenen efectes diferents segons el model. A Random Forest, el Z-score va passar de 0,897045/0,895354 a 0,906490/0,904600 segons [B4_balanceo_normalizacion_rf.md](results/week3/summaries/B4_balanceo_normalizacion_rf.md).
- PCA va arribar a 90% de variància amb 20 components i 95% amb 30; sense PCA es mantenia un resultat lleugerament millor, 0,873836/0,872947. Veure [B5_pca_domain_shift.md](results/week3/summaries/B5_pca_domain_shift.md).
**Decisió:** mantenim la base invariant i el split per subjectes. Random Forest és el model de referència del modelatge mixt i conservar 98 característiques és millor que reduir-les a una família o a 20–30 components en els resultats guardats.

### Setmana 4 – Decisió 3 i producte final

**Problema:** el train estava desbalancejat i contenia moltes finestres solapades. També volíem mesurar si un model entrenat amb un dataset funcionava directament en l’altre, és a dir, si el cross-domain era viable. A més, comparàvem si undersampling repartit en el temps mantenia el rendiment i reduïa el cost.

**Proposta:** reduir només el train fins a igualar totes les classes a 2.351 finestres per classe (11.755 finestres totals), conservant test i repartint la selecció dins de cada subjecte/CSV. També vam executar les dues direccions cross-domain sense partició nova i amb Z-score per dataset. El codi és a [data_reduction.py](working/week4/data_reduction.py), [plot_reduction.py](working/week4/plot_reduction.py), [cross_domain_UCI](working/week4/cross_domain_UCI) i [cross_domain_MS](working/week4/cross_domain_MS).

**Evidència:**

| Model i configuració | Accuracy | F1 macro |
|---|---:|---:|
| LR complet | 0,8730 | 0,8722 |
| LR class_weight | 0,8636 | 0,8636 |
| LR train reduït | 0,8620 | 0,8626 |
| RF complet | 0,8976 | 0,8956 |
| RF class_weight | 0,9003 | 0,8983 |
| RF train reduït | 0,8774 | 0,8753 |

Transferència entre datasets:

| Direcció i configuració | Accuracy | F1 macro |
|---|---:|---:|
| UCI → MotionSense, sense correcció | 0,6743 | 0,6309 |
| UCI → MotionSense, Z-score per domini | 0,5891 | 0,5686 |
| MotionSense → UCI, sense correcció | 0,5925 | 0,5745 |
| MotionSense → UCI, Z-score per domini | 0,6560 | 0,6360 |

Dades i gràfics: [reduction_comparison_summary.csv](results/week4/reduction_comparison_summary.csv), [reduction_metrics.png](results/week4/reduction_metrics.png), [reduction_confusion.png](results/week4/reduction_confusion.png), [UCI → MotionSense](results/week4/cross_domain_UCI_to_MS/cross_domain_results.csv) i [MotionSense → UCI](results/week4/cross_domain_MS_to_UCI/cross_domain_ms_to_uci_results.csv). També hi ha el [resum B6](results/week4/summaries/B6_cross_domain.md).

**Anàlisi:** el train va passar de 20.458 a 11.755 finestres. Per a Logistic Regression la reducció no conserva exactament el rendiment: cau aproximadament 0,011 en accuracy i 0,010 en F1 respecte al train complet. Per a Random Forest la reducció cau més i perd recall a `walking` en l’anàlisi mostrada.

El cross-domain no és estable: UCI → MotionSense passa de 0,6743/0,6309 sense correcció a 0,5891/0,5686 amb Z-score, mentre que MotionSense → UCI millora de 0,5925/0,5745 a 0,6560/0,6360. Això indica domain shift i evita tractar el Z-score com una correcció universal.

**Decisió:** la reducció és útil per investigar solapament i cost, però no és la configuració final triada per rendiment: conservem train complet i, per Random Forest, provem `class_weight`. El cross-domain queda com a test de setmana 4 i no demostra encara una transferència fiable; caldria una validació OOD independent abans d’usar-lo en producció.

<!-- TODO – Setmana 4: falta definir i executar el test OOD independent i el producte final (interfície/API/notebook demostració). -->
<!-- TODO – Setmana 4: falta afegir les conclusions finals de la Decisió 3 i una valoració de què es desplegaria realment. -->

## Pitfalls detectats

- **Fuita de subjectes:** una divisió aleatòria per finestres mesclaria la mateixa persona al train i test; hem separat sempre per `subject_global`.
- **Solapament temporal:** el 50% de solapament significa que finestres consecutives estan relacionades; a la reducció les triem repartides dins de cada grup.
- **Desbalanceig:** el train té més finestres de MotionSense i hi ha més mostra de classes dinàmiques; hem calculat pesos i hem provat balanceig i reducció.
- **Domain shift:** els mòbils i posicions no són els mateixos; el Z-score separa per dataset i les formes de les distribucions difereixen.
- **Orientació:** el mateix moviment apareix en eixos diferents. Hem projecte sobre la gravetat i hem calculat components verticals, horitzontals i magnitud.
- **Metadades i dades originals:** `data/` està ignorada per Git i no es pot suposar que clonar el repositori descarrega les dades.
- **Entorn no versionat:** no existeix un environment Conda ni requirements.txt actualment.

## Resultats finals i valoració crítica

| Configuració | Accuracy | F1 macro |
|---|---:|---:|
| UCI baseline, split original | 0,9610 | 0,9609 |
| UCI GroupKFold, Logistic Regression | 0,9580 | 0,9573 |
| Base comuna baseline | 0,8823 | 0,8807 |
| Base comuna Random Forest | 0,8976 | 0,8956 |
| Base comuna LOSO | 0,9060 | 0,8993 |
| MS → UCI cross-domain | 0,6560* | 0,6360* |
| UCI → MS cross-domain | 0,6743* | 0,6309* |

\* La primera transferència indicada amb Z-score usa el valor normalitzat; UCI → MS és el resultat raw. L’única comparació directa disponible no és idèntica a totes les direccions.

Les conclusions realment fermes són que una separació per subjectes elimina una fuga clara i que Random Forest és fort dins del domini mixt. El cross-domain encara no és fiable i mostra canvis importants segons la direcció. Falta completar el test OOD i la documentació d’ús final.

