# PW4: Supervised and Unsupervised Machine Learning

Reproduce everything: `snakemake --cores 1`

## Session A: Concrete strength
Data: UCI Concrete Compressive Strength (Yeh, 1998).

### Variables
| Variable | Unit |
|---|---|
| cement, slag, ash, water, superplastic, coarse_agg, fine_agg | kg/m3 |
| age | days |
| strength (target) | MPa |

### Cleaning
1030 rows originally, 1005 after removing duplicates. Missing values: 0.
If one copy of a row is in the training set and another is in the test set, the model has already seen that test example. The test score can then look better than it really is on new data (data leakage).
Coarse aggregate (mean about 974 kg/m3), fine aggregate (773), cement (279) and water (182) have much larger values than superplasticizer (6). Cement, slag, coarse and fine aggregate also have large standard deviations (about 78 to 104).

Strength generally increases with cement content, but the points are widely scattered, so cement alone does not determine strength. Strength tends to rise quickly with age up to about 28 days and then levels off. The relationship is not linear. The lower values at very old ages do not prove that concrete gets weaker, because different mixes may have been tested at different ages.

![cement](results/A2_strength_vs_cement.png)
![age](results/A2_strength_vs_age.png)

Split: 804 training rows, 201 test rows.

### Linear regression
strength = -23.389 + 0.11667 cement + 0.09807 slag + 0.08458 ash - 0.13139 water + 0.33148 superplastic + 0.01552 coarse_agg + 0.02065 fine_agg + 0.11064 age

Strength and intercept are in MPa; ingredient coefficients in MPa per kg/m3; the age coefficient in MPa per day.

| Train RMSE | Test RMSE | Test MAE | Train R2 | Train adj. R2 | Test R2 |
|---|---|---|---|---|---|
| 10.002 | 11.191 | 8.895 | 0.610 | 0.606 | 0.580 |

![residuals](results/A4_residuals_vs_age.png)
The residuals show a curved pattern. Up to 7 days they are mostly negative, so the model predicts too high. From about 28 to 100 days they are mostly positive, and from 56 to 100 days all are positive, so the model usually predicts too low. At about one year they are negative again. This systematic pattern shows that a linear age term cannot describe the effect of age, so the model is missing a nonlinear relationship.

### Polynomial regression
| Degree | p | Train RMSE | Test RMSE | Train R2 | Train adj. R2 | Test R2 |
|---|---|---|---|---|---|---|
| 1 | 8 | 10.002 | 11.191 | 0.610 | 0.606 | 0.580 |
| 2 | 44 | 6.989 | 8.308 | 0.809 | 0.798 | 0.769 |
| 3 | 164 | 4.396 | 5.952 | 0.925 | 0.905 | 0.881 |
| 4 | 494 | 2.334 | 39.410 | 0.979 | 0.945 | -4.206 |
I choose degree 3: it has the lowest test RMSE (5.95 MPa) and the highest test R2 (0.881). At degree 4 there are 494 features for only 804 training rows. Train R2 rises to 0.979 but test R2 falls to -4.21, which is severe overfitting. Adjusted R2 is still high (0.945), so it alone does not protect us. The degree was chosen using test results, so its test score may be optimistic.

### KNN
| K | Train acc. | Test acc. |
|---|---|---|
| 1 | 0.998 | 0.831 |
| 3 | 0.934 | 0.801 |
| 5 | 0.907 | 0.816 |
| 7 | 0.893 | 0.836 |
| 15 | 0.848 | 0.826 |
| 25 | 0.841 | 0.806 |
| 51 | 0.805 | 0.781 |
| 101 | 0.757 | 0.736 |

![knn](results/A6_knn_sweep.png)

K=7: scaled 0.836, unscaled 0.821.
Five splits: 0.801, 0.851, 0.821, 0.836, 0.806 (mean 0.823, std 0.019, range 0.050).
I choose K=7 because it has the highest test accuracy in the sweep (0.836). K=1 nearly memorises the training data (0.998), while K=101 underfits. Across five splits the standard deviation is 0.019 and the range is 0.050. The differences between K=7 and K=1, 5 or 15, and between scaled (0.836) and unscaled (0.821), are small compared with this spread, so they are not clearly meaningful. K was chosen using test results, so the score may be optimistic.

### Decision tree
| max_depth | Leaves | Train acc. | Test acc. |
|---|---|---|---|
| 1 | 2 | 0.755 | 0.701 |
| 2 | 4 | 0.755 | 0.701 |
| 3 | 8 | 0.840 | 0.796 |
| 4 | 16 | 0.869 | 0.826 |
| 5 | 26 | 0.889 | 0.846 |
| 6 | 38 | 0.930 | 0.841 |
| 8 | 61 | 0.973 | 0.856 |
| None | 80 | 0.998 | 0.881 |

![tree](results/A6_tree_sweep.png)
The gap is about 0.04 to 0.05 for depths 1 to 5, then grows to 0.09 at depth 6 and 0.12 for depth 8 and the unlimited tree. I choose depth 5. It has 26 leaves instead of 80, so it is easier to read, but its test accuracy is lower than that of the unlimited tree (0.846 vs 0.881).
```
age <= 42
    cement <= 257.7
        split on water <= 156.2
    cement > 257.7
        split on superplastic <= 0.95
age > 42
    superplastic <= 6.45
        split on fine_agg <= 749.55
    superplastic > 6.45
        split on cement <= 203.35
```
Root question: age <= 42 days.
The root question is age <= 42 days. It makes physical sense, because concrete gains strength over time as the cement hydrates.

### Metrics (K=7, depth=5, threshold 0.5)
| Model | TP | FP | FN | TN | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|---|---|---|---|
| KNN | 54 | 15 | 18 | 114 | 0.836 | 0.783 | 0.750 | 0.766 |
| Tree | 58 | 17 | 14 | 112 | 0.846 | 0.773 | 0.806 | 0.789 |

KNN thresholds:
| Threshold | TP | FP | FN | TN | Precision | Recall |
|---|---|---|---|---|---|---|
| 0.3 | 61 | 23 | 11 | 106 | 0.726 | 0.847 |
| 0.5 | 54 | 15 | 18 | 114 | 0.783 | 0.750 |
| 0.7 | 39 | 11 | 33 | 118 | 0.780 | 0.542 |
| 0.9 | 18 | 1 | 54 | 128 | 0.947 | 0.250 |
A false positive is the dangerous mistake: the model says the concrete reaches 40 MPa, but it does not. Precision is the key metric. For safety I choose a threshold of 0.9 for KNN. Compared with 0.5, false positives fall from 15 to 1 and precision rises from 0.783 to 0.947. The cost is that false negatives rise from 18 to 54 and recall falls from 0.750 to 0.250. One false positive remains, so the model cannot replace laboratory testing. The threshold was chosen using test results.

### Feature importance
| Input | Raw coef. | Standardised coef. | Tree importance | Permutation KNN | Permutation tree |
|---|---|---|---|---|---|
| cement | 0.117 | 12.119 | 0.253 | 0.165 | 0.170 |
| slag | 0.098 | 8.437 | 0.036 | 0.055 | 0.009 |
| ash | 0.085 | 5.440 | 0.037 | 0.016 | 0.000 |
| water | -0.131 | -2.828 | 0.095 | 0.068 | 0.012 |
| superplastic | 0.331 | 1.971 | 0.164 | 0.066 | 0.188 |
| coarse_agg | 0.016 | 1.199 | 0.011 | 0.038 | 0.002 |
| fine_agg | 0.021 | 1.670 | 0.091 | 0.081 | 0.072 |
| age | 0.111 | 6.894 | 0.313 | 0.176 | 0.165 |
![importance](results/A8_importances.png)
Raw coefficients depend on units, so their sizes cannot be compared. By absolute value, superplasticizer is first in the raw ranking, but the standardised ranking is led by cement (12.1), slag (8.4) and age (6.9), because standardised coefficients show the effect of one standard deviation. The methods do not agree completely. Age and cement are the top two for tree importance and KNN permutation importance. For the tree's permutation importance, superplasticizer, cement and age are the top three, with close values. This agrees with the engineers about age. Water alone ranks lower, but the water-to-cement ratio is not one of these inputs, so this table cannot test it directly. High importance does not prove causation: it shows what the model uses, and ingredients may be correlated in these mix recipes.

### Bonus: physics features
| Features | p | Train RMSE | Test RMSE | Train R2 | Train adj. R2 | Test R2 |
|---|---|---|---|---|---|---|
| log(age) | 8 | 6.920 | 7.652 | 0.813 | 0.811 | 0.804 |
| log(age) + w/b | 8 | 6.883 | 7.600 | 0.815 | 0.813 | 0.806 |
With log(age), a linear model with only 8 features reaches test R2 0.804. This is better than the degree 2 polynomial (44 features, 0.769) but below degree 3 (164 features, 0.881). Adding w/b changes little (0.806). Domain knowledge can greatly improve a simple model, although the more flexible degree 3 model still scores higher.

## Session B: Wine chemistry
Data: UCI Wine (Forina et al.), loaded from scikit-learn: 178 wines, 13 measurements.
The data are chemical analyses of 178 wines grown in the same region of Italy from three cultivars (Forina et al.). There are 13 measurements, including alcohol, acids, phenols, colour and proline. Proline has by far the largest range (278 to 1680) and standard deviation (315), followed by magnesium (14.3). Nonflavanoid phenols have the smallest range (0.13 to 0.66) and standard deviation (0.12).

### Raw vs scaled PCA
Raw PC1 explains 99.8% of variance (proline loading 0.9998).
Scaled: PC1 36.2%, PC2 19.2%, together 55.4%. 8 components are needed for 90%.
```
--- raw PC1 loadings ---
proline                         0.999823
magnesium                       0.017868
color_intensity                 0.002327
alcohol                         0.001659
flavanoids                      0.001567
total_phenols                   0.000990
od280/od315_of_diluted_wines    0.000705
proanthocyanins                 0.000601
ash                             0.000195
hue                             0.000171
nonflavanoid_phenols           -0.000123
malic_acid                     -0.000681
alcalinity_of_ash              -0.004671
```

```
--- explained variance ---
       ratio  cumulative
1   0.361988    0.361988
2   0.192075    0.554063
3   0.111236    0.665300
4   0.070690    0.735990
5   0.065633    0.801623
6   0.049358    0.850981
7   0.042387    0.893368
8   0.026807    0.920175
9   0.022222    0.942397
10  0.019300    0.961697
11  0.017368    0.979066
12  0.012982    0.992048
13  0.007952    1.000000
```
Proline dominates raw PC1 because its variance is far larger than that of the other measurements, and PCA without scaling follows the largest variance. I would not accept it as the main chemical difference, because it mostly reflects the measurement scale.

![scree](results/B3_scree.png)
![plane](results/B3_pca_plane.png)

```
--- PC1 loadings ---
flavanoids                      0.422934
total_phenols                   0.394661
od280/od315_of_diluted_wines    0.376167
proanthocyanins                 0.313429
hue                             0.296715
proline                         0.286752
alcohol                         0.144329
magnesium                       0.141992
ash                            -0.002051
color_intensity                -0.088617
alcalinity_of_ash              -0.239320
malic_acid                     -0.245188
nonflavanoid_phenols           -0.298533

--- PC2 loadings ---
color_intensity                 0.529996
alcohol                         0.483652
proline                         0.364903
ash                             0.316069
magnesium                       0.299634
malic_acid                      0.224931
total_phenols                   0.065040
proanthocyanins                 0.039302
nonflavanoid_phenols            0.028779
flavanoids                     -0.003360
alcalinity_of_ash              -0.010591
od280/od315_of_diluted_wines   -0.164496
hue                            -0.279235
```
PC1: the positive side has more flavanoids, total phenols, OD280/OD315 and proanthocyanins. The negative side has more nonflavanoid phenols, malic acid and alkalinity of ash. PC2: the positive side has stronger colour and more alcohol, proline, ash and magnesium. The negative side has higher hue and OD280/OD315. By eye, I would guess three groups, although their borders are not completely clear.

### K-Means
```
k=3, n_init=1:
  seed 0: inertia 1277.928
  seed 1: inertia 1278.761
  seed 2: inertia 1277.928
  seed 3: inertia 1277.928
  seed 4: inertia 1279.966
  seed 5: inertia 1278.761
  seed 6: inertia 1282.464
  seed 7: inertia 1278.761
  n_init=10: inertia 1277.928
```
![elbow](results/B4_elbow.png)
Each seed starts from different centres, and K-Means can stop in a local minimum, so the inertia differs. n_init=10 runs the algorithm ten times and keeps the lowest inertia. I choose k=3: inertia drops by 655 from k=1 to 2 and by 381 from 2 to 3, but only by 97 from 3 to 4. We cannot just minimise inertia, because it tends to keep falling as k grows and reaches zero when every distinct point has its own cluster.

```
cluster sizes: [65 51 62]

--- centres (real units) ---
                                       0           1            2
alcohol                        12.250923   13.134118    13.676774
malic_acid                      1.897385    3.307255     1.997903
ash                             2.231231    2.417647     2.466290
alcalinity_of_ash              20.063077   21.241176    17.462903
magnesium                      92.738462   98.666667   107.967742
total_phenols                   2.247692    1.683922     2.847581
flavanoids                      2.050000    0.818824     3.003226
nonflavanoid_phenols            0.357692    0.451961     0.292097
proanthocyanins                 1.624154    1.145882     1.922097
color_intensity                 2.973077    7.234706     5.453548
hue                             1.062708    0.691961     1.065484
od280/od315_of_diluted_wines    2.803385    1.696667     3.163387
proline                       510.169231  619.058824  1100.225806
```
![clusters](results/B5_pca_clusters.png)
- Cluster 0: lower alcohol (12.25), weak colour (2.97) and low proline (510).
- Cluster 1: low flavanoids (0.82) and hue (0.69), with strong colour (7.23) and more malic acid (3.31).
- Cluster 2: high alcohol (13.68), proline (1100) and flavanoids (3.00).

### Agreement with cultivars
| Data | Agreement |
|---|---|
| Scaled | 0.966 |
| Raw | 0.702 |
| PC1-PC2 | 0.966 |

```
--- crosstab: scaled ---
cluster    0   1   2
cultivar            
0          0   0  59
1         65   3   3
2          0  48   0

--- crosstab: raw ---
cluster    0   1   2
cultivar            
0          0  46  13
1         50   1  20
2         19   0  29

--- crosstab: PC1-PC2 ---
cluster    0   1   2
cultivar            
0          0  59   0
1         65   5   1
2          0   0  48
```
Raw data give lower agreement (0.702) because proline's large scale dominates the distances. Scaling lets all measurements contribute on a comparable scale (0.966). PC1 and PC2 give the same agreement (0.966) although they keep only 55.4% of the variance, so they retain much of the cluster structure. This suggests that the three cultivars have largely different chemical profiles, with some overlap.

### Snakemake
After deleting data/ and results/, `snakemake -n` planned four jobs: fetch, session_a, session_b and all, because the outputs were missing. After the full run, running `snakemake --cores 1` again reported `Nothing to be done`: all requested files were present and up to date.

After changing K from 7 to 5, only session_a and all ran. The reason for session_a was `Updated input files: sessionA.py`, and all ran because results/A_metrics.csv was updated. fetch did not run because its output already existed and nothing required it to be rebuilt. session_b did not run because its input and code had not changed. K was then set back to 7.

One command reproduces the results: `snakemake --cores 1`

### Bonus: labels
KNN test accuracy: 0.933 with 13 features, 0.933 with 2 PCs.
Both KNN models reach 0.933, while the best K-Means agreement is 0.966. The comparison is not completely fair: KNN learns from labels and is tested on 45 unseen wines from one split, while K-Means is evaluated on all 178 wines, and the labels are used afterwards to match each cluster to a cultivar. A higher number here does not show that K-Means is the better method.
