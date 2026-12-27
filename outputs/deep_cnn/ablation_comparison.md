# Sıfırdan CNN Ablasyon Karşılaştırması (Test Seti, n = 616)

| Deney | Parametre | Best Epoch | Test Acc (%) | Macro Prec (%) | Macro Rec (%) | Macro F1 (%) | Hata | Süre (s) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| exp1 (Orijinal 3-Blok CNN) | 93,954 | 8/12 | 92.53% | 92.54% | 91.72% | 92.09% | 46 | 589.30 |
| exp1_v2 (DeepCNN + Cosine) | 1,173,730 | 29/35 | 92.69% | 92.02% | 93.63% | 92.50% | 45 | 484.16 |
| exp1_v3 (DeepCNN + Cosine + Aug) | 1,173,730 | 18/25 | 86.36% | 86.14% | 87.91% | 86.16% | 84 | 395.83 |
