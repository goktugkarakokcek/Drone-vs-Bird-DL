# Çözünürlük Yanlılığı Stres Testi (n = 616)

Test setindeki tüm `drone` görselleri bellekte `275×183` + JPEG `quality=45` seviyesine düşürüldü (`bird` görsellerine dokunulmadı).

| Model | Orijinal Acc | Orijinal Macro F1 | Stres Acc | Stres Macro F1 | Stres Drone Recall | Δ Acc (puan) | Δ F1 (puan) | Hata (O→S) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| exp1 (Orijinal 94K CNN) | 92.53% | 92.09% | 92.69% | 92.25% | 95.73% | +0.16 | +0.17 | 46→45 |
| exp1_v2 (DeepCNN, Sentetik Yok) | 92.69% | 92.50% | 93.18% | 92.99% | 90.13% | +0.49 | +0.49 | 45→42 |
| exp1_v4 (DeepCNN + Sentetik) | 90.10% | 89.91% | 90.91% | 90.72% | 86.40% | +0.81 | +0.81 | 61→56 |
| exp2 (ResNet18 + Aug) | 99.51% | 99.49% | 98.21% | 98.14% | 97.60% | -1.30 | -1.35 | 3→11 |
