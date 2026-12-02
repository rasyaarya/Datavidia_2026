# Datavidia 11.0 Task 3

Validasi lokal `M04_CONTINUE` dijalankan di CPU dengan satu checkpoint beku. Tiga fold development dipisah berdasarkan mesin. Setiap fold dievaluasi dengan checkpoint yang sama.

## Development

| Regime | Kueri | Accuracy@1 | Accuracy@2 |
|---|---:|---:|---:|
| T utama | 14.808 | 12.84% | 18.83% |
| T sesuai profil test | 3.996 | 13.91% | 20.12% |
| TR dengan 10 support | 6.422 | 14.11% | 19.45% |
| TR dengan 12 support | 2.061 | 14.75% | 20.57% |

[Data agregat dan per fold](verification_report.json). Nilai akurasi di JSON menggunakan skala 0 sampai 1. T sesuai profil test mengambil subset dari panel utama yang disesuaikan dengan profil test.

## Holdout beku

Holdout CPU mencakup 3.045 mesin dan 23.341 kueri. Model dipilih dari development sebelum holdout dibuka. Regime TR mensimulasikan akses ke 10 atau 12 contoh support.

| Regime | Kueri | Accuracy@1 | Accuracy@2 |
|---|---:|---:|---:|
| T utama | 14.814 | 13.13% | 18.50% |
| TR dengan 10 support | 6.451 | 13.33% | 18.85% |
| TR dengan 12 support | 2.076 | 13.73% | 19.32% |

Accuracy@2 pada holdout T unggul 8,07 poin persentase dari B02 dan turun 0,32 poin persentase dari development CPU. Seluruh hasil di atas berasal dari evaluasi lokal.

[Halaman kompetisi](https://www.kaggle.com/competitions/task-3-datavidia-11-0)
