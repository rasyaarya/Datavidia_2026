# Hypothesis Queue (Gate G0 — Wajib Sebelum Coding) — Task 2

---

## Kartu Hipotesis #1 — Cabang A (DINOv2 + Patch-OT Anomaly)
- **ID & Cabang**: `EXP-01` | Cabang A: Pure-Vision ViT Foundation Model (`DINOv2`) + Patch-to-Patch Optimal Transport
- **Bukti Pemicu (dari `PHASE0_AUDIT.md`)**:
  - Median `gray_corr = 0,0478` dan max `pc_peak = 0,0756` membuktikan `pre.jpg` dan `post.jpg` tidak pixel-aligned; 21,8% mengalami brightness shift besar.
- **Fenomena Domain / DGP yang Ingin Ditangkap**:
  - Perubahan semantik yang kebal terhadap pergeseran sudut pandang/zoom/pencahayaan, serta deteksi **konsentrisitas radial** di peta anomali patch `post` untuk memisahkan `Explosion` dari `Earthquake`/`Hurricane`.
- **Syarat Diterima (Gate Pass Criteria)**:
  - `Stab-ARI > 0,85` terhadap rotasi/flip/brightness jitter, `Phys-Align` dominan di diagonal 6×6, `Min-Cls% >= 3%`, 0 NaN, verifikasi format submission lolos.
- **Status Persetujuan User**: `[x] Approved` (Human Checkpoint #1 — 2026-11-26)

---

## Kartu Hipotesis #2 — Cabang B (ConvNeXt / Swin Multi-Stage + Cloud-Masked Physics)
- **ID & Cabang**: `EXP-02` | Cabang B: Hierarchical CNN/Swin (`ConvNeXt` + `Swin`) + Fitur Fisika RGB Cloud-Masked
- **Bukti Pemicu (dari `PHASE0_AUDIT.md`)**:
  - Tekstur lokal reruntuhan (`edge_mean`, `hf_energy`), garis pantai (`border_water_frac`), arang (`dark_frac`), dan selimut abu (`ash_frac`) memiliki sinyal kuat, namun 8,1% pasangan terganggu perubahan awan.
- **Fenomena Domain / DGP yang Ingin Ditangkap**:
  - Bias induktif lokal multi-skala (tekstur & tepi bangunan/vegetasi) yang ortogonal terhadap global attention ViT, digabung dengan indeks fisika RGB bebas-awan.
- **Syarat Diterima (Gate Pass Criteria)**:
  - Memberikan kesepakatan moderat-tinggi dengan Cabang A (`NMI > 0,45`, tidak identik 100% agar berguna untuk ensemble) serta meningkatkan `Phys-Align` pada kelas berbasis tekstur/spektral (`Fire`, `Volcano`, `Tsunami`).
- **Status Persetujuan User**: `[x] Approved` (Human Checkpoint #1 — 2026-11-26)

---

## Kartu Hipotesis #3 — Cabang C (Multi-View Graph Consensus & Sinkhorn Prior Calibration)
- **ID & Cabang**: `EXP-03` | Cabang C: Transductive kNN Graph Label Propagation + Confidence-Weighted Self-Training
- **Bukti Pemicu (dari `PHASE0_AUDIT.md`)**:
  - 256 pasangan berawan tebal & 694 pasangan brightness-shift berisiko salah klaster jika hanya mengandalkan 1 view; clue panitia (`all-Earthquake ≈ 0,06`) mengindikasikan distribusi imbalanced di bawah Macro F1.
- **Fenomena Domain / DGP yang Ingin Ditangkap**:
  - Penyebaran label semu berkepercayaan tinggi (konsensus Cabang A + B) melalui graf kemiripan gabungan untuk menyelamatkan sampel noisy/berawan dan mengkalibrasi prior kelas agar Macro F1 optimal.
- **Syarat Diterima (Gate Pass Criteria)**:
  - Meningkatkan `Sil`, `Stab-ARI`, dan `Phys-Align` dibandingkan Cabang A maupun Cabang B secara individual, serta lulus uji reproduksibilitas 100% MD5 offline notebook.
- **Status Persetujuan User**: `[x] Approved` (Human Checkpoint #1 — 2026-11-26)

---

## Kartu Hipotesis #4 — `EXP-06` (Structural Reconstruction: Event-Community + Change-Attended Patch Pooling + Same-Image Anomaly Physics)
- **ID & Cabang**: `EXP-06` | Rekonstruksi Struktural (Anti-Plateau Triggered setelah Anchor LB #1 = `0.30322` vs `#1 = 0.75732`)
- **Bukti Pemicu (dari `EXPERIMENTS.md`, `REFLECTIONS.md`, & Spektrum Graf kNN)**:
  - Public LB #1 = `0.30322` (gap `-0.454` dari Rank #1 `0.75732`).
  - Analisis spektrum graf kNN `DINOv2-Reg4` membuktikan dataset terdiri dari **~20 komunitas event bencana sangat rapat** (eigengap terbesar di `K=20`, kohesi internal `0,72–0,84`, median 1-NN cosine `0,7945`).
  - `EXP-05` gagal karena: (1) memaksa prior Sinkhorn seragam (`Expl=12%`, `Volc=15%`), (2) `K=12` mencampur event berbeda, (3) fisika global 100% citra tenggelam oleh 80% latar belakang & pergeseran pencahayaan antarwaktu.
- **Fenomena Domain / DGP yang Ingin Ditangkap**:
  - **Change-Attended Patch Pooling (`e_impact`, `e_impact - e_pre_matched`)**: fokus 100% pada top-20% patch `post` yang benar-benar berubah menurut Patch-OT 37×37 (bebas bioma & kebal misalignment).
  - **Same-Image Anomaly-Masked Physics (`Inside vs Outside` pada `post.jpg` yang SAMA)**: menghilangkan 100% *illumination shift* antarwaktu dan mempertajam sinyal lokal (`char_contrast`, `ash_contrast`, `water_contrast`, `edge_contrast`, `n_components_top15`).
  - **Unbalanced / Natural-Prior Event-to-Class Alignment** pada ~20 komunitas event murni (4 backbone bersih tanpa `MAE-Large`).
- **Syarat Diterima (Gate Pass Criteria)**:
  - Meningkatkan kohesi & margin diagonal fisik (`6/6` Rank #1 dengan margin kontras jauh lebih tajam dari `+0,171`), menjaga `5-BB/4-BB TTA-300 ARI > 0,85`, bebas confounder `ΔL`, dan lulus verifikasi 100% byte-exact MD5 offline notebook.
- **Status Persetujuan User**: `[x] Approved` (2026-11-26)

---

## Kartu Hipotesis #5 — `EXP-07 (Revised)` (DINOv3-SAT + SIFT RANSAC Audit + Self-Supervised Confounder-Orthogonalized Head)
- **ID & Cabang**: `EXP-07R` | Pure-Vision Satellite SSL (`timm/vit_large_patch16_dinov3.sat493m`) + Confounder-Orthogonalized Representation
- **Bukti Pemicu (dari Red-Team Refutation di `REFLECTIONS.md`)**:
  - `X_hyb` masih didominasi confounder bioma & pencahayaan (`pre_edge_mean` $R^2=0,661$, `delta_L_mean` $R^2=0,460$, `post_cloud_frac` $R^2=0,383$).
  - `X_hyb Spectral K=28` memiliki `WithinVar = 0,863` dan `17/28 (60,7%)` klaster berbalik kelas antara Top-4 centroid vs Outer-50%; `X_imp` `Clu-TTA-ARI` hanya `0,4275`.
  - Registrasi perspektif lokal (SIFT + RANSAC Homography) belum pernah diuji pada data ini.
- **Fenomena Domain / DGP yang Ingin Ditangkap**:
  - Representasi domain satelit murni (`DINOv3-SAT`, 493M citra satelit SSL tanpa label/prompt, terverifikasi publik HTTP 200) pada `512×512` (32×32 patch) + *Change-Attended Patch Pooling*.
  - Pengukuran langsung fraksi pasangan yang dapat disejajarkan via SIFT + RANSAC Homography (200 sampel deterministik).
  - Proyeksi self-supervised yang invarian terhadap TTA rotasi/flip/kecerahan sekaligus orthogonal terhadap `pre_edge_mean`, `delta_L_mean`, dan `post_cloud_frac`.
- **Syarat Diterima (Hard Gate Pass Criteria)**:
  - Menurunkan Ridge $R^2$ terhadap `pre_edge_mean`/`delta_L_mean`/`post_cloud_frac`, menurunkan `WithinVar < 0,65`, dan menaikkan `Clu-TTA-ARI > 0,85` sebelum penamaan klaster multi-quantile FAQ #7 diizinkan.
- **Status Persetujuan User**: `[x] Approved` (Opsi 2 — 2026-11-27)

---

## Kartu Hipotesis #6 — `EXP-11R` (Full `512×512` Conditionally-Denoised + Border-Masked + D4 4-Rotation Pooled `DINOv3-SAT`, Tanpa `Reg4 CCA`)
- **ID & Cabang**: `EXP-11R` | Pure-Vision Satellite SSL (`timm/vit_large_patch16_dinov3.sat493m` @ `512×512`, 32×32 = 1.024 patch)
- **Bukti Pemicu (dari Audit Red-Team & Inspeksi Visual Manusia)**:
  - `51,3%` pasangan memiliki ≥1 artefak struktural (`noise_med > 8`: `22,0%`, `blur`: `15,2%`, `clip_low` tepi hitam rotasi: `14,8%`, `cloud`: `10,5%`).
  - `post_noise_med` (`|r| <= 0,034`) ortogonal terhadap bencana, sedangkan extreme color jitter merusak `-60% s/d -72%` sinyal bencana.
  - `EXP-08` CCA dengan `DINOv2-Reg4` menggandakan confounder (`pre_edge R² 0,444→0,742`, `delta_L R² 0,345→0,646`).
- **Desain**:
  - Conditional denoising (`cv2.fastNlMeansDenoisingColored` jika `noise_med > 4,5`), valid-pixel masking tepi hitam (`RGB <= 3`), dan **D4 4-rotation pooling (`0°, 90°, 180°, 270°`)** pada resolusi penuh **`512×512`** (tanpa kompromi resolusi).
- **Hard Gate Pass Criteria**:
  - `post_noise_med R²` turun dari `0,537` ke `< 0,15`.
  - `TTA-300` cosine naik dari `0,768` ke `> 0,96`.
  - `post_char/ash/water R²` tetap `>= 0,35–0,50` (0 spectral erasure).
- **Status Persetujuan User**: `[x] Approved` (2026-11-27)
