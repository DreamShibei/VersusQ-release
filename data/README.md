# Benchmark annotations

The [evaluation launcher](../eval/eval_bench.sh) uses the two LSVQ test splits for the in-domain mean. The out-of-domain mean covers KoNViD-1k, LIVE-VQC, LIVE-YT-Gaming, Waterloo-IVC-4K and VDPVE. CGVDS and LIVE-YT-HFR are optional and excluded from these means.

## Video folders

Download videos from the providers below and set `DATASETS_DIR` to the directory containing these folders. Run `bash eval/eval_bench.sh --list` from the repository root to see dataset names, sizes and comparison counts.

| Launcher name | Folder under `DATASETS_DIR` | File matching |
|---|---|---|
| `LSVQ`, `LSVQ_1080p` | `LSVQ-videos/` | Keep the batch directories, e.g. `yfcc-batch1/747.mp4`. Filenames repeat across batches. |
| `Konvid-1k` | `KoNViD/` | Exact filename or a unique numeric ID before the first underscore |
| `LIVE-VQC` | `LIVE-VQC/` | Filename |
| `LIVE-YT-Gaming` | `LIVE-YT-Gaming/` | Filename |
| `Waterloo_IVC_4K` | `WaterlooIVC4K/` | A file such as `HEVC/01/960x540_1.mp4` maps to `HEVC_01_960x540_1.mp4`. |
| `VDPVE` | `VDPVE/` | Filename |
| `CGVDS` | `CGVDS/` | Filename |
| `live_hfr` | `LIVE-HFR-master/` | Filename |

## Score format

Each JSON file contains an `annotations` array. Each record has an `image_id` (a filename or relative path), `ann_type` set to `score`, and a numeric `score` stored as a string. The counts below describe the included annotations. Some files use a subset or a different score scale from the original release. For training JSONL examples, see [samples](samples/).

## Annotations with redistribution notices

Keep the complete applicable notice with any distributed copy of these annotations. In publications, acknowledge the originating laboratory and university and cite the works listed in the notice. The original notices below include the full attribution requirements and disclaimers.

| Dataset and source | Annotation file | Records | Copyright notice |
|---|---|---:|---|
| [LSVQ test](https://github.com/baidut/PatchVQ#download-lsvq-database) | [LSVQ_whole_test_ds_score.json](LSVQ/LSVQ_whole_test_ds_score.json) | 7,182 | [UT Austin LIVE, 2020](notices/LSVQ.md) |
| [LSVQ 1080p test](https://github.com/baidut/PatchVQ#download-lsvq-database) | [LSVQ_whole_test_1080p_ds_score.json](LSVQ/LSVQ_whole_test_1080p_ds_score.json) | 3,573 | [UT Austin LIVE, 2020](notices/LSVQ.md) |
| [LIVE-VQC](https://live.ece.utexas.edu/research/LIVEVQC/) | [LIVE-VQC_total_ds_score.json](test_json_files/LIVE-VQC_total_ds_score.json) | 585 | [UT Austin LIVE, 2018](notices/LIVE-VQC.txt) |
| [LIVE-YT-Gaming](https://live.ece.utexas.edu/research/LIVE-YT-Gaming/index.html) | [LIVE-YT-Gaming_total_score.json](test_json_files/LIVE-YT-Gaming_total_score.json) | 600 | [UT Austin LIVE, 2021](notices/LIVE-YT-Gaming.txt) |
| [LIVE-YT-HFR](https://live.ece.utexas.edu/research/LIVE_YT_HFR/LIVE_YT_HFR/index.html) | [live_hfr_total_score.json](test_json_files/live_hfr_total_score.json) | 480 | [UT Austin LIVE, 2020](notices/LIVE-YT-HFR.txt) |
| [Waterloo-IVC-4K](https://ivc.uwaterloo.ca/database/4KVQA.html#Copyright) | [Waterloo_IVC_4K_total_score.json](test_json_files/Waterloo_IVC_4K_total_score.json) | 1,200 | [University of Waterloo IVC, 2019](notices/Waterloo-IVC-4K.txt) |

## Score files with provider-specific terms

For permission to redistribute these scores, contact the dataset providers. The terms for video clips and annotations can differ.

| Dataset and source | Annotation file | Records | Source details |
|---|---|---:|---|
| [CGVDS](https://github.com/stootaghaj/Cloud-Gaming-Video-Dataset) | [CGVDS_total_score.json](test_json_files/CGVDS_total_score.json) | 357 | The project lists the subjective ratings and describes publisher rights for the game footage. |
| [KoNViD-1k](https://database.mmsp-kn.de/konvid-1k-database.html) | [Konvid-1k_total_ds_score.json](test_json_files/Konvid-1k_total_ds_score.json) | 1,200 | The Konstanz group provides the metadata and requests both references under “Cite us”. |
| [VDPVE](https://github.com/YixuanGao98/VDPVE-VQA-Dataset-for-Perceptual-Video-Enhancement) | [VDPVE_train_score.json](test_json_files/VDPVE_train_score.json) | 839 |  |
