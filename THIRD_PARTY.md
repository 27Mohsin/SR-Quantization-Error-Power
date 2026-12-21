# Data sources and third-party terms

The authors trained four model variants and recorded quality and deployment measurements. The two studies use overlapping observations. [SHARED_SHA256.txt](SHARED_SHA256.txt) identifies matching files across the two archives.

| Material | Source and scope |
|---|---|
| Study measurements and summaries | The original numerical analyses are covered by [LICENSE-DATA](LICENSE-DATA) where the authors hold rights. |
| Raw profiles and provider metadata | Records from [Qualcomm AI Hub Workbench](https://workbench.aihub.qualcomm.com/) include profiler outputs, job and device information. Treat raw responses, provider identifiers and third-party fields in mixed files as excluded from the project licenses. Consult the terms applicable to the profiling account before redistribution. |
| Source datasets and models | The archive contains evaluation measurements. Images, weights and model binaries are excluded. The original providers retain their terms. |
| Python dependencies | [requirements.txt](requirements.txt) lists separately installed packages. Each retains its own license. |

The MIT license applies to original Python scripts under analysis/, verify_results.py, run_all.sh and the accompanying software documentation. The presence of a third-party record inside a directory or ZIP does not grant additional rights over that record.
