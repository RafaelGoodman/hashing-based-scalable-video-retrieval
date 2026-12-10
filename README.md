# Hashing-Based Scalable Video Retrieval

Final-year Computer Science dissertation project by Rafael Goodman at Queen's University Belfast (2025).

This project studies compact binary representations for scalable video retrieval. It extends a BERT-inspired video hashing pipeline with interchangeable temporal encoders, then compares their retrieval performance on the FCVID dataset.

Click [here](https://www.image2url.com/r2/default/documents/1796923617795-8364bc5c-f132-4cfa-9a96-9e232722933b.pdf) to read the full dissertation.

## Project Overview

The system uses pre-extracted, frame-level VGG features and learns binary hash codes for videos. It compares four temporal architectures: Bidirectional Transformer Hashing (BTH), LSTM, RNN, and 1D-CNN. Models are evaluated with 16, 32, and 64-bit codes using Hamming-distance retrieval, mAP@K, and precision-recall metrics.

## Results

BTH achieved the highest mAP@K in the reported comparison across all tested code lengths. With 64-bit codes, it achieved mAP@5 of **0.4729** and mAP@100 of **0.2082** on the FCVID test set. The experiments also showed a consistent retrieval-performance improvement with longer codes.

![64-bit mAP@K comparison across the evaluated models](results/64-bit/plots/64_map_topk.png)

## Reproducing the Experiments

### Environment

The experiments were developed with Python 3.8 and PyTorch 2.4.1. The scripts also use NumPy, SciPy, h5py, scikit-learn, and Matplotlib. GPU training and similarity-matrix preprocessing require substantial compute and memory; the original experiments used the [Kelvin2 HPC](https://www.ni-hpc.ac.uk/Kelvin2/) research cluster.

### Data

The FCVID dataset and pre-extracted VGG features are not included. The feature files were distributed by the authors of [Self-Supervised Video Hashing (SSVH)](https://github.com/lixiangpengcs/Self-Supervised-Video-Hashing). Obtain and use them according to the dataset and provider's terms. Place the feature and label files expected by `data.py` in `data/`, then configure the project and data paths in `utils/args.py`.

### Configure and Run

In `utils/args.py`, set `model_type` to `transformer`, `lstm`, `rnn`, or `cnn`, and set `nbits` to 16, 32, or 64. Set `home_root` to the project directory and ensure the data paths point to the downloaded files.

Generate the similarity matrix with:

```bash
python utils/apro_adj.py
```

The matrix is large and requires substantial memory. The Slurm scripts (`run_train.sh` and `run_eval.sh`) are configured for Kelvin2 and need a valid project path and cluster environment before submission:

```bash
sbatch run_train.sh
sbatch run_eval.sh
```

Evaluation outputs are written under `results/`. To regenerate plots for the selected bit length, run:

```bash
python plot.py
```

## Notes
This project builds on the BTH work by Li et al., [Self-Supervised Video Hashing via Bidirectional Transformers](https://doi.org/10.1109/CVPR46437.2021.01334), and the accompanying [SSVH codebase](https://github.com/lixiangpengcs/Self-Supervised-Video-Hashing).