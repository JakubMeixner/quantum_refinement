# Photonic refinement for PathMNIST

**The hybrid checkpoint improved test accuracy from 79.57% to 80.17% on all 7,180 PathMNIST test images.** With the same hybrid checkpoint held fixed, switching on the simulated photonic residual contributed **2 net correct predictions (+0.028 percentage points)**. The other 41 net corrections were already present with the residual off. [Paired predictions](results/test_predictions.csv) · [Metrics and checkpoint hashes](results/evaluation.json)

PER QUANTUM AD ASTRA placed third at QL Future 2025 with the ORCA biomedical image classification challenge. The team was Jakub Meixner, Michał Mazurek, Aleksander Kaczmarek and Mateusz Bała. [Official QL Future results](https://qlfuture.eu/edition2025/)

<img src="assets/hackathon-cover.png" alt="QL Future 2025 team presentation cover for Challenge 1, Biomedical Image Classification" width="740">

[Download the archived team presentation (PDF)](assets/ql-future-2025-team-presentation.pdf). The slides preserve the 2025 pitch, including a proposed mobile melanoma-screening use case. The experiment below measures nine-class tissue classification on colorectal histology patches. [PathMNIST dataset paper](https://pmc.ncbi.nlm.nih.gov/articles/PMC9852451/)

## Results on the same test split

| Checkpoint and inference path | Correct / 7,180 | Accuracy | Weighted F1 | Weighted precision |
| --- | ---: | ---: | ---: | ---: |
| Classical checkpoint | 5,713 | 79.568% | 79.976% | 81.676% |
| Hybrid checkpoint, residual off | 5,754 | 80.139% | 80.457% | 82.029% |
| Hybrid checkpoint, residual on | **5,756** | **80.167%** | **80.486%** | **82.030%** |

![Paired change from the classical checkpoint. Updated BatchNorm statistics account for 41 net correct predictions. Adding the simulated photonic residual contributes 2 more.](assets/paired-checkpoint-gain.png)

1. **Use the same images and scoring path.** The evaluation uses the official 28×28 RGB test split in dataset order, the same normalization for both checkpoints, and the archived model’s 128-score output. Accuracy divides correct predictions by 7,180. Weighted F1 and precision weight each class by its test support. [Dataset archive](https://zenodo.org/records/10519652) · [Evaluation code](evaluate.py)
2. **Isolate the classical state.** With the hybrid residual off, 109 errors were corrected and 68 predictions regressed relative to the classical checkpoint. The checkpoints’ shared trainable tensors match exactly. The only 15 differing shared tensors are the running means, running variances, and batch counters of five BatchNorm layers. In evaluation mode the running means and variances are the active difference. Their net effect is `100 × (109 − 68) / 7,180 = +0.571` percentage points. [Model and loading code](refinement.py) · [Tensor comparison and paired counts](results/evaluation.json)
3. **Switch on the photonic residual.** With the hybrid checkpoint fixed, eight predictions changed from wrong to right and six changed from right to wrong. The net effect is `100 × (8 − 6) / 7,180 = +0.028` percentage points. Seeds 0, 1 and 2 yielded identical predicted labels in this evaluation. These repeats use one trained checkpoint and one test split. [Per-image predictions](results/test_predictions.csv)
4. **Check where the average comes from.** The full hybrid checkpoint gained 19 correct predictions on adipose tissue (1,105 → 1,124 of 1,338) and lost 20 on smooth muscle (347 → 327 of 592). The aggregate improvement includes tradeoffs across tissue classes. [Confusion matrices](results/evaluation.json) · [Class definitions](https://github.com/MedMNIST/MedMNIST/blob/main/medmnist/info.py)

The archived notebook shows 79.58% (5,714 of 7,180) and 80.30% (1,606 of 2,000). The refinement subset was sampled without a saved seed or index list. Those scores describe the historical runs, and the matched evaluation above supplies the before-and-after comparison. The refreshed CPU baseline differs from the saved baseline by one correct prediction. [Archived notebook](yo_on_mnist.ipynb)

### Scope of the gain

The paired test measures the inference effect of adding this learned residual to this checkpoint. Attribution to the photonic operation would require matched retraining with a classical residual and controlled BatchNorm updates. The single-photon input permits a classical calculation of ideal output probabilities from a single column of the passive circuit’s unitary. For benchmark context, the MedMNIST authors report **90.7%** for ResNet-18 at 28×28 on PathMNIST, averaged over at least three trials. Their setup differs from this checkpoint audit. [ORCA PT-1 simulation paper](https://arxiv.org/html/2505.23217v1) · [Hybrid model benchmarking study](https://arxiv.org/html/2403.07059#S6.SS1) · [MedMNIST benchmarks, Table 3](https://pmc.ncbi.nlm.nih.gov/articles/PMC9852451/#Tab3)

The team developed the project in the PT-1 hackathon setting. The archived notebook instantiates the SDK’s single-loop simulator with 300 shots and supplies no device configuration. The results in this release come from that simulator. PCSS reported PT-1 runs at the event. A device job record for these checkpoints remains unverified. [Notebook configuration](yo_on_mnist.ipynb) · [ORCA SDK portal](https://sdk.orcacomputing.com/) · [PCSS event report](https://pl.linkedin.com/posts/pcss_nauka_orca-ibm-hackathon-activity-7318648846778077185-N3Pf)

## How the two stages work

```mermaid
flowchart LR
    image["28×28 RGB patch"] --> cnn["CNN → 128 features"]
    cnn --> classic["Classical projection"]
    cnn --> compress["128 → 2 angles"]
    compress --> pt["ORCA PTLayer<br/>3 mean photon counts"]
    pt --> expand["3 → 128 + sigmoid"]
    expand --> sum["Classical scores + ½ photonic residual"]
    classic --> sum
    sum --> pred["Argmax → tissue label"]
    classDef classical fill:#dcf1fa,stroke:#2083a0,color:#102a46;
    classDef photonic fill:#f0e5ff,stroke:#7954b3,color:#302049;
    class image,cnn,classic,sum,pred classical;
    class compress,pt,expand photonic;
```

Stage 1 trains the CNN and classical branch with cross-entropy. Stage 2 loads the shared parameters, freezes their gradients, and trains the residual projections using the ORCA SDK’s variational classifier and SPSA. BatchNorm running statistics can still update in training mode. The original forward pass returns the 128 scores directly and bypasses the separately declared nine-output layer. The release preserves that checkpoint behavior. [Training notebook](pathmnist_refinement.ipynb) · [Model code](refinement.py)

## Reproduce

1. Use Python 3.11. Install the project dependencies and JupyterLab in a virtual environment.
2. Download `pathmnist.npz` from the [official MedMNIST archive](https://zenodo.org/records/10519652). The expected MD5 is `a8b06965200029087d5bd730944a56c1`. Set `DATASET` in the notebook if the file is outside `~/.medmnist/`.
3. Start JupyterLab from the repository root and open [pathmnist_refinement.ipynb](pathmnist_refinement.ipynb). The default cells score the existing classical checkpoint. Set the training flags to regenerate weights under `runs/training/`.
4. To run Stage 2 or the paired audit, install the separately distributed SDK in the same environment through [ORCA Computing](https://sdk.orcacomputing.com/). The reported evaluation used SDK 2.9.0, PyTorch 2.6.0 CPU and Numba 0.61.2. Set `RUN_QUANTUM` in the notebook for hybrid inference. A hardware run requires an authorized PT-1 configuration supplied locally through `TBI_PARAMS`.

```bash
python -m pip install -r requirements.txt jupyterlab
python -m jupyterlab
```

After installing the ORCA SDK, run the paired evaluation.

```bash
python evaluate.py /path/to/pathmnist.npz
```

The evaluator writes the confusion matrices, checkpoint hashes, and one row per test image to `runs/evaluation/` by default. The two original weights remain available at [partial_weights.pth](partial_weights.pth) and [quantum_weights.pth](quantum_weights.pth). The batch-normalization and residual findings above can also be verified directly from the published CSV without installing the ORCA SDK.
