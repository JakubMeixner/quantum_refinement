# Biomedical image classification with quantum refinement

On the full, 7,180-image PathMNIST test split, the hybrid checkpoint classified **5,756 patches correctly**, up from **5,713** for the classical checkpoint (**+0.599 percentage points**). Holding the hybrid checkpoint fixed and enabling its simulated photonic branch produced **two net additional correct predictions**. The original presentation and its two confusion matrices appear below alongside the notebook counts behind them. [Full-split predictions](results/test_predictions.csv) · [Evaluation record](results/evaluation.json) · [Eight-slide presentation](assets/ql-future-2025-team-presentation.pdf)

Jakub Meixner, Michał Mazurek, Aleksander Kaczmarek and Mateusz Bała placed third at QL Future in April 2025. The presentation credits “Per Quanta ad Astra”. The organizer lists the team as “PER QUANTUM AD ASTRA”. [Official results](https://qlfuture.eu/edition2025/) · [Team notebook linked in the presentation](https://github.com/mmazurekgda/quantum-refinement)

## The dataset and task · slide 2

Each input is a **28 × 28 RGB patch of colorectal histology**. The classifier assigns it one of nine tissue labels. PathMNIST is the colon pathology dataset in the MedMNIST2D collection. The authors drew the training and validation patches from NCT-CRC-HE-100K and used CRC-VAL-HE-7K, collected at a different clinical center, for testing. The unit counted in the results is one tissue patch. [Yang et al., dataset description and Table 1](https://pmc.ncbi.nlm.nih.gov/articles/PMC9852451/) · [Kather et al., source histology study](https://pmc.ncbi.nlm.nih.gov/articles/PMC6345440/)

![Slide 2 shows the tissue-patch montage, enlarged histology examples and the position of PathMNIST within MedMNIST.](assets/pathmnist-slide-2.png)

| Training | Validation | Test |
| ---: | ---: | ---: |
| 89,996 patches | 10,004 patches | 7,180 patches |

The nine labels are numbered 0–8 in both matrices below. [Official dataset and files](https://zenodo.org/records/10519652) · [Label definitions](https://github.com/MedMNIST/MedMNIST/blob/main/medmnist/info.py)

## Two-stage architecture · slide 4

![The team’s architecture slide shows classical CPU and GPU training, followed by CPU and QPU refinement, alongside its Conv2D and quantum-layer pseudocode.](assets/two-stage-training-slide-4.png)

1. **Classical training.** Five convolutional blocks produce a 128-component feature vector. The classical branch maps those features to 128 scores. The saved forward pass takes the argmax over these scores and bypasses a separately declared nine-output layer. The released code preserves this behavior so the weights can be evaluated as trained. [Model implementation](refinement.py) · [Classical training notebook](pathmnist_refinement.ipynb)
2. **Photonic refinement.** Two learned angles encode the feature vector for the ORCA PT layer. The input state is `(0, 1, 0)`, with one photon in three modes. The layer returns three mean photon counts from 300 samples. A learned projection and sigmoid map them to 128 values, and the model adds half this residual to the classical scores. Slide 4 sketches a joint update of classical and quantum parameters. In the saved second stage the shared weights are frozen, the residual projections can train, and BatchNorm running statistics can update. [Archived training cells](yo_on_mnist.ipynb) · [Model implementation](refinement.py)
3. **Execution backend.** The slide labels the second stage “CPU + QPU”. The archived run prints a single-loop simulator configuration, which the full-split audit reproduces. Device-level attribution for these checkpoints would require a matching PT-1 job record. [Saved backend configuration](yo_on_mnist.ipynb) · [ORCA SDK portal](https://sdk.orcacomputing.com/)

## What the confusion matrices show · slide 5

| Classical · 7,180 test patches | Quantum refinement · 2,000 sampled test patches |
| --- | --- |
| [![Green, row-normalized classical confusion matrix from slide 5](assets/classical-matrix-slide-5.png)](assets/classical-matrix-slide-5.png) | [![Purple, row-normalized hybrid confusion matrix from slide 5](assets/hybrid-matrix-slide-5.png)](assets/hybrid-matrix-slide-5.png) |

Rows are true tissue classes and columns are predictions. Each cell is a percentage of its row, so a diagonal value measures **recall for that tissue**. Smooth muscle illustrates the effect of the different denominators. Its recall was 347/592 (**58.6%**) in the classical run and 87/167 (**52.1%**) in the hybrid run. For debris the corresponding counts were 270/339 (**79.6%**) and 72/86 (**83.7%**). [Original matrices and reports](yo_on_mnist.ipynb)

<details>
<summary>All nine diagonal values and their notebook denominators</summary>

| Label | Tissue | Classical correct / support | Recall | Hybrid correct / support | Recall |
| ---: | --- | ---: | ---: | ---: | ---: |
| 0 | Adipose | 1,105 / 1,338 | 82.6% | 315 / 380 | 82.9% |
| 1 | Background | 847 / 847 | 100.0% | 264 / 264 | 100.0% |
| 2 | Debris | 270 / 339 | 79.6% | 72 / 86 | 83.7% |
| 3 | Lymphocytes | 552 / 634 | 87.1% | 149 / 168 | 88.7% |
| 4 | Mucus | 792 / 1,035 | 76.5% | 216 / 285 | 75.8% |
| 5 | Smooth muscle | 347 / 592 | 58.6% | 87 / 167 | 52.1% |
| 6 | Normal colon mucosa | 518 / 741 | 69.9% | 144 / 200 | 72.0% |
| 7 | Cancer-associated stroma | 192 / 421 | 45.6% | 56 / 114 | 49.1% |
| 8 | Colorectal adenocarcinoma epithelium | 1,091 / 1,233 | 88.5% | 303 / 336 | 90.2% |

</details>

Slide 5 estimates **~2–3% accuracy gain** and **~2% precision gain**. It supplies no calculation or averaging rule. The saved metrics associated with the figures give the following arithmetic. [Slide 5 in the presentation](assets/ql-future-2025-team-presentation.pdf#page=5) · [Archived notebook outputs](yo_on_mnist.ipynb)

| Historical metric | Classical | Hybrid | Difference in percentage points |
| --- | ---: | ---: | ---: |
| Accuracy | 79.582% | 80.300% | +0.718 |
| Weighted precision | 81.689% | 81.789% | +0.099 |
| Weighted F1 | 79.991% | 80.507% | +0.516 |

For accuracy the calculation is `100 × (1,606 / 2,000 − 5,714 / 7,180)`. Expressed relative to the classical score, the differences are +0.902% for accuracy and +0.122% for weighted precision. Neither convention reproduces the slide estimates. The notebook randomly sampled the hybrid test subset and saved no index list or seed for it. [Historical evaluation and sampling cells](yo_on_mnist.ipynb)

### What changed on identical test images

The public checkpoint audit uses the official test archive, evaluates all 7,180 patches in the same order and uses the archived scoring path for both checkpoints. The CPU replay of the classical checkpoint yields one fewer correct prediction than its historical output. [Evaluator](evaluate.py) · [Checkpoint hashes and metrics](results/evaluation.json)

| Inference path | Correct / 7,180 | Accuracy | Weighted precision | Weighted F1 |
| --- | ---: | ---: | ---: | ---: |
| Classical checkpoint | 5,713 | 79.568% | 81.676% | 79.976% |
| Hybrid checkpoint, residual off | 5,754 | 80.139% | 82.029% | 80.457% |
| Hybrid checkpoint, residual on | **5,756** | **80.167%** | **82.030%** | **80.486%** |

With the residual off, the hybrid checkpoint corrected 109 errors and introduced 68, a net gain of **41**. The only differences among the shared tensors are BatchNorm running means, variances and counters. In evaluation mode the means and variances affect the scores. With that state held fixed, the residual corrected eight errors and introduced six, giving **+2 / 7,180 = +0.028 percentage points**. Seeds 0, 1 and 2 produced identical labels. The total gain of 43 patches describes these checkpoints. To test the contribution of the photonic operation during training would require a matched classical residual and controlled BatchNorm updates. [Per-patch predictions](results/test_predictions.csv) · [Tensor and error counts](results/evaluation.json)

## Models in the presentation’s state-of-the-art table · slide 3

![The original slide 3 table lists ten skin-lesion methods with accuracy, sensitivity and specificity.](assets/skin-lesion-models-slide-3.png)

The slide places this literature table alongside FotoFinder Moleanalyzer pro, a dermoscopic decision-support product. The matching literature table covers several **skin-lesion datasets**, with different tasks and evaluation protocols. Its highest displayed accuracy is **97.70%** for Transfer + Pretrained, although the slide highlights **97.50%** for AlexNet, VGG16. For a benchmark on the team’s actual task, MedMNIST Table 3 reports **90.7%** accuracy for ResNet-18 and **91.1%** for ResNet-50 on 28 × 28 PathMNIST, averaged over at least three trials. [Bhatt et al., Table 1](https://doi.org/10.1016/j.imed.2022.08.004) · [FotoFinder instructions for use, §3](https://www.fotofinder-systems.com/fileadmin/Documentation/IFU_Moleanalyzer_pro_6.1_20240610_EN.pdf) · [Yang et al., Table 3](https://pmc.ncbi.nlm.nih.gov/articles/PMC9852451/#Tab3)

<details>
<summary>All ten slide rows, datasets from the review, and checks against the literature</summary>

The percentages reproduce slide 3. The dataset column identifies the corresponding row of Bhatt et al.’s Table 1. A dash represents an unreported value. [Presentation, slide 3](assets/ql-future-2025-team-presentation.pdf#page=3) · [Published comparison table](https://cs.medjournals.cn/article/doi/full/10.1016/j.imed.2022.08.004)

| Method on slide | Dataset in review | Accuracy (%) | Sensitivity (%) | Specificity (%) |
| --- | --- | ---: | ---: | ---: |
| DCNN | ISIC 2017 | 95.00 | 97.00 | 96.00 |
| AlexNet, VGG16 | PH2 | 97.50 | 100.00 | 96.87 |
| FCN + GoogleNet | ISBI 2016 | 88.92 | 69.33 | 93.75 |
| Deep RCNN + Fuzzy C | ISBI 2016 | 94.20 | 95.00 | 94.00 |
| DenseNet + IcNR | ISBI 2017 | 93.40 | 93.00 | — |
| Optimized CNN | DermIS + DermQuest | 93.00 | 94.00 | 94.00 |
| Transfer + Pretrained | MED-NODE | 97.70 | 97.30 | 97.40 |
| Ensemble ResNet+V3 | ISBI 2018 | 89.00 | 86.20 | 79.60 |
| LDA + CNN | ISBI 2017 | 85.80 | 52.00 | 97.40 |
| CNN + Reg. | ISIC Archive | 94.49 | 94.30 | 93.60 |

- **Optimized CNN.** The slide gives 94.00% sensitivity. Both published comparison tables give 99.40% sensitivity and 94.00% specificity. The original abstract supplies no numerical sensitivity, so 99.40% is attributed to the reviews. [Bhatt et al., Table 1](https://doi.org/10.1016/j.imed.2022.08.004) · [Naeem et al., Table 5](https://ieeexplore.ieee.org/ielx7/6287639/8948470/09113301.pdf) · [Zhang et al.](https://pubmed.ncbi.nlm.nih.gov/31980095/)
- **CNN + Reg.** The slide gives 94.49% accuracy. Albahar reports 97.49% maximum average accuracy and describes averaging true-positive rates over classes. [Original IEEE paper](https://ieeexplore.ieee.org/ielx7/6287639/8600701/08669763.pdf)
- **Transfer + Pretrained.** Hosny et al.’s MED-NODE results give 97.70% accuracy, 97.34% sensitivity and 97.34% specificity. The slide and review give 97.30% and 97.40% for the latter two figures. [Original experiment and conclusion](https://journals.plos.org/plosone/article?id=10.1371/journal.pone.0217293)
- **Ensemble ResNet+V3.** Shahin et al. report up to 89.9% validation accuracy on seven lesion types. The slide lists 89.00%. Naeem et al. assign 79.6% to sensitivity and 86.2% to precision, and leave specificity blank. The metric labels on this slide row are therefore disputed. [Authors’ university publication record](https://nu.edu.eg/publications/deep-ensemble-learning-skin-lesion-classification-dermoscopic-images) · [Naeem et al., Table 5](https://ieeexplore.ieee.org/ielx7/6287639/8948470/09113301.pdf)

</details>

Slides 6–7 propose a lightweight phone and desktop application, real-time inference and transient handling of photos. The available evaluation measures tissue-label accuracy and classification errors. Clinical effectiveness, latency on a phone, hardware speedup and deployment privacy remain unverified for this project. [Presentation, slides 6–7](assets/ql-future-2025-team-presentation.pdf#page=6) · [MedMNIST intended use](https://medmnist.com/)

[![Cover of the team’s QL Future presentation, 12–13 April 2025](assets/hackathon-cover.png)](assets/ql-future-2025-team-presentation.pdf)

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

The evaluator writes the confusion matrices, checkpoint hashes, and one row per test image to `runs/evaluation/` by default. The two original weights remain available at [partial_weights.pth](partial_weights.pth) and [quantum_weights.pth](quantum_weights.pth). Use the published CSV to recompute the paired error counts without the ORCA SDK. The JSON lists the BatchNorm tensors that differ between checkpoints.
