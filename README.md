# Quantum refinement for colorectal tissue classification

**Per Quantum Ad Astra** built a two-stage PathMNIST classifier for the ORCA challenge at QL Future 2025. Jakub Meixner, Michał Mazurek, Aleksander Kaczmarek and Mateusz Bała trained a convolutional network, then added a photonic layer to refine its predictions. The team placed third. [Team presentation](assets/ql-future-2025-team-presentation.pdf) · [Original team repository](https://github.com/mmazurekgda/quantum-refinement) · [Event results](https://qlfuture.eu/edition2025/)

## Team results

The team's notebook records **79.58% accuracy on 7,180 test patches** for the classical model and **80.30% on 2,000 sampled test patches** after refinement. The recorded scores differ by **0.72 percentage points**. The notebook gives the classical score on the full test set, so the gain on the same 2,000 patches remains unknown. [Team notebook and classification reports](yo_on_mnist.ipynb)

| Evaluation | Correct / tested | Accuracy | Weighted precision | Weighted F1 |
| --- | ---: | ---: | ---: | ---: |
| Classical | 5,714 / 7,180 | 79.58% | 81.69% | 79.99% |
| After photonic refinement | 1,606 / 2,000 | 80.30% | 81.79% | 80.51% |

<details>
<summary>How these figures relate to the team’s pitch</summary>

The presentation estimates an accuracy gain of about 2–3% and a precision gain of about 2%. The notebook’s saved outputs give differences of 0.718 percentage points for accuracy and 0.099 percentage points for weighted precision. For accuracy, the calculation is `100 × (1,606 / 2,000 − 5,714 / 7,180)`. The presentation leaves the calculation behind its estimates unspecified. [Team presentation](assets/ql-future-2025-team-presentation.pdf#page=5) · [Team notebook](yo_on_mnist.ipynb)

</details>

### Results by tissue type

| Classical | After photonic refinement |
| :---: | :---: |
| [![Classical confusion matrix with true tissue labels on the vertical axis and predictions on the horizontal axis](assets/classical-matrix-slide-5.png)](assets/classical-matrix-slide-5.png) | [![Hybrid confusion matrix with the same axes and class order](assets/hybrid-matrix-slide-5.png)](assets/hybrid-matrix-slide-5.png) |

*Each row shows how the model classified one tissue type. The diagonal is the percentage it classified correctly.*

Across the two runs, debris recall rose from **79.6%** to **83.7%**, while smooth-muscle recall fell from **58.6%** to **52.1%**. The full counts below show how many examples of each tissue contributed to those percentages. [Team confusion matrices](assets/ql-future-2025-team-presentation.pdf#page=5) · [Notebook counts](yo_on_mnist.ipynb)

<details>
<summary>Class labels, counts and recall</summary>

| Label | Tissue | Classical correct / tested | Recall | Hybrid correct / tested | Recall |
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

## Dataset

PathMNIST contains **28 × 28 RGB colorectal histology patches**. Each patch belongs to one of nine tissue classes, including healthy tissues, background and colorectal adenocarcinoma epithelium. The team used the official split of 89,996 training, 10,004 validation and 7,180 test patches. [Team data-loading cells](yo_on_mnist.ipynb) · [PathMNIST dataset](https://zenodo.org/records/10519652)

![Colorectal tissue patches at two scales beside the MedMNIST dataset overview](assets/pathmnist-slide-2.png)

*The two panels on the left show the variation in tissue appearance. The panel on the right locates PathMNIST within the MedMNIST collection.*

## Model architecture

1. **Classical training.** Five convolutional blocks encode each patch into 128 features. A classical branch produces the scores used for prediction.
2. **Photonic refinement.** A learned projection converts those features into two input angles for the ORCA layer. The layer estimates three mean photon counts from 300 samples. A second projection maps these counts back to 128 values, applies a sigmoid and adds half of the result to the classical scores. The team froze the shared model weights during this stage. [Team model and training cells](yo_on_mnist.ipynb)

![Two-stage training diagram alongside the team’s convolutional and quantum-layer pseudocode](assets/two-stage-training-slide-4.png)

*The team’s design assigns classical training to CPU/GPU resources and photonic refinement to CPU/QPU resources. The saved notebook run used the single-loop simulator.*

### ORCA Computing

<a href="https://sdk.orcacomputing.com/"><img src="assets/orca-computing-light.png" width="320" alt="ORCA Computing"></a>

ORCA Computing builds photonic quantum computers that process information using light. Its PT Series SDK connects PyTorch models to simulators and photonic hardware. The team used the SDK’s `PTLayer` to implement the refinement branch. [ORCA PT-1](https://orcacomputing.com/orca-pt-1/) · [Official SDK](https://sdk.orcacomputing.com/) · [Logo from QL Future](https://qlfuture.eu/wp-content/uploads/2024/03/Frame-6873.svg) · [Team implementation](yo_on_mnist.ipynb)

## Run the notebooks

1. Use Python 3.11 and download `pathmnist.npz` from the [official dataset archive](https://zenodo.org/records/10519652). Set `DATASET` in the runnable notebook if the file is outside `~/.medmnist/`.
2. From the repository root, install the dependencies and start JupyterLab.

   ```bash
   python -m pip install -r requirements.txt jupyterlab
   python -m jupyterlab
   ```

3. Open the runnable notebook to score the saved classical checkpoint. For photonic refinement, install the separately distributed ORCA SDK in the same environment and enable `RUN_QUANTUM`. The notebook includes switches for retraining both stages. [Runnable notebook](pathmnist_refinement.ipynb) · [ORCA SDK](https://sdk.orcacomputing.com/)

The original notebook preserves the team’s recorded outputs. The presentation includes the team’s related-work table on skin-lesion classification and its proposed mobile application. [Original notebook](yo_on_mnist.ipynb) · [Presentation PDF](assets/ql-future-2025-team-presentation.pdf) · [Related-work table](assets/skin-lesion-models-slide-3.png)
