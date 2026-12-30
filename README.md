# MaskFuse-Sleep

Code and saved predictions for the article

> **MaskFuse-Sleep: A fusion method for sleep staging with a wearable EEG headband that tolerates missing sensors**
> Alper Talha Karadeniz, Department of Software Engineering, Samsun University, Türkiye
> Manuscript prepared for submission to the *Journal of Neuroscience Methods*.

MaskFuse-Sleep stages sleep from headband EEG and uses motion and pulse signals when they are available. The EEG branch is a complete model on its own. A side branch processes motion and pulse, and a gate that sees which sensors are present adds a correction to the EEG output. Side sensors are switched off at random during training, so one set of weights works with any combination of them.

## Results

Participant-level five-fold cross-validation on the BOAS dataset, average of three seeds, 114,890 epochs.

| Model | Kappa (95% CI) | Accuracy | Macro F1 |
|---|---|---|---|
| Published headband model | 0.769 (0.746–0.791) | 0.867 | 0.719 |
| EEG backbone | 0.767 (0.742–0.792) | 0.867 | 0.712 |
| Concatenation fusion | 0.775 (0.750–0.800) | 0.871 | 0.719 |
| Epoch-level gated fusion | 0.784 (0.761–0.807) | 0.875 | 0.729 |
| **MaskFuse-Sleep** (chosen on validation data) | 0.781 (0.758–0.804) | 0.874 | 0.727 |

Kappa on the 94 nights with all sensors when sensors are removed at test time. The EEG backbone has 0.784.

| Sensor removed | With sensor dropout (proposed) | Without sensor dropout |
|---|---|---|
| None | 0.806 | 0.793 |
| Pulse | 0.801 | 0.788 |
| Motion | 0.789 | 0.757 |
| Motion and pulse | 0.780 | 0.763 |

## Repository

```
maskfuse/       preprocessing, data split, models, training, metrics
scripts/        download, preprocessing, experiments, evaluation
predictions/    predicted stages of all models (0-4 = W, N1, N2, N3, REM)
docs/           evaluation protocol
tests/          quick checks without data
```

The models are in [`maskfuse/models.py`](maskfuse/models.py). The evaluation rules and the changes made during the study are in [`docs/protocol.md`](docs/protocol.md).

## Reproduce the tables from the saved predictions

No GPU is needed. Only the label files of the dataset are downloaded.

```bash
pip install -r requirements.txt
bash scripts/download_data.sh boas labels
python scripts/evaluate_main.py       # Tables 3-5
python scripts/evaluate_ablation.py   # Tables 6 and 7
```

## Train the models

```bash
bash scripts/download_data.sh boas
python scripts/preprocess.py
python scripts/run_experiments.py main
python scripts/run_experiments.py ablation
python scripts/evaluate_main.py --predictions results/main_predictions.npz
python scripts/evaluate_ablation.py --predictions results/ablation_predictions.npz
```

The reported runs used an NVIDIA L4 GPU on Google Colab. The preprocessed data are held in memory. A single model can be trained with, for example, `python scripts/run_experiments.py main --variants maskfuse --seeds 0 --folds 0`. Retraining gives slightly different numbers, because GPU training is not fully deterministic. In the article, the retrained model of the ablation study reached a kappa of 0.785 and the main run 0.781.

The code was reorganized and translated into English for this release. The computations were kept.

## Data

The Bitbrain Open Access Sleep (BOAS) dataset is available from OpenNeuro under accession number ds005555 with a CC0 license: https://doi.org/10.18112/openneuro.ds005555.v1.1.3. The recordings are not copied into this repository.

## Limits

The model was tested on one headband and in adults without serious illness. It uses the whole night, so it does not work in real time. It is research code and not a medical device.

## Use of AI tools

The code was written with the help of Claude (Anthropic), as declared in the article.

## License

The code and the saved predictions are released under the [MIT License](LICENSE). The BOAS dataset has its own CC0 license.

## Contact

Alper Talha Karadeniz, alper.karadeniz@samsun.edu.tr, ORCID 0000-0003-4165-3932
