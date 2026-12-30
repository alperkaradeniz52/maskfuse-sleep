# Evaluation protocol

This is an English translation of the internal notes that were written during the study. They were kept in the project files and were not registered on a public platform. Dates are from 2026.

## Main comparison (written 23 December, before any result)

- **Data.** OpenNeuro ds005555 (CC0), 128 nights from 100 people. Only headband signals are used: EEG (2 channels), IMU (6) and pulse. Labels are the consensus of three experts.
- **Split.** Five outer folds at participant level, seed 2026. Each fold has 20 test, 16 validation and 64 training participants. All nights of a person stay in one part.
- **Selection.** Models are chosen on validation participants only. Test predictions are saved but not scored until the model is fixed, and are then scored once.
- **Backbone.** EEG encoder and BiLSTM, with the same training settings, split and seeds as the fusion models.
- **Primary measure.** Cohen's kappa, pooled over the epochs that the published headband model scored (artifact epochs left out). Secondary: accuracy, macro F1, all labeled epochs, kappa per night.
- **Conditions for success** (participant bootstrap, 2000 draws): the lower limit of the 95% interval must be above zero for fusion minus backbone and for fusion minus published model.
- At most three development rounds. The result is reported whatever it is.

**Round 1** (four complete folds, one seed, test not seen). Mean validation kappa: EEG only 0.774, side sensors only 0.505, concatenation 0.783, masked gated residual fusion 0.785.

**Round 2** (rules written before the results). EEG only, concatenation, masked gated residual fusion and epoch-level gated fusion, three seeds each, probabilities averaged. The fusion model with the highest validation kappa pooled over the five folds becomes the proposed model.

Pooled validation kappa: EEG only 0.7846, concatenation 0.7876, **masked gated residual fusion 0.7948**, epoch-level gate 0.7938, published model 0.7813. The masked gated residual fusion was selected. The test folds were scored after this line had been written.

## Ablation and sensor loss (written 24 December, before their results)

- The proposed model is fixed. These experiments are not used to choose a model.
- Same folds, three seeds and the same training settings. Measure: difference in test kappa, participant bootstrap, Holm correction within each family, on all 128 nights and on the 94 nights with three sensors.
- **Sensors:** motion and pulse only, EEG + motion, EEG + pulse, EEG only.
- **Design:** no gate, no sensor dropout.
- **Other models:** EEG-only network of matched size, TinySleepNet, late fusion (average of the EEG-only and side-only probabilities, or EEG only if a night has no side sensor), published model.
- **Sensor loss** (test time only, 94 nights): motion off, pulse off, both off, for the models with and without sensor dropout. One EEG channel off for the proposed model and the backbone.
- **Expectation set in advance:** with sensors switched off, the lower limit of the interval for the proposed model minus the backbone must stay above −0.01.

**Change on 24 December, before any test result of this stage was seen.** Three planned variants were removed to limit the number of experiments: no residual output, no auxiliary losses and no hand-made features. The first two had been started for one fold and were not scored.

## Added after the test

The choice of the model inside each fold and the separate results for women and men were computed afterwards from the saved predictions.
