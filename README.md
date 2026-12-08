# RetiMamba-KF source materials

This is a partial source bundle. It contains no trained weights, patient images, study records or actual prediction scores.

| Component | Status |
| --- | --- |
| Stage 1 backbone (GroupMamba) | Official upstream model source and original MIT license in `groupmamba_stage1_source/`. The precise revision used in the study remains to be verified. |
| Three-seed score aggregation | Runnable Python example with synthetic inputs in `retimamba_weight_free_example/`. |
| Stage 2B ADSR | Historical inference code identifies the configured architecture as `adsr_qprior` with `quality_gate_enabled=True`. The ADSR-Net upstream reference is in `adsr_upstream/`. The study-specific integration remains to be verified. |
| Training loss | Historical adaptation code identifies `retimamba.losses.QualityWeightedBinaryAUCLoss`. The upstream ADSR-Net CWS implementation is included as a reference. The study training loss implementation and parameters remain to be verified. |

## Run the synthetic aggregation example

```sh
cd retimamba_weight_free_example
python3 ensemble.py examples/synthetic_scores.csv
```

The output should match `examples/expected_output.csv`. End-to-end inference requires the study model implementation and trained weights. Confirm distribution rights for any additional study code before publishing.

## Configuration reference

`config/verified_settings.json` records settings verified from the historical Stage 1 stress-test entry point and the three-seed Stage 2B evaluation runner. A null value denotes a setting awaiting the manuscript or original training configuration. The file serves as a reference for packaging the study implementation.
