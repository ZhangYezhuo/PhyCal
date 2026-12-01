# PhyCal

Research code for **Physics-Informed Unlabeled Conformal Calibration for Automatic Modulation Classification Under Channel Shift**.

Yezhuo Zhang, Zinan Zhou, Ruixiang Zhang, and Xuanpeng Li · Southeast University · [Citation](CITATION.cff) · [License](LICENSE)

# Citation
If you find this work useful for your research, please consider citing our paper:

```bibtex
@misc{zhang2026phycal,
  author       = {Zhang, Yezhuo and Zhou, Zinan and Zhang, Ruixiang and Li, Xuanpeng},
  title        = {{PhyCal}: Physics-Informed Unlabeled Conformal Calibration for Automatic Modulation Classification Under Channel Shift},
  year         = {2026},
  howpublished = {arXiv preprint arXiv:2611.40779},
  url          = {[https://arxiv.org/abs/2611.40779](https://arxiv.org/abs/2611.40779)}
}
```

## Method

Channel shifts can make a modulation classifier's prediction sets miss their nominal coverage. PhyCal combines physically degraded views of labeled source I/Q frames with signal descriptors from unlabeled target frames to recalibrate a frozen classifier. Separate unlabeled target buffers estimate the channel mixture and set the prediction threshold. We evaluate ResNet18, MCLDNN, and CSPMNet on RML22, MIGOU-MOD, and real multipath OTA captures.

![PhyCal overview: source channel views, unlabeled target mixture estimation, and prediction-set calibration](assets/phycal-framework.png)

*Figure 1 from the manuscript: the PhyCal calibration pipeline.*

At **90% nominal coverage**, PhyCal-Full-Piv achieved **0.84 percentage points** mean absolute coverage error on ResNet18-Adapt across four RML22 and MIGOU-MOD channel shifts, without target labels. Target-LAC reached **0.93 points** with 1,024 labeled target frames. The single-pass PhyCal-Lite variant adds about **0.3%** backbone MACs.

## GPU setup

The experiments require Linux, Python 3.11+, and an NVIDIA GPU. From the repository root, create a virtual environment and install a CUDA-enabled PyTorch build using the [official PyTorch instructions](https://pytorch.org/get-started/locally/). Then install PhyCal and verify CUDA access:

```bash
python -m pip install -e .
python -c 'import torch; assert torch.cuda.is_available(), "CUDA is not available"; print(torch.cuda.get_device_name(0))'
```

## Datasets

Download the original releases from their providers. Raw data and pretrained checkpoints are not included.

| Dataset | Default input path |
| --- | --- |
| [RML22](https://github.com/venkateshsathya/RML22) | `data/rml22/RML22.01A` |
| [MIGOU-MOD](https://data.mendeley.com/datasets/fkwr8mzndr/1) | `data/migou_mod/migou_dataset_19.08_400000x128.pkl` |
| [Multipath OTA v2](https://data.mendeley.com/datasets/tjzsbph49x/2) | `data/multipath_ota/` with `subset_train.h5`, `subset_val.h5`, and `subset_test.h5` |

For a different MIGOU-MOD location, set `migou_input` in both [`uda_initial.yaml`](configs/uda_initial.yaml) and [`phycal_backbones.yaml`](configs/phycal_backbones.yaml).

## Run a standalone benchmark: Multipath OTA

This run trains the classifiers and calibration models on the real Multipath OTA dataset. It does not require RML22, MIGOU-MOD, or pretrained checkpoints. Run from the repository root:

```bash
python -m scripts.prepare_multipath_ota &&
python -m cpamc.multipath_ota --config configs/multipath_ota.yaml --predict-only &&
python -m scripts.evaluate_stage multipath_ota
```

The evaluation writes coverage and prediction-set-size summaries under `artifacts/phycal_multipath_ota_v1/reports/`. Target labels are opened for evaluation and labeled reference methods only after the label-free predictions are sealed.

## Reproduce the full benchmark suite

Run the following stages in order with all three datasets available. Outputs go to `artifacts/`. Use a fresh checkout for a new experimental configuration; run directories are sealed to their original configuration.

1. Prepare data and freeze the original experimental roles:

   ```bash
   python -m scripts.prepare_rml22 --train-native &&
   python -m scripts.prepare_uda_data &&
   python -m scripts.prepare_multipath_ota
   ```

2. Build the source classifiers, adaptation checkpoints and baseline parents:

   ```bash
   python -m cpamc.uda_initial &&
   python -m scripts.refine_uda_iw &&
   python -m scripts.audit_uda_initial &&
   python -m scripts.report_uda_initial &&
   python -m cpamc.uda_factorial &&
   python -m scripts.audit_uda_factorial &&
   python -m scripts.evaluate_uda_factorial &&
   python -m cpamc.uda_shift_baselines &&
   python -m scripts.evaluate_uda_shift_baselines &&
   python -m cpamc.uda_cdan_sfcp &&
   python -m scripts.evaluate_uda_cdan_sfcp
   ```

3. Build the calibration, baseline and architecture runs, in dependency order. Each stage seals predictions before evaluation opens target labels:

   ```bash
   for stage in confidence_teachers confidence_adapters adapted_scoring \
     rank_cdf_calibration rank_residual_calibration physical_probe_calibration \
     view_mixture_calibration cspmnet_phyadapt phycal_multi_coverage \
     phycal_baselines phycal_lite multipath_ota phycal_backbones multipath_ota_extended
   do
     python -m "cpamc.$stage" --predict-only &&
     python -m scripts.evaluate_stage "$stage" || break
   done
   ```

4. Run the robustness studies:

   ```bash
   python -m cpamc.phycal_robustness --predict-only &&
   python -m scripts.evaluate_phycal_robustness &&
   python -m scripts.run_extended_robustness
   ```
