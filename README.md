# PureLight: Learning Complex Luminaires with Light Tracing

### [Paper](https://arxiv.org/abs/2606.04319) | [Project page](https://pedrovfigueiredo.github.io/projects/purelight/index.html)

Official implementation of **PureLight: Learning Complex Luminaires with Light Tracing** by Pedro Figueiredo, Zixuan Li, Beibei Wang, Miloš Hašan, and Nima Khademi Kalantari, presented at SIGGRAPH Asia 2026 (Conference Papers).

This release contains the code needed to:

- construct the photon map and train the teacher conditional normalizing flow;
- generate teacher-supervised appearance samples;
- train the distilled appearance network;
- train **Ours**, the unbiased learned importance sampler;
- train **Ours Fast**, the biased discrete RGB importance sampler; and
- render scenes using the distilled appearance and either importance sampling proposal.

This release does not include the transparency network, which follows [Neural Complex Luminaires: Representation and Rendering (NCL)](https://doi.org/10.1145/3450626.3459798).

## Method overview

```text
luminaire XML ──┬── photon-map construction ──┐
                └── teacher flow training ────┤
                                              ├── appearance samples (HDF5)
                                              └── distilled appearance model
                                                        ├── Ours proposal
                                                        ├── Ours Fast proposal
                                                        └── Mitsuba renderer
```

| Method | Renderer option | Proposal | Radiance estimate |
| --- | --- | --- | --- |
| Ours | `--importance_sampling_rgb_estimator unbiased` | Conditional normalizing flow | Distilled appearance network |
| Ours Fast | `--importance_sampling_rgb_estimator biased` | Conditional discrete RGB grid | Fast grid estimate |

Both methods use the same appearance checkpoint and renderer. Only the proposal checkpoint and estimator option differ.

## Requirements

- An NVIDIA GPU supported by PyTorch, Mitsuba, and tiny-cuda-nn
- CUDA 12.8 toolkit, including `nvcc`
- A C++ build toolchain supported by tiny-cuda-nn
- Git
- [uv](https://docs.astral.sh/uv/)

The code was tested on an NVIDIA GeForce RTX 4090 GPU and an AMD Ryzen 7 5800X CPU.

Python 3.12 is selected by `.python-version`. The dependency list is deliberately limited to packages imported by the released training and rendering paths. Optional optimizers such as Prodigy and Lion are not installed; the release configs use AdamW.

Create the environment from the repository root:

```bash
uv sync
```

`uv sync` builds the tiny-cuda-nn PyTorch extension from its `v2.0` tag. If its automatic GPU architecture detection is incorrect, set `TCNN_CUDA_ARCHITECTURES` to the compute capability of the target GPU before running the command.

On Windows, Git may exceed the legacy path limit while checking out tiny-cuda-nn's CUTLASS submodule. Use a short uv cache path if that happens: `set UV_CACHE_DIR=C:\uvc&& uv sync` in Command Prompt, or `$env:UV_CACHE_DIR='C:\uvc'; uv sync` in PowerShell.

Check the installation:

```bash
uv run python -c "import torch, mitsuba, tinycudann; print(torch.__version__, torch.cuda.is_available(), mitsuba.__version__)"
```

## Example assets and checkpoints

The repository includes the assets used by the commands below:

- `assets/luminaires/rough_flower/flower_v0.5_dsd_dielectric_rough.xml`: detailed rough-flower scene used for photon mapping and teacher training;
- `assets/luminaires/rough_flower/unified_emitter.xml`: rough-flower proxy used for proposal training and rendering; and
- `assets/scenes/horse_room/scene.xml`: the living-room (horse-room) render scene.

The horse-room scene is the Mitsuba conversion of *The Grey & White Room* by Wig42 and is distributed under CC BY 3.0; see `assets/scenes/horse_room/LICENSE.txt`.

Pretrained rough-flower checkpoints are available in this [Google Drive folder](https://drive.google.com/drive/folders/1iqCrc3PzIH0slRymwTAdl1aWafB_Ci1k?usp=sharing):

- `distilled_appearance.pt`: distilled appearance shared by both methods;
- `importance_sampling_ours.pt`: Ours (unbiased) proposal; and
- `importance_sampling_ours_fast.pt`: Ours Fast (biased) proposal.

Download the files and place them in the following layout. The proposal `config.yaml` files are already included in the repository because the renderer loads each proposal configuration from beside its `ckpts/` directory.

```text
checkpoints/rough_flower/
├── distilled_appearance.pt
├── ours/
│   ├── config.yaml
│   └── ckpts/
│       └── importance_sampling_ours.pt
└── ours_fast/
    ├── config.yaml
    └── ckpts/
        └── importance_sampling_ours_fast.pt
```

The downloaded checkpoint files are ignored by Git, as are generated files under `data/`, `outputs/`, and `artifacts/`.

## Rendering with pretrained checkpoints

Run the horse-room example at 64 spp with **Ours**:

```bash
uv run python vis_scripts/mitsuba_scripts/luminaire_learned_emitter_distill_mesh_integrator.py --emitter_name rough_flower --emitter_path assets/luminaires/rough_flower/unified_emitter.xml --scene_path assets/scenes/horse_room/scene.xml --distilled_ckpt_path checkpoints/rough_flower/distilled_appearance.pt --importance_sampling_ckpt_path checkpoints/rough_flower/ours/ckpts/importance_sampling_ours.pt --importance_sampling_rgb_estimator unbiased --out_dir outputs/rough_flower/render/pretrained_ours --spp 64 --radiance_scale 10.0 --scale 0.3 0.3 0.3 --translate -1.0 0.5 -0.2 --n_crops_per_batch 4 --batch_spp 4
```

Run the same example with **Ours Fast**:

```bash
uv run python vis_scripts/mitsuba_scripts/luminaire_learned_emitter_distill_mesh_integrator.py --emitter_name rough_flower --emitter_path assets/luminaires/rough_flower/unified_emitter.xml --scene_path assets/scenes/horse_room/scene.xml --distilled_ckpt_path checkpoints/rough_flower/distilled_appearance.pt --importance_sampling_ckpt_path checkpoints/rough_flower/ours_fast/ckpts/importance_sampling_ours_fast.pt --importance_sampling_rgb_estimator biased --out_dir outputs/rough_flower/render/pretrained_ours_fast --spp 64 --radiance_scale 10.0 --scale 0.3 0.3 0.3 --translate -1.0 0.5 -0.2 --n_crops_per_batch 4 --batch_spp 4
```

## Training

All commands below are run from the repository root and form one rough-flower example. Teacher and proposal training create timestamped run directories; substitute the generated directory name wherever `<teacher-run>`, `<ours-run>`, or `<ours-fast-run>` appears.

### 1. Construct the photon map

```bash
uv run python train_scripts/train_photon_map_px.py --config configs/release/teacher.yaml --set output_dir=outputs/rough_flower/photon_map --set n_epochs=1
```

The run directory contains `photon_maps/photon_map_epoch*.npz`, `photon_kdtrees/`, validation images, and the resolved `config.yaml`.

### 2. Train the teacher normalizing flow

```bash
uv run python train_scripts/train_NF_simple_lumpos.py --config configs/release/teacher.yaml --set experiments_dir=outputs/rough_flower/teacher
```

The final teacher checkpoint is written below the run's `ckpts/` directory.

### 3. Generate appearance-distillation samples

We compute this distillation dataset from the teacher flow and photon map because the photon map is CPU-bound. Once generated, the samples are stored in a single HDF5 file and can be reused for multiple distillation runs. This step benefits greatly from parallelization across multiple nodes. Increasing beyond 2048 batches may improve the distillation quality.

```bash
uv run python utils/generate_distill_training_samples_photonmap_nf_sphcap.py --config outputs/rough_flower/teacher/<teacher-run>/config.yaml --photon_map_dir outputs/rough_flower/photon_map/photon_maps --kdtree_dir outputs/rough_flower/photon_map/photon_kdtrees --output_path data/rough_flower/appearance_samples.h5 --ckpt_path outputs/rough_flower/teacher/<teacher-run>/ckpts/flower_v0.5_dsd_dielectric_rough_flowmatching_simple_final.pt --n_batches 2048 --seed 0
```

### 4. Train the distilled appearance model

```bash
uv run python train_scripts/distill_from_scratch_torch_mesh.py --data_path data/rough_flower/appearance_samples.h5 --teacher_experiment_dir outputs/rough_flower/teacher/<teacher-run> --tcnn_config configs/distill/appearance_net_9d_hash_large.json --save_every 20000 --distill_subdir appearance --dir_space world --iterations 100001 --optimizer adamw --grad_clip_norm 2.0 --lr_schedule cosine --lr_warmup_steps 500 --min_lr_ratio 0.01 --ema_decay 0.999 --radiance_scale 300.0
```

The checkpoint used below is `outputs/rough_flower/teacher/<teacher-run>/appearance/distilled_model_torch_normals.pt`.

### 5a. Train Ours (unbiased)

```bash
uv run python train_scripts/train_importance_sampling_sphcap_online_mesh.py --config configs/release/ours.yaml --set experiments_dir=outputs/rough_flower/importance/ours --set distill_ckpt=outputs/rough_flower/teacher/<teacher-run>/appearance/distilled_model_torch_normals.pt
```

### 5b. Train Ours Fast (biased)

```bash
uv run python train_scripts/train_importance_sampling_discrete_online_mesh_color.py --config configs/release/ours_fast.yaml --set experiments_dir=outputs/rough_flower/importance/ours_fast --set distill_ckpt=outputs/rough_flower/teacher/<teacher-run>/appearance/distilled_model_torch_normals.pt
```

Each proposal run stores a resolved `config.yaml` beside its `ckpts/` directory. Keep that layout when moving a proposal checkpoint: the renderer resolves the configuration from the checkpoint's parent run directory.

## Rendering

For **Ours**, pass the flow proposal checkpoint and select the unbiased estimator:

```bash
uv run python vis_scripts/mitsuba_scripts/luminaire_learned_emitter_distill_mesh_integrator.py --emitter_name rough_flower --emitter_path assets/luminaires/rough_flower/unified_emitter.xml --scene_path assets/scenes/horse_room/scene.xml --distilled_ckpt_path outputs/rough_flower/teacher/<teacher-run>/appearance/distilled_model_torch_normals.pt --importance_sampling_ckpt_path outputs/rough_flower/importance/ours/<ours-run>/ckpts/model_epoch0100.pt --importance_sampling_rgb_estimator unbiased --out_dir outputs/rough_flower/render/ours --spp 64 --radiance_scale 10.0 --scale 0.3 0.3 0.3 --translate -1.0 0.5 -0.2 --n_crops_per_batch 4 --batch_spp 4
```

For **Ours Fast**, pass the discrete RGB proposal checkpoint and select the biased estimator:

```bash
uv run python vis_scripts/mitsuba_scripts/luminaire_learned_emitter_distill_mesh_integrator.py --emitter_name rough_flower --emitter_path assets/luminaires/rough_flower/unified_emitter.xml --scene_path assets/scenes/horse_room/scene.xml --distilled_ckpt_path outputs/rough_flower/teacher/<teacher-run>/appearance/distilled_model_torch_normals.pt --importance_sampling_ckpt_path outputs/rough_flower/importance/ours_fast/<ours-fast-run>/ckpts/model_epoch0100.pt --importance_sampling_rgb_estimator biased --out_dir outputs/rough_flower/render/ours_fast --spp 64 --radiance_scale 10.0 --scale 0.3 0.3 0.3 --translate -1.0 0.5 -0.2 --n_crops_per_batch 4 --batch_spp 4
```

`--debug_mode nee-only` is an ablation switch to generate results of Fig. 11.

## Repository layout

```text
assets/         Rough-flower luminaire and horse-room example scene
checkpoints/    Proposal configs for separately downloaded pretrained weights
configs/        Release YAML and tiny-cuda-nn network configurations
datasets/       HDF5 random-batch loader used by appearance distillation
models/         Teacher flow, appearance network, and proposal models
train_scripts/  Photon-map, teacher, appearance, and proposal training
utils/          Sampling, transforms, photon lookup, and dataset generation
vis_scripts/    Mitsuba renderer and scene assembly
```

## News

- 2026-09-14: Repository announced.
- 2026-09-29: Code release with training and rendering scripts.

## License

The PureLight paper and the original source code and documentation in this repository are licensed under the [Creative Commons Attribution 4.0 International License](https://creativecommons.org/licenses/by/4.0/). Third-party assets remain subject to their own license notices; in particular, the bundled horse-room scene is distributed under CC BY 3.0 as documented in `assets/scenes/horse_room/LICENSE.txt`.

## Citation

If our work is useful for your research, please consider citing:

```bibtex
@inproceedings{figueiredo2026purelight,
    title={{PureLight}: Learning Complex Luminaires with Light Tracing},
    author={Pedro Figueiredo and Zixuan Li and Beibei Wang and Miloš Hašan and Nima Khademi Kalantari},
    booktitle={SIGGRAPH Asia 2026 Conference Papers},
    series={SA Conference Papers '26},
    year={2026},
    location={Kuala Lumpur, Malaysia},
    publisher={Association for Computing Machinery},
    doi={10.1145/3829340.3842314},
    isbn={979-8-4007-2842-6},
    url={https://doi.org/10.1145/3829340.3842314},
}
```
