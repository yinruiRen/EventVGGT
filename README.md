<h1 align="center">[ECCV 2026] EventVGGT: Exploring Cross-Modal Distillation for Consistent Event-based Depth Estimation</h1>

<div align="center">
  <a href="https://arxiv.org/pdf/2603.09385"><img src="https://img.shields.io/static/v1?label=Paper&message=arXiv&color=red&logo=arxiv"></a> &ensp;
</div>

<div align="center">
  <img src="assets/teaser.png" width="900px" alt="Teaser Image">
</div>

## Overview
We presented EventVGGT, a novel framework for temporally consistent, annotation-free event-based depth estimation. By explicitly modeling asynchronous event streams as continuous video sequences, our approach enables the distillation of robust spatio-temporal and multi-view geometric priors from the image-based VGGT to event domain.

## Quick Start
First, clone this repository to your local machine, and install the dependencies

```bash
git clone git@github.com:yinruiRen/EventVGGT.git
cd EventVGGT
conda create -n EventVGGT python=3.10
pip install -r requirements.txt
```

You can now run inference with the model.

Before running inference, download the EventVGGT weights (`checkpoint.pt`) from [Hugging Face](https://huggingface.co/yinruiRen/EventVGGT/tree/main). These weights were trained exclusively on the EventScape dataset.
```bash
python infer.py
```

To demonstrate the depth-to-point-cloud back-projection described in our paper, we provide sample data and the corresponding code:

```text
assets/sample/
├── eventscape_event/  # Event image
├── eventscape_rgb/    # RGB image
├── predict_depth/     # Depth maps predicted by EventVGGT
└── semantic/          # Semantic labels used to filter out sky regions
```

Run the following command with the `checkpoint_pose.pt` weights from [Hugging Face](https://huggingface.co/yinruiRen/EventVGGT/tree/main) to convert the depth map into a point cloud:

```bash
python depth2pointcloud.py --checkpoint /path/to/checkpoint_pose.pt
```

**Note:** `checkpoint_pose.pt` was trained by extending EventVGGT with the camera loss and point loss from [VGGT](https://github.com/facebookresearch/vggt). Because this checkpoint is additionally optimized for camera and point-cloud related tasks, its depth estimation performance may be worse during inference.

## TODO

- ✅ Release `infer.py`.
- ✅ Release the weights trained on the EventScape dataset.
- ⭕ Release the training code and evaluation code.

## Acknowledgements
Thanks to [VGGT](https://github.com/facebookresearch/vggt/tree/main), our work, EventVGGT, is built upon this foundation.

## Citation
```bash
@article{ren2026eventvggt,
  title={EventVGGT: Exploring Cross-Modal Distillation for Consistent Event-based Depth Estimation},
  author={Ren, Yinrui and Zhu, Jinjing and Chen, Kanghao and Li, Zhuoxiao and Ou, Jing and Cao, Zidong and Hua, Tongyan and Shi, Peilun and Fu, Yingchun and Zhao, Wufan and others},
  journal={arXiv preprint arXiv:2603.09385},
  year={2026}
}
```
