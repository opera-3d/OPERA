# Changelog

## Initial release — 1 December 2026

Scope: pretrained checkpoints and inference code.

- Alignment (GPAM) checkpoints as assets of the GitHub release `v1.0.0`: four files for TRELLIS.2 (structure module, VGGT-object
  PCA, DINOv3 feature module, RGB module) and three for Era3D (depth, Caption–T5, DINOv3).
- Inference code for TRELLIS.2 (`flow/`): baseline, structure guidance, material guidance and both combined, from one input
  image to a textured GLB.
- Reference inference code for Era3D (`diffusion/`): baseline and five guided configurations, from one input image to six
  colour and normal views.
- Download, verification and load-check scripts; documentation of requirements, third-party models and what was tested.

- Licensing: MIT for OPERA source code and documentation; CC BY-NC 4.0 for the seven released OPERA checkpoint/PCA assets.

Further updates will follow.
