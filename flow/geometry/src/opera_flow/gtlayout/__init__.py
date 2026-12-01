"""GT-layout-supervised guidance of the frozen TRELLIS.2 sparse-structure flow (docs/SEVEN_GUIDANCE_SOLUTIONS.md).

Modules
  sampler_diff   differentiable re-implementation of the stock SS sampler (zero-equivalent to upstream at zero module)
  losses         class-balanced BCE + soft Dice layout loss at the stock 32^3 max-pool and at 64^3; camera-frame GT
  tokens         shared condition interface (P-3D / P-2D / c-2D token sets -> pooled tokens -> cross-attention)
  c1_adapter     post-CFG residual CFM velocity adapter (candidate C1)
  c4_head        bounded state action head trained through the real remaining rollout (candidate C4)
  data           pair dataset over the GPAM data v2 and MoGe-2 extraction directories
  manifest_pilot hash-fixed pilot subset (150 TRAIN) and the VAL-40 / VAL-60 split with sha256

Every module here is trainable ONLY in the small heads; the generator, encoder, decoder and teachers stay frozen and
GT is used only for training and evaluation.
"""
