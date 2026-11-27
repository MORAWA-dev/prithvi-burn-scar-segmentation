# Prithvi-EO-2.0 burn-scar segmentation benchmark

Independent portfolio project by Ibrahim Kabore, November 2026. Comparing scratch U-Net with a frozen and partially fine-tuned Prithvi-EO-2.0 300M encoder, with identical spatial holdouts.

| Model | Trainable parameters | Selected epoch | Test burn IoU | Test F1 | Mean IoU |
|---|---:|---:|---:|---:|---:|
| U-Net ResNet-34 (scratch) | 24,445,777 | 4 | 0.7550 | 0.8604 | 0.8590 |
| Frozen Prithvi | 952,225 | 5 | 0.8144 | 0.8977 | 0.8931 |
| Partial Prithvi | 51,337,121 | 2 | 0.8221 | 0.9024 | 0.8977 |

Paired block bootstrap, 70 held-out blocks, 1,000 replicates: frozen minus U-Net IoU +0.0594 [0.0279, 0.1077]; partial minus U-Net +0.0670 [0.0368, 0.1124]; partial minus frozen +0.0077 [0.0024, 0.0144]. Conditional percentile intervals, not independent model-seed uncertainty.

![Comparison](figures/04_segmentation_comparison.png)

## Method

HLS Burn Scars (804 six-band 512×512 chips, 30 m, 2018–2021, contiguous USA). A 100 km projected block split with 10 km footprint buffers retained 485 train, 118 validation, 163 test and excluded 38. The test includes 42,092,997 valid pixels. Each chip is tiled into four nonoverlapping 256×256 tiles. Physical reflectance is standardized with the original Prithvi statistics converted to reflectance units. Invalid pixels are excluded from weighted BCE plus Dice. All arms trained six epochs on an NVIDIA L4 with batch size four and BF16. Selection uses validation foreground IoU; threshold fixed at 0.5. Partial arm unfreezes the final four transformer blocks, with lower encoder learning rate.

## Reproduce

Run notebook 01 in Colab CPU, notebook 02 on a BF16-capable GPU (L4 worked), and then upload evaluate.py to Colab and execute `%run -i /content/evaluate.py` in the same runtime after training. The paths assume MyDrive/Prithvi_Burn_Scar_Segmentation. The evaluation script uses the classes and checkpoint paths defined in notebook 02. The training and test metrics are from the executed run; the final evaluation script reconstructs the cells executed interactively. Checkpoints and original data are retained privately, not redistributed here.

Sources: [HLS Burn Scars dataset](https://huggingface.co/datasets/ibm-nasa-geospatial/hls_burn_scars), DOI 10.57967/hf/0956; [Prithvi-EO-2.0-300M](https://huggingface.co/ibm-nasa-geospatial/Prithvi-EO-2.0-300M), original pretrained backbone; [TerraTorch](https://github.com/torchgeo/terratorch). Dataset attribution: Christopher Phillips, Sujit Roy, Kumar Ankur and Rahul Ramachandran (2023), CC BY 4.0 per dataset card.

## Limitations

This is a geographically buffered benchmark within one curated dataset, not operational fire detection or worldwide transfer. Spatially separated supervised splits do not prove absence of overlap with the foundation model's pretraining imagery. Different architectures and learning rates mean the comparison does not isolate pretraining alone. One training seed, no independent year holdout. Partial fine-tuning peaked at epoch 2; the frozen encoder offers nearly equivalent performance with substantially fewer trainable parameters. The third fixed visual example illustrates a missed burn scar in all three models.
