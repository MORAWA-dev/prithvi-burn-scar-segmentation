# How much does fine-tuning Prithvi improve burned-area mapping?

I tested whether a pretrained Earth observation encoder offers advantages over a conventional segmentation network using HLS satellite imagery and reference burn masks. I created a 100 km block holdout with 10 km footprint buffers to avoid overlapping supervised training and test scenes. The final test comprised 163 chips across 70 blocks.

The scratch U-Net achieved 75.50% burn IoU. A frozen Prithvi-EO-2.0 300M encoder with a trainable decoder achieved 81.44%, and partially fine-tuning four transformer blocks reached 82.21%. A paired geographic bootstrap estimated gains of 5.94 and 6.70 percentage points relative to U-Net. The improvement from partial fine-tuning over frozen features was smaller, 0.77 points, with a conditional percentile interval of 0.24 to 1.44 points.

The frozen configuration trained under a million parameters, while the partial configuration trained over 51 million. Partial fine-tuning reached its best validation IoU at epoch 2 and subsequently declined. The results make the frozen encoder an attractive parameter-efficiency baseline.

The gains apply to this curated geographic holdout, not a new continent or independent year. A fixed illustrative example shows that all three models can miss a reference scar. The experiment highlights the importance of spatial evaluation, transparent comparison and retaining failure cases.
