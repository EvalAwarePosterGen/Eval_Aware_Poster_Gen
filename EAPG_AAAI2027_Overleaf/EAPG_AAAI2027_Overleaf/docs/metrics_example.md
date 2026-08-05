we
perform the following:
– Vis Alignment. We apply the same blurring operation to both the input sample videos and the
generated videos, and compute their Structural Similarity Index Measure (SSIM) (Wang et al.,
2004). We then average the scores over all the samples within the dataset. We call this metric Blur
SSIM. Higher values mean better alignment.
– Edge Alignment. We apply the same Canny edge extraction to both the input sample videos
and the generated videos, and compute a classification F1 score (van Rijsbergen, 1979) on the
black-and-white pixel classification. We then average the F1 scores over the dataset. We call this
metric Edge F1. Higher values mean better alignment.
– Depth Alignment. We compute the scale-invariant Root Mean Squared Error (si-RMSE) (Eigen
et al., 2014) between the depth maps extracted from both the input sample videos and the generated
videos using DepthAnythingV2 (Yang et al., 2024). We call this metric Depth si-RMSE. Lower values
mean better alignment.
– Segmentation Alignment. We compute the mean Intersection over Union (mIoU) between the
segmentation masks generated using our GroundingDINO+SAM2 annotation pipeline (Ravi et al.,
2024). Since GroundingDINO is an open-set object detection model, it might detect the same object
multiple times, resulting in repeated instance segmentations. To address this, we aggregate all
segmentation masks associated with the same phrase in the captions into a single segmentation
mask, ensuring comparisons are made at the object level across the video. Next, we establish
correspondences between the ground truth and generated segmentation masks using an matching
algorithm based on the IoU distance function. Masks with an IoU below 0.1 are discarded to
eliminate spurious matches, and the final mIoU score is computed as the mean IoU over all valid
correspondences. We call this metric Mask mIoU. Higher values mean better alignment.
• Diversity. For a given condition input, we expect Cosmos-Transfer1 can generate different videos based
on different text prompts. To evaluate diversity, we design the following metric based on LPIPS (Zhang
et al., 2018). For each condition input, we generate �� videos from �� different text prompts. We compute
the LPIPS scores for the ��(�� − 1)/2 pairs of the �� videos. We average the LPIPS scores over all these
pairs to get the averaged perceptual similarity. We then average over all samples in the dataset. We call
this metric Diversity-LPIPS. Higher values mean better diversity.
• Overall Generation Quality. We report the DOVER-technical score (Wu et al., 2023), which serves as a
perceptual metric for assessing the general aesthetic quality of the generated videos. A higher DOVER
score indicates better visual quality. We average the DOVER scores across all videos within the dataset.
We call this metric Quality Score.