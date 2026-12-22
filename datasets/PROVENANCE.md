# Dataset provenance

## Training dataset: COCO 2017 validation split (subset)
- Source: `http://images.cocodataset.org/zips/val2017.zip` (5 000 images, 640 px) and
  `http://images.cocodataset.org/annotations/annotations_trainval2017.zip` (captions).
- Captions: **CC BY 4.0** (COCO annotations). Images: Flickr photos under the CC licences
  recorded per image in the COCO metadata (mixed CC BY / CC BY-NC / CC BY-ND …).
- Preprocessing: centre-free LANCZOS resize to 64×64 RGB → `datasets/coco/coco_val2017_64.npy`;
  captions → `coco_val2017_captions.json`. Manifest with counts and SHA-256 written by
  `ImageTextDataset.manifest()` to `experiments/ae/dataset_manifest.json`.
- Redistribution: **images and derived arrays are not committed** to the repository; the
  ingestion script `scripts/prepare_coco.py` downloads them locally.
- Licensing caveat: a model trained on COCO inherits dataset-specific restrictions for
  commercial use; review the per-image licences before any redistribution of weights.

## Reconstruction test target
- `research/testdata/nasa_portrait_jessica_meir.jpg` — NASA image `jsc2025e078605_alt`
  ("Official portrait of NASA astronaut Jessica Meir wearing a spacesuit",
  https://images.nasa.gov/details/jsc2025e078605_alt). NASA imagery is generally not subject to
  copyright (public domain). Used only as a reconstruction target (Mode A validation).

## Reference repository (concept only, no code)
- `sirioberati/gradient-descent-for-a-face`, commit `ccabd0b863f5bec6edac05ef5138ea285cc0c90f`.
  **No licence file / `license: null`** → all rights reserved; no source code was copied,
  adapted or redistributed. Techniques were re-implemented clean-room.
