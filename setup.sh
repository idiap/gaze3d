#!/bin/bash

# Download the head detection & tracking models (OmniHead: YOLO11m + BoT-SORT config)
# from Hugging Face: https://huggingface.co/Idiap/HeadTracking
# They are stored in ./weights/HeadTracking. demo.py also downloads them automatically if missing.
python -c "from head_tracking import download_head_tracking_models as d; print('\n'.join(d()))"

echo "Download complete: weights/HeadTracking"
