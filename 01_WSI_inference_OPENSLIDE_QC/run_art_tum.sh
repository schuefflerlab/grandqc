#!/bin/bash
# setting
SLIDE_FOLDER="$HOME/repos/grandqc/in/"
OUTPUT_DIR="$HOME/repos/grandqc/out/"
QC_MPP_MODEL=1.5
CREATE_GEOJSON="Y"

python "$HOME/repos/grandqc/01_WSI_inference_OPENSLIDE_QC/wsi_tis_detect.py" --model_dir "$HOME/repos/grandqc/01_WSI_inference_OPENSLIDE_QC/models/td/" --slide_file "$HOME/repos/grandqc/in/SLIDE.svs" --output_dir "$HOME/repos/grandqc/out/"
python "$HOME/repos/grandqc/01_WSI_inference_OPENSLIDE_QC/main.py" --model_dir "$HOME/repos/grandqc/01_WSI_inference_OPENSLIDE_QC/models/qc/" --slide_file "$HOME/repos/grandqc/in/SLIDE.svs" --output_dir "$HOME/repos/grandqc/out/" --ol_factor 20 --model "GrandQC_MPP15.pth" --mpp_model 1.5 --tissue_dir "$HOME/repos/grandqc/out/" --create_geojson "N"


echo "All processes completed!"
