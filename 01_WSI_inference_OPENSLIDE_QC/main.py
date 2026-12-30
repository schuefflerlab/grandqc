"""
Comments to version:
- Uses tissue maps from tissue detector. Therefore, slides should be processed by tissue detector firstly.
- Consider adding color schema if you use the tool for a new entity
"""
from wsi_colors import colors_QC7 as colors
import torch
import argparse
from openslide import open_slide
from PIL import Image
import os
import sys
import json
from wsi_slide_info import slide_info
from wsi_process import slide_process_single, mask_to_geojson
from wsi_maps import make_overlay
import numpy as np
import timeit
import cv2
from datetime import datetime
Image.MAX_IMAGE_PIXELS = 1000000000


# DEVICE
DEVICE = 'cuda'
'''
'cuda:0' - NVIDIA GPU card
'mps'    - APPLE Silicon
'''

# Input parameter
parser = argparse.ArgumentParser()
parser.add_argument('--slide_file', dest='slide_file', default='', help='path to WSI', type=str)
parser.add_argument('--slide_folder', dest='slide_folder', default='', help='path to WSI folder, ignored if slide_file is given', type=str)
parser.add_argument('--output_dir', dest='output_dir', help='path to output folder', type=str)
parser.add_argument('--create_geojson', dest='create_geojson', help='create geojson for QC or not', default="Y", type=str)
parser.add_argument('--start', dest='start', default=0,  help='start num of WSIs', type=int)
parser.add_argument('--end', dest='end', default=-1, help='end num of WSIs', type=int)
parser.add_argument('--ol_factor', dest='ol_factor', default=10,
                    help='reduction factor of the overlay compared to dimensions of original WSI', type=int)
parser.add_argument('--model', dest='model', default=None,
                    help='The model name (default: chosen by mpp_model; for 5x: "GrandQC_MPP2.pth", for 7x: "GrandQC_MPP15.pth", for 10x: "GrandQC_MPP1.pth")', type=str)
parser.add_argument('--mpp_model', dest='mpp_model', default=1.5,
                    help='MPP for the model (for 5x: 2, for 7x: 1.5 (default), for 10x: 1)', type=float)
parser.add_argument('--tissue_dir', dest='tissue_dir', help='path to output folder of tissue detector (default: same as output_dir)', type=str)
parser.add_argument('--model_dir', dest='model_dir', default="./models/qc/", help='path to models "quality control"', type=str)

args = parser.parse_args()

# Choose the model that matches mpp_model, unless a model is given explicitly
MODEL_NAMES = {1.0: 'GrandQC_MPP1.pth', 1.5: 'GrandQC_MPP15.pth', 2.0: 'GrandQC_MPP2.pth'}
if args.model is None:
    if args.mpp_model not in MODEL_NAMES:
        parser.error('--mpp_model must be 1.0, 1.5 or 2.0 if --model is not given')
    args.model = MODEL_NAMES[args.mpp_model]

start = args.start
end = args.end
create_geojson = args.create_geojson
SLIDE_FILE = args.slide_file
SLIDE_DIR = args.slide_folder
OUTPUT_DIR = args.output_dir
OVERLAY_FACTOR = args.ol_factor
MODEL_QC_NAME = args.model
MPP_MODEL = args.mpp_model
TISSUE_DIR = args.tissue_dir or OUTPUT_DIR
MODEL_QC_DIR = args.model_dir
M_P_S_MODEL = 512
ENCODER_MODEL = 'timm-efficientnet-b0'
ENCODER_MODEL_WEIGHTS = 'imagenet'

# CLASSES
BACK_CLASS = 7

if end == -1 and SLIDE_DIR != '':
    end = len(os.listdir(SLIDE_DIR))

if SLIDE_FILE != '':
    case_name = os.path.basename(SLIDE_FILE)
    REPORT_FILE_NAME = f'{case_name}_AIResult_GrandQC_STATS'     # File name, ".txt" will be added in the end
else :
    case_name = os.path.basename(OUTPUT_DIR)
    REPORT_FILE_NAME = f'{case_name}_AIResult_GrandQC_STATS_' + str(start) + '_' + str(end)     # File name, ".txt" will be added in the end

if create_geojson == "Y":
    geojson_root = os.path.join(OUTPUT_DIR, "geojson_qc")
    os.makedirs(geojson_root, exist_ok=True)

REPORT_OUTPUT_DIR = OUTPUT_DIR # where to save the text report


# =============================================================================
# LOAD MODELS
# =============================================================================
model_prim = torch.load(MODEL_QC_DIR + MODEL_QC_NAME, map_location=DEVICE, weights_only=False)

# ====================================================================
# PREPARE REPORT FILE, OUTPUT FOLDERS
# =============================================================================

# Prepare report file header
path_result = os.path.join(REPORT_OUTPUT_DIR, REPORT_FILE_NAME + ".txt")
output_header = "slide_name" + "\t" + "obj_power" + "\t" + "mpp" + "\t"
output_header = output_header + "patch_n_h_l0" + "\t" + "patch_n_w_l0" + "\t"
output_header = output_header + "patch_overall" + "\t"
output_header = output_header + "height" + "\t" + "width" + "\t"
output_header = output_header + "time"
output_header = output_header + "tissue" + "\t" + "clean" + "\t" + "fold" + "\t" + "foreign" + "\t" + "pen" + "\t" + "air" + "\t" + "blur"
output_header = output_header + "\n"
#results = open(path_result, "a+")
#results.write(output_header)
#results.close()

maps_dir = os.path.join(OUTPUT_DIR, 'maps_qc')
overlay_dir = os.path.join(OUTPUT_DIR, 'overlays_qc')
mask_dir = os.path.join(OUTPUT_DIR, 'mask_qc')

try:
    os.mkdir(maps_dir)
    os.mkdir(overlay_dir)
    os.mkdir(mask_dir)
except Exception as e:
    print('The target folders are already there ..')

# ====================================================================
# MAIN SCRIPT
# =============================================================================

# Read in slide names
if SLIDE_FILE != '':
    SLIDE_DIR = os.path.dirname(SLIDE_FILE)
    slide_names = [os.path.basename(SLIDE_FILE)]
    start = 0
    end = 1
else :
    slide_names = sorted(os.listdir(SLIDE_DIR))

# Start analysis loop
for slide_name in slide_names[start:end]:
    try:
        # Register start time
        start = timeit.default_timer()

        print("")
        print("GrandQC Artefact Detection:", slide_name)

        # Open slide
        path_slide = os.path.join(SLIDE_DIR, slide_name)
        slide = open_slide(path_slide)

        # GET SLIDE INFO
        p_s, patch_n_w_l0, patch_n_h_l0, mpp, w_l0, h_l0, obj_power = slide_info(slide, M_P_S_MODEL, MPP_MODEL)

        # LOAD TISSUE DETECTION MAP
        tis_det_map = Image.open(os.path.join(TISSUE_DIR, 'tis_det_mask', slide_name + '_AIResult_GrandQC_TDMASK.png'))
        '''
        Tissue detection map is generated on MPP = 10
        This map is used for on-fly control of the necessity of model inference.
        Two variants: reduced version with perfect correlation or full version scaled to working MPP of the tumor detection model
        Classes: 0 - tissue, 1 - background
        '''

        tis_det_map_mpp = np.array(tis_det_map.convert('L').resize((int(w_l0 * mpp / MPP_MODEL), int(h_l0 * mpp / MPP_MODEL)), Image.Resampling.LANCZOS))
        map, full_mask, map_conv = slide_process_single(model_prim, tis_det_map_mpp, slide, patch_n_w_l0, patch_n_h_l0, p_s,
                                              M_P_S_MODEL, colors, ENCODER_MODEL,
                                              ENCODER_MODEL_WEIGHTS, DEVICE, BACK_CLASS, MPP_MODEL, mpp, w_l0, h_l0, slide_name, OVERLAY_FACTOR)

        # Timer stop
        stop = timeit.default_timer()

        map_path = os.path.join(maps_dir, slide_name + "_AIResult_GrandQC_QCMAP.png")
        map_conv.save(map_path)

        mask_path = os.path.join(mask_dir, slide_name + "_AIResult_GrandQC_QCMASK.png")
        cv2.imwrite(mask_path, full_mask)
        if create_geojson == "Y":
            geojson_path = os.path.join(geojson_root, slide_name + '.geojson')
            factor = MPP_MODEL / mpp
            mask_to_geojson(mask_path, geojson_path, factor)

        # =============================================================================
        # Calculate artifact statistics
        # =============================================================================
        art_px_0 = np.count_nonzero(full_mask == 0) # paddings (no slide)
        art_px_1 = np.count_nonzero(full_mask == 1) # clean
        art_px_2 = np.count_nonzero(full_mask == 2) # folds
        art_px_3 = np.count_nonzero(full_mask == 3) # foreign
        art_px_4 = np.count_nonzero(full_mask == 4) # pen
        art_px_5 = np.count_nonzero(full_mask == 5) # air
        art_px_6 = np.count_nonzero(full_mask == 6) # blur
        art_px_7 = np.count_nonzero(full_mask == 7) # background
        px_tissue = art_px_1 + art_px_2 + art_px_3 + art_px_4 + art_px_5 + art_px_6
        px_scanarea = px_tissue + art_px_7
        
        # Fractions are None (null in JSON) if undefined, e.g. artifact fractions on slides without tissue
        def fraction(px, px_total):
            return round(px / px_total, 4) if px_total > 0 else None

        output_json = {}
        output_json['call'] = sys.argv
        output_json['model'] = {}
        output_json['model']['name'] = 'GrandQC'
        output_json['model']['url'] = 'https://github.com/cpath-ukk/grandqc'
        output_json['model']['version'] = '1'
        output_json['model']['commit'] = 'fab13bf'
        output_json['date'] = datetime.now().isoformat()
        output_json['result'] = {}
        output_json['result']['patch_n_h_l0'] = patch_n_h_l0
        output_json['result']['patch_n_w_l0'] = patch_n_w_l0
        output_json['result']['patch_overall'] = patch_n_h_l0 * patch_n_w_l0
        output_json['result']['height'] = patch_n_h_l0 * p_s
        output_json['result']['width'] = patch_n_w_l0 * p_s
        output_json['result']['time'] = round((stop - start) / 60, 1)
        output_json['result']['tissue'] = fraction(px_tissue, px_scanarea)
        output_json['result']['clean'] = fraction(art_px_1, px_tissue)
        output_json['result']['fold'] = fraction(art_px_2, px_tissue)
        output_json['result']['foreign'] = fraction(art_px_3, px_tissue)
        output_json['result']['pen'] = fraction(art_px_4, px_tissue)
        output_json['result']['air'] = fraction(art_px_5, px_tissue)
        output_json['result']['blur'] = fraction(art_px_6, px_tissue)

        del full_mask

        # =============================================================================
        # 8. MAKE AND SAVE OVERLAY for C8: HEATMAP ON REDUCED AND CROPPED SLIDE CLON
        # =============================================================================
        overlay = make_overlay(slide, map, p_s, patch_n_w_l0, patch_n_h_l0, OVERLAY_FACTOR)

        del map

        # Save overlaid image
        overlay_im = Image.fromarray(overlay)
        overlay_im_name = os.path.join(overlay_dir, slide_name + "_AIResult_GrandQC_QCOVERLAY.jpg")
        overlay_im.save(overlay_im_name)

        output_json['result']['map'] = os.path.basename(map_path)
        #output_json['result']['mask'] = os.path.basename(mask_path)
        output_json['result']['overlay'] = os.path.basename(overlay_im_name)
        output_json['result']['tissuemask'] = slide_name + "_AIResult_GrandQC_TISSUEMASK.png" # keep in sync with wsi_tis_detect.py:161

        del overlay

        # Write down per slide result
        # Basic data about slide (size, pixel size, objective power, height, width)
        output_temp = slide_name + "\t" + str(obj_power) + "\t" + str(mpp) + "\t"
        output_temp = output_temp + str(patch_n_h_l0) + "\t" + str(patch_n_w_l0) + "\t"
        output_temp = output_temp + str(patch_n_h_l0 * patch_n_w_l0) + "\t"
        output_temp = output_temp + str(patch_n_h_l0 * p_s) + "\t" + str(patch_n_w_l0 * p_s) + "\t"

        output_temp = output_temp + str(round((stop - start) / 60, 1))

        output_temp = output_temp + "\n"

        #results = open(path_result, "a+")
        #results.write(output_temp)
        #results.close()

        output_json['slide'] = {}
        output_json['slide']['file_path'] = path_slide
        output_json['slide']['barcode'] = os.path.splitext(slide_name)[0].split('_')[0]
        output_json['slide']['obj_power'] = obj_power
        output_json['slide']['mpp'] = mpp

        path_result_json = os.path.join(REPORT_OUTPUT_DIR, f'{slide_name}' + "_AIResult_GrandQC.json")
        with open(path_result_json, 'w') as f:
            json.dump(output_json, f)
        
        print("GrandQC Artefact Detection:", slide_name, " ... done.\n")
    except Exception as e:
        print(f"GrandQC Artefact Detection: There was some problem with the slide. The error is: {e}")
