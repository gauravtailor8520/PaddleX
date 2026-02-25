from paddlex import create_pipeline, load_pipeline_config
import os

# -------------------------------------------------------------------------
# 1. Pipeline Initialization with Custom Models
# -------------------------------------------------------------------------

# By default, create_pipeline(pipeline="PaddleOCR-VL") uses the default configuration.
# To use specific models or custom weights, you should load the config first.

pipeline_name = "PaddleOCR-VL"
config = load_pipeline_config(pipeline_name)

# --- Modifying Layout Detection Model ---
# You can change the model_dir to point to your local model weights.
# Note: model_name must be one of "PP-DocLayoutV2" or "PP-DocLayoutV3" due to pipeline restrictions.
# config["SubModules"]["LayoutDetection"]["model_dir"] = "/path/to/your/custom/layout_model_dir"

# --- Modifying VL Recognition Model ---
# You can change the model_name to another supported model (e.g., "PaddleOCR-VL-1.5-0.9B")
# or point to a local model directory.
# config["SubModules"]["VLRecognition"]["model_name"] = "PaddleOCR-VL-1.5-0.9B"
# config["SubModules"]["VLRecognition"]["model_dir"] = "/path/to/your/custom/vl_model_dir"

# Create the pipeline with the customized configuration
pipeline = create_pipeline(config=config)

# -------------------------------------------------------------------------
# 2. Running Prediction with Runtime Parameters
# -------------------------------------------------------------------------

# Path to the input image
input_image_path = "/content/8-Table1-1.png"

# Check if image exists (optional check)
if not os.path.exists(input_image_path):
    print(f"Warning: {input_image_path} not found. Please provide a valid image path.")
    # For demonstration purposes, we'll stop here if no image is found.
    # exit()

# Perform prediction with various parameters
# The predict() method accepts many arguments to control the behavior of the models.

output = pipeline.predict(
    input_image_path,

    # --- Layout Detection Parameters ---
    # layout_threshold: Confidence threshold for layout detection (float or dict).
    # You can pass a single float or a dictionary mapping class IDs to thresholds.
    layout_threshold=0.6,

    # layout_nms: Whether to use Non-Maximum Suppression (bool).
    layout_nms=True,

    # layout_unclip_ratio: Unclip ratio for expanding bounding boxes (float or list of floats).
    layout_unclip_ratio=[1.2, 1.2],

    # layout_merge_bboxes_mode: Mode for merging overlapping bounding boxes (dict).
    # Example: {0: "union", 1: "large"}

    # use_doc_orientation_classify: Whether to use document orientation classification (bool).
    use_doc_orientation_classify=True,

    # use_doc_unwarping: Whether to use document unwarping (bool).
    use_doc_unwarping=True,

    # --- VL Recognition Parameters (for OCR/Table/Formula) ---
    # min_pixels / max_pixels: Resolution limits for the VL model preprocessing.
    min_pixels=128 * 28 * 28,  # Default: 112896
    max_pixels=16384 * 28 * 28, # Default: 1003520

    # Sampling parameters for text generation
    top_p=0.9,
    temperature=0.1,
    repetition_penalty=1.05,
    max_new_tokens=2048,

    # --- Pipeline Logic Parameters ---
    # prompt_label: Label for the prompt if layout detection is disabled (str).
    # Options: 'ocr', 'formula', 'table', 'chart'
    # prompt_label='ocr',

    # use_chart_recognition: Whether to perform chart recognition (bool).
    use_chart_recognition=True,

    # use_seal_recognition: Whether to perform seal recognition (bool).
    use_seal_recognition=True,

    # use_ocr_for_image_block: Whether to run OCR on image blocks (bool).
    use_ocr_for_image_block=False,

    # merge_layout_blocks: Whether to merge adjacent layout blocks (bool).
    merge_layout_blocks=True
)

# -------------------------------------------------------------------------
# 3. Saving Results
# -------------------------------------------------------------------------

save_dir = "./output_markdown"
for res in output:
    res.save_to_markdown(save_dir)
    print(f"Result saved to {save_dir}")
