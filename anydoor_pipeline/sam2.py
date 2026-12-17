"""Segment an image using SAM 2.1 and a bounding-box prompt."""
import numpy as np
from pathlib import Path
import torch


MODEL_ID = "facebook/sam2.1-hiera-tiny"


def segment_box(image, box, device="cuda", model_id=MODEL_ID):
    from transformers import Sam2Model, Sam2Processor

    local = Path(__file__).resolve().parent.parent / ".models" / "sam2.1-hiera-tiny"
    source = str(local) if model_id == MODEL_ID and (local / "model.safetensors").is_file() else model_id
    processor = Sam2Processor.from_pretrained(source)
    model = Sam2Model.from_pretrained(source).to(device).eval()
    inputs = processor(images=image, input_boxes=[[list(map(float, box))]], return_tensors="pt").to(device)
    with torch.inference_mode():
        outputs = model(**inputs, multimask_output=False)
    masks = processor.post_process_masks(outputs.pred_masks.cpu(), inputs["original_sizes"].cpu())
    mask = masks[0][0, 0].numpy().astype(np.uint8)
    del model, outputs, inputs
    if not mask.any():
        raise ValueError("SAM 2 produced an empty reference mask")
    return mask
