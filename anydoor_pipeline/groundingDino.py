"""Text-prompted object and background-region detection."""
from PIL import Image
from pathlib import Path
import torch


MODEL_ID = "IDEA-Research/grounding-dino-tiny"


class GroundingDino:
    def __init__(self, device="cuda", model_id=MODEL_ID):
        from transformers import AutoConfig, AutoModelForZeroShotObjectDetection, AutoProcessor

        self.device = torch.device(device)
        local = Path(__file__).resolve().parent.parent / ".models" / "grounding-dino-tiny"
        source = str(local) if model_id == MODEL_ID and (local / "model.safetensors").is_file() else model_id
        self.processor = AutoProcessor.from_pretrained(source)
        config = AutoConfig.from_pretrained(source)
        config.disable_custom_kernels = True
        self.model = AutoModelForZeroShotObjectDetection.from_pretrained(source, config=config).to(self.device).eval()

    def detect(self, image: Image.Image, prompt: str, threshold: float = 0.25):
        text = prompt.strip().lower()
        if not text:
            raise ValueError("Detection prompt cannot be empty")
        if not text.endswith("."):
            text += "."
        inputs = self.processor(images=image, text=text, return_tensors="pt").to(self.device)
        with torch.inference_mode():
            outputs = self.model(**inputs)
        result = self.processor.post_process_grounded_object_detection(
            outputs, inputs.input_ids, threshold=threshold, text_threshold=0.25,
            target_sizes=[(image.height, image.width)],
        )[0]
        if not len(result["scores"]):
            raise ValueError(f"Grounding DINO found no {prompt!r} (threshold {threshold}); try another prompt or threshold")
        index = int(result["scores"].argmax())
        box = result["boxes"][index].detach().cpu().tolist()
        return {"box": box, "score": float(result["scores"][index].cpu()),
                "label": result["text_labels"][index] if "text_labels" in result else prompt}
