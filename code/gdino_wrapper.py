import torch

from gdino_utils import resolve_device


class GroundingDINOWrapper:
    def __init__(self, model, processor, device=None):
        """
        model: a loaded Grounding-DINO model
        processor: the Hugging Face processor
        device: "cuda", "mps" or "cpu" (auto-detected when None)
        """
        device = resolve_device(device)

        self.device = device
        self.model = model.to(device)
        self.processor = processor

    def prepare_inputs(self, batch):
        """
        Convert your dataset batch into a device-ready structure.

        PIL images are left as-is because the processor handles them; tensors
        are moved to the configured device.
        """

        images = [
            img.to(self.device) if torch.is_tensor(img) else img
            for img in batch["images"]
        ]
        captions = batch["prompts"]
        boxes = [b.to(self.device) for b in batch["boxes"]]

        return {
            "images": images,
            "captions": captions,
            "boxes": boxes,
            "page_indices": batch["page_indices"]
        }

    def forward(self, batch):
        """
        Run a forward pass through Grounding-DINO.
        """
        # images = batch["images"]
        # captions = batch["prompts"]

        # HF processor handles batching + resizing internally
        # inputs = self.processor(
        #     images=images,
        #     text=captions,
        #     return_tensors="pt"
        # ).to(self.device)

        images = batch["images"]      # list of PIL images
        prompts = batch["prompts"]    # list of strings

        outputs = []

        for img, text in zip(images, prompts):
            inputs = self.processor(
                images=img,           # single PIL image
                text=text,            # single caption
                return_tensors="pt"
            ).to(self.device)

            out = self.model(**inputs)
            outputs.append(out)
            
        return outputs