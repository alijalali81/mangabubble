import torch

class GroundingDINOWrapper:
    def __init__(self, model, processor, device=None):
        """
        model: a loaded Grounding-DINO model
        processor: the Hugging Face processor
        device: "cuda" or "cpu"
        """
        
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"

        self.device = device
        self.model = model.to(device)
        self.processor = processor

    def prepare_inputs(self, batch):
        """
        Convert your dataset batch into the exact structure
        Grounding-DINO expects.
        """

        images = [img.to(self.device) for img in batch["images"]]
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