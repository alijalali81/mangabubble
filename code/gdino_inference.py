import torch
import numpy as np
from PIL import ImageDraw, ImageFont


def postprocess(outputs, processor, orig_size, box_threshold=0.05):
    """
    outputs: model output dict for ONE image
    orig_size: (H, W) of original image
    """

    # HF processor handles box decoding
    target_sizes = torch.tensor([orig_size])
    results = processor.post_process_grounded_object_detection(
        outputs,
        threshold=box_threshold,
        target_sizes=target_sizes
    )[0]

    # results contains:
    # - "scores": [N]
    # - "labels": [N]
    # - "boxes": [N, 4] in xyxy pixel coords

    return results

# def postprocess(outputs, processor, orig_size, box_threshold=0.3):
#     """
#     outputs: model output dict for ONE image
#     orig_size: (H, W) of original image
#     """
#     target_sizes = torch.tensor([orig_size])

#     processor.post_process_object_detection
#     results = processor.post_process_grounding_dino(
#         outputs,
#         target_sizes=target_sizes
#     )[0]

#     # Filter by score
#     keep = results["scores"] > box_threshold

#     return {
#         "scores": results["scores"][keep],
#         "labels": results["labels"][keep],
#         "boxes": results["boxes"][keep]
#     }



def draw_predictions(image, results):
    draw = ImageDraw.Draw(image)

    for score, box in zip(results["scores"], results["boxes"]):
        x1, y1, x2, y2 = box.tolist()
        draw.rectangle([x1, y1, x2, y2], outline="red", width=3)
        draw.text((x1, y1), f"{score:.2f}", fill="red")

    return image


def run_inference(gdino, processor, image, prompt, box_threshold=0.3):
    """
    image: PIL image
    prompt: string
    """
    orig_w, orig_h = image.size

    # 1. Processor
    inputs = processor(
        images=image,
        text=prompt,
        return_tensors="pt"
    ).to(gdino.device)

    # 2. Model
    outputs = gdino.model(**inputs)

    # 3. Post-process
    results = postprocess(
        outputs,
        processor,
        orig_size=(orig_h, orig_w),
        box_threshold=box_threshold
    )

    # 4. Draw
    vis = draw_predictions(image.copy(), results)

    return vis, results


# def run_inference(gdino, processor, image, prompt, box_threshold=0.3):
#     orig_w, orig_h = image.size

#     inputs = processor(
#         images=image,
#         text=prompt,
#         return_tensors="pt"
#     ).to(gdino.device)

#     outputs = gdino.model(**inputs)

#     results = processor.post_process_grounding_dino(
#         outputs,
#         target_sizes=torch.tensor([(orig_h, orig_w)])
#     )[0]

#     keep = results["scores"] > box_threshold

#     results = {
#         "scores": results["scores"][keep],
#         "labels": results["labels"][keep],
#         "boxes": results["boxes"][keep]
#     }

#     vis = draw_predictions(image.copy(), results)
#     return vis, results
