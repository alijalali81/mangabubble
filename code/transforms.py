# transforms.py

import random
import torch
import torchvision.transforms as T
import torchvision.transforms.functional as F


# class DetectionTransforms:
#     """
#     Applies image transforms and keeps bounding boxes + polygons aligned.
#     """

#     def __init__(self, resize=(800, 800), augment=True):
#         self.resize = resize
#         self.augment = augment

#         self.to_tensor = T.ToTensor()
#         self.normalize = T.Normalize(
#             mean=[0.485, 0.456, 0.406],
#             std=[0.229, 0.224, 0.225]
#         )

#     def __call__(self, img, boxes, polygons):
#         orig_w, orig_h = img.size
#         new_w, new_h = self.resize

#         # -----------------------------
#         # Resize
#         # -----------------------------
#         img = F.resize(img, self.resize)

#         scale_x = new_w / orig_w
#         scale_y = new_h / orig_h

#         boxes = boxes.clone()
#         boxes[:, [0, 2]] *= scale_x
#         boxes[:, [1, 3]] *= scale_y

#         new_polygons = [
#             [(x * scale_x, y * scale_y) for (x, y) in poly]
#             for poly in polygons
#         ]

#         # -----------------------------
#         # Random Horizontal Flip
#         # -----------------------------
#         if self.augment and random.random() < 0.5:
#             img = F.hflip(img)

#             boxes[:, [0, 2]] = new_w - boxes[:, [2, 0]]

#             new_polygons = [
#                 [(new_w - x, y) for (x, y) in poly]
#                 for poly in new_polygons
#             ]

#         # -----------------------------
#         # ToTensor + Normalize
#         # -----------------------------
#         img = self.to_tensor(img)
#         img = self.normalize(img)

#         return img, boxes, new_polygons
    

class DetectionTransforms:
    def __init__(self, resize=(800, 800), augment=True):
        self.resize = resize
        self.augment = augment

    def __call__(self, img, boxes, polygons):
        orig_w, orig_h = img.size
        new_w, new_h = self.resize

        # Resize
        img = F.resize(img, self.resize)

        scale_x = new_w / orig_w
        scale_y = new_h / orig_h

        boxes = boxes.clone()
        boxes[:, [0, 2]] *= scale_x
        boxes[:, [1, 3]] *= scale_y

        new_polygons = [
            [(x * scale_x, y * scale_y) for (x, y) in poly]
            for poly in polygons
        ]

        # Flip
        if self.augment and random.random() < 0.5:
            img = F.hflip(img)
            boxes[:, [0, 2]] = new_w - boxes[:, [2, 0]]
            new_polygons = [
                [(new_w - x, y) for (x, y) in poly]
                for poly in new_polygons
            ]

        # IMPORTANT: return PIL image, not tensor
        return img, boxes, new_polygons
