# vehicle_segmentation.py
import torch
import cv2
import numpy as np
from segment_anything import SamPredictor, sam_model_registry
from ultralytics import YOLO
from PIL import Image

class VehicleSegmenter:
    def __init__(self, device=None):
        if device is None:
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.device = device
        self.yolo_model = YOLO('yolo11x-seg.pt').to(self.device)
        self.sam_model = sam_model_registry["vit_h"](checkpoint="sam_vit_h_4b8939.pth").to(self.device)
        self.predictor = SamPredictor(self.sam_model)
    
    def get_main_vehicle_mask(self, image):
        image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        image_pil = Image.fromarray(image_rgb)
        image_width, image_height = image_pil.size
        #Detect Vehicles
        results = self.yolo_model(image, conf=0.25)
        boxes = results[0].boxes.xyxy.cpu().numpy()
        classes = results[0].boxes.cls.cpu().numpy()
         # Filter for vehicles (cars=2, trucks=7, buses=5 in COCO dataset)
        vehicle_indices = np.where((classes == 2) | (classes == 7) | (classes == 5) )[0]
        
        if len(vehicle_indices) == 0:
            return None, None
        
        vehicle_boxes = boxes[vehicle_indices]
        #Choosing the main vehicle 
        image_center = np.array([image.shape[1] / 2, image.shape[0] / 2])
        areas = (vehicle_boxes[:, 2] - vehicle_boxes[:, 0]) * (vehicle_boxes[:, 3] - vehicle_boxes[:, 1])
        centers = np.column_stack(((vehicle_boxes[:, 2] + vehicle_boxes[:, 0]) / 2, 
                                    (vehicle_boxes[:, 3] + vehicle_boxes[:, 1]) / 2))
        distances = np.linalg.norm(centers - image_center, axis=1)
        normalized_distances = distances / np.max(distances)
        normalized_areas = areas / np.max(areas)
        scores = 0.7 * normalized_areas - 0.3 * normalized_distances
        target_idx = np.argmax(scores)
        target_box = vehicle_boxes[target_idx]
        #SAM Segmentation
        self.predictor.set_image(image_rgb)
        center_point = np.array([[(target_box[0] + target_box[2]) / 2, (target_box[1] + target_box[3]) / 2]])
        masks, _, _ = self.predictor.predict(point_coords=center_point, point_labels=np.array([1]), box=target_box.astype(int), multimask_output=True)
        
        masks, _, _ = self.predictor.predict(
            point_coords=center_point,
            point_labels=np.array([1]),
            box=target_box.astype(int),
            multimask_output=False
        )
        return masks[0], image.shape
    
    def get_segmented_vehicle(self, image):
        mask, _ = self.get_main_vehicle_mask(image)
        if mask is None:
            return None
        
        white_background = np.ones_like(image) * 255
        mask = ~mask
        mask = mask.astype(np.float32)
        mask = cv2.GaussianBlur(mask, (21, 21), 0)
        mask = mask[..., None]
        result = image * (1 - mask) + white_background * mask
        return result.astype(np.uint8)

vehicle_segmenter = VehicleSegmenter()
