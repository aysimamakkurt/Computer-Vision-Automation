#func.py
import cv2
from fuzzywuzzy import fuzz
import numpy as np
import re
import utils
from load_models import model_loader
from difflib import SequenceMatcher



#Car Part Segtmentation Classes and colors

CLASS_INFO = {
    0: {"name": "Back-bumper", "color": (255, 0, 0)},
    1: {"name": "Back-door", "color": (0, 255, 0)},
    2: {"name": "Grille", "color": (0, 0, 255)},
    3: {"name": "Headlight", "color": (255, 150, 0)},
    4: {"name": "Hood", "color": (255, 0, 150)},
    5: {"name": "License-plate", "color": (0, 255, 150)},
    6: {"name": "Mirror", "color": (150, 255, 0)},
    7: {"name": "Quarter-panel", "color": (0, 150, 255)},
    8: {"name": "Rocker-panel", "color": (150, 0, 255)},
    9: {"name": "Roof", "color": (255, 75, 75)},
    10: {"name": "Tail-light", "color": (75, 255, 75)},
    11: {"name": "Trunk", "color": (255, 0, 255)},
    12: {"name": "Back-wheel", "color": (255, 255, 0)},
    13: {"name": "Windshield", "color": (0, 255, 255)},
    14: {"name": "back-quarter-window", "color": (255, 40, 0)},
    15: {"name": "front-quarter-window", "color": (160, 160, 160)},
    16: {"name": "tail-gate", "color": (180, 180, 180)},
    17: {"name": "Back-window", "color": (80, 80, 80)},
    18: {"name": "Back-windshield", "color": (0, 0, 255)},
    19: {"name": "Fender", "color": (150, 255, 240)},
    20: {"name": "Front-bumper", "color": (255, 0, 0)},
    21: {"name": "Front-door", "color": (150, 150, 200)},
    22: {"name": "Front-wheel", "color": (100, 100, 255)},
    23: {"name": "Front-window", "color": (255, 100, 100)}
}

def get_class_info(class_id):
    return CLASS_INFO.get(class_id, {"name": f"unknown-{class_id}", "color": (200, 200, 200)})


#OCR
def clean_label(label):
    return re.sub(r'[^a-zA-Z0-9\s]', '', label).strip().upper()

SIMILARITY_THRESHOLD = 60
CAR_BRANDS = ["TOYOTA", "BMW", "FORD", "AUDI", "MERCEDES", "HONDA", "CHEVROLET", "NISSAN", "VOLKSWAGEN", "PRIMASTAR", 
              "TRANSIT", "CITROEN", "DACIA", "FIAT", "HYUNDAI", "JEEP", "KIA", "MAZDA", "MINI", "OPEL", "PEUGEOT", 
              "RENAULT", "SKODA", "SUZUKI", "VOLVO"]

def is_car_brand(label):
    label_cleaned = clean_label(label)
    return any(fuzz.ratio(label_cleaned, brand) >= SIMILARITY_THRESHOLD for brand in CAR_BRANDS)

ocr_model,ocr_processor = model_loader.load_ocr_model()

def process_ocr(image):
    task = utils.TaskType.OCR_WITH_REGION
    results = utils.run_example(task, image)
    ocr_results = results[task]
    detected_texts = []
    for label, bbox in zip(ocr_results['labels'], ocr_results['quad_boxes']):
        if not is_car_brand(label):
            detected_texts.append({"text": label, "polygon": bbox})
    return detected_texts

#LOGO
logo_model = model_loader.load_logo_model()

def process_logo(image_np):
    results = logo_model.predict(image_np, conf=0.5)
    detected_logos = []
    for result in results:
        for box in result.boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            conf_score = box.conf[0].item()
            label = result.names[int(box.cls[0])]
            detected_logos.append({"label": label, "confidence": conf_score, "bbox": [x1, y1, x2, y2]})
    return detected_logos


def apply_blur(image_cv, regions):
    mask = np.zeros(image_cv.shape[:2], dtype=np.uint8)

    for region in regions:
        if 'polygon' in region:
            pts = np.array(region['polygon'], np.int32).reshape((-1, 1, 2))
            cv2.fillPoly(mask, [pts], 255)
        elif 'bbox' in region:
            x1, y1, x2, y2 = region["bbox"]
            cv2.rectangle(mask, (x1, y1), (x2, y2), 255, -1)

    blurred = cv2.GaussianBlur(image_cv, (51, 51), 75)
    mask_3ch = cv2.merge([mask, mask, mask])
    result = np.where(mask_3ch == 255, blurred, image_cv)
    return result

#Checking the similarity between text and logo detections of segmented image and original image


def polygon_area(polygon):
    pts = np.array(polygon).reshape(-1, 2)
    return 0.5 * abs(np.dot(pts[:,0], np.roll(pts[:,1], 1)) - np.dot(pts[:,1], np.roll(pts[:,0], 1)))

def bbox_area(bbox):
    x1, y1, x2, y2 = bbox
    return abs((x2 - x1) * (y2 - y1))

# text similarity
def are_texts_similar(t1, t2, threshold=0.7):
    return SequenceMatcher(None, t1.lower(), t2.lower()).ratio() >= threshold

#polygon closeness
def are_polygons_close(p1, p2, tolerance=10):
    p1 = np.array(p1).reshape(-1, 2)
    p2 = np.array(p2).reshape(-1, 2)
    if p1.shape != p2.shape:
        return False
    return np.all(np.linalg.norm(p1 - p2, axis=1) < tolerance)

def are_regions_duplicate(r1, r2):
    # text similarity and polygon closeness check   
        return (
        are_texts_similar(r1["text"], r2["text"], threshold=0.7) and
        are_polygons_close(r1["polygon"], r2["polygon"])
    )

#Function to select the larger region based on area
def select_larger_region(region1, region2):
    if 'polygon' in region1:
        area1 = polygon_area(region1['polygon'])
        area2 = polygon_area(region2['polygon'])
    else:
        area1 = bbox_area(region1['bbox'])
        area2 = bbox_area(region2['bbox'])
    return region1 if area1 >= area2 else region2
