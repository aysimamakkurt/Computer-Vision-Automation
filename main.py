import hashlib
import io
import json
import time
from io import BytesIO
import asyncio

import cv2
import numpy as np
from PIL import Image, ImageDraw
from fastapi import Depends, FastAPI, File, HTTPException, UploadFile
from fastapi.responses import JSONResponse, Response, StreamingResponse,RedirectResponse
from shapely.geometry import Polygon

import func
from load_models import model_loader
from vehicle_segmentation import vehicle_segmenter


logo_model = model_loader.load_logo_model()
classification_model = model_loader.load_classification_model()
carpart_model = model_loader.load_carpart_model()
damage_model = model_loader.load_damage_model()
transform = model_loader.get_classification_transform()
ocr_model = model_loader.load_ocr_model()


description = """\
ImageAI-Computer Vision API
"""

app = FastAPI(
    title="ImageAI Web Service",
    description=description,
)


@app.get("/")
async def go_to_docs():
    return RedirectResponse("/docs")


# Global cache (in-memory)
segmented_image_cache = {}
segmented_image_mask_cache = {}


# Function to generate a unique key for the image based on its content
def generate_image_key(image_bytes: bytes) -> str:
    return hashlib.sha256(image_bytes).hexdigest()

#Classification
with open("class_names.json", "r") as f:
    class_names = json.load(f)
class_descriptions = {
    "primo": {"en": "Left front corner", "it": "Angolo anteriore sinistro"},
    "secondo": {"en": "Right front corner", "it": "Angolo anteriore destro"},
    "terzo": {"en": "Left rear corner", "it": "Angolo posteriore sinistro"},
    "quarto": {"en": "Right rear corner", "it": "Angolo posteriore destro"},
    "ultimo": {"en": "Interior photo", "it": "Foto dell'interno"}
}


# Dependency
async def get_cached_segmented_vehicle(file: UploadFile = File(...)):
    image_bytes = await file.read()
    image_key = generate_image_key(image_bytes)
    if image_key in segmented_image_cache:
        segmented_vehicle = segmented_image_cache[image_key]
    else:
        image_np = np.frombuffer(image_bytes, np.uint8)
        image = cv2.imdecode(image_np, cv2.IMREAD_COLOR)
        segmented_vehicle = vehicle_segmenter.get_segmented_vehicle(image)
        if segmented_vehicle is None:
            raise HTTPException(status_code=400, detail={"error_code": 100, "message": "Main Vehicle Segmentation failed"})
        segmented_image_cache[image_key] = segmented_vehicle
    return segmented_vehicle

async def get_cached_segmented_vehicle_mask(file: UploadFile = File(...)):
    image_bytes = await file.read()
    image_key = generate_image_key(image_bytes)
    if image_key in segmented_image_mask_cache:
        segmented_vehicle_mask = segmented_image_mask_cache[image_key]
    else:
        image_np = np.frombuffer(image_bytes, np.uint8)
        image = cv2.imdecode(image_np, cv2.IMREAD_COLOR)
        segmented_vehicle_mask = vehicle_segmenter.get_main_vehicle_mask(image)
        if segmented_vehicle_mask is None:
            raise HTTPException(status_code=400, detail={"error_code": 101, "message": "Main Vehicle Segmentation Mask failed"})
        segmented_image_mask_cache[image_key] = segmented_vehicle_mask
    return segmented_vehicle_mask


#Classification : output is the class of the image (angle) and its description in english and italian (to just check more quickly if the model is working correctly )

#Softmax function to calculate the probabilities
def softmax(x):
    e_x = np.exp(x - np.max(x))
    return e_x / e_x.sum()

@app.post("/classification/")
async def predict_class(file: UploadFile = File(...), threshold: float = 0.87):
    '''Analyze the angle of the car in the image. The model predicts the angle class and provides a description in English and Italian.
    
    Class names are:
    - primo: Left front corner  
    - secondo: Right front corner
    - terzo: Left rear corner
    - quarto: Right rear corner
    - ultimo: Interior photo
    - None: No angle detected

        Args:
            file (UploadFile): The image file to analyze.
            threshold (float): The confidence threshold for the prediction.The default is 0.87.

        Returns:
            dict: A dictionary containing the filename, predicted class, confidence score, and descriptions in English and Italian.
            If the confidence score is below the threshold, a warning message is returned instead of the class.'''
    start_total_time = time.time()

    image = Image.open(io.BytesIO(await file.read())).convert("RGB") # (H, W, C)
    image = transform(image)  # (C, H, W)
    image = image.unsqueeze(0).cpu().numpy()  # (1, 3, H, W)

    ort_session = model_loader.load_classification_model()
    inputs = {ort_session.get_inputs()[0].name: image}
    outputs = ort_session.run(None, inputs)

    logits = outputs[0].squeeze()  
    probs = softmax(logits)
    pred_idx = int(np.argmax(probs))
    confidence = float(probs[pred_idx])

    predicted_class = class_names[pred_idx]
    class_description = class_descriptions.get(predicted_class.lower(), {})

    warning = None
    if confidence < threshold:
        warning = "L'angolazione della foto non è corretta, per favore scattala di nuovo."
        end_total_time = time.time()
        return {
        "filename": file.filename,
        "warning": warning,
        "confidence": round(confidence, 3),
        "total_time": round((end_total_time - start_total_time) , 2)
    }

    else:
        end_total_time = time.time()

        return {
        "filename": file.filename,
        "class": predicted_class,
        "confidence": round(confidence, 3),
        "description_en": class_description.get("en", "No description available"),
        "description_it": class_description.get("it", "Descrizione non disponibile"),
        "total_time": round((end_total_time - start_total_time), 2)
    }



#Main car segmentation : output is the segmented car image (main car + white background)
@app.post("/segmentation/")
async def main_car_segmentation(file: UploadFile = File(...)):
    '''Segment the main car in the image. The model predicts the main car and provides a segmented image with a white background.

        Args:
            file (UploadFile): The image file to analyze.

        Returns:
            StreamingResponse: A streaming response containing the segmented image in JPEG format.
            The response includes a header with the processing time in seconds.'''  
    start_time = time.time()
    segmented_vehicle = await get_cached_segmented_vehicle(file)
    buffer = BytesIO()
    _, encoded_img = cv2.imencode(".jpg", segmented_vehicle)
    buffer.write(encoded_img.tobytes())
    buffer.seek(0)
    processing_time = time.time() - start_time
    response = StreamingResponse(buffer, media_type="image/jpeg")
    response.headers["X-Processing-Time"] = str(round(processing_time, 2))
    return response


#Main Car Segmentation Mask to Polygon : output is the polygon points of the main car 
@app.post("/segmentation_polygon/")
async def main_vehicle_polygon(file: UploadFile = File(...)):
    '''Segment the main car in the image and return the polygon points of the segmented vehicle.

        Args:
            file (UploadFile): The image file to analyze.

        Returns:
            JSONResponse: A JSON response containing the polygon points of the segmented vehicle.Polygon points are represented as a list of tuples (x, y).
            If no vehicle is detected, an error message is returned. The response includes a header with the processing time in seconds.
        '''
    start_time = time.time()

    try:
        image_bytes = await file.read()
        image_np = np.frombuffer(image_bytes, np.uint8)
        image = cv2.imdecode(image_np, cv2.IMREAD_COLOR)
        file.file.seek(0)  
        segmented_vehicle_mask = await get_cached_segmented_vehicle_mask(file)
        mask, shape = segmented_vehicle_mask
        if mask is None:
            processing_time = time.time() - start_time
            return JSONResponse(content={
                "error": "No vehicle detected",
                "processing_time_seconds": round(processing_time, 2)
            }, status_code=400)
        contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            processing_time = time.time() - start_time
            return JSONResponse(content={
                "error": "No polygon found",
                "processing_time_seconds": round(processing_time, 2)
            }, status_code=400)
        largest_contour = max(contours, key=cv2.contourArea)
        polygon = [(int(point[0][0]), int(point[0][1])) for point in largest_contour]
        processing_time = time.time() - start_time
        return JSONResponse(content={
            "polygon": polygon,
            "processing_time_seconds": round(processing_time, 2)
        })
    except Exception as e:
        processing_time = time.time() - start_time
        return JSONResponse(content={
            "error": str(e),
            "processing_time_seconds": round(processing_time, 2)
        }, status_code=500)

#Overlay Mask : output is the original image with the main car mask overlayed on it (yellow color)
@app.post("/overlay_mask/")
async def overlay_mask(file: UploadFile = File(...)):
    '''Overlay the main car mask on the original image with a yellow transparent color.

        Args:
            file (UploadFile): The image file to analyze.

        Returns:
            StreamingResponse: A streaming response containing the original image with the main car mask overlayed in JPEG format.
            The response includes a header with the processing time in seconds.
        '''
    start_time = time.time()
    image_bytes = await file.read()
    image_np = np.frombuffer(image_bytes, np.uint8)
    image = cv2.imdecode(image_np, cv2.IMREAD_COLOR)
    file.file.seek(0)  
    segmented_vehicle_mask = await get_cached_segmented_vehicle_mask(file)
    mask, shape = segmented_vehicle_mask
    if mask is None:
        processing_time = time.time() - start_time
        return JSONResponse(content={
            "error": "No vehicle detected",
            "processing_time_seconds": round(processing_time, 2)
        }, status_code=400)
    overlay = image.copy()
    yellow = np.zeros_like(image, dtype=np.uint8)
    yellow[:, :] = [0, 255, 255]
    mask_3ch = np.repeat(mask[:, :, np.newaxis], 3, axis=2)
    overlay = np.where(mask_3ch, cv2.addWeighted(image, 0.7, yellow, 0.3, 0), image)
    buffer = BytesIO()
    _, encoded_img = cv2.imencode(".jpg", overlay)
    buffer.write(encoded_img.tobytes())
    buffer.seek(0)
    processing_time = time.time() - start_time
    response = StreamingResponse(buffer, media_type="image/jpeg")
    response.headers["X-Processing-Time"] = str(round(processing_time, 2))
    return response


#Logo and Text Detection : output is the texts(what is writing) and polygon of text and logos and boxes of logos
@app.post("/detect_texts_and_logos/")
async def detect_texts_and_logos(file: UploadFile = File(...)):
    '''Detect texts and logos in the image. The model predicts the texts and logos and provides their bounding boxes and polygons.

        Args:
            file (UploadFile): The image file to analyze.
            file(get_cached_segmented_vehicle): The segmented vehicle image.

        Returns:
            JSONResponse: A JSON response containing the detected texts and logos with their bounding boxes.
            The response includes a header with the processing time in seconds.

        '''
    start_time = time.time()
    try:
        # Read original image
        image_bytes = await file.read()
        image = Image.open(BytesIO(image_bytes)).convert("RGB")
        image_np = np.array(image)

        # OCR and logo detection on original
        original_texts = func.process_ocr(image)
        original_logos = func.process_logo(image_np)

        # Segmented image
        file.file.seek(0)
        segmented_vehicle = await get_cached_segmented_vehicle(file)
        if segmented_vehicle is not None:
            segmented_image = Image.fromarray(cv2.cvtColor(segmented_vehicle, cv2.COLOR_BGR2RGB))
            segmented_texts = func.process_ocr(segmented_image)
            segmented_logos = func.process_logo(segmented_vehicle)
        else:
            segmented_texts = []
            segmented_logos = []

        # TEXT SELECTION
        combined_texts = []
        used = [False] * len(segmented_texts)
        for o_text in original_texts:
            best_match = None
            best_idx = -1
            for i, s_text in enumerate(segmented_texts):
                if not used[i] and func.are_regions_duplicate(o_text, s_text):
                    selected = func.select_larger_region(o_text, s_text)
                    best_match = selected
                    best_idx = i
                    break  # find match
            if best_match:
                combined_texts.append(best_match)
                used[best_idx] = True
            else:
                combined_texts.append(o_text)
        #  remaining segmented texts
        for i, s_text in enumerate(segmented_texts):
            if not used[i]:
                combined_texts.append(s_text)


        # LOGO SELECTION
        combined_logos = []
        used = [False] * len(segmented_logos)
        for o_logo in original_logos:
            best_idx = -1
            for i, s_logo in enumerate(segmented_logos):
                # check if boxes are close
                dist = np.linalg.norm(np.array(o_logo['bbox']) - np.array(s_logo['bbox']))
                if not used[i] and dist < 6:  # adjustable threshold
                    best_idx = i
                    break
            if best_idx >= 0:
                selected = func.select_larger_region(o_logo, segmented_logos[best_idx])
                combined_logos.append(selected)
                used[best_idx] = True
            else:
                combined_logos.append(o_logo)

        for i, s_logo in enumerate(segmented_logos):
            if not used[i]:
                combined_logos.append(s_logo)

        combined_results = {
            "combined": {
                "texts": combined_texts,
                "logos": combined_logos
            },
            "processing_time_seconds": round(time.time() - start_time, 2)
        }

        return JSONResponse(content=combined_results)

    except Exception as e:
        processing_time = time.time() - start_time
        raise HTTPException(status_code=400, detail={"error_code": 102, "message": "OCR or Logo detection failed"})



#Logo and Text Blurring : output is the original image with the text and logo blurred (detection is running both on original and segmented image)
@app.post("/ocr_and_logo_blur/")
async def ocr_and_logo_blur(file: UploadFile = File(...)):
    '''Blur the detected texts and logos in the original image and segmented image. The model predicts the texts and logos and provides a blurred original image.

        Args:
            file (UploadFile): The image file to analyze.
            file(get_cached_segmented_vehicle): The segmented vehicle image.

        Returns:
            StreamingResponse: A streaming response containing the original image with the blurred texts and logos in JPEG format.
            The response includes a header with the processing time in seconds.

        '''
    start_time = time.time()
    try:
        # Process original image
        image_bytes = await file.read() 
        image = Image.open(BytesIO(image_bytes)).convert("RGB") 
        image_np = np.array(image)
        image_cv = cv2.cvtColor(image_np, cv2.COLOR_RGB2BGR) 
        # Get text and logos from original image
        original_texts = func.process_ocr(image) 
        original_logos = func.process_logo(image_np)
        
        # Get segmented vehicle from cache 
        file.file.seek(0)  
        segmented_vehicle = await get_cached_segmented_vehicle(file)
        
        # Process segmented vehicle if available
        if segmented_vehicle is not None:
            segmented_image = Image.fromarray(cv2.cvtColor(segmented_vehicle, cv2.COLOR_BGR2RGB))
            segmented_texts = func.process_ocr(segmented_image)
            segmented_logos = func.process_logo(segmented_vehicle)
        else:
            segmented_texts = []
            segmented_logos = []
        
        # Combine all regions to blur (from both original and segmented)
        regions_to_blur = original_texts + original_logos + segmented_texts + segmented_logos      
        blurred_image = func.apply_blur(image_cv.copy(), regions_to_blur)
        _, encoded_image = cv2.imencode(".jpg", blurred_image)
        processing_time = time.time() - start_time
        
        response = StreamingResponse(
            BytesIO(encoded_image.tobytes()), 
            media_type="image/jpg"
        )
        response.headers["X-Processing-Time"] = str(round(processing_time, 2))
        return response
        
    except Exception as e:
        processing_time = time.time() - start_time
        raise HTTPException(status_code=400, detail={"error_code": 103, "message": "OCR or Logo blurring failed"})


#Car Part Analysis : output is the name and box of the part 
@app.post("/car_part_analysis/")
async def car_part_analysis(segmented_vehicle: np.ndarray = Depends(get_cached_segmented_vehicle)):
    '''Analyze the car parts in the segmented vehicle image. The model predicts the car parts and provides their names and bounding boxes.

        Args:
            file(get_cached_segmented_vehicle): The segmented vehicle image.

        Returns:
            JSONResponse: A JSON response containing the detected car parts with their names and bounding boxes.
            The response includes a header with the processing time in seconds.
        '''
    start_time = time.time()
    try:
        results = carpart_model.predict(segmented_vehicle)
        detections = []
        
        if results[0].boxes is not None:
            for box in results[0].boxes:
                class_id = int(box.cls.item())
                class_info = func.get_class_info(class_id)
                detections.append({
                    "class_id": class_id,
                    "class_name": class_info["name"],
                    "confidence": round(float(box.conf.item()), 2),
                    "box": {
                        "x1": float(box.xyxy[0][0]),
                        "y1": float(box.xyxy[0][1]),
                        "x2": float(box.xyxy[0][2]),
                        "y2": float(box.xyxy[0][3])
                    }
                })
        
        detections.sort(key=lambda x: x["confidence"], reverse=True)
        processing_time = time.time() - start_time
        return JSONResponse(content={
            "success": True, 
            "detections": detections,
            "processing_time_seconds": round(processing_time, 2)
        })
    except Exception as e:
        processing_time = time.time() - start_time
        return JSONResponse(content={
            "success": False, 
            "error": str(e),
            "processing_time_seconds": round(processing_time, 2)
        }, status_code=500)
    


#Car Part Visualization : output is the segmented car image with the part mask (colored) overlayed on it
@app.post("/car_part_visualization/")
async def car_part_visualization(segmented_vehicle: np.ndarray = Depends(get_cached_segmented_vehicle)):
    '''Visualize the car parts in the segmented vehicle image. The model predicts the car parts and provides a segmented image with colored masks overlayed on it.

        Args:
            file(get_cached_segmented_vehicle): The segmented vehicle image.

        Returns:
            StreamingResponse: A streaming response containing the segmented image with the car part masks overlayed in JPEG format.
            The response includes a header with the processing time in seconds.
        '''
    start_time = time.time()
    try:
        pil_image = Image.fromarray(segmented_vehicle)
        results = carpart_model.predict(segmented_vehicle, conf=0.5)
        result = results[0]
        masks = result.masks

        if masks is not None:
            overlay = Image.new("RGBA", pil_image.size, (255, 255, 255, 0))
            overlay_draw = ImageDraw.Draw(overlay)
            for mask, class_id in zip(masks, result.boxes.cls):
                polygon = mask.xy[0]
                if len(polygon) >= 3:
                    class_info = func.get_class_info(int(class_id))
                    mask_color = class_info["color"] + (127,)
                    overlay_draw.polygon(polygon, outline=mask_color[:3], fill=mask_color)
                    # Drawing the centroid of the polygon for checking the mask 
                    centroid = Polygon(polygon).centroid
                    circle_radius = 5
                    overlay_draw.ellipse([
                        (centroid.x - circle_radius, centroid.y - circle_radius),
                        (centroid.x + circle_radius, centroid.y + circle_radius)
                    ], fill=(255, 0, 0))
            pil_image = pil_image.convert("RGBA")
            pil_image = Image.alpha_composite(pil_image, overlay)
        img_rgb = cv2.cvtColor(np.array(pil_image), cv2.COLOR_RGBA2RGB)
        _, img_encoded = cv2.imencode(".jpg", img_rgb)
        processing_time = time.time() - start_time
        response = Response(content=img_encoded.tobytes(), media_type="image/jpeg")
        response.headers["X-Processing-Time"] = str(round(processing_time, 2))
        return response
    except Exception as e:
        processing_time = time.time() - start_time
        return JSONResponse(content={
            "success": False, 
            "error": str(e),
            "processing_time_seconds": round(processing_time, 2)
        }, status_code=500)
    


#Damage Detection : output is the segmented car image with the damage mask (colored) overlayed on it
@app.post("/damage_visualization/")
async def damage_detection_visualization(file: UploadFile = File(...)):
    '''Detect and visualize damage on the segmented vehicle image. The model predicts the damage and provides a segmented image with colored masks overlayed on it.

        Args:
            file(get_cached_segmented_vehicle): The segmented vehicle image.

        Returns:
            StreamingResponse: A streaming response containing the segmented image with the damage masks overlayed in JPEG format.
            The response includes a header with the processing time in seconds.
        '''
    start_time = time.time()
    try:
        file.file.seek(0) 
        segmented_vehicle = await get_cached_segmented_vehicle(file)
        
        if segmented_vehicle is None:
            raise HTTPException(status_code=400, detail={"error_code": 100, "message": "Main Vehicle Segmentation failed"})
        
        results = damage_model.predict(segmented_vehicle, conf=0.5) 
        
        vis_image = segmented_vehicle.copy()
        
        if hasattr(results[0], 'masks') and results[0].masks is not None:
            for r in results:
                masks = r.masks.data.cpu().numpy()
                for mask in masks:
                    mask_resized = cv2.resize(mask, (vis_image.shape[1], vis_image.shape[0]))
                    color = [np.random.randint(0, 255) for _ in range(3)]
                    vis_image[mask_resized > 0] = vis_image[mask_resized > 0] * 0.6 + np.array(color) * 0.4
                
                boxes = r.boxes.xyxy.cpu().numpy()
                for box in boxes:
                    x1, y1, x2, y2 = map(int, box)
                    cv2.rectangle(vis_image, (x1, y1), (x2, y2), color, 2)
                    label = f"{damage_model.names[int(r.boxes.cls[0])]} {r.boxes.conf[0]:.2f}"
                    cv2.putText(vis_image, label, (x1, y1-10), 
                               cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
        _, encoded_img = cv2.imencode(".jpg", vis_image)
        return StreamingResponse(
            io.BytesIO(encoded_img.tobytes()),
            media_type="image/jpeg",
            headers={"X-Processing-Time": f"{time.time()-start_time:.2f}"}
        )
        
    except Exception as e:
            raise HTTPException(status_code=400, detail={"error_code": 104, "message": "Damage detection failed"})

#Damage Detection on Parts : output is the name of the damaged and not damaged parts
@app.post("/damage_on_parts/")
async def damage_on_parts(segmented_vehicle: np.ndarray = Depends(get_cached_segmented_vehicle)):
    '''Detect damage on car parts in the segmented vehicle image. The model predicts the damaged and not damaged parts and provides their names.

        Args:
            file(get_cached_segmented_vehicle): The segmented vehicle image.

        Returns:
            JSONResponse: A JSON response containing the detected damaged and reusable (not damaged) parts.
            The response includes a header with the processing time in seconds.
        '''
    
   
    start_time = time.time()
    try:
        # damage and parts detection
        carpart_results = carpart_model.predict(segmented_vehicle, conf=0.5)[0]
        damage_results = damage_model.predict(segmented_vehicle, conf=0.5)[0]

        carpart_masks = carpart_results.masks
        damage_masks = damage_results.masks
        carpart_classes = carpart_results.boxes.cls if carpart_results.boxes else []
        damage_classes = damage_results.boxes.cls if damage_results.boxes else []

        damaged_part = set()
        not_damaged_part = set()

        if carpart_masks is None:
            return JSONResponse(content={
                "success": False,
            }, status_code=404)

        height, width = segmented_vehicle.shape[:2]

        for idx_part, (part_mask, part_cls) in enumerate(zip(carpart_masks.data, carpart_classes)):
            part_mask_np = cv2.resize(part_mask.cpu().numpy(), (width, height)).astype(bool)
            class_id = int(part_cls.item())
            class_info = func.get_class_info(class_id)
            class_name = class_info["name"]

            hasar_var = False
            part_area = np.sum(part_mask_np)  

            if damage_masks is not None and part_area > 0:
                for damage_mask in damage_masks.data:
                    damage_mask_np = cv2.resize(damage_mask.cpu().numpy(), (width, height)).astype(bool)
                    intersection = np.logical_and(part_mask_np, damage_mask_np)
                    intersection_area = np.sum(intersection)
                

                    if intersection_area / part_area >= 0.10 : # 10% overlap between part and damage
                        hasar_var = True
                        break

            if hasar_var:
                damaged_part.add(class_name)
            else:
                not_damaged_part.add(class_name)


        processing_time = time.time() - start_time
        return JSONResponse(content={
            "success": True,
            "damaged_part": list(damaged_part),
            "not_damaged_part": list(not_damaged_part),
            "processing_time_seconds": round(processing_time, 2)
        })

    except Exception as e:
        processing_time = time.time() - start_time
        return JSONResponse(content={
            "success": False,
            "error": str(e),
            "processing_time_seconds": round(processing_time, 2)
        }, status_code=500)

#In every 10 minutes, clear the cache
@app.on_event("startup")
async def clear_cache_periodically():
    async def clear_cache():
        while True:
            await asyncio.sleep(600)  # seconds
            segmented_image_cache.clear()
            segmented_image_mask_cache.clear()
            print("[INFO] Caches cleared.")

    asyncio.create_task(clear_cache())
