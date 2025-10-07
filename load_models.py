# load_models.py
from transformers import AutoProcessor
from ultralytics import YOLO
import torch
import torchvision.transforms as transforms
import onnxruntime as ort
from transformers import AutoModelForCausalLM, AutoProcessor
import utils

class ModelLoader:
    def __init__(self, device=None):
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model_paths = {            
            "logo": "weights/logo_new.pt",
            "carpart": "weights/carpartseg.pt",
            "damage": "weights/damage_new.pt",
            "classification": "weights/best_mobilenetv2_model.onnx",
            "ocr_model": 'microsoft/Florence-2-base'
        }
        self.models = {}
        self.processors = {}

    def load_ocr_model(self):
        if "ocr_model" not in self.models:
            model = AutoModelForCausalLM.from_pretrained(self.model_paths["ocr_model"], trust_remote_code=True).eval().to(self.device)
            processor = AutoProcessor.from_pretrained(self.model_paths["ocr_model"], trust_remote_code=True)
            utils.set_model_info(model, processor)
            self.models["ocr_model"] = model
            self.processors["ocr_model"] = processor
        return self.models["ocr_model"], self.processors["ocr_model"]



    def load_logo_model(self):
        if "logo" not in self.models:
            self.models["logo"] = YOLO(self.model_paths["logo"]).to(self.device)
        return self.models["logo"]

    def load_carpart_model(self):
        if "carpart" not in self.models:
            self.models["carpart"] = YOLO(self.model_paths["carpart"]).to("cpu")
        return self.models["carpart"]

    def load_damage_model(self):
        if "damage" not in self.models:
            self.models["damage"] = YOLO(self.model_paths["damage"]).to("cpu")
        return self.models["damage"]

    def load_classification_model(self):
        if "classification" not in self.models:
            ort_session = ort.InferenceSession(
                self.model_paths["classification"],
                providers=["CPUExecutionProvider"]
            )
            self.models["classification"] = ort_session
        return self.models["classification"]

    @staticmethod
    def get_classification_transform():
        return transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                std=[0.229, 0.224, 0.225])
        ])  # Standard ImageNet normalization for MobileNetV2 

model_loader = ModelLoader()


