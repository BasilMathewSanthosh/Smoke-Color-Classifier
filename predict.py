#!/usr/bin/env python3
"""
Enhanced Smoke Color Detection - Prediction & Chemical Threat Analysis Script
Classifies smoke color from an image, maps it to chemical danger profiles, and visualizes results.
"""

import os
import argparse
from datetime import datetime
import numpy as np
import cv2
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.image import load_img, img_to_array


class EnhancedSmokePredictor:
    def __init__(self, model_path='smoke-color-model.h5', img_size=256):
        self.model_path = model_path
        self.img_size = img_size
        self.model = None

        self.chemical_map = {
            "white": {
                "status": "Safe",
                "chemical": "Water vapor / Steam",
                "danger_level": 0,
                "description": "Normal water vapor or steam emission",
                "action": "No action required - normal operation",
                "health_risk": "None",
                "color_code": "🤍"
            },
            "black": {
                "status": "Dangerous",
                "chemical": "Carbon particles / Incomplete combustion",
                "danger_level": 3,
                "description": "Fire hazard, incomplete combustion, toxic carbon particles",
                "action": "Investigate combustion process, check for fire hazards",
                "health_risk": "Respiratory irritation, potential carcinogen exposure",
                "color_code": "⚫"
            },
            "red": {
                "status": "Extremely Dangerous",
                "chemical": "Nitrogen dioxide (NO2) / Iron oxide",
                "danger_level": 4,
                "description": "Highly toxic nitrogen compounds, potential chemical leak",
                "action": "IMMEDIATE EVACUATION - Activate emergency protocols",
                "health_risk": "Severe respiratory damage, chemical poisoning",
                "color_code": "🔴"
            },
            "blue": {
                "status": "Dangerous",
                "chemical": "Copper compounds / Methane combustion",
                "danger_level": 3,
                "description": "Metal processing emissions or incomplete methane burn",
                "action": "Check ventilation systems, monitor air quality",
                "health_risk": "Metal toxicity, respiratory issues",
                "color_code": "🔵"
            },
            "green": {
                "status": "Extremely Dangerous",
                "chemical": "Chlorine compounds / Copper chloride",
                "danger_level": 4,
                "description": "Highly toxic chlorine gases, immediate health threat",
                "action": "EMERGENCY EVACUATION - Contact hazmat team immediately",
                "health_risk": "Severe lung damage, chemical burns, death risk",
                "color_code": "🟢"
            }
        }

        # Class names ordered alphabetically as expected by Keras flow_from_directory
        self.class_names = ['black', 'blue', 'green', 'red', 'white']

    def load_model(self):
        """Loads the trained Keras CNN model."""
        try:
            if os.path.exists(self.model_path):
                self.model = load_model(self.model_path)
                print(f"✅ Model loaded successfully from: {self.model_path}")
                return True
            else:
                print(f"❌ Model file not found: {self.model_path}")
                return False
        except Exception as e:
            print(f"❌ Error loading model: {str(e)}")
            return False

    def preprocess_image(self, img_path):
        """Preprocesses the input image for CNN prediction."""
        try:
            img = load_img(img_path, target_size=(self.img_size, self.img_size))
            img_array = img_to_array(img) / 255.0
            img_array = np.expand_dims(img_array, axis=0)
            return img_array, img
        except Exception as e:
            print(f"❌ Error preprocessing image: {str(e)}")
            return None, None

    def predict_smoke_color(self, img_path, confidence_threshold=0.6):
        """Predicts smoke color class, confidence score, and retrieves chemical info."""
        if self.model is None:
            loaded = self.load_model()
            if not loaded:
                return None

        img_array, _ = self.preprocess_image(img_path)
        if img_array is None:
            return None

        try:
            predictions = self.model.predict(img_array, verbose=0)[0]
        except Exception as e:
            print(f"❌ Prediction error: {e}")
            return None

        if len(predictions) != len(self.class_names):
            print("❌ Prediction vector size doesn't match number of classes.")
            return None

        top_indices = np.argsort(predictions)[::-1]
        predicted_idx = top_indices[0]
        predicted_color = self.class_names[predicted_idx]
        confidence = float(predictions[predicted_idx])

        secondary_predictions = [
            (self.class_names[i], float(predictions[i]))
            for i in top_indices[1:3]
        ]

        if confidence < confidence_threshold:
            confidence_level = "Low"
            reliability = "⚠️ Uncertain"
        elif confidence < 0.8:
            confidence_level = "Medium"
            reliability = "🔶 Moderate"
        else:
            confidence_level = "High"
            reliability = "✅ Reliable"

        result = {
            'predicted_color': predicted_color,
            'confidence': confidence,
            'confidence_level': confidence_level,
            'reliability': reliability,
            'chemical_info': self.chemical_map.get(predicted_color, {}),
            'secondary_predictions': secondary_predictions,
            'all_probabilities': dict(zip(self.class_names, map(float, predictions))),
            'timestamp': datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        }

        return result

    def display_detailed_results(self, result, img_path):
        """Prints formatted prediction and hazard analysis to console."""
        if result is None:
            print("❌ No result to display.")
            return

        color_info = result['chemical_info']
        print("=" * 60)
        print(f"📸 Image: {os.path.basename(img_path)}")
        print(f"{color_info.get('color_code', '')} Detected Color: {result['predicted_color'].upper()}")
        print(f"🎯 Confidence: {result['confidence']:.2%} ({result['confidence_level']})")
        print(f"📊 Reliability: {result['reliability']}")
        print(f"🧪 Chemical: {color_info.get('chemical', 'N/A')}")
        print(f"⚠️ Danger Level: {color_info.get('danger_level', 'N/A')}/4 ({color_info.get('status', 'N/A')})")
        print(f"📃 Description: {color_info.get('description', 'N/A')}")
        print(f"💀 Health Risk: {color_info.get('health_risk', 'N/A')}")
        print(f"🚨 Action: {color_info.get('action', 'N/A')}")
        print(f"🕒 Timestamp: {result.get('timestamp')}")
        print("=" * 60)

    def visualize_prediction(self, img_path, result):
        """Displays input image, prediction probability bar chart, and pie chart."""
        try:
            img = cv2.imread(img_path)
            if img is None:
                print("⚠️ Could not read image for visualization.")
                return
            img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

            fig, axes = plt.subplots(1, 3, figsize=(20, 6))

            # Original image
            axes[0].imshow(img_rgb)
            axes[0].axis('off')
            axes[0].set_title(f"Input: {os.path.basename(img_path)}")

            # Bar chart
            colors = list(result['all_probabilities'].keys())
            values = list(result['all_probabilities'].values())
            bar_colors = ['black', 'blue', 'green', 'red', 'lightgray']

            bars = axes[1].bar(colors, values, color=bar_colors)
            for bar, value in zip(bars, values):
                axes[1].text(
                    bar.get_x() + bar.get_width() / 2.,
                    value + 0.01,
                    f'{value:.1%}',
                    ha='center'
                )
            axes[1].set_ylim(0, 1)
            axes[1].set_title("Prediction Probabilities")
            axes[1].set_ylabel("Confidence")

            # Pie chart
            axes[2].pie(
                values,
                labels=colors,
                autopct='%1.1f%%',
                startangle=90,
                colors=bar_colors
            )
            axes[2].axis('equal')
            axes[2].set_title("Confidence Distribution")

            plt.tight_layout()
            plt.show()

        except Exception as e:
            print(f"⚠️ Visualization error: {e}")


def main():
    parser = argparse.ArgumentParser(description="Smoke Color Classification & Threat Predictor")
    parser.add_argument("--image", type=str, help="Path to input smoke image")
    parser.add_argument("--model", type=str, default="smoke-color-model.h5", help="Path to trained .h5 model")
    parser.add_argument("--visualize", action="store_true", help="Display visualization charts")

    args = parser.parse_args()

    # Direct non-interactive execution if image parameter provided
    if args.image:
        predictor = EnhancedSmokePredictor(model_path=args.model)
        result = predictor.predict_smoke_color(args.image)
        if result:
            predictor.display_detailed_results(result, args.image)
            if args.visualize:
                predictor.visualize_prediction(args.image, result)
        return

    # Interactive CLI mode
    print("🔥 Smoke Color Detection & Chemical Threat Analysis System")
    print("=" * 60)

    model_path = input("📂 Enter model path (default: 'smoke-color-model.h5'): ").strip()
    if not model_path:
        model_path = 'smoke-color-model.h5'

    predictor = EnhancedSmokePredictor(model_path=model_path, img_size=256)
    predictor.load_model()

    while True:
        print("\nOptions:")
        print("1. Predict single image")
        print("2. Exit")
        choice = input("Enter choice (1/2): ").strip()

        if choice == '1':
            img_path = input("Enter image path: ").strip()
            if not os.path.exists(img_path):
                print("❌ Image not found!")
                continue

            result = predictor.predict_smoke_color(img_path)
            if result:
                predictor.display_detailed_results(result, img_path)

                viz_choice = input("📊 Visualize result graph? (y/n): ").strip().lower()
                if viz_choice == 'y':
                    predictor.visualize_prediction(img_path, result)
        elif choice == '2':
            print("Exiting application.")
            break
        else:
            print("❌ Invalid choice, try again.")


if __name__ == "__main__":
    main()
