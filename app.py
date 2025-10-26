import os
import json
import time
import requests
import pandas as pd
from flask import Flask, request, jsonify, render_template, redirect, url_for, session, flash, send_from_directory
from flask_cors import CORS
import sqlite3
import random
import math
from werkzeug.security import generate_password_hash, check_password_hash
from datetime import datetime, timedelta
from werkzeug.utils import secure_filename
import google.generativeai as genai
from PIL import Image
import re

# PyTorch imports
import torch
from torchvision import models, transforms

# ========== Flask App Initialization ==========
app = Flask(__name__)
app.secret_key = 'supersecret_foodgpt_2024'
app.config['UPLOAD_FOLDER'] = 'uploads'
app.config['MAX_CONTENT_LENGTH'] = 10 * 1024 * 1024  # 10MB max file size
app.config['SESSION_PERMANENT'] = False
app.config['SESSION_TYPE'] = 'filesystem'
CORS(app)

# Allowed image extensions
ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg', 'gif', 'webp'}

# ========== Directory Setup ==========
os.makedirs('templates', exist_ok=True)
os.makedirs('static', exist_ok=True)
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)

# ========== PyTorch Model Setup ==========
try:
    # Load pre-trained ResNet50 model
    resnet_model = models.resnet50(pretrained=True)
    resnet_model.eval()
    
    # Load Food-101 classes
    try:
        with open("food-101_classes.txt", "r") as f:
            food101_classes = [line.strip() for line in f.readlines()]
        print(f"✅ Loaded {len(food101_classes)} Food-101 classes")
        pytorch_model_available = True
    except FileNotFoundError:
        print("⚠️ Food-101 classes file not found. PyTorch model will not be available.")
        food101_classes = []
        pytorch_model_available = False
except Exception as e:
    print(f"❌ PyTorch model loading failed: {e}")
    pytorch_model_available = False

# Image preprocessing for PyTorch model
pytorch_preprocess = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])

def classify_food_with_pytorch(image_path):
    """Classify food image using PyTorch ResNet50 model"""
    if not pytorch_model_available or not food101_classes:
        return None, "PyTorch model not available"
    
    try:
        img = Image.open(image_path).convert("RGB")
        input_tensor = pytorch_preprocess(img).unsqueeze(0)
        
        with torch.no_grad():
            outputs = resnet_model(input_tensor)
            probabilities = torch.nn.functional.softmax(outputs, dim=1)
            confidence, predicted = probabilities.max(1)
            class_name = food101_classes[predicted[0]]
            confidence_value = confidence.item()
            
            return class_name, confidence_value
    except Exception as e:
        return None, str(e)

# ========== Gemini API Configuration ==========
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
gemini_configured = False
model = None
vision_model = None

def allowed_file(filename):
    """Check if file extension is allowed"""
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

if GEMINI_API_KEY and GEMINI_API_KEY.strip() != "":
    try:
        genai.configure(api_key=GEMINI_API_KEY)
        
        # List available models to find the right one
        available_models = []
        try:
            for m in genai.list_models():
                if 'generateContent' in m.supported_generation_methods:
                    available_models.append(m.name)
            print(f"Available models: {available_models}")
        except:
            pass
        
        # Try different models in order of preference
        models_to_try = [
            'gemini-2.0-flash',
            'gemini-1.5-flash',
            'gemini-1.5-pro',
            'gemini-pro'
        ]
        
        vision_models_to_try = [
            'gemini-2.0-flash',
            'gemini-1.5-flash',
            'gemini-1.5-pro',
            'gemini-pro-vision'
        ]
        
        # Configure text model
        for model_name in models_to_try:
            try:
                model = genai.GenerativeModel(model_name)
                test_response = model.generate_content("Hello")
                if test_response and hasattr(test_response, 'text') and test_response.text:
                    gemini_configured = True
                    print(f"✅ Gemini Text API configured successfully with {model_name}")
                    break
            except Exception as e:
                print(f"⚠️  Model {model_name} not available: {str(e)[:80]}")
                continue
        
        # Configure vision model
        for vision_model_name in vision_models_to_try:
            try:
                vision_model = genai.GenerativeModel(vision_model_name)
                print(f"✅ Gemini Vision API configured successfully with {vision_model_name}")
                break
            except Exception as e:
                print(f"⚠️  Vision Model {vision_model_name} not available: {str(e)[:80]}")
                continue
        
        if not gemini_configured:
            print("❌ No compatible Gemini model found")
            model = None
            
    except Exception as e:
        print(f"❌ Gemini API configuration error: {e}")
        model = None
        vision_model = None
else:
    print("⚠️  Gemini API key not configured")

if not gemini_configured:
    print("🔧 Using enhanced fallback mode for chatbot")

# ========== Database Setup ==========
DATABASE = 'food_gpt.db'

# Load the 10K restaurant dataset
try:
    restaurants_df = pd.read_csv('restaurants_dataset_10k.csv')
    menu_df = pd.read_csv('menu_dataset_10k.csv')
    print(f"✅ Loaded {len(restaurants_df)} restaurants and {len(menu_df)} menu items")
    print(f"📊 Cities available: {sorted(restaurants_df['city'].unique())}")
except FileNotFoundError:
    print("❌ Dataset files not found. Please run generate_restaurant_dataset.py first")
    restaurants_df = pd.DataFrame()
    menu_df = pd.DataFrame()

# ========== Helper Functions ==========

def extract_nutritional_info(text):
    """
    Extract nutritional information from AI response text
    Returns dict with calories, protein, carbs, fat
    """
    nutrition = {
        'calories': 'N/A',
        'protein': 'N/A',
        'carbs': 'N/A',
        'fat': 'N/A'
    }
    
    # Pattern to match: "Calories:** 450 kcal" or "**Calories:** 450" etc.
    patterns = {
        'calories': r'\*\*Calories:?\*\*\s*[~]?(\d+(?:,\d+)?)\s*(?:kcal|cal)?',
        'protein': r'\*\*Protein:?\*\*\s*[~]?(\d+(?:\.\d+)?)\s*g',
        'carbs': r'\*\*Carbohydrates:?\*\*\s*[~]?(\d+(?:\.\d+)?)\s*g',
        'fat': r'\*\*Fats?:?\*\*\s*[~]?(\d+(?:\.\d+)?)\s*g'
    }
    
    # Alternative patterns without markdown
    alt_patterns = {
        'calories': r'[Cc]alories:?\s*[~]?(\d+(?:,\d+)?)\s*(?:kcal|cal)?',
        'protein': r'[Pp]rotein:?\s*[~]?(\d+(?:\.\d+)?)\s*g',
        'carbs': r'[Cc]arbohydrates?:?\s*[~]?(\d+(?:\.\d+)?)\s*g',
        'fat': r'[Ff]ats?:?\s*[~]?(\d+(?:\.\d+)?)\s*g'
    }
    
    for key, pattern in patterns.items():
        match = re.search(pattern, text, re.IGNORECASE)
        if match:
            value = match.group(1).replace(',', '')
            if key == 'calories':
                nutrition[key] = f"{value} kcal"
            else:
                nutrition[key] = f"{value}g"
        else:
            # Try alternative pattern
            alt_match = re.search(alt_patterns[key], text, re.IGNORECASE)
            if alt_match:
                value = alt_match.group(1).replace(',', '')
                if key == 'calories':
                    nutrition[key] = f"{value} kcal"
                else:
                    nutrition[key] = f"{value}g"
    
    return nutrition

def get_user_location_from_ip():
    """Get user's real location using IP geolocation"""
    try:
        response = requests.get('http://ip-api.com/json/', timeout=5)
        if response.status_code == 200:
            data = response.json()
            lat = data.get('lat')
            lon = data.get('lon')
            city = data.get('city', 'Unknown')
            print(f"🌍 User location: {city} ({lat}, {lon})")
            return lat, lon, city
    except Exception as e:
        print(f"❌ IP location failed: {e}")
    return 12.9716, 77.5946, 'Bangalore'

def calculate_distance(lat1, lon1, lat2, lon2):
    """Calculate distance using Haversine formula"""
    R = 6371
    lat1_rad = math.radians(lat1)
    lat2_rad = math.radians(lat2)
    delta_lat = math.radians(lat2 - lat1)
    delta_lon = math.radians(lon2 - lon1)
    a = math.sin(delta_lat/2)**2 + math.cos(lat1_rad) * math.cos(lat2_rad) * math.sin(delta_lon/2)**2
    c = 2 * math.asin(math.sqrt(a))
    return R * c

def search_restaurants_in_dataset(location, cuisine_type="", limit=20):
    """Search restaurants from dataset"""
    if restaurants_df.empty or menu_df.empty:
        return []
    
    user_lat, user_lon, user_city = get_user_location_from_ip()
    city_restaurants = restaurants_df[restaurants_df['city'].str.lower() == location.lower()]
    
    if city_restaurants.empty:
        city_restaurants = restaurants_df[restaurants_df['city'].str.lower().str.contains(location.lower(), na=False)]
        if city_restaurants.empty:
            return []
    
    if cuisine_type:
        city_restaurants = city_restaurants[
            city_restaurants['cuisine_type'].str.lower().str.contains(cuisine_type.lower(), na=False)
        ]
    
    restaurants_with_distance = []
    
    for _, restaurant in city_restaurants.head(limit).iterrows():
        distance_km = calculate_distance(
            user_lat, user_lon,
            restaurant['latitude'], restaurant['longitude']
        )
        
        restaurant_menu = menu_df[menu_df['restaurant_id'] == restaurant['restaurant_id']]
        menu_items = []
        
        for _, menu_item in restaurant_menu.iterrows():
            menu_items.append({
                "name": menu_item['dish_name'],
                "description": menu_item['description'],
                "price": menu_item['price'],
                "calories": menu_item['calories'],
                "protein": menu_item['protein'],
                "carbs": menu_item['carbs'],
                "fat": menu_item['fat'],
                "is_healthy": menu_item['is_healthy'],
                "category": menu_item['category']
            })
        
        restaurant_data = {
            "id": f"dataset_{restaurant['restaurant_id']}",
            "name": restaurant['name'],
            "address": restaurant['address'],
            "phone": restaurant['phone'],
            "rating": restaurant['rating'],
            "cuisine_type": restaurant['cuisine_type'],
            "latitude": restaurant['latitude'],
            "longitude": restaurant['longitude'],
            "distance_km": round(distance_km, 2),
            "distance_display": f"{round(distance_km, 1)} km away",
            "price_level": restaurant['price_level'],
            "google_maps_url": f"https://www.google.com/maps/search/?api=1&query={restaurant['latitude']},{restaurant['longitude']}",
            "website": restaurant['website'],
            "photo_url": restaurant['photo_url'],
            "top_nutritional_dishes": menu_items[:3],
            "full_menu": menu_items,
            "menu_available": len(menu_items) > 0,
            "source": "10k-dataset"
        }
        restaurants_with_distance.append(restaurant_data)
    
    restaurants_with_distance.sort(key=lambda x: x['distance_km'])
    return restaurants_with_distance

def get_restaurant_full_menu(restaurant_id):
    """Get complete menu for a restaurant"""
    try:
        if restaurant_id.startswith('dataset_'):
            rest_id = int(restaurant_id.replace('dataset_', ''))
        else:
            rest_id = int(restaurant_id)
        
        restaurant_info = restaurants_df[restaurants_df['restaurant_id'] == rest_id]
        if restaurant_info.empty:
            return None, None, None
        
        restaurant = restaurant_info.iloc[0]
        restaurant_menu = menu_df[menu_df['restaurant_id'] == rest_id]
        
        menu_categories = {}
        for _, item in restaurant_menu.iterrows():
            category = item['category']
            if category not in menu_categories:
                menu_categories[category] = []
            
            menu_categories[category].append({
                "name": item['dish_name'],
                "description": item['description'],
                "price": item['price'],
                "calories": item['calories'],
                "protein": item['protein'],
                "carbs": item['carbs'],
                "fat": item['fat'],
                "is_healthy": item['is_healthy']
            })
        
        total_items = len(restaurant_menu)
        healthy_items = len(restaurant_menu[restaurant_menu['is_healthy'] == True])
        avg_calories = restaurant_menu['calories'].mean() if total_items > 0 else 0
        healthy_percentage = (healthy_items / total_items * 100) if total_items > 0 else 0
        
        restaurant_data = {
            "id": restaurant_id,
            "name": restaurant['name'],
            "address": restaurant['address'],
            "cuisine_type": restaurant['cuisine_type'],
            "rating": restaurant['rating'],
            "price_level": restaurant['price_level']
        }
        
        menu_summary = {
            "total_items": total_items,
            "healthy_items": healthy_items,
            "average_calories": round(avg_calories),
            "healthy_percentage": round(healthy_percentage)
        }
        
        return restaurant_data, menu_categories, menu_summary
        
    except Exception as e:
        print(f"❌ Error getting menu: {e}")
        return None, None, None

def get_db_connection():
    """Get database connection"""
    try:
        conn = sqlite3.connect(DATABASE)
        conn.row_factory = sqlite3.Row
        return conn
    except Exception as e:
        print(f"❌ Database connection error: {e}")
        return None

def init_db():
    """Initialize database with FIXED schema"""
    conn = get_db_connection()
    if not conn:
        return False
    
    try:
        # Drop and recreate favorites table to fix schema issues
        conn.execute('DROP TABLE IF EXISTS favorites')
        
        # Create users table
        conn.execute('''
            CREATE TABLE IF NOT EXISTS users (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                username TEXT UNIQUE NOT NULL,
                password TEXT NOT NULL,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        ''')
        
        # Create user profiles table with additional fields
        conn.execute('''
            CREATE TABLE IF NOT EXISTS user_profiles (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id INTEGER NOT NULL,
                email TEXT UNIQUE,
                age INTEGER,
                weight REAL,
                height REAL,
                gender TEXT,
                activity_level TEXT,
                photo_url TEXT,
                location TEXT,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                FOREIGN KEY (user_id) REFERENCES users (id)
            )
        ''')
        
        # Create weekly history table
        conn.execute('''
            CREATE TABLE IF NOT EXISTS weekly_history (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id INTEGER NOT NULL,
                week_start_date DATE NOT NULL,
                calories_consumed INTEGER DEFAULT 0,
                dishes_tried INTEGER DEFAULT 0,
                favorite_dishes INTEGER DEFAULT 0,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                FOREIGN KEY (user_id) REFERENCES users (id)
            )
        ''')
        
        # FIXED: Create favorites table with proper schema
        conn.execute('''
            CREATE TABLE favorites (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id INTEGER NOT NULL,
                recipe_id TEXT,
                title TEXT NOT NULL,
                restaurant_name TEXT DEFAULT '',
                restaurant_location TEXT DEFAULT '',
                calories TEXT DEFAULT 'N/A',
                carbs TEXT DEFAULT 'N/A',
                protein TEXT DEFAULT 'N/A',
                fat TEXT DEFAULT 'N/A',
                price TEXT DEFAULT 'N/A',
                tried BOOLEAN DEFAULT 0,
                saved_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                FOREIGN KEY (user_id) REFERENCES users (id)
            )
        ''')
        
        # Create default admin user if none exists
        user_count = conn.execute("SELECT COUNT(*) FROM users").fetchone()[0]
        if user_count == 0:
            hashed_password = generate_password_hash('admin123')
            conn.execute("INSERT INTO users (username, password) VALUES (?, ?)", ('admin', hashed_password))
            user_id = conn.execute('SELECT last_insert_rowid()').fetchone()[0]
            
            conn.execute('''
                INSERT INTO user_profiles (user_id, email, age, weight, height, location)
                VALUES (?, ?, ?, ?, ?, ?)
            ''', (user_id, 'admin@example.com', 30, 70.0, 175.0, 'Mumbai, India'))
            
            print("✅ Default admin user created")
        
        conn.commit()
        conn.close()
        print("✅ Database initialized successfully!")
        return True
        
    except Exception as e:
        print(f"❌ Database initialization failed: {e}")
        if conn:
            conn.close()
        return False

def calculate_daily_calories(weight, height, age, gender, activity_level):
    """
    Calculate daily calorie needs using Mifflin-St Jeor Equation
    """
    # Base metabolic rate (BMR) calculation
    if gender.lower() == 'male':
        bmr = 10 * float(weight) + 6.25 * float(height) - 5 * float(age) + 5
    else:
        bmr = 10 * float(weight) + 6.25 * float(height) - 5 * float(age) - 161
    
    # Activity factor
    activity_factors = {
        'sedentary': 1.2,
        'light': 1.375,
        'moderate': 1.55,
        'very': 1.725,
        'extra': 1.9
    }
    
    activity_factor = activity_factors.get(activity_level.lower(), 1.2)
    
    # Total daily energy expenditure (TDEE)
    tdee = bmr * activity_factor
    
    # For weight maintenance
    maintenance_calories = round(tdee)
    
    # For weight loss (500 calorie deficit)
    weight_loss_calories = round(tdee - 500)
    
    # For weight gain (500 calorie surplus)
    weight_gain_calories = round(tdee + 500)
    
    return {
        'maintenance': maintenance_calories,
        'weight_loss': weight_loss_calories,
        'weight_gain': weight_gain_calories,
        'bmr': round(bmr)
    }

def call_gemini_api(prompt):
    """Call Gemini API with fallback"""
    if not gemini_configured or not model:
        return get_enhanced_fallback_response(prompt)
    
    try:
        response = model.generate_content(prompt)
        if response and hasattr(response, 'text') and response.text:
            return response.text.strip()
        else:
            return get_enhanced_fallback_response(prompt)
    except Exception as e:
        print(f"❌ Gemini API error: {e}")
        return get_enhanced_fallback_response(prompt)

def analyze_food_image(image_path, diet_preference="any"):
    """Analyze food image using Gemini Vision API with PyTorch fallback"""
    # Try Gemini Vision API first
    if vision_model:
        try:
            # Open and prepare the image
            img = Image.open(image_path)
            
            # LAYER 1: Screen/UI Detection (Check if it's a screenshot first)
            screen_detection_prompt = """
            Look at this image very carefully. Answer ONLY with one word: SCREENSHOT or PHOTO

            Is this image:
            A) A SCREENSHOT of a computer screen, phone screen, app interface, website, or any digital display?
            B) A PHOTO of real-world objects taken with a camera?
            
            Screenshots have characteristics like:
            - Window frames, title bars, toolbars
            - UI elements (buttons, menus, forms)
            - Text-heavy layouts
            - Browser tabs or application interfaces
            - Perfectly straight edges and digital rendering
            
            Real photos have characteristics like:
            - Natural lighting and shadows
            - 3D depth and perspective
            - Physical textures
            - Real-world backgrounds
            
            Answer with ONE WORD ONLY:
            - SCREENSHOT (if it's a digital screen capture)
            - PHOTO (if it's a real photograph)
            """
            
            screen_check = vision_model.generate_content([screen_detection_prompt, img])
            screen_result = screen_check.text.strip().upper() if screen_check and hasattr(screen_check, 'text') else ""
            
            print(f"🖥️ Screen Detection: '{screen_result}'")
            
            # If it's a screenshot, immediately reject
            if "SCREENSHOT" in screen_result:
                return """**⚠️ Screenshot Detected - Not a Food Image**

This appears to be a **screenshot** of a digital interface (app, website, or software), not a photograph of real food.

**I can only analyze:**
- 📸 Real photographs of actual food
- 🍽️ Pictures of meals, dishes, or ingredients
- 🥗 Photos taken with a camera of physical food items

**This looks like:**
- A computer/phone screen capture
- An app interface or website
- Digital content or UI elements

**Please upload:**
✅ A real photo of food (taken with a camera)
✅ Clear image of meals, snacks, or ingredients
✅ Physical food items you want analyzed

Or ask me a nutrition question instead! 💬"""
            
            # LAYER 2: Detailed food detection (only if it's not a screenshot)
            food_detection_prompt = """
            You are examining a PHOTOGRAPH (not a screenshot). Determine if this photo contains REAL, PHYSICAL FOOD.
            
            REAL FOOD means:
            - Actual prepared meals or dishes you can eat
            - Raw ingredients (vegetables, fruits, meat, grains, etc.)
            - Beverages in glasses/cups (juice, coffee, smoothies)
            - Snacks, desserts, or baked goods
            - Food on plates, bowls, or cutting boards
            - Anything edible photographed in the real world
            
            NOT FOOD means:
            - Images of text, documents, or forms
            - Pictures of screens, monitors, or digital displays
            - People, animals, or objects
            - Empty plates or utensils without food
            - Anything not edible or not actual food
            
            Look very carefully at this image:
            1. Can you see PHYSICAL FOOD ITEMS?
            2. Are there plates, bowls, or containers with food?
            3. Is this a photograph of something you could actually eat?
            
            Answer with ONLY ONE WORD:
            - YES (if you clearly see real, physical food in the photo)
            - NO (if you do NOT see real food, or if you're uncertain)
            
            ONE WORD ONLY - NO EXPLANATION.
            """
            
            detection_response = vision_model.generate_content([food_detection_prompt, img])
            
            if not detection_response or not hasattr(detection_response, 'text'):
                return "❌ I couldn't analyze this image. Please try uploading a clearer photo."
            
            # Clean up the response
            detection_result = detection_response.text.strip().upper()
            detection_result = detection_result.replace('"', '').replace("'", "").replace(".", "").replace(",", "")
            
            print(f"🔍 Food Detection Result: '{detection_result}'")
            
            # Strict validation - must explicitly say YES
            if detection_result != "YES":
                return """**⚠️ No Food Detected in This Image**

I couldn't identify any **real food items** in this image.

**What I need to see:**
- 🍽️ Prepared meals and dishes
- 🥗 Raw ingredients (vegetables, fruits, meat)
- 🍹 Beverages in cups or glasses
- 🍰 Snacks, desserts, or baked goods
- 🥘 Food on plates, bowls, or containers

**For best results:**
✅ Take a clear photo of actual food
✅ Ensure good lighting
✅ Make food the main subject of the photo
✅ Get close enough to see the food clearly

**Alternative:** Describe the food to me and I'll provide nutritional information! 💬"""
            
            # LAYER 3: Final verification before detailed analysis
            verification_prompt = """
            Before I provide nutritional analysis, I need to confirm this is real food.
            
            Answer these questions with YES or NO:
            1. Is this a photograph of PHYSICAL, REAL-WORLD food (not a screen/UI)?
            2. Can you see prepared dishes, ingredients, or edible items?
            3. Would a nutrition expert be able to analyze the food in this image?
            
            If ALL three answers are YES, respond with: CONFIRMED
            If ANY answer is NO, respond with: NOT_FOOD
            
            ONE WORD ONLY.
            """
            
            verification = vision_model.generate_content([verification_prompt, img])
            verify_result = verification.text.strip().upper() if verification and hasattr(verification, 'text') else ""
            
            print(f"✅ Final Verification: '{verify_result}'")
            
            if "NOT_FOOD" in verify_result or "CONFIRMED" not in verify_result:
                return """**⚠️ Unable to Analyze This Image**

After careful review, I cannot identify analyzable food in this image.

**Common issues:**
- Image might be a screenshot or digital content
- Food items not clearly visible
- Image quality too low
- No food present in the frame

**Please upload:**
- A clear, real photograph of food
- Good lighting and focus
- Food as the main subject

Or feel free to ask me any nutrition questions! 🍎"""
            
            print("✅ Food confirmed! Proceeding with nutritional analysis...")
            
            # DETAILED ANALYSIS (only after passing all checks)
            detailed_prompt = f"""You have confirmed this is a REAL FOOD photograph. Provide detailed nutritional analysis.

**Diet Preference:** {diet_preference}

Analyze this food comprehensively. IMPORTANT: You MUST provide specific numeric values for calories, protein, carbs, and fats in this EXACT format:

## 1. 🍽️ Food Identification
- Name each food item visible
- Estimated portion sizes
- Cooking method
- Cuisine type

## 2. 📊 Nutritional Breakdown (per serving)
**Calories:** [NUMBER] kcal
**Protein:** [NUMBER] g
**Carbohydrates:** [NUMBER] g (Fiber: [NUMBER] g, Sugar: [NUMBER] g)
**Fats:** [NUMBER] g (Saturated: [NUMBER] g, Unsaturated: [NUMBER] g)
**Sodium:** [NUMBER] mg
**Key Vitamins/Minerals:** (list main ones)

## 3. 💚 Health Assessment
- **Health Score:** ___/10 (explain rating)
- **Diet Compatibility:** {diet_preference} diet
- **Improvements:** How to make it healthier
- **Allergens:** Potential allergens present
- **Best for:** Who should eat this meal

## 4. 🕐 Meal Context
- **Ideal timing:** Breakfast/Lunch/Dinner/Snack
- **Portion check:** Is amount appropriate?
- **Pairs well with:** Complementary foods

## 5. 👨‍🍳 Recipe Suggestions
- **Similar dishes:** 2-3 alternatives
- **Quick recipe:** Brief steps to prepare
- **Cooking tips:** Enhance flavor and nutrition

## 6. 🌟 Health Benefits
- **Key benefits:** Main nutritional advantages
- **Diet fit:** Role in balanced eating
- **Watch out:** Any concerns (sodium, sugar, etc.)

CRITICAL: Make sure to include specific numbers for Calories, Protein, Carbohydrates, and Fats in section 2!"""

            response = vision_model.generate_content([detailed_prompt, img])
            
            if response and hasattr(response, 'text') and response.text:
                return response.text.strip()
            else:
                # Fall back to PyTorch model if Gemini fails
                pass
                
        except Exception as e:
            error_msg = str(e)
            print(f"❌ Vision API error: {error_msg}")
            
            if "quota" in error_msg.lower() or "limit" in error_msg.lower():
                return """**⚠️ API Usage Limit Reached**

The image analysis service has temporarily reached its limit.

**Options:**
- Wait a few minutes and try again
- Describe the food and I'll provide info
- Ask me any nutrition questions!"""
    
    # Fall back to PyTorch model
    print("🔄 Falling back to PyTorch model for image analysis")
    class_name, confidence_or_error = classify_food_with_pytorch(image_path)
    
    if isinstance(class_name, str):
        # Check if we got a confidence value or an error
        if isinstance(confidence_or_error, float):
            confidence = confidence_or_error
            if confidence < 0.5:
                return """**⚠️ Food Not Recognized**

I couldn't confidently identify the food in this image.

**Tips:**
- Ensure the food is clearly visible
- Use good lighting
- Try a different angle

Or describe the food to me! 💬"""
            
            return f"""**Food Classification (PyTorch Model)**
            
I've identified this food as: **{class_name}**

**Confidence:** {round(confidence * 100)}%

Unfortunately, detailed nutritional analysis is not available with this method. 

For detailed analysis, please:
- Describe the food to me in text
- Try again when the Gemini Vision API is available

**What I can tell you:**
- This appears to be: {class_name}
- Based on Food-101 dataset

Ask me about nutrition for {class_name}! 🍎"""
        else:
            # We got an error message
            return f"❌ PyTorch model error: {confidence_or_error}"
    else:
        # class_name is None, indicating an error
        error_msg = confidence_or_error if confidence_or_error else "Unknown error"
        return f"❌ PyTorch model failed: {error_msg}"

def get_enhanced_fallback_response(user_input):
    """Enhanced fallback responses with nutritional data"""
    user_input_lower = user_input.lower()
    
    # Common food nutrition database for fallback
    common_foods = {
        'chicken breast': {'calories': '165', 'protein': '31', 'carbs': '0', 'fat': '3.6'},
        'brown rice': {'calories': '216', 'protein': '5', 'carbs': '45', 'fat': '1.8'},
        'broccoli': {'calories': '55', 'protein': '3.7', 'carbs': '11', 'fat': '0.6'},
        'salmon': {'calories': '206', 'protein': '22', 'carbs': '0', 'fat': '12'},
        'oatmeal': {'calories': '389', 'protein': '16.9', 'carbs': '66', 'fat': '6.9'},
        'banana': {'calories': '105', 'protein': '1.3', 'carbs': '27', 'fat': '0.4'},
        'egg': {'calories': '155', 'protein': '13', 'carbs': '1.1', 'fat': '11'},
        'yogurt': {'calories': '59', 'protein': '10', 'carbs': '3.6', 'fat': '0.4'},
        'avocado': {'calories': '160', 'protein': '2', 'carbs': '8.5', 'fat': '14.7'},
        'quinoa': {'calories': '222', 'protein': '8.1', 'carbs': '39', 'fat': '3.6'},
        'sweet potato': {'calories': '86', 'protein': '1.6', 'carbs': '20', 'fat': '0.1'},
        'spinach': {'calories': '23', 'protein': '2.9', 'carbs': '3.6', 'fat': '0.4'},
        'almonds': {'calories': '579', 'protein': '21', 'carbs': '22', 'fat': '50'},
        'apple': {'calories': '95', 'protein': '0.5', 'carbs': '25', 'fat': '0.3'},
        'tuna': {'calories': '132', 'protein': '28', 'carbs': '0', 'fat': '1.3'},
        'lentils': {'calories': '230', 'protein': '18', 'carbs': '40', 'fat': '0.8'},
        'pasta': {'calories': '371', 'protein': '13', 'carbs': '74', 'fat': '1.5'},
        'bread': {'calories': '265', 'protein': '9', 'carbs': '49', 'fat': '3.2'},
        'milk': {'calories': '149', 'protein': '7.7', 'carbs': '11.7', 'fat': '8'},
        'cheese': {'calories': '402', 'protein': '25', 'carbs': '1.3', 'fat': '33'},
    }
    
    # Check if user is asking about a specific food
    for food_name, nutrition in common_foods.items():
        if food_name in user_input_lower:
            return f"""**Nutritional Information: {food_name.title()} 🥗**

**Per 100g serving:**
- **Calories:** {nutrition['calories']} kcal
- **Protein:** {nutrition['protein']}g
- **Carbohydrates:** {nutrition['carbs']}g
- **Fat:** {nutrition['fat']}g

**Health Benefits:**
- Great source of essential nutrients
- Fits well in balanced diets
- Can be prepared in multiple ways

**Cooking Tips:**
- Pair with vegetables for complete meal
- Control portion sizes
- Choose healthy cooking methods

Need more detailed info? Ask me specific questions! 💬"""
    
    nutrition_responses = {
        'calorie': """**Understanding Calories 🔥**

Calories measure food energy. Daily needs:
- Women: 1,800-2,400 calories
- Men: 2,200-3,000 calories
- Active individuals: Add 300-500 calories

**Nutrient-Dense Choices:**
- Fruits & vegetables (low cal, high nutrients)
- Lean proteins (chicken, fish, legumes)
- Whole grains (oats, brown rice, quinoa)""",

        'protein': """**Protein Power Guide 💪**

**Excellent Sources:**
- Animal: Chicken (31g/100g), fish, eggs, Greek yogurt
- Plant: Lentils (18g/100g), tofu, chickpeas, quinoa

**Daily Requirements:**
- Sedentary: 0.8g per kg body weight
- Active: 1.2-1.7g per kg body weight""",

        'healthy': """**Healthy Eating Made Simple 🥗**

**Core Principles:**
1. Balance - All food groups in moderation
2. Color - Eat rainbow of fruits/vegetables
3. Hydration - 8+ glasses water daily

**Smart Swaps:**
- White → Whole grain bread/pasta
- Fried → Baked/grilled/steamed""",

        'recipe': """**Quick & Nutritious Recipes 👨‍🍳**

**Mediterranean Bowl:**
- Base: Quinoa or brown rice
- Protein: Grilled chicken or chickpeas
- Veggies: Cucumber, tomato, bell peppers

**Power Smoothie:**
- 1 cup spinach/kale
- 1 banana + berries
- Protein powder + almond milk""",

        'weight': """**Healthy Weight Management ⚖️**

**Sustainable Approach:**
- Consistency over perfection
- Portion awareness
- Regular meals
- 30+ minutes daily activity
- 7-9 hours sleep""",

        'vitamin': """**Essential Nutrients Guide 🌟**

**Key Vitamins:**
- Vitamin C - Citrus, bell peppers
- Vitamin D - Sunlight, fatty fish
- Iron - Spinach, lentils
- Calcium - Dairy, leafy greens"""
    }
    
    for keyword, response in nutrition_responses.items():
        if keyword in user_input_lower:
            return response
    
    return """**FoodGPT Nutrition Assistant** 🍎

I help with food and nutrition questions!

**What I can assist with:**
- 📊 Nutritional guidance
- 🍽️ Recipe & meal planning
- 🥗 Healthy eating habits
- 💪 Fitness nutrition
- 🌱 Special diets
- 📸 Food image analysis

Ask me anything about nutrition! 🥑"""

# ========== ROUTES ==========

@app.route('/', methods=['GET', 'POST'])
def index():
    if request.method == 'POST':
        username = request.form.get('username')
        password = request.form.get('password')

        conn = get_db_connection()
        if conn:
            try:
                user = conn.execute('SELECT * FROM users WHERE username = ?', (username,)).fetchone()
                if user and check_password_hash(user['password'], password):
                    session['username'] = user['username']
                    session['user_id'] = user['id']
                    conn.close()
                    return redirect(url_for('landing'))
                else:
                    error = "Invalid username or password"
                    conn.close()
                    return render_template('login.html', error=error)
            except Exception as e:
                conn.close()
                error = "Login failed"
                return render_template('login.html', error=error)
        else:
            error = "Database error"
            return render_template('login.html', error=error)

    if 'username' in session:
        return redirect(url_for('landing'))
    return render_template('login.html')

@app.route('/login', methods=['GET', 'POST'])
def login():
    if 'username' in session:
        return redirect(url_for('landing'))
        
    if request.method == 'POST':
        username = request.form.get('username', '').strip()
        password = request.form.get('password', '')
        
        if not username or not password:
            flash('Please provide both username and password', 'error')
        else:
            conn = get_db_connection()
            if conn:
                try:
                    user = conn.execute('SELECT * FROM users WHERE username = ?', (username,)).fetchone()
                    if user and check_password_hash(user['password'], password):
                        session['username'] = user['username']
                        session['user_id'] = user['id']
                        flash('Login successful!', 'success')
                        conn.close()
                        return redirect(url_for('landing'))
                    else:
                        flash('Invalid username or password', 'error')
                except Exception as e:
                    flash('Login failed', 'error')
                finally:
                    conn.close()
    
    return render_template('login.html')

@app.route('/landing')
def landing():
    if 'username' not in session:
        return redirect(url_for('login'))
    return render_template('landing.html')

@app.route('/find_restaurants')
def find_restaurants():
    if 'username' not in session:
        return redirect(url_for('login'))
    return render_template('restaurants.html')

@app.route('/ask_gpt')
def ask_gpt():
    if 'username' not in session:
        return redirect(url_for('login'))
    return render_template('chat.html')

@app.route('/dashboard')
def dashboard():
    if 'username' not in session:
        return redirect(url_for('login'))
    return render_template('dashboard.html')

@app.route('/profile', methods=['GET', 'POST'])
def profile():
    if 'username' not in session:
        return redirect(url_for('login'))
    
    user_id = session.get('user_id')
    conn = get_db_connection()
    
    if request.method == 'POST':
        try:
            # Get form data
            email = request.form.get('email', '').strip()
            age = request.form.get('age', '').strip()
            weight = request.form.get('weight', '').strip()
            height = request.form.get('height', '').strip()
            gender = request.form.get('gender', '').strip()
            activity_level = request.form.get('activity_level', '').strip()
            location = request.form.get('location', '').strip()
            
            # Update profile
            conn.execute('''
                UPDATE user_profiles 
                SET email = ?, age = ?, weight = ?, height = ?, gender = ?, activity_level = ?, location = ?
                WHERE user_id = ?
            ''', (email, age, weight, height, gender, activity_level, location, user_id))
            
            conn.commit()
            flash('Profile updated successfully!', 'success')
            
        except Exception as e:
            conn.rollback()
            flash(f'Error updating profile: {str(e)}', 'error')
    
    # Get current profile data
    profile = conn.execute(
        'SELECT * FROM user_profiles WHERE user_id = ?',
        (user_id,)
    ).fetchone()
    
    conn.close()
    
    return render_template('profile.html', profile=profile)

@app.route('/logout')
def logout():
    session.clear()
    flash('You have been logged out.', 'info')
    return redirect(url_for('login'))

@app.route('/static/<path:filename>')
def static_files(filename):
    return send_from_directory('static', filename)

# ========== API ROUTES ==========

@app.route('/search_restaurants', methods=['POST'])
def search_restaurants():
    """Search restaurants"""
    if 'username' not in session:
        return jsonify({"error": "Authentication required"}), 401
        
    try:
        data = request.get_json()
        if not data:
            return jsonify({"error": "No data provided"}), 400
        
        location = data.get('location', '').strip()
        cuisine_type = data.get('cuisine_type', '').strip()
        
        if not location:
            return jsonify({"error": "Location is required"}), 400
        
        if restaurants_df.empty or menu_df.empty:
            return jsonify({"error": "Dataset not loaded. Please upload datasets."}), 500
        
        restaurants = search_restaurants_in_dataset(location, cuisine_type, 20)
        
        if not restaurants:
            available_cities = sorted(restaurants_df['city'].unique()) if not restaurants_df.empty else []
            return jsonify({
                "restaurants": [],
                "total_found": 0,
                "error": f"No restaurants found for {location}",
                "available_cities": available_cities
            })
        
        return jsonify({
            "restaurants": restaurants,
            "total_found": len(restaurants),
            "location_searched": location
        })
        
    except Exception as e:
        print(f"❌ Search error: {e}")
        return jsonify({"error": "Search failed"}), 500

@app.route('/api/restaurant/<restaurant_id>/menu', methods=['GET'])
def get_restaurant_menu(restaurant_id):
    """Get restaurant menu"""
    if 'username' not in session:
        return jsonify({"error": "Authentication required"}), 401
    
    try:
        restaurant_data, menu_categories, menu_summary = get_restaurant_full_menu(restaurant_id)
        
        if not restaurant_data:
            return jsonify({"error": "Restaurant not found"}), 404
        
        return jsonify({
            "restaurant": restaurant_data,
            "menu": menu_categories,
            "menu_summary": menu_summary
        })
        
    except Exception as e:
        print(f"❌ Menu error: {e}")
        return jsonify({"error": "Failed to fetch menu"}), 500

@app.route('/api/chat', methods=['POST'])
def api_chat():
    """Chat API with nutritional info extraction"""
    if 'username' not in session:
        return jsonify({"error": "Authentication required"}), 401
        
    try:
        data = request.get_json()
        if not data:
            return jsonify({"error": "No message received"}), 400
        
        user_input = data.get("message", "").strip()
        diet = data.get("diet", "any")
        
        if not user_input:
            return jsonify({"error": "Please provide a message"}), 400
        
        enhanced_prompt = f"""You are FoodGPT, a nutrition assistant.

User's Diet Preference: {diet}
        
User: {user_input}

Provide helpful, accurate nutritional advice with:
- Direct answer to their question
- Practical tips
- Health benefits
- Recipe ideas if relevant
- Consider their {diet} diet preference

IMPORTANT: When providing nutritional information about food, ALWAYS include specific numeric values in this format:
**Calories:** [NUMBER] kcal
**Protein:** [NUMBER] g
**Carbohydrates:** [NUMBER] g
**Fats:** [NUMBER] g

Use markdown formatting and emojis for engagement."""
        
        if gemini_configured:
            response_text = call_gemini_api(enhanced_prompt)
            source = "gemini-ai"
        else:
            response_text = get_enhanced_fallback_response(user_input)
            source = "fallback"
        
        # Extract nutritional information from the response
        nutrition_data = extract_nutritional_info(response_text)
        
        return jsonify({
            "response": response_text,
            "status": "success",
            "source": source,
            "nutrition": nutrition_data  # Include extracted nutrition data
        })
        
    except Exception as e:
        print(f"❌ Chat error: {e}")
        return jsonify({"error": "Chat failed"}), 500

@app.route('/api/analyze-image', methods=['POST'])
def analyze_image():
    """Analyze uploaded food image"""
    if 'username' not in session:
        return jsonify({"error": "Authentication required"}), 401
    
    try:
        # Check if image file is present
        if 'image' not in request.files:
            return jsonify({"error": "No image file provided"}), 400
        
        file = request.files['image']
        
        # Check if file is selected
        if file.filename == '':
            return jsonify({"error": "No file selected"}), 400
        
        # Check file extension
        if not allowed_file(file.filename):
            return jsonify({"error": "Invalid file type. Please upload PNG, JPG, JPEG, GIF, or WEBP"}), 400
        
        # Get diet preference
        diet = request.form.get('diet', 'any')
        
        # Secure the filename and save
        filename = secure_filename(file.filename)
        timestamp = int(time.time())
        unique_filename = f"{timestamp}_{filename}"
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], unique_filename)
        
        file.save(filepath)
        print(f"📸 Image saved: {filepath}")
        
        # Analyze the image
        analysis = analyze_food_image(filepath, diet)
        
        # Extract nutritional information from the analysis
        nutrition_data = extract_nutritional_info(analysis)
        
        # Optional: Delete the file after analysis to save space
        try:
            os.remove(filepath)
            print(f"🗑️  Deleted temporary file: {filepath}")
        except:
            pass
        
        return jsonify({
            "response": analysis,
            "status": "success",
            "source": "gemini-vision" if vision_model else "pytorch-model",
            "nutrition": nutrition_data  # Include extracted nutrition data
        })
        
    except Exception as e:
        print(f"❌ Image analysis error: {e}")
        return jsonify({"error": f"Image analysis failed: {str(e)}"}), 500

@app.route('/api/favorites', methods=['POST'])
def add_favorite():
    """Add to favorites with proper validation"""
    if 'username' not in session:
        return jsonify({"error": "Authentication required"}), 401
    
    try:
        data = request.get_json()
        if not data:
            return jsonify({"error": "No data provided"}), 400
        
        print(f"📥 Received favorite data: {data}")  # Debug log
        
        title = data.get("title", "").strip()
        restaurant_name = data.get("restaurant_name", "").strip()
        restaurant_location = data.get("restaurant_location", "").strip()
        
        def safe_str(value):
            if value in [None, "", "undefined", "null"]:
                return "N/A"
            return str(value)
        
        # Get nutritional values with proper validation
        calories = safe_str(data.get("calories"))
        carbs = safe_str(data.get("carbs"))
        protein = safe_str(data.get("protein"))
        fat = safe_str(data.get("fat"))
        price = safe_str(data.get("price"))
        
        print(f"📊 Nutritional data - Calories: {calories}, Protein: {protein}, Carbs: {carbs}, Fat: {fat}")  # Debug log
        
        if not title:
            return jsonify({"error": "Dish title is required"}), 400
        
        user_id = session.get('user_id')
        conn = get_db_connection()
        
        if not conn:
            return jsonify({"error": "Database error"}), 500
        
        try:
            existing = conn.execute(
                "SELECT * FROM favorites WHERE user_id = ? AND title = ?", 
                (user_id, title)
            ).fetchone()
            
            if existing:
                conn.close()
                return jsonify({
                    "success": True,
                    "message": "Already in favorites!",
                    "already_exists": True
                })
            
            conn.execute("""
                INSERT INTO favorites (user_id, recipe_id, title, restaurant_name, 
                                    restaurant_location, calories, carbs, protein, fat, price, tried)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (user_id, str(int(time.time())), title, restaurant_name, restaurant_location,
                calories, carbs, protein, fat, price, False))
            
            conn.commit()
            conn.close()
            
            print(f"✅ Added favorite: {title} with nutrition data")
            
            return jsonify({
                "success": True,
                "message": "Added to favorites!",
                "already_exists": False,
                "nutrition": {
                    "calories": calories,
                    "protein": protein,
                    "carbs": carbs,
                    "fat": fat
                }
            })
            
        except Exception as e:
            if conn:
                conn.rollback()
                conn.close()
            print(f"❌ DB error: {e}")
            return jsonify({"error": f"Database error: {str(e)}"}), 500
            
    except Exception as e:
        print(f"❌ Add favorite error: {e}")
        return jsonify({"error": str(e)}), 500

@app.route('/api/favorites/list', methods=['GET', 'POST'])
@app.route('/api/favorites', methods=['GET'])
def get_favorites():
    """Get user's favorites - supports GET"""
    if 'username' not in session:
        return jsonify({"error": "Authentication required"}), 401
    
    try:
        user_id = session.get('user_id')
        conn = get_db_connection()
        
        if not conn:
            return jsonify({"error": "Database error"}), 500
        
        favorites = conn.execute(
            "SELECT * FROM favorites WHERE user_id = ? ORDER BY saved_at DESC", 
            (user_id,)
        ).fetchall()
        
        conn.close()
        
        favorites_list = []
        for fav in favorites:
            favorites_list.append({
                "id": fav['id'],
                "recipe_id": fav['recipe_id'],
                "title": fav['title'],
                "restaurant_name": fav['restaurant_name'] or '',
                "restaurant_location": fav['restaurant_location'] or '',
                "calories": fav['calories'],
                "carbs": fav['carbs'],
                "protein": fav['protein'],
                "fat": fav['fat'],
                "price": fav['price'],
                "tried": bool(fav['tried']),
                "saved_at": fav['saved_at']
            })
        
        return jsonify({
            "success": True,
            "favorites": favorites_list,
            "total": len(favorites_list)
        })
        
    except Exception as e:
        print(f"❌ Get favorites error: {e}")
        return jsonify({"error": str(e)}), 500

@app.route('/api/favorites/<int:favorite_id>', methods=['DELETE'])
def delete_favorite(favorite_id):
    """Delete a favorite"""
    if 'username' not in session:
        return jsonify({"error": "Authentication required"}), 401
    
    try:
        user_id = session.get('user_id')
        conn = get_db_connection()
        
        if not conn:
            return jsonify({"error": "Database error"}), 500
        
        conn.execute(
            "DELETE FROM favorites WHERE id = ? AND user_id = ?",
            (favorite_id, user_id)
        )
        conn.commit()
        conn.close()
        
        return jsonify({
            "success": True,
            "message": "Removed from favorites"
        })
        
    except Exception as e:
        print(f"❌ Delete error: {e}")
        return jsonify({"error": str(e)}), 500

@app.route('/api/favorites/<int:favorite_id>/toggle_tried', methods=['POST'])
@app.route('/api/favorites/<int:favorite_id>/tried', methods=['POST'])
def toggle_tried(favorite_id):
    """Toggle tried status and update weekly calories"""
    if 'username' not in session:
        return jsonify({"error": "Authentication required"}), 401
    
    try:
        user_id = session.get('user_id')
        conn = get_db_connection()
        
        if not conn:
            return jsonify({"error": "Database error"}), 500
        
        # Get current favorite record
        favorite = conn.execute(
            "SELECT * FROM favorites WHERE id = ? AND user_id = ?",
            (favorite_id, user_id)
        ).fetchone()
        
        if not favorite:
            conn.close()
            return jsonify({"error": "Favorite not found"}), 404
        
        # Toggle tried status
        new_tried = not bool(favorite['tried'])
        
        # Update favorites table
        conn.execute(
            "UPDATE favorites SET tried = ? WHERE id = ? AND user_id = ?",
            (new_tried, favorite_id, user_id)
        )
        
        # If marking as tried, add calories to weekly history
        if new_tried:
            # Get calories from favorite - improved parsing
            cal_str = favorite['calories']
            calories = 0
            
            if cal_str and cal_str != 'N/A':
                try:
                    # Extract numeric value from calories string
                    # Handle formats like "450 kcal", "450", "450kcal"
                    import re
                    cal_match = re.search(r'(\d+)', cal_str)
                    if cal_match:
                        calories = int(cal_match.group(1))
                except:
                    pass
            
            # Get current week start date (Monday)
            today = datetime.now()
            week_start = today - timedelta(days=today.weekday())
            week_start_date = week_start.date()
            
            # Check if weekly record exists for this week
            week_record = conn.execute(
                "SELECT * FROM weekly_history WHERE user_id = ? AND week_start_date = ?",
                (user_id, week_start_date)
            ).fetchone()
            
            if week_record:
                # Update existing weekly record
                conn.execute(
                    """UPDATE weekly_history 
                       SET calories_consumed = calories_consumed + ?,
                           dishes_tried = dishes_tried + 1,
                           favorite_dishes = favorite_dishes + 1
                       WHERE id = ?""",
                    (calories, week_record['id'])
                )
            else:
                # Create new weekly record
                conn.execute(
                    """INSERT INTO weekly_history 
                       (user_id, week_start_date, calories_consumed, dishes_tried, favorite_dishes)
                       VALUES (?, ?, ?, ?, ?)""",
                    (user_id, week_start_date, calories, 1, 1)
                )
        
        conn.commit()
        conn.close()
        
        return jsonify({
            "success": True,
            "message": f"Marked as {'tried' if new_tried else 'not tried'}!",
            "tried": new_tried,
            "calories_added": calories if new_tried else 0
        })
        
    except Exception as e:
        print(f"❌ Toggle error: {e}")
        return jsonify({"error": str(e)}), 500

@app.route('/api/dashboard/stats', methods=['GET'])
def get_dashboard_stats():
    """Get dashboard statistics"""
    if 'username' not in session:
        return jsonify({"error": "Authentication required"}), 401
    
    try:
        user_id = session.get('user_id')
        conn = get_db_connection()
        
        if not conn:
            return jsonify({"error": "Database error"}), 500
        
        total_favorites = conn.execute(
            "SELECT COUNT(*) as count FROM favorites WHERE user_id = ?",
            (user_id,)
        ).fetchone()['count']
        
        tried_count = conn.execute(
            "SELECT COUNT(*) as count FROM favorites WHERE user_id = ? AND tried = 1",
            (user_id,)
        ).fetchone()['count']
        
        favorites = conn.execute(
            "SELECT calories FROM favorites WHERE user_id = ?",
            (user_id,)
        ).fetchall()
        
        total_calories = 0
        for fav in favorites:
            cal_str = fav['calories']
            if cal_str and cal_str != 'N/A':
                try:
                    cal_val = ''.join(filter(str.isdigit, cal_str))
                    if cal_val:
                        total_calories += int(cal_val)
                except:
                    pass
        
        conn.close()
        
        return jsonify({
            "success": True,
            "stats": {
                "total_favorites": total_favorites,
                "tried_count": tried_count,
                "total_calories": total_calories,
                "avg_calories": round(total_calories / total_favorites) if total_favorites > 0 else 0
            }
        })
        
    except Exception as e:
        print(f"❌ Dashboard stats error: {e}")
        return jsonify({"error": str(e)}), 500

@app.route('/api/dashboard/weekly', methods=['GET'])
def get_weekly_data():
    """Get weekly calorie data for chart"""
    if 'username' not in session:
        return jsonify({"error": "Authentication required"}), 401
    
    try:
        user_id = session.get('user_id')
        conn = get_db_connection()
        
        if not conn:
            return jsonify({"error": "Database error"}), 500
        
        # Get weekly history data
        weekly_data = conn.execute("""
            SELECT 
                week_start_date,
                calories_consumed,
                dishes_tried,
                favorite_dishes
            FROM weekly_history 
            WHERE user_id = ? 
            ORDER BY week_start_date DESC
            LIMIT 8
        """, (user_id,)).fetchall()
        
        conn.close()
        
        # Format data for chart
        chart_data = []
        for week in weekly_data:
            chart_data.append({
                'week': week['week_start_date'],
                'calories': week['calories_consumed'],
                'dishes': week['dishes_tried'],
                'favorites': week['favorite_dishes']
            })
        
        # If no data, create empty entries for last 4 weeks
        if not chart_data:
            today = datetime.now()
            for i in range(4):
                week_date = today - timedelta(weeks=i)
                chart_data.append({
                    'week': week_date.strftime('%Y-%m-%d'),
                    'calories': 0,
                    'dishes': 0,
                    'favorites': 0
                })
        
        return jsonify({
            "success": True,
            "weekly_data": chart_data
        })
        
    except Exception as e:
        print(f"❌ Weekly data error: {e}")
        return jsonify({"error": str(e)}), 500

@app.route('/api/diet_recommendations', methods=['GET'])
def get_diet_recommendations():
    """Get diet recommendations based on user profile"""
    if 'username' not in session:
        return jsonify({"error": "Authentication required"}), 401
    
    try:
        user_id = session.get('user_id')
        conn = get_db_connection()
        
        if not conn:
            return jsonify({"error": "Database error"}), 500
        
        # Get user profile
        profile = conn.execute(
            'SELECT * FROM user_profiles WHERE user_id = ?',
            (user_id,)
        ).fetchone()
        
        # FIXED: Check if profile exists and has all required fields
        if not profile:
            conn.close()
            return jsonify({
                "error": "Profile not found",
                "message": "Please create your profile first"
            }), 404
        
        # FIXED: Safely access profile fields with proper validation
        profile_dict = dict(profile) if profile else {}
        
        # Check if all required fields are present and valid
        required_fields = ['weight', 'height', 'age', 'gender', 'activity_level']
        missing_fields = []
        
        for field in required_fields:
            if field not in profile_dict or profile_dict[field] is None or profile_dict[field] == '':
                missing_fields.append(field)
        
        if missing_fields:
            conn.close()
            return jsonify({
                "error": "Incomplete profile information",
                "message": f"Please update your profile with: {', '.join(missing_fields)}",
                "missing_fields": missing_fields
            }), 400
        
        # Calculate daily calorie needs
        calorie_needs = calculate_daily_calories(
            profile_dict['weight'], 
            profile_dict['height'], 
            profile_dict['age'], 
            profile_dict['gender'], 
            profile_dict['activity_level']
        )
        
        # Get today's calorie consumption
        today = datetime.now().date()
        
        # Get all favorites marked as tried today
        today_favorites = conn.execute('''
            SELECT calories FROM favorites 
            WHERE user_id = ? AND tried = 1 AND DATE(saved_at) = ?
        ''', (user_id, today)).fetchall()
        
        today_calories = 0
        for fav in today_favorites:
            cal_str = fav['calories']
            if cal_str and cal_str != 'N/A':
                try:
                    # Extract numeric value from calories string
                    import re
                    cal_match = re.search(r'(\d+)', cal_str)
                    if cal_match:
                        today_calories += int(cal_match.group(1))
                except:
                    pass
        
        conn.close()
        
        # Determine status and recommendations
        status = "normal"
        recommendations = []
        
        if today_calories > calorie_needs['maintenance']:
            status = "exceeded"
            recommendations = [
                "You've exceeded your daily calorie maintenance level.",
                "Tomorrow, consider lighter meals with more vegetables and lean protein.",
                "Increase physical activity to burn extra calories.",
                "Drink plenty of water to help with digestion."
            ]
        elif today_calories > calorie_needs['weight_loss']:
            status = "maintenance"
            recommendations = [
                "You're within your maintenance calorie range.",
                "Continue with balanced meals including protein, carbs, and healthy fats.",
                "Include at least 5 servings of fruits and vegetables."
            ]
        else:
            status = "deficit"
            recommendations = [
                "You're below your recommended calorie intake.",
                "Ensure you're eating enough to meet your energy needs.",
                "Consider nutrient-dense foods if trying to lose weight.",
                "Don't skip meals as it can lead to overeating later."
            ]
        
        return jsonify({
            "success": True,
            "calorie_needs": calorie_needs,
            "today_calories": today_calories,
            "status": status,
            "recommendations": recommendations,
            "profile": {
                "weight": profile_dict['weight'],
                "height": profile_dict['height'],
                "age": profile_dict['age'],
                "gender": profile_dict['gender'],
                "activity_level": profile_dict['activity_level']
            }
        })
        
    except Exception as e:
        print(f"❌ Diet recommendations error: {e}")
        return jsonify({"error": str(e)}), 500

@app.route('/api/daily_calories', methods=['GET'])
def get_daily_calories():
    """Get daily calorie consumption for the last 7 days"""
    if 'username' not in session:
        return jsonify({"error": "Authentication required"}), 401
    
    try:
        user_id = session.get('user_id')
        conn = get_db_connection()
        
        if not conn:
            return jsonify({"error": "Database error"}), 500
        
        # Get user profile for calorie needs
        profile = conn.execute(
            'SELECT * FROM user_profiles WHERE user_id = ?',
            (user_id,)
        ).fetchone()
        
        calorie_needs = None
        if profile:
            # FIXED: Safely access profile fields
            profile_dict = dict(profile)
            
            # Check if all required fields are present
            if all(field in profile_dict and profile_dict[field] is not None and profile_dict[field] != '' 
                   for field in ['weight', 'height', 'age', 'gender', 'activity_level']):
                calorie_needs = calculate_daily_calories(
                    profile_dict['weight'], 
                    profile_dict['height'], 
                    profile_dict['age'], 
                    profile_dict['gender'], 
                    profile_dict['activity_level']
                )
        
        # Get daily calories for the last 7 days
        today = datetime.now().date()
        daily_data = []
        
        for i in range(7):
            date = today - timedelta(days=i)
            
            # Get all favorites marked as tried on this date
            day_favorites = conn.execute('''
                SELECT calories FROM favorites 
                WHERE user_id = ? AND tried = 1 AND DATE(saved_at) = ?
            ''', (user_id, date)).fetchall()
            
            day_calories = 0
            for fav in day_favorites:
                cal_str = fav['calories']
                if cal_str and cal_str != 'N/A':
                    try:
                        # Extract numeric value from calories string
                        import re
                        cal_match = re.search(r'(\d+)', cal_str)
                        if cal_match:
                            day_calories += int(cal_match.group(1))
                    except:
                        pass
            
            daily_data.append({
                'date': date.strftime('%Y-%m-%d'),
                'day_name': date.strftime('%A'),
                'calories': day_calories,
                'target': calorie_needs['maintenance'] if calorie_needs else 2000
            })
        
        conn.close()
        
        return jsonify({
            "success": True,
            "daily_data": daily_data,
            "calorie_needs": calorie_needs
        })
        
    except Exception as e:
        print(f"❌ Daily calories error: {e}")
        return jsonify({"error": str(e)}), 500

# ========== SIGNUP ROUTE (OPTIONAL) ==========
@app.route('/signup', methods=['GET', 'POST'])
def signup():
    """User signup"""
    if 'username' in session:
        return redirect(url_for('landing'))
    
    if request.method == 'POST':
        username = request.form.get('username', '').strip()
        password = request.form.get('password', '')
        email = request.form.get('email', '').strip()
        
        if not username or not password:
            flash('Username and password are required', 'error')
            return render_template('signup.html')
        
        conn = get_db_connection()
        if conn:
            try:
                # Check if user exists
                existing = conn.execute('SELECT * FROM users WHERE username = ?', (username,)).fetchone()
                if existing:
                    flash('Username already exists', 'error')
                    conn.close()
                    return render_template('signup.html')
                
                # Create new user
                hashed_password = generate_password_hash(password)
                conn.execute("INSERT INTO users (username, password) VALUES (?, ?)", (username, hashed_password))
                user_id = conn.execute('SELECT last_insert_rowid()').fetchone()[0]
                
                # Create profile
                conn.execute('''
                    INSERT INTO user_profiles (user_id, email)
                    VALUES (?, ?)
                ''', (user_id, email if email else None))
                
                conn.commit()
                conn.close()
                
                flash('Account created successfully! Please login.', 'success')
                return redirect(url_for('login'))
                
            except Exception as e:
                conn.close()
                flash('Signup failed', 'error')
                return render_template('signup.html')
    
    return render_template('signup.html')

# ========== Main Execution ==========
if __name__ == '__main__':
    print("🚀 Starting Food-GPT Application...")
    print("=" * 80)
    
    # Initialize database
    if init_db():
        print("✅ Database initialized!")
    else:
        print("❌ Database initialization failed!")
        exit(1)
    
    print(f"\n📊 Dataset Status:")
    if not restaurants_df.empty:
        print(f"   • Restaurants: {len(restaurants_df)}")
        print(f"   • Menu Items: {len(menu_df)}")
        print(f"   • Cities: {len(restaurants_df['city'].unique())}")
    else:
        print("   • ❌ Dataset not loaded")
    
    print(f"\n🔑 API Configuration:")
    print(f"   • Gemini Text API: {'✅ Configured' if gemini_configured else '❌ Using fallback'}")
    print(f"   • Gemini Vision API: {'✅ Configured' if vision_model else '❌ Not available'}")
    print(f"   • PyTorch Model: {'✅ Available' if pytorch_model_available else '❌ Not available'}")
    
    print(f"\n📸 Image Analysis:")
    print(f"   • Max file size: 10MB")
    print(f"   • Allowed formats: PNG, JPG, JPEG, GIF, WEBP")
    print(f"   • Food detection: ✅ Enabled")
    print(f"   • Nutritional extraction: ✅ Enabled")
    
    print(f"\n🌐 Server starting on http://127.0.0.1:5000")
    print(f"💡 Default login: admin / admin123")
    print("=" * 80)
    
    app.run(debug=True, host='0.0.0.0', port=5000)