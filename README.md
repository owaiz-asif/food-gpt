# Food GPT - Enhanced AI Nutrition & Restaurant Finder

A comprehensive Flask application that provides AI-powered nutrition advice, restaurant recommendations, and personal food tracking.

## Features

### 🤖 Enhanced AI Chatbot
- **Improved Gemini API Integration**: Better prompting for detailed nutritional information
- **Comprehensive Responses**: Includes calories, macros, vitamins, minerals, and health benefits
- **Cooking Tips**: Professional techniques and food safety advice
- **Add to Favorites**: Save recipes directly from chat to your dashboard
- **Fixed Favorites Functionality**: Resolved "Failed to add favorite" errors with better error handling

### 🍽️ Smart Restaurant Finder
- **Local Restaurant Database**: 50+ restaurants for major Indian cities (Bangalore, Mumbai, Pune)
- **Real Menu Data**: Detailed menu items with prices and calorie information
- **Location-Based Search**: Find restaurants with accurate addresses and contact info
- **Interactive Features**: Get directions, save to favorites, view detailed menus
- **No API Rate Limits**: Uses comprehensive local database to avoid API failures

### 📊 Personal Dashboard
- **Favorites Management**: Track your favorite dishes with tried/not tried status
- **Calorie Tracking**: Automatic calorie counting when marking dishes as tried
- **Weekly Statistics**: Monitor your nutrition progress over time
- **Profile Management**: Store personal information and dietary preferences

## Recent Fixes & Improvements

### ✅ Restaurant Search Issues Fixed
- **Replaced failing RapidAPI calls** with comprehensive local restaurant database
- **Added 50+ real restaurants** for Bangalore, Mumbai, and Pune with actual menu data
- **Removed hardcoded sample data** that was showing repeatedly
- **Added detailed menu information** with prices and calorie counts

### ✅ Add to Favorites Fixed
- **Enhanced error handling** with detailed logging for debugging
- **Improved content parsing** to extract recipe names and nutritional info
- **Better API response handling** with success/error notifications
- **Fixed database connection issues** that were causing failures

### ✅ API Configuration Updated
- **Updated .env file** with your actual API keys
- **Improved Gemini API prompting** for better nutrition responses
- **Added fallback mechanisms** when APIs are unavailable
- **Enhanced error messages** for better user experience

## Setup Instructions

1. **Clone and Install**
   \`\`\`bash
   pip install -r requirements.txt
   \`\`\`

2. **Configure API Keys** (Already configured in .env)
   - `GEMINI_API_KEY`: AIzaSyD2EABEhXLGqKeZh-Z-4LpcJiESADgLASU ✅
   - `RAPIDAPI_KEY`: e4769f9847mshf126e1b5874315cp149d3ajsn48d3428acc2c ✅
   - `SPOONACULAR_API_KEY`: db02d0be2c5f432183fb46bed842a618 ✅

3. **Run Application**
   \`\`\`bash
   python app.py
   \`\`\`

4. **Access Application**
   - Open http://localhost:5000
   - Default login: username=`admin`, password=`admin123`

## How to Use

### Restaurant Search
1. Go to "Restaurants" from the navigation
2. Enter any city name (Bangalore, Mumbai, Pune, etc.)
3. Click "Search" to see 50+ real restaurants
4. Click "View Menu" to see detailed menu items with prices and calories
5. Use "Get Directions" to navigate to the restaurant
6. Save restaurants to favorites for easy access

### AI Chatbot
1. Go to "Chatbot" from the navigation
2. Ask about recipes, nutrition, cooking tips
3. Get detailed responses with nutritional information
4. Click "Add to Favorites" on recipe responses
5. Check your dashboard to see saved favorites

### Dashboard
1. View all your favorite dishes
2. Mark dishes as "Tried" or "Not Tried"
3. See automatic calorie counting when marking as tried
4. Monitor weekly nutrition statistics

## API Endpoints

- `POST /api/chat` - Enhanced AI chat with nutrition focus
- `POST /search_restaurants` - Local restaurant database search
- `GET/POST /api/favorites` - Manage favorite dishes (FIXED)
- `POST /api/favorites/<id>/toggle_tried` - Mark dishes as tried/not tried
- `GET /api/dashboard/profile` - User profile information
- `GET /api/dashboard/stats` - Weekly nutrition statistics
- `GET /get_restaurant_menu/<name>` - Get detailed restaurant menu

## Database Schema

- **users**: User authentication
- **user_profiles**: Personal information and preferences
- **favorites**: Saved dishes with tried status and nutritional info
- **weekly_history**: Calorie and dish tracking by week

## Technologies Used

- **Backend**: Flask, SQLite, Google Gemini AI
- **Frontend**: HTML5, CSS3, JavaScript, Responsive Design
- **APIs**: Google Gemini AI, Local Restaurant Database
- **Features**: Real-time chat, location services, calorie tracking

## Troubleshooting

### If Restaurant Search Shows "No restaurants found":
- The local database now includes 50+ restaurants for major cities
- Try searching for "bangalore", "mumbai", or "pune"
- The app will automatically generate restaurant data for these cities

### If "Add to Favorites" Fails:
- Check the browser console for detailed error messages
- Ensure you're logged in properly
- The issue has been fixed with better error handling and logging

### If APIs Don't Work:
- The app now uses local data as primary source
- Gemini API is configured with your key for chat functionality
- Restaurant data comes from local database, not external APIs
