from flask import Flask, request, jsonify
from flask_cors import CORS
from flask_pymongo import PyMongo
from bson.objectid import ObjectId
import pickle
import numpy as np
from datetime import datetime, timedelta
import os
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report
import pandas as pd
import joblib
import re
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from nltk.stem import PorterStemmer
import warnings
warnings.filterwarnings('ignore')

# Initialize Flask app
app = Flask(__name__)
CORS(app)

# MongoDB Configuration
app.config["MONGO_URI"] = "mongodb+srv://jittoshalvin101:jitto@clustermm.dg7zdtd.mongodb.net/task"
mongo = PyMongo(app)

# Initialize NLP components with error handling
try:
    # Download required NLTK data with updated punkt_tab
    nltk.download('punkt_tab', quiet=True)  # Updated for newer NLTK versions
    nltk.download('punkt', quiet=True)      # Fallback for older versions
    nltk.download('stopwords', quiet=True)
    stop_words = set(stopwords.words('english'))
    stemmer = PorterStemmer()
    print("NLTK components loaded successfully")
except Exception as e:
    print(f"NLTK setup warning: {e}")
    stop_words = {'the', 'a', 'an', 'and', 'or', 'but', 'in', 'on', 'at', 'to', 'for', 'of', 'with', 'by'}
    stemmer = None

# Global variables for ML models
classification_model = None
priority_model = None
tfidf_vectorizer = None

class TaskClassifier:
    """AI-powered task classification and priority prediction system"""
    
    def __init__(self):
        self.load_or_train_models()
    
    def preprocess_text(self, text):
        """NLP preprocessing pipeline for task descriptions with fallback tokenization"""
        if not text:
            return ""
        
        # Convert to lowercase and remove special characters
        text = re.sub(r'[^a-zA-Z\s]', '', text.lower())
        
        try:
            # Try NLTK tokenization first
            if stemmer:
                tokens = word_tokenize(text)
                # Remove stopwords and apply stemming
                tokens = [stemmer.stem(word) for word in tokens if word not in stop_words and len(word) > 2]
                return ' '.join(tokens)
        except Exception as e:
            print(f"NLTK tokenization failed, using fallback: {e}")
            # Fallback to simple split-based tokenization
            words = text.split()
            # Remove stopwords without stemming
            tokens = [word for word in words if word not in stop_words and len(word) > 2]
            return ' '.join(tokens)
        
        return text
    
    def load_or_train_models(self):
        """Load existing models or train new ones with sample data"""
        global classification_model, priority_model, tfidf_vectorizer
        
        try:
            # Try to load existing models
            classification_model = joblib.load('models/classification_model.pkl')
            priority_model = joblib.load('models/priority_model.pkl')
            tfidf_vectorizer = joblib.load('models/tfidf_vectorizer.pkl')
            print("Models loaded successfully")
        except Exception as e:
            print(f"Model loading failed: {e}")
            print("Training new models with sample data...")
            self.train_models_with_sample_data()
    
    def train_models_with_sample_data(self):
        """Train models with synthetic task data"""
        global classification_model, priority_model, tfidf_vectorizer
        
        try:
            # Sample training data
            sample_data = [
                ("Fix login bug in authentication system", "bug", "high"),
                ("Implement user dashboard design", "feature", "medium"),
                ("Update project documentation", "documentation", "low"),
                ("Database optimization and indexing", "optimization", "high"),
                ("Code review for payment module", "review", "medium"),
                ("Setup CI/CD pipeline configuration", "devops", "high"),
                ("Create unit tests for API endpoints", "testing", "medium"),
                ("Design new mobile app interface", "design", "low"),
                ("Performance monitoring implementation", "monitoring", "high"),
                ("User feedback analysis and reporting", "analysis", "low"),
                ("Security audit of authentication", "security", "high"),
                ("Feature enhancement for search", "feature", "medium"),
                ("Bug fix in data export functionality", "bug", "high"),
                ("Documentation update for API", "documentation", "low"),
                ("Database backup automation", "devops", "medium"),
                ("Refactor legacy code structure", "refactor", "medium"),
                ("Add new payment gateway integration", "feature", "high"),
                ("Fix mobile responsive design issues", "bug", "medium"),
                ("Setup monitoring dashboard", "monitoring", "low"),
                ("Create API documentation", "documentation", "low")
            ]
            
            # Prepare training data
            descriptions = [item[0] for item in sample_data]
            categories = [item[1] for item in sample_data]
            priorities = [item[2] for item in sample_data]
            
            # Preprocess text data
            processed_descriptions = [self.preprocess_text(desc) for desc in descriptions]
            print(f"Processed {len(processed_descriptions)} training samples")
            
            # TF-IDF Vectorization
            tfidf_vectorizer = TfidfVectorizer(max_features=1000, ngram_range=(1, 2))
            X = tfidf_vectorizer.fit_transform(processed_descriptions)
            
            # Train classification model
            classification_model = MultinomialNB()
            classification_model.fit(X, categories)
            
            # Train priority prediction model
            priority_model = RandomForestClassifier(n_estimators=50, random_state=42)
            priority_model.fit(X.toarray(), priorities)
            
            # Create models directory if it doesn't exist
            os.makedirs('models', exist_ok=True)
            
            # Save models
            joblib.dump(classification_model, 'models/classification_model.pkl')
            joblib.dump(priority_model, 'models/priority_model.pkl')
            joblib.dump(tfidf_vectorizer, 'models/tfidf_vectorizer.pkl')
            
            print("Models trained and saved successfully")
            
        except Exception as e:
            print(f"Model training failed: {e}")
            # Set default models if training fails
            classification_model = None
            priority_model = None
            tfidf_vectorizer = None
    
    def classify_task(self, description):
        """Classify task category using NLP"""
        if not description or not classification_model or not tfidf_vectorizer:
            return {"category": "general", "confidence": 0.5}
        
        try:
            processed_text = self.preprocess_text(description)
            vectorized_text = tfidf_vectorizer.transform([processed_text])
            
            # Get prediction and probability
            prediction = classification_model.predict(vectorized_text)[0]
            probabilities = classification_model.predict_proba(vectorized_text)[0]
            confidence = max(probabilities)
            
            return {
                "category": prediction,
                "confidence": float(confidence)
            }
        except Exception as e:
            print(f"Classification error: {e}")
            return {"category": "general", "confidence": 0.5}
    
    def predict_priority(self, description, deadline_days=None):
        """Predict task priority using ML model"""
        if not description or not priority_model or not tfidf_vectorizer:
            return {"suggestedPriority": "medium", "reasoning": "Default priority"}
        
        try:
            processed_text = self.preprocess_text(description)
            vectorized_text = tfidf_vectorizer.transform([processed_text])
            
            # Get priority prediction
            prediction = priority_model.predict(vectorized_text.toarray())[0]
            probabilities = priority_model.predict_proba(vectorized_text.toarray())[0]
            
            # Generate reasoning based on keywords and deadline
            reasoning = self.generate_priority_reasoning(description, deadline_days, prediction)
            
            return {
                "suggestedPriority": prediction,
                "confidence": float(max(probabilities)),
                "reasoning": reasoning
            }
        except Exception as e:
            print(f"Priority prediction error: {e}")
            return {"suggestedPriority": "medium", "reasoning": "Error in prediction"}
    
    def generate_priority_reasoning(self, description, deadline_days, predicted_priority):
        """Generate human-readable reasoning for priority prediction"""
        high_priority_keywords = ['urgent', 'critical', 'bug', 'security', 'fix', 'error', 'crash']
        medium_priority_keywords = ['feature', 'enhancement', 'improvement', 'update']
        low_priority_keywords = ['documentation', 'cleanup', 'refactor', 'nice-to-have']
        
        description_lower = description.lower()
        
        if any(keyword in description_lower for keyword in high_priority_keywords):
            return f"Contains high-priority keywords. Predicted as {predicted_priority} priority."
        elif any(keyword in description_lower for keyword in medium_priority_keywords):
            return f"Feature-related task. Predicted as {predicted_priority} priority."
        elif any(keyword in description_lower for keyword in low_priority_keywords):
            return f"Maintenance task. Predicted as {predicted_priority} priority."
        elif deadline_days and deadline_days <= 2:
            return f"Urgent deadline ({deadline_days} days). Predicted as high priority."
        elif deadline_days and deadline_days <= 7:
            return f"Short deadline ({deadline_days} days). Predicted as medium priority."
        else:
            return f"Based on content analysis. Predicted as {predicted_priority} priority."

# Initialize AI classifier
print("Initializing AI classifier...")
try:
    ai_classifier = TaskClassifier()
    print("AI classifier initialized successfully")
except Exception as e:
    print(f"AI classifier initialization failed: {e}")
    ai_classifier = None

# Helper functions
def serialize_task(task):
    """Convert MongoDB document to JSON serializable format"""
    if task:
        task['_id'] = str(task['_id'])
        return task
    return None

def calculate_deadline_days(deadline_str):
    """Calculate days until deadline"""
    try:
        deadline = datetime.strptime(deadline_str, '%Y-%m-%d')
        today = datetime.now()
        return (deadline - today).days
    except:
        return None

# API Routes

@app.route('/api/health', methods=['GET'])
def health_check():
    """Health check endpoint"""
    return jsonify({
        "status": "healthy",
        "timestamp": datetime.now().isoformat(),
        "models_loaded": {
            "classification": classification_model is not None,
            "priority": priority_model is not None,
            "tfidf": tfidf_vectorizer is not None,
            "ai_classifier": ai_classifier is not None
        }
    }), 200

@app.route('/api/tasks', methods=['GET'])
def get_tasks():
    """Retrieve all tasks for a user"""
    try:
        user_id = request.args.get('userId', 'default_user')
        tasks = list(mongo.db.tasks.find({"userId": user_id}).sort("createdAt", -1))
        
        serialized_tasks = [serialize_task(task) for task in tasks]
        
        return jsonify({
            "success": True,
            "tasks": serialized_tasks,
            "count": len(serialized_tasks)
        }), 200
        
    except Exception as e:
        return jsonify({
            "success": False,
            "error": str(e)
        }), 500

@app.route('/api/tasks', methods=['POST'])
def create_task():
    """Create new task with AI classification"""
    try:
        data = request.get_json()
        
        # Validate required fields
        if not data.get('title'):
            return jsonify({
                "success": False,
                "error": "Task title is required"
            }), 400
        
        # Calculate deadline days
        deadline_days = calculate_deadline_days(data.get('deadline', ''))
        
        # Create task document
        task = {
            "title": data['title'],
            "description": data.get('description', ''),
            "deadline": data.get('deadline'),
            "priority": data.get('priority', 'medium'),
            "status": "pending",
            "userId": data.get('userId', 'default_user'),
            "createdAt": datetime.now(),
            "updatedAt": datetime.now()
        }
        
        # Insert task into MongoDB
        result = mongo.db.tasks.insert_one(task)
        task['_id'] = str(result.inserted_id)
        
        # Get AI predictions if classifier is available
        classification = {"category": "general", "confidence": 0.5}
        priority_prediction = {"suggestedPriority": "medium", "reasoning": "Default priority"}
        
        if ai_classifier:
            try:
                classification = ai_classifier.classify_task(task['description'])
                priority_prediction = ai_classifier.predict_priority(
                    task['description'], 
                    deadline_days
                )
            except Exception as e:
                print(f"AI prediction error: {e}")
        
        # Update task with AI insights
        mongo.db.tasks.update_one(
            {"_id": result.inserted_id},
            {
                "$set": {
                    "aiClassification": classification,
                    "aiPriorityPrediction": priority_prediction,
                    "deadlineDays": deadline_days
                }
            }
        )
        
        return jsonify({
            "success": True,
            "task": serialize_task(task),
            "classification": classification,
            "predictions": priority_prediction
        }), 201
        
    except Exception as e:
        return jsonify({
            "success": False,
            "error": str(e)
        }), 500

@app.route('/api/tasks/<task_id>', methods=['PUT'])
def update_task(task_id):
    """Update task status or details"""
    try:
        data = request.get_json()
        
        update_data = {
            "updatedAt": datetime.now()
        }
        
        # Update allowed fields
        allowed_fields = ['status', 'priority', 'title', 'description', 'deadline']
        for field in allowed_fields:
            if field in data:
                update_data[field] = data[field]
        
        # Update task in MongoDB
        result = mongo.db.tasks.update_one(
            {"_id": ObjectId(task_id)},
            {"$set": update_data}
        )
        
        if result.matched_count == 0:
            return jsonify({
                "success": False,
                "error": "Task not found"
            }), 404
        
        # Get updated task
        updated_task = mongo.db.tasks.find_one({"_id": ObjectId(task_id)})
        
        return jsonify({
            "success": True,
            "task": serialize_task(updated_task)
        }), 200
        
    except Exception as e:
        return jsonify({
            "success": False,
            "error": str(e)
        }), 500

@app.route('/api/ai/predict', methods=['POST'])
def ai_predict():
    """Get AI predictions for a specific task"""
    try:
        data = request.get_json()
        task_id = data.get('taskId')
        
        if not task_id:
            return jsonify({
                "success": False,
                "error": "Task ID is required"
            }), 400
        
        # Get task from database
        task = mongo.db.tasks.find_one({"_id": ObjectId(task_id)})
        
        if not task:
            return jsonify({
                "success": False,
                "error": "Task not found"
            }), 404
        
        # Get AI predictions
        classification = {"category": "general", "confidence": 0.5}
        priority_prediction = {"suggestedPriority": "medium", "reasoning": "Default priority"}
        
        if ai_classifier:
            try:
                classification = ai_classifier.classify_task(task.get('description', ''))
                deadline_days = calculate_deadline_days(task.get('deadline', ''))
                priority_prediction = ai_classifier.predict_priority(
                    task.get('description', ''), 
                    deadline_days
                )
            except Exception as e:
                print(f"AI prediction error: {e}")
        
        return jsonify({
            "success": True,
            "taskId": task_id,
            "classification": classification,
            "predictions": priority_prediction
        }), 200
        
    except Exception as e:
        return jsonify({
            "success": False,
            "error": str(e)
        }), 500

@app.route('/api/ai/reprioritize', methods=['POST'])
def reprioritize_tasks():
    """AI-powered task reprioritization"""
    try:
        data = request.get_json()
        user_id = data.get('userId', 'default_user')
        
        # Get all pending tasks for user
        tasks = list(mongo.db.tasks.find({
            "userId": user_id,
            "status": {"$in": ["pending", "in_progress"]}
        }))
        
        reprioritized_tasks = []
        
        for task in tasks:
            new_priority = "medium"  # Default
            priority_prediction = {"suggestedPriority": "medium", "reasoning": "Default priority"}
            
            if ai_classifier:
                try:
                    # Get AI priority prediction
                    deadline_days = calculate_deadline_days(task.get('deadline', ''))
                    priority_prediction = ai_classifier.predict_priority(
                        task.get('description', ''),
                        deadline_days
                    )
                    new_priority = priority_prediction['suggestedPriority']
                except Exception as e:
                    print(f"Reprioritization error: {e}")
            
            # Update task priority based on AI prediction
            mongo.db.tasks.update_one(
                {"_id": task["_id"]},
                {
                    "$set": {
                        "priority": new_priority,
                        "aiPriorityPrediction": priority_prediction,
                        "updatedAt": datetime.now()
                    }
                }
            )
            
            task['priority'] = new_priority
            reprioritized_tasks.append(serialize_task(task))
        
        # Sort by priority (high -> medium -> low)
        priority_order = {'high': 0, 'medium': 1, 'low': 2}
        reprioritized_tasks.sort(key=lambda x: priority_order.get(x['priority'], 3))
        
        return jsonify({
            "success": True,
            "reprioritizedTasks": reprioritized_tasks,
            "count": len(reprioritized_tasks)
        }), 200
        
    except Exception as e:
        return jsonify({
            "success": False,
            "error": str(e)
        }), 500

@app.route('/api/ai/workload-analytics', methods=['GET'])
def get_workload_analytics():
    """Get workload analytics and AI performance metrics"""
    try:
        user_id = request.args.get('userId', 'default_user')
        
        # Get task statistics
        total_tasks = mongo.db.tasks.count_documents({"userId": user_id})
        completed_tasks = mongo.db.tasks.count_documents({
            "userId": user_id,
            "status": "completed"
        })
        pending_tasks = mongo.db.tasks.count_documents({
            "userId": user_id,
            "status": "pending"
        })
        in_progress_tasks = mongo.db.tasks.count_documents({
            "userId": user_id,
            "status": "in_progress"
        })
        
        # Calculate AI performance metrics
        tasks_with_ai = list(mongo.db.tasks.find({
            "userId": user_id,
            "aiClassification": {"$exists": True}
        }))
        
        classification_accuracy = 0.85  # Simulated accuracy
        priority_prediction_score = 0.78  # Simulated score
        ai_efficiency_score = (classification_accuracy + priority_prediction_score) / 2 * 100
        
        analytics = {
            "totalTasks": total_tasks,
            "completedTasks": completed_tasks,
            "pendingTasks": pending_tasks,
            "inProgressTasks": in_progress_tasks,
            "completionRate": (completed_tasks / total_tasks * 100) if total_tasks > 0 else 0,
            "aiEfficiencyScore": ai_efficiency_score,
            "classificationAccuracy": classification_accuracy,
            "priorityPredictionScore": priority_prediction_score,
            "balanceOptimization": "Active",
            "lastModelUpdate": "Today",
            "tasksWithAI": len(tasks_with_ai)
        }
        
        return jsonify({
            "success": True,
            "analytics": analytics
        }), 200
        
    except Exception as e:
        return jsonify({
            "success": False,
            "error": str(e)
        }), 500

@app.route('/api/user/profile', methods=['GET'])
def get_user_profile():
    """Get user profile information"""
    try:
        # Simulated user data - in production, this would come from authentication
        user = {
            "id": "default_user",
            "name": "AI Task Manager User",
            "email": "user@example.com",
            "preferences": {
                "aiAssistance": True,
                "autoReprioritize": True,
                "notificationsEnabled": True
            }
        }
        
        return jsonify({
            "success": True,
            "user": user
        }), 200
        
    except Exception as e:
        return jsonify({
            "success": False,
            "error": str(e)
        }), 500

# Error handlers
@app.errorhandler(404)
def not_found(error):
    return jsonify({
        "success": False,
        "error": "Endpoint not found"
    }), 404

@app.errorhandler(500)
def internal_error(error):
    return jsonify({
        "success": False,
        "error": "Internal server error"
    }), 500

if __name__ == '__main__':
    print("Starting AI-Powered Task Management System...")
    print("Loading ML models...")
    
    # Create MongoDB indexes for better performance
    try:
        mongo.db.tasks.create_index([("userId", 1), ("createdAt", -1)])
        mongo.db.tasks.create_index([("status", 1)])
        mongo.db.tasks.create_index([("priority", 1)])
        print("Database indexes created successfully")
    except Exception as e:
        print(f"Database index creation failed: {e}")
    
    # Start Flask development server
    print("Flask server starting on http://localhost:5000")
    app.run(host='0.0.0.0', port=5000, debug=True)
