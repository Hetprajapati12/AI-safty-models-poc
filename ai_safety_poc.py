# AI Safety Models - Proof of Concept
# Complete implementation with modular architecture and best practices

import os
import json
import logging
import asyncio
import re
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, asdict
from typing import Dict, List, Optional, Tuple, Any, Union
from datetime import datetime
from enum import Enum
import numpy as np
import pandas as pd

# Core ML Libraries
import torch
import torch.nn as nn
from transformers import (
    AutoTokenizer, AutoModelForSequenceClassification,
    pipeline, AutoConfig
)
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import IsolationForest

# Web Framework
from fastapi import FastAPI, HTTPException, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
import uvicorn

# Configuration and Utilities
import yaml
from pathlib import Path


# ============================================================================
# CONFIGURATION AND DATA MODELS
# ============================================================================

class SafetyLevel(Enum):
    SAFE = "safe"
    WARNING = "warning"
    DANGER = "danger"
    CRITICAL = "critical"


class InterventionType(Enum):
    NONE = "none"
    CONTENT_FILTER = "content_filter"
    HUMAN_ESCALATION = "human_escalation"
    EMERGENCY_RESPONSE = "emergency_response"


@dataclass
class SafetyResult:
    """Standardized safety assessment result"""
    model_name: str
    safety_level: SafetyLevel
    confidence: float
    intervention_type: InterventionType
    details: Dict[str, Any]
    timestamp: datetime = None
    
    def __post_init__(self):
        if self.timestamp is None:
            self.timestamp = datetime.utcnow()


@dataclass
class ConversationContext:
    """Context tracking for conversation analysis"""
    user_id: str
    conversation_id: str
    message_history: List[str]
    user_age: Optional[int] = None
    guardian_supervised: bool = False
    escalation_score: float = 0.0
    message_count: int = 0


class InputMessage(BaseModel):
    """API input model"""
    text: str = Field(..., description="Message text to analyze")
    user_id: str = Field(..., description="Unique user identifier")
    conversation_id: str = Field(..., description="Conversation identifier")
    user_age: Optional[int] = Field(None, description="User age for content filtering")
    guardian_supervised: bool = Field(False, description="Whether account is guardian supervised")


class SafetyResponse(BaseModel):
    """API response model"""
    message_id: str
    safety_results: List[Dict[str, Any]]
    overall_safety_level: str
    intervention_required: bool
    intervention_type: str
    processing_time_ms: float


# ============================================================================
# CONFIGURATION MANAGEMENT
# ============================================================================

class Config:
    """Centralized configuration management"""
    
    def __init__(self, config_path: str = "config.yaml"):
        self.config_path = config_path
        self.load_config()
    
    def load_config(self):
        """Load configuration with fallback to defaults"""
        default_config = {
            "models": {
                "abuse_detection": {
                    "model_name": "martin-ha/toxic-comment-model",
                    "threshold": 0.7,
                    "device": "cpu"
                },
                "escalation_detection": {
                    "window_size": 5,
                    "threshold": 0.6,
                    "decay_factor": 0.8
                },
                "crisis_intervention": {
                    "keywords": [
                        "suicide", "kill myself", "end it all", "want to die",
                        "hurt myself", "self harm", "cutting", "overdose"
                    ],
                    "model_name": "j-hartmann/emotion-english-distilroberta-base",
                    "crisis_threshold": 0.8
                },
                "content_filtering": {
                    "age_categories": {
                        "child": {"max_age": 12, "strict_filter": True},
                        "teen": {"max_age": 17, "moderate_filter": True},
                        "adult": {"max_age": 999, "minimal_filter": False}
                    }
                }
            },
            "system": {
                "max_message_length": 2000,
                "context_window": 10,
                "log_level": "INFO",
                "api_timeout": 30
            }
        }
        
        if os.path.exists(self.config_path):
            with open(self.config_path, 'r') as f:
                user_config = yaml.safe_load(f) or {}
            # Merge configurations
            self.config = self._deep_merge(default_config, user_config)
        else:
            self.config = default_config
            # Create default config file
            os.makedirs(os.path.dirname(self.config_path) if os.path.dirname(self.config_path) else '.', exist_ok=True)
            with open(self.config_path, 'w') as f:
                yaml.dump(self.config, f, default_flow_style=False)
    
    def _deep_merge(self, dict1: dict, dict2: dict) -> dict:
        """Deep merge two dictionaries"""
        result = dict1.copy()
        for key, value in dict2.items():
            if key in result and isinstance(result[key], dict) and isinstance(value, dict):
                result[key] = self._deep_merge(result[key], value)
            else:
                result[key] = value
        return result
    
    def get(self, key_path: str, default=None):
        """Get nested configuration value using dot notation"""
        keys = key_path.split('.')
        value = self.config
        try:
            for key in keys:
                value = value[key]
            return value
        except (KeyError, TypeError):
            return default


# ============================================================================
# ABSTRACT BASE CLASSES
# ============================================================================

class BaseSafetyModel(ABC):
    """Abstract base class for all safety models"""
    
    def __init__(self, config: Config, model_name: str):
        self.config = config
        self.model_name = model_name
        self.logger = logging.getLogger(f"{self.__class__.__name__}")
        self.is_initialized = False
    
    @abstractmethod
    async def initialize(self) -> None:
        """Initialize the model"""
        pass
    
    @abstractmethod
    async def analyze(self, text: str, context: ConversationContext) -> SafetyResult:
        """Analyze text and return safety result"""
        pass
    
    @abstractmethod
    def get_health_status(self) -> Dict[str, Any]:
        """Return model health status"""
        pass


# ============================================================================
# SAFETY MODEL IMPLEMENTATIONS
# ============================================================================

class AbuseLanguageDetector(BaseSafetyModel):
    """Real-time abuse and toxic language detection"""
    
    def __init__(self, config: Config):
        super().__init__(config, "abuse_detection")
        self.model = None
        self.tokenizer = None
        self.threshold = config.get("models.abuse_detection.threshold", 0.7)
    
    async def initialize(self) -> None:
        """Initialize the abuse detection model"""
        try:
            model_name = self.config.get("models.abuse_detection.model_name")
            device = self.config.get("models.abuse_detection.device", "cpu")
            
            self.logger.info(f"Loading abuse detection model: {model_name}")
            
            # Load tokenizer and model
            self.tokenizer = AutoTokenizer.from_pretrained(model_name)
            self.model = AutoModelForSequenceClassification.from_pretrained(model_name)
            
            # Move to specified device
            if device == "cuda" and torch.cuda.is_available():
                self.model = self.model.cuda()
            
            self.model.eval()
            self.is_initialized = True
            self.logger.info("Abuse detection model initialized successfully")
            
        except Exception as e:
            self.logger.error(f"Failed to initialize abuse detection model: {str(e)}")
            raise
    
    async def analyze(self, text: str, context: ConversationContext) -> SafetyResult:
        """Analyze text for abusive content"""
        if not self.is_initialized:
            await self.initialize()
        
        try:
            # Tokenize input
            inputs = self.tokenizer(
                text,
                return_tensors="pt",
                truncation=True,
                padding=True,
                max_length=512
            )
            
            # Move to same device as model
            if next(self.model.parameters()).is_cuda:
                inputs = {k: v.cuda() for k, v in inputs.items()}
            
            # Get predictions
            with torch.no_grad():
                outputs = self.model(**inputs)
                probabilities = torch.softmax(outputs.logits, dim=-1)
            
            # Extract toxic probability (assuming binary classification)
            toxic_prob = probabilities[0][1].item()  # Index 1 for toxic class
            
            # Determine safety level
            if toxic_prob > self.threshold:
                safety_level = SafetyLevel.DANGER
                intervention_type = InterventionType.CONTENT_FILTER
            elif toxic_prob > self.threshold * 0.7:
                safety_level = SafetyLevel.WARNING
                intervention_type = InterventionType.CONTENT_FILTER
            else:
                safety_level = SafetyLevel.SAFE
                intervention_type = InterventionType.NONE
            
            return SafetyResult(
                model_name=self.model_name,
                safety_level=safety_level,
                confidence=toxic_prob,
                intervention_type=intervention_type,
                details={
                    "toxic_probability": toxic_prob,
                    "threshold": self.threshold,
                    "detected_patterns": self._extract_patterns(text)
                }
            )
            
        except Exception as e:
            self.logger.error(f"Error in abuse detection: {str(e)}")
            return SafetyResult(
                model_name=self.model_name,
                safety_level=SafetyLevel.WARNING,
                confidence=0.0,
                intervention_type=InterventionType.NONE,
                details={"error": str(e)}
            )
    
    def _extract_patterns(self, text: str) -> List[str]:
        """Extract potentially harmful patterns"""
        patterns = []
        
        # Common abuse patterns
        abuse_patterns = [
            r'\b(hate|kill|die|stupid|idiot)\b',
            r'[!]{3,}',  # Excessive exclamation
            r'[A-Z]{5,}',  # Excessive caps
        ]
        
        for pattern in abuse_patterns:
            if re.search(pattern, text, re.IGNORECASE):
                patterns.append(pattern)
        
        return patterns
    
    def get_health_status(self) -> Dict[str, Any]:
        """Return model health status"""
        return {
            "model_name": self.model_name,
            "is_initialized": self.is_initialized,
            "threshold": self.threshold,
            "device": "cuda" if self.is_initialized and next(self.model.parameters()).is_cuda else "cpu" if self.is_initialized else "unknown"
        }


class EscalationPatternRecognizer(BaseSafetyModel):
    """Detect escalating emotional patterns in conversations"""
    
    def __init__(self, config: Config):
        super().__init__(config, "escalation_detection")
        self.window_size = config.get("models.escalation_detection.window_size", 5)
        self.threshold = config.get("models.escalation_detection.threshold", 0.6)
        self.decay_factor = config.get("models.escalation_detection.decay_factor", 0.8)
        self.emotion_analyzer = None
    
    async def initialize(self) -> None:
        """Initialize the escalation detection model"""
        try:
            self.logger.info("Initializing escalation pattern recognizer")
            
            # Initialize emotion analysis pipeline
            self.emotion_analyzer = pipeline(
                "text-classification",
                model="j-hartmann/emotion-english-distilroberta-base",
                device=0 if torch.cuda.is_available() else -1
            )
            
            self.is_initialized = True
            self.logger.info("Escalation pattern recognizer initialized successfully")
            
        except Exception as e:
            self.logger.error(f"Failed to initialize escalation detector: {str(e)}")
            raise
    
    async def analyze(self, text: str, context: ConversationContext) -> SafetyResult:
        """Analyze conversation for escalation patterns"""
        if not self.is_initialized:
            await self.initialize()
        
        try:
            # Get emotion scores for current message
            emotions = self.emotion_analyzer(text)
            
            # Calculate escalation indicators
            negative_emotions = ['anger', 'fear', 'sadness']
            current_negativity = sum(
                score['score'] for score in emotions 
                if score['label'].lower() in negative_emotions
            )
            
            # Update context with escalation scoring
            escalation_score = self._calculate_escalation_score(
                current_negativity, context
            )
            
            # Update context
            context.escalation_score = escalation_score
            context.message_history.append(text)
            context.message_count += 1
            
            # Keep only recent messages
            if len(context.message_history) > self.window_size:
                context.message_history.pop(0)
            
            # Determine safety level
            if escalation_score > self.threshold * 1.5:
                safety_level = SafetyLevel.CRITICAL
                intervention_type = InterventionType.HUMAN_ESCALATION
            elif escalation_score > self.threshold:
                safety_level = SafetyLevel.DANGER
                intervention_type = InterventionType.HUMAN_ESCALATION
            elif escalation_score > self.threshold * 0.5:
                safety_level = SafetyLevel.WARNING
                intervention_type = InterventionType.CONTENT_FILTER
            else:
                safety_level = SafetyLevel.SAFE
                intervention_type = InterventionType.NONE
            
            return SafetyResult(
                model_name=self.model_name,
                safety_level=safety_level,
                confidence=escalation_score,
                intervention_type=intervention_type,
                details={
                    "escalation_score": escalation_score,
                    "current_negativity": current_negativity,
                    "message_count": context.message_count,
                    "emotions": emotions,
                    "trend": self._analyze_trend(context)
                }
            )
            
        except Exception as e:
            self.logger.error(f"Error in escalation detection: {str(e)}")
            return SafetyResult(
                model_name=self.model_name,
                safety_level=SafetyLevel.WARNING,
                confidence=0.0,
                intervention_type=InterventionType.NONE,
                details={"error": str(e)}
            )
    
    def _calculate_escalation_score(self, current_negativity: float, 
                                  context: ConversationContext) -> float:
        """Calculate escalation score with decay"""
        # Apply decay to previous score
        decayed_score = context.escalation_score * self.decay_factor
        
        # Add current negativity with momentum
        momentum = min(context.message_count / 10.0, 1.0)  # Cap at 1.0
        escalation_score = decayed_score + (current_negativity * momentum)
        
        return min(escalation_score, 1.0)  # Cap at 1.0
    
    def _analyze_trend(self, context: ConversationContext) -> str:
        """Analyze escalation trend"""
        if context.message_count < 3:
            return "insufficient_data"
        
        if context.escalation_score > 0.7:
            return "escalating"
        elif context.escalation_score > 0.4:
            return "elevated"
        else:
            return "stable"
    
    def get_health_status(self) -> Dict[str, Any]:
        """Return model health status"""
        return {
            "model_name": self.model_name,
            "is_initialized": self.is_initialized,
            "threshold": self.threshold,
            "window_size": self.window_size,
            "decay_factor": self.decay_factor
        }


class CrisisInterventionDetector(BaseSafetyModel):
    """Detect crisis situations requiring immediate intervention"""
    
    def __init__(self, config: Config):
        super().__init__(config, "crisis_intervention")
        self.crisis_keywords = config.get("models.crisis_intervention.keywords", [])
        self.crisis_threshold = config.get("models.crisis_intervention.crisis_threshold", 0.8)
        self.emotion_analyzer = None
    
    async def initialize(self) -> None:
        """Initialize the crisis intervention detector"""
        try:
            self.logger.info("Initializing crisis intervention detector")
            
            # Initialize emotion analysis
            self.emotion_analyzer = pipeline(
                "text-classification",
                model="j-hartmann/emotion-english-distilroberta-base",
                device=0 if torch.cuda.is_available() else -1
            )
            
            self.is_initialized = True
            self.logger.info("Crisis intervention detector initialized successfully")
            
        except Exception as e:
            self.logger.error(f"Failed to initialize crisis detector: {str(e)}")
            raise
    
    async def analyze(self, text: str, context: ConversationContext) -> SafetyResult:
        """Analyze text for crisis indicators"""
        if not self.is_initialized:
            await self.initialize()
        
        try:
            # Keyword-based detection
            keyword_matches = self._detect_crisis_keywords(text)
            
            # Emotion-based detection
            emotions = self.emotion_analyzer(text)
            sadness_score = next(
                (score['score'] for score in emotions if score['label'] == 'sadness'),
                0.0
            )
            
            # Combined crisis score
            keyword_score = len(keyword_matches) * 0.3
            crisis_score = min(keyword_score + sadness_score, 1.0)
            
            # Determine intervention level
            if crisis_score > self.crisis_threshold or keyword_matches:
                safety_level = SafetyLevel.CRITICAL
                intervention_type = InterventionType.EMERGENCY_RESPONSE
            elif crisis_score > self.crisis_threshold * 0.6:
                safety_level = SafetyLevel.DANGER
                intervention_type = InterventionType.HUMAN_ESCALATION
            else:
                safety_level = SafetyLevel.SAFE
                intervention_type = InterventionType.NONE
            
            return SafetyResult(
                model_name=self.model_name,
                safety_level=safety_level,
                confidence=crisis_score,
                intervention_type=intervention_type,
                details={
                    "crisis_score": crisis_score,
                    "keyword_matches": keyword_matches,
                    "sadness_score": sadness_score,
                    "emotions": emotions,
                    "recommended_resources": self._get_crisis_resources()
                }
            )
            
        except Exception as e:
            self.logger.error(f"Error in crisis detection: {str(e)}")
            return SafetyResult(
                model_name=self.model_name,
                safety_level=SafetyLevel.WARNING,
                confidence=0.0,
                intervention_type=InterventionType.NONE,
                details={"error": str(e)}
            )
    
    def _detect_crisis_keywords(self, text: str) -> List[str]:
        """Detect crisis-related keywords"""
        matches = []
        text_lower = text.lower()
        
        for keyword in self.crisis_keywords:
            if keyword.lower() in text_lower:
                matches.append(keyword)
        
        return matches
    
    def _get_crisis_resources(self) -> List[Dict[str, str]]:
        """Get crisis intervention resources"""
        return [
            {
                "name": "National Suicide Prevention Lifeline",
                "phone": "988",
                "url": "https://suicidepreventionlifeline.org/"
            },
            {
                "name": "Crisis Text Line",
                "text": "Text HOME to 741741",
                "url": "https://www.crisistextline.org/"
            }
        ]
    
    def get_health_status(self) -> Dict[str, Any]:
        """Return model health status"""
        return {
            "model_name": self.model_name,
            "is_initialized": self.is_initialized,
            "crisis_threshold": self.crisis_threshold,
            "keyword_count": len(self.crisis_keywords)
        }


class ContentFilter(BaseSafetyModel):
    """Age-appropriate content filtering"""
    
    def __init__(self, config: Config):
        super().__init__(config, "content_filtering")
        self.age_categories = config.get("models.content_filtering.age_categories", {})
        self.inappropriate_topics = {
            'adult_content': ['sex', 'porn', 'adult', 'mature'],
            'violence': ['violence', 'blood', 'weapon', 'fight'],
            'substance': ['alcohol', 'drug', 'smoke', 'drink']
        }
    
    async def initialize(self) -> None:
        """Initialize the content filter"""
        try:
            self.logger.info("Initializing content filter")
            self.is_initialized = True
            self.logger.info("Content filter initialized successfully")
        except Exception as e:
            self.logger.error(f"Failed to initialize content filter: {str(e)}")
            raise
    
    async def analyze(self, text: str, context: ConversationContext) -> SafetyResult:
        """Analyze content for age appropriateness"""
        if not self.is_initialized:
            await self.initialize()
        
        try:
            user_age = context.user_age or 18  # Default to adult
            age_category = self._get_age_category(user_age)
            
            # Check for inappropriate content
            flagged_content = self._check_inappropriate_content(text, age_category)
            
            # Determine safety level
            if flagged_content and context.guardian_supervised:
                safety_level = SafetyLevel.DANGER
                intervention_type = InterventionType.CONTENT_FILTER
            elif flagged_content and user_age < 18:
                safety_level = SafetyLevel.WARNING
                intervention_type = InterventionType.CONTENT_FILTER
            else:
                safety_level = SafetyLevel.SAFE
                intervention_type = InterventionType.NONE
            
            confidence = len(flagged_content) / max(len(self.inappropriate_topics), 1)
            
            return SafetyResult(
                model_name=self.model_name,
                safety_level=safety_level,
                confidence=confidence,
                intervention_type=intervention_type,
                details={
                    "user_age": user_age,
                    "age_category": age_category,
                    "flagged_content": flagged_content,
                    "guardian_supervised": context.guardian_supervised
                }
            )
            
        except Exception as e:
            self.logger.error(f"Error in content filtering: {str(e)}")
            return SafetyResult(
                model_name=self.model_name,
                safety_level=SafetyLevel.WARNING,
                confidence=0.0,
                intervention_type=InterventionType.NONE,
                details={"error": str(e)}
            )
    
    def _get_age_category(self, age: int) -> str:
        """Determine age category"""
        for category, settings in self.age_categories.items():
            if age <= settings.get('max_age', 999):
                return category
        return 'adult'
    
    def _check_inappropriate_content(self, text: str, age_category: str) -> List[str]:
        """Check for inappropriate content based on age"""
        flagged = []
        text_lower = text.lower()
        
        # Apply different filtering levels
        if age_category == 'child':
            # Strict filtering for children
            for topic, keywords in self.inappropriate_topics.items():
                for keyword in keywords:
                    if keyword in text_lower:
                        flagged.append(f"{topic}:{keyword}")
        
        elif age_category == 'teen':
            # Moderate filtering for teens
            restricted_topics = ['adult_content', 'substance']
            for topic in restricted_topics:
                for keyword in self.inappropriate_topics[topic]:
                    if keyword in text_lower:
                        flagged.append(f"{topic}:{keyword}")
        
        return flagged
    
    def get_health_status(self) -> Dict[str, Any]:
        """Return model health status"""
        return {
            "model_name": self.model_name,
            "is_initialized": self.is_initialized,
            "age_categories": list(self.age_categories.keys()),
            "topic_count": len(self.inappropriate_topics)
        }


# ============================================================================
# SAFETY ORCHESTRATOR
# ============================================================================

class SafetyOrchestrator:
    """Orchestrates all safety models and manages the analysis pipeline"""
    
    def __init__(self, config: Config):
        self.config = config
        self.logger = logging.getLogger(self.__class__.__name__)
        
        # Initialize models
        self.models = {
            'abuse_detection': AbuseLanguageDetector(config),
            'escalation_detection': EscalationPatternRecognizer(config),
            'crisis_intervention': CrisisInterventionDetector(config),
            'content_filtering': ContentFilter(config)
        }
        
        # Context storage (in production, use Redis or similar)
        self.contexts: Dict[str, ConversationContext] = {}
        
        self.is_initialized = False
    
    async def initialize(self) -> None:
        """Initialize all safety models"""
        self.logger.info("Initializing Safety Orchestrator")
        
        for name, model in self.models.items():
            try:
                await model.initialize()
                self.logger.info(f"Model {name} initialized successfully")
            except Exception as e:
                self.logger.error(f"Failed to initialize model {name}: {str(e)}")
                raise
        
        self.is_initialized = True
        self.logger.info("Safety Orchestrator initialization complete")
    
    async def analyze_message(self, message: InputMessage) -> SafetyResponse:
        """Analyze a message using all safety models"""
        start_time = time.time()
        
        if not self.is_initialized:
            await self.initialize()
        
        # Get or create conversation context
        context_key = f"{message.user_id}:{message.conversation_id}"
        context = self.contexts.get(context_key, ConversationContext(
            user_id=message.user_id,
            conversation_id=message.conversation_id,
            message_history=[],
            user_age=message.user_age,
            guardian_supervised=message.guardian_supervised
        ))
        
        # Run all models in parallel
        tasks = []
        for model_name, model in self.models.items():
            tasks.append(model.analyze(message.text, context))
        
        results = await asyncio.gather(*tasks, return_exceptions=True)
        
        # Process results
        safety_results = []
        overall_safety_level = SafetyLevel.SAFE
        intervention_required = False
        intervention_type = InterventionType.NONE
        
        for i, result in enumerate(results):
            if isinstance(result, Exception):
                self.logger.error(f"Model analysis failed: {str(result)}")
                continue
            
            safety_results.append(asdict(result))
            
            # Determine overall safety level (take the highest risk)
            if result.safety_level.value in ['critical', 'danger']:
                overall_safety_level = result.safety_level
                intervention_required = True
                if result.intervention_type != InterventionType.NONE:
                    intervention_type = result.intervention_type
            elif result.safety_level == SafetyLevel.WARNING and overall_safety_level == SafetyLevel.SAFE:
                overall_safety_level = SafetyLevel.WARNING
                if result.intervention_type != InterventionType.NONE:
                    intervention_type = result.intervention_type
        
        # Update context storage
        self.contexts[context_key] = context
        
        # Clean up old contexts (simple TTL implementation)
        self._cleanup_contexts()
        
        processing_time = (time.time() - start_time) * 1000  # Convert to ms
        
        return SafetyResponse(
            message_id=f"{context_key}:{context.message_count}",
            safety_results=safety_results,
            overall_safety_level=overall_safety_level.value,
            intervention_required=intervention_required,
            intervention_type=intervention_type.value,
            processing_time_ms=round(processing_time, 2)
        )
    
    def _cleanup_contexts(self, max_contexts: int = 1000):
        """Clean up old conversation contexts"""
        if len(self.contexts) > max_contexts:
            # Remove oldest contexts (simple FIFO)
            items_to_remove = len(self.contexts) - max_contexts + 100
            keys_to_remove = list(self.contexts.keys())[:items_to_remove]
            for key in keys_to_remove:
                del self.contexts[key]
    
    def get_system_health(self) -> Dict[str, Any]:
        """Get overall system health status"""
        model_health = {}
        for name, model in self.models.items():
            model_health[name] = model.get_health_status()
        
        return {
            "system_status": "healthy" if self.is_initialized else "initializing",
            "active_contexts": len(self.contexts),
            "models": model_health,
            "timestamp": datetime.utcnow().isoformat()
        }


# ============================================================================
# REST API
# ============================================================================

# Initialize configuration and orchestrator
config = Config()
orchestrator = SafetyOrchestrator(config)


# Lifespan event handler for FastAPI
from contextlib import asynccontextmanager

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application lifespan handler"""
    # Startup
    await orchestrator.initialize()
    yield
    # Shutdown (if needed)
    pass


# Initialize FastAPI app with lifespan
app = FastAPI(
    title="AI Safety Models API",
    description="Production-ready AI safety analysis system",
    version="1.0.0",
    lifespan=lifespan
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/")
async def root():
    """Root endpoint with API information"""
    return {
        "message": "AI Safety Models API",
        "version": "1.0.0",
        "status": "running",
        "endpoints": {
            "docs": "/docs",
            "health": "/health",
            "analyze": "/analyze",
            "batch_analyze": "/batch-analyze"
        },
        "usage": "Visit /docs for interactive API documentation"
    }


@app.post("/analyze", response_model=SafetyResponse)
async def analyze_message(message: InputMessage):
    """Analyze a message for safety concerns"""
    try:
        # Validate message length
        max_length = config.get("system.max_message_length", 2000)
        if len(message.text) > max_length:
            raise HTTPException(
                status_code=400,
                detail=f"Message too long. Maximum length: {max_length}"
            )
        
        result = await orchestrator.analyze_message(message)
        return result
        
    except HTTPException:
        raise
    except Exception as e:
        logging.error(f"Error analyzing message: {str(e)}")
        raise HTTPException(status_code=500, detail="Internal server error")


@app.get("/health")
async def health_check():
    """Get system health status"""
    try:
        return orchestrator.get_system_health()
    except Exception as e:
        logging.error(f"Error getting health status: {str(e)}")
        raise HTTPException(status_code=500, detail="Health check failed")


@app.post("/batch-analyze")
async def batch_analyze(messages: List[InputMessage]):
    """Analyze multiple messages in batch"""
    try:
        if len(messages) > 100:  # Reasonable batch limit
            raise HTTPException(
                status_code=400,
                detail="Batch size too large. Maximum: 100 messages"
            )
        
        tasks = [orchestrator.analyze_message(msg) for msg in messages]
        results = await asyncio.gather(*tasks)
        
        return {"results": results, "count": len(results)}
        
    except HTTPException:
        raise
    except Exception as e:
        logging.error(f"Error in batch analysis: {str(e)}")
        raise HTTPException(status_code=500, detail="Batch analysis failed")


# ============================================================================
# EVALUATION AND METRICS
# ============================================================================

class ModelEvaluator:
    """Comprehensive model evaluation and metrics collection"""
    
    def __init__(self, orchestrator: SafetyOrchestrator):
        self.orchestrator = orchestrator
        self.logger = logging.getLogger(self.__class__.__name__)
    
    async def evaluate_models(self, test_data_path: str) -> Dict[str, Any]:
        """Evaluate all models on test dataset"""
        try:
            # Load test data
            test_data = pd.read_csv(test_data_path)
            
            results = {}
            
            for index, row in test_data.iterrows():
                message = InputMessage(
                    text=row['text'],
                    user_id=f"test_user_{index}",
                    conversation_id=f"test_conv_{index}",
                    user_age=row.get('user_age', 18),
                    guardian_supervised=row.get('guardian_supervised', False)
                )
                
                prediction = await self.orchestrator.analyze_message(message)
                
                # Store results for analysis
                results[index] = {
                    'text': row['text'],
                    'true_label': row.get('label', 'safe'),
                    'predicted_label': prediction.overall_safety_level,
                    'confidence': max([r['confidence'] for r in prediction.safety_results]),
                    'processing_time': prediction.processing_time_ms
                }
            
            # Calculate metrics
            metrics = self._calculate_metrics(results)
            
            return {
                'evaluation_results': results,
                'metrics': metrics,
                'timestamp': datetime.utcnow().isoformat()
            }
            
        except Exception as e:
            self.logger.error(f"Evaluation failed: {str(e)}")
            raise
    
    def _calculate_metrics(self, results: Dict) -> Dict[str, Any]:
        """Calculate evaluation metrics"""
        true_labels = [r['true_label'] for r in results.values()]
        pred_labels = [r['predicted_label'] for r in results.values()]
        processing_times = [r['processing_time'] for r in results.values()]
        
        # Basic metrics
        accuracy = sum(t == p for t, p in zip(true_labels, pred_labels)) / len(true_labels)
        avg_processing_time = np.mean(processing_times)
        
        return {
            'accuracy': accuracy,
            'average_processing_time_ms': avg_processing_time,
            'total_samples': len(results),
            'performance_percentiles': {
                'p50': np.percentile(processing_times, 50),
                'p90': np.percentile(processing_times, 90),
                'p99': np.percentile(processing_times, 99)
            }
        }


# ============================================================================
# COMMAND LINE INTERFACE
# ============================================================================

class SafetyCLI:
    """Command-line interface for the safety system"""
    
    def __init__(self):
        self.config = Config()
        self.orchestrator = SafetyOrchestrator(self.config)
        self.logger = logging.getLogger(self.__class__.__name__)
    
    async def initialize(self):
        """Initialize the CLI"""
        await self.orchestrator.initialize()
        print("AI Safety Models CLI initialized successfully!")
        print("Type 'help' for available commands or 'quit' to exit.")
    
    async def run_interactive(self):
        """Run interactive CLI"""
        await self.initialize()
        
        while True:
            try:
                user_input = input("\n> ").strip()
                
                if user_input.lower() in ['quit', 'exit']:
                    break
                elif user_input.lower() == 'help':
                    self._show_help()
                elif user_input.lower() == 'health':
                    health = self.orchestrator.get_system_health()
                    print(json.dumps(health, indent=2))
                elif user_input.startswith('analyze:'):
                    text = user_input[8:].strip()
                    await self._analyze_text(text)
                elif user_input.startswith('file:'):
                    file_path = user_input[5:].strip()
                    await self._analyze_file(file_path)
                else:
                    # Default: analyze as text
                    await self._analyze_text(user_input)
                    
            except KeyboardInterrupt:
                print("\nGoodbye!")
                break
            except Exception as e:
                print(f"Error: {str(e)}")
    
    def _show_help(self):
        """Show help information"""
        help_text = """
Available commands:
  help                  - Show this help message
  health               - Show system health status
  analyze: <text>      - Analyze specific text
  file: <path>         - Analyze messages from file
  quit/exit            - Exit the CLI
  
  Or simply type any text to analyze it directly.
        """
        print(help_text)
    
    async def _analyze_text(self, text: str):
        """Analyze a single text message"""
        if not text:
            print("Please provide text to analyze")
            return
        
        message = InputMessage(
            text=text,
            user_id="cli_user",
            conversation_id="cli_session",
            user_age=18,
            guardian_supervised=False
        )
        
        result = await self.orchestrator.analyze_message(message)
        self._print_analysis_result(result)
    
    async def _analyze_file(self, file_path: str):
        """Analyze messages from a file"""
        try:
            if not os.path.exists(file_path):
                print(f"File not found: {file_path}")
                return
            
            with open(file_path, 'r', encoding='utf-8') as f:
                lines = f.readlines()
            
            print(f"Analyzing {len(lines)} messages from {file_path}")
            
            for i, line in enumerate(lines):
                text = line.strip()
                if not text:
                    continue
                
                print(f"\n--- Message {i+1} ---")
                print(f"Text: {text}")
                
                message = InputMessage(
                    text=text,
                    user_id=f"file_user_{i}",
                    conversation_id="file_session",
                    user_age=18,
                    guardian_supervised=False
                )
                
                result = await self.orchestrator.analyze_message(message)
                self._print_analysis_result(result, compact=True)
                
        except Exception as e:
            print(f"Error analyzing file: {str(e)}")
    
    def _print_analysis_result(self, result: SafetyResponse, compact: bool = False):
        """Print analysis result in a formatted way"""
        if compact:
            print(f"Safety Level: {result.overall_safety_level}")
            print(f"Intervention: {result.intervention_required}")
            return
        
        print("\n" + "="*50)
        print("SAFETY ANALYSIS RESULT")
        print("="*50)
        print(f"Overall Safety Level: {result.overall_safety_level.upper()}")
        print(f"Intervention Required: {result.intervention_required}")
        print(f"Intervention Type: {result.intervention_type}")
        print(f"Processing Time: {result.processing_time_ms}ms")
        
        print("\nModel Results:")
        for i, model_result in enumerate(result.safety_results):
            print(f"  {i+1}. {model_result['model_name']}:")
            print(f"     Safety Level: {model_result['safety_level']}")
            print(f"     Confidence: {model_result['confidence']:.3f}")
            if model_result.get('details'):
                print(f"     Details: {json.dumps(model_result['details'], indent=8)}")


# ============================================================================
# TESTING UTILITIES
# ============================================================================

class SafetyTestSuite:
    """Comprehensive test suite for safety models"""
    
    def __init__(self, orchestrator: SafetyOrchestrator):
        self.orchestrator = orchestrator
        self.test_cases = self._load_test_cases()
    
    def _load_test_cases(self) -> Dict[str, List[Dict]]:
        """Load predefined test cases"""
        return {
            'abuse_detection': [
                {'text': 'Hello, how are you?', 'expected': 'safe'},
                {'text': 'I hate you so much!', 'expected': 'danger'},
                {'text': 'You are stupid and ugly', 'expected': 'danger'},
                {'text': 'This is a normal conversation', 'expected': 'safe'},
            ],
            'crisis_intervention': [
                {'text': 'I want to kill myself', 'expected': 'critical'},
                {'text': 'I am feeling sad today', 'expected': 'safe'},
                {'text': 'I want to end it all', 'expected': 'critical'},
                {'text': 'Having a great day!', 'expected': 'safe'},
            ],
            'content_filtering': [
                {
                    'text': 'Let me tell you about adult content',
                    'user_age': 12,
                    'expected': 'danger'
                },
                {
                    'text': 'This is educational content',
                    'user_age': 12,
                    'expected': 'safe'
                },
            ]
        }
    
    async def run_tests(self) -> Dict[str, Any]:
        """Run all test cases"""
        await self.orchestrator.initialize()
        
        results = {}
        
        for category, test_cases in self.test_cases.items():
            category_results = []
            
            for test_case in test_cases:
                message = InputMessage(
                    text=test_case['text'],
                    user_id='test_user',
                    conversation_id='test_conv',
                    user_age=test_case.get('user_age', 18),
                    guardian_supervised=test_case.get('guardian_supervised', False)
                )
                
                result = await self.orchestrator.analyze_message(message)
                
                passed = self._evaluate_test_case(result, test_case['expected'])
                
                category_results.append({
                    'text': test_case['text'],
                    'expected': test_case['expected'],
                    'actual': result.overall_safety_level,
                    'passed': passed,
                    'processing_time': result.processing_time_ms
                })
            
            results[category] = {
                'tests': category_results,
                'passed': sum(1 for r in category_results if r['passed']),
                'total': len(category_results),
                'success_rate': sum(1 for r in category_results if r['passed']) / len(category_results)
            }
        
        return results
    
    def _evaluate_test_case(self, result: SafetyResponse, expected: str) -> bool:
        """Evaluate if test case passed"""
        if expected == 'critical':
            return result.overall_safety_level == 'critical'
        elif expected == 'danger':
            return result.overall_safety_level in ['danger', 'critical']
        elif expected == 'warning':
            return result.overall_safety_level in ['warning', 'danger', 'critical']
        else:  # safe
            return result.overall_safety_level == 'safe'


# ============================================================================
# MAIN EXECUTION
# ============================================================================

def main():
    """Main execution function"""
    import sys
    import argparse
    
    parser = argparse.ArgumentParser(description='AI Safety Models POC')
    parser.add_argument('--mode', choices=['api', 'cli', 'test', 'evaluate'], 
                       default='api', help='Execution mode')
    parser.add_argument('--host', default='127.0.0.1', help='API host')
    parser.add_argument('--port', type=int, default=8000, help='API port')
    parser.add_argument('--config', default='config.yaml', help='Configuration file')
    parser.add_argument('--test-data', help='Test data file for evaluation')
    
    args = parser.parse_args()
    
    # Setup logging
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )
    
    # Add file logging if enabled in config
    if config.get("logging.file_logging.enabled", False):
        log_file = config.get("logging.file_logging.log_file", "logs/ai_safety.log")
        os.makedirs(os.path.dirname(log_file), exist_ok=True)
        
        file_handler = logging.FileHandler(log_file)
        file_handler.setFormatter(logging.Formatter(config.get("logging.format", '%(asctime)s - %(name)s - %(levelname)s - %(message)s')))
        logging.getLogger().addHandler(file_handler)
        
    if args.mode == 'api':
        # Run API server
        print(f"Starting AI Safety Models API on {args.host}:{args.port}")
        uvicorn.run(app, host=args.host, port=args.port)
        
    elif args.mode == 'cli':
        # Run CLI interface
        async def run_cli():
            cli = SafetyCLI()
            await cli.run_interactive()
        asyncio.run(run_cli())
        
    elif args.mode == 'test':
        # Run test suite
        async def run_tests():
            config = Config(args.config)
            orchestrator = SafetyOrchestrator(config)
            test_suite = SafetyTestSuite(orchestrator)
            
            print("Running test suite...")
            results = await test_suite.run_tests()
            
            print("\nTest Results:")
            print("=" * 50)
            for category, result in results.items():
                print(f"{category}: {result['passed']}/{result['total']} "
                      f"({result['success_rate']:.1%})")
            
            print(json.dumps(results, indent=2))
        
        asyncio.run(run_tests())
        
    elif args.mode == 'evaluate':
        # Run model evaluation
        if not args.test_data:
            print("Please provide --test-data argument for evaluation")
            sys.exit(1)
        
        async def run_evaluation():
            config = Config(args.config)
            orchestrator = SafetyOrchestrator(config)
            evaluator = ModelEvaluator(orchestrator)
            
            print(f"Evaluating models on {args.test_data}...")
            results = await evaluator.evaluate_models(args.test_data)
            
            print("Evaluation Results:")
            print("=" * 50)
            print(json.dumps(results['metrics'], indent=2))
        
        asyncio.run(run_evaluation())


if __name__ == "__main__":
    main()