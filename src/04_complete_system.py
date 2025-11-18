"""
SISTEMA COMPLETO SHOPAI RECOMMENDATION
Prueba técnica para Ingeniero de IA/ML
"""

import pandas as pd
import numpy as np
import openai
from fastapi import FastAPI, HTTPException, BackgroundTasks
from pydantic import BaseModel
from typing import List, Optional, Dict
import uvicorn
import os
from dotenv import load_dotenv
import time
import logging
from datetime import datetime

# Configurar logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Cargar variables de entorno
load_dotenv()

class ShopAIRecommender:
    """
    Sistema completo de recomendaciones para ShopAI
    Combina embeddings de OpenAI con lógica de negocio
    """
    
    def __init__(self):
        logger.info("Inicializando ShopAI Recommendation System...")
        
        # Configurar OpenAI (en un caso real, usaríamos una API key real)
        # openai.api_key = os.getenv('OPENAI_API_KEY')
        
        # Cargar datos
        self.ratings = self.load_data()
        self.products = pd.read_csv('data/sample_products.csv')
        
        # Generar embeddings (simulados por ahora)
        self.products_with_embeddings = self.generate_embeddings(self.products)
        
        # Métricas de monitoreo
        self.metrics = {
            'api_calls': 0,
            'recommendations_generated': 0,
            'errors': 0,
            'last_retraining': datetime.now().isoformat()
        }
        
        logger.info("Sistema inicializado correctamente")
    
    def load_data(self) -> pd.DataFrame:
        """Cargar datos desde CSV (en realidad sería desde S3)"""
        logger.info("Cargando datos de ratings...")
        return pd.read_csv('data/sample_ratings.csv')
    
    def generate_embeddings(self, products_df: pd.DataFrame) -> pd.DataFrame:
        """
        Generar embeddings para productos usando OpenAI
        Por ahora simulamos, pero esta sería la implementación real:
        """
        logger.info("🤖 Generando embeddings para productos...")
        
        # SIMULACIÓN - En realidad llamaríamos a OpenAI API
        # embeddings = []
        # for _, product in products_df.iterrows():
        #     text = f"{product['product_name']}. {product['description']}. Category: {product['category']}"
        #     response = openai.Embedding.create(
        #         input=text,
        #         model="text-embedding-ada-002"
        #     )
        #     embedding = response['data'][0]['embedding']
        #     embeddings.append(embedding)
        
        # Simular embeddings
        np.random.seed(42)
        num_products = len(products_df)
        embedding_dim = 1536
        simulated_embeddings = np.random.randn(num_products, embedding_dim)
        embeddings_normalized = simulated_embeddings / np.linalg.norm(simulated_embeddings, axis=1, keepdims=True)
        
        products_df['embedding'] = list(embeddings_normalized)
        products_df['embedding_generated_at'] = datetime.now().isoformat()
        
        logger.info(f"Embeddings generados para {num_products} productos")
        return products_df
    
    def cosine_similarity(self, vec1: np.ndarray, vec2: np.ndarray) -> float:
        """Calcular similitud coseno entre dos vectores"""
        return np.dot(vec1, vec2) / (np.linalg.norm(vec1) * np.linalg.norm(vec2))
    
    def get_similar_products(self, product_id: int, top_k: int = 5) -> List[Dict]:
        """Obtener productos similares basado en embeddings"""
        logger.info(f"Buscando productos similares a {product_id}")
        
        product = self.products_with_embeddings[
            self.products_with_embeddings['product_id'] == product_id
        ]
        
        if product.empty:
            raise ValueError(f"Producto {product_id} no encontrado")
        
        target_embedding = product['embedding'].values[0]
        similarities = []
        
        for _, p in self.products_with_embeddings.iterrows():
            if p['product_id'] != product_id:
                similarity = self.cosine_similarity(target_embedding, p['embedding'])
                similarities.append({
                    'product_id': p['product_id'],
                    'product_name': p['product_name'],
                    'category': p['category'],
                    'price': float(p['price']),
                    'similarity_score': float(similarity),
                    'recommendation_type': 'semantic_similarity'
                })
        
        similarities.sort(key=lambda x: x['similarity_score'], reverse=True)
        self.metrics['recommendations_generated'] += 1
        
        return similarities[:top_k]
    
    def get_collaborative_recommendations(self, user_id: int, top_k: int = 5) -> List[Dict]:
        """Recomendaciones basadas en filtrado colaborativo simple"""
        logger.info(f"Generando recomendaciones colaborativas para usuario {user_id}")
        
        # Usuarios similares (basado en ratings)
        user_ratings = self.ratings[self.ratings['user_id'] == user_id]
        
        if user_ratings.empty:
            return self.get_popular_products(top_k)
        
        # Encontrar productos populares entre usuarios con tastes similares
        user_products = set(user_ratings['product_id'])
        
        # Productos mejor calificados por otros usuarios
        other_ratings = self.ratings[~self.ratings['product_id'].isin(user_products)]
        popular_products = other_ratings.groupby('product_id').agg({
            'rating': ['mean', 'count']
        }).round(3)
        
        popular_products.columns = ['avg_rating', 'rating_count']
        popular_products = popular_products.reset_index()
        
        # Filtrar productos con suficiente ratings y unir info
        recommendations = []
        for _, product in popular_products.nlargest(top_k * 2, 'avg_rating').iterrows():
            if product['rating_count'] >= 5:  # Mínimo de ratings
                product_info = self.products[self.products['product_id'] == product['product_id']].iloc[0]
                recommendations.append({
                    'product_id': product['product_id'],
                    'product_name': product_info['product_name'],
                    'category': product_info['category'],
                    'price': float(product_info['price']),
                    'avg_rating': float(product['avg_rating']),
                    'rating_count': int(product['rating_count']),
                    'recommendation_type': 'collaborative_filtering'
                })
        
        return recommendations[:top_k]
    
    def get_popular_products(self, top_k: int = 5) -> List[Dict]:
        """Obtener productos populares (para cold start)"""
        product_popularity = self.ratings['product_id'].value_counts()
        popular_products = []
        
        for product_id, count in product_popularity.head(top_k).items():
            product_info = self.products[self.products['product_id'] == product_id].iloc[0]
            popular_products.append({
                'product_id': product_id,
                'product_name': product_info['product_name'],
                'category': product_info['category'],
                'price': float(product_info['price']),
                'popularity_score': float(count / product_popularity.max()),
                'recommendation_type': 'popularity'
            })
        
        return popular_products
    
    def hybrid_recommendation(self, user_id: Optional[int] = None, product_id: Optional[int] = None, top_k: int = 5) -> Dict:
        """Recomendación híbrida que combina múltiples enfoques"""
        logger.info(f"Generando recomendación híbrida")
        
        recommendations = []
        
        if product_id is not None:
            # Recomendación basada en producto
            similar_products = self.get_similar_products(product_id, top_k)
            recommendations.extend(similar_products)
        
        if user_id is not None:
            # Recomendación basada en usuario
            user_recs = self.get_collaborative_recommendations(user_id, top_k)
            recommendations.extend(user_recs)
        
        if not recommendations:
            # Fallback a productos populares
            recommendations = self.get_popular_products(top_k)
        
        # Eliminar duplicados y ordenar
        seen = set()
        unique_recommendations = []
        for rec in recommendations:
            rec_id = rec['product_id']
            if rec_id not in seen:
                seen.add(rec_id)
                unique_recommendations.append(rec)
        
        # Mezclar y limitar
        np.random.shuffle(unique_recommendations)
        
        self.metrics['recommendations_generated'] += 1
        
        return {
            'recommendations': unique_recommendations[:top_k],
            'generated_at': datetime.now().isoformat(),
            'total_products_considered': len(recommendations)
        }
    
    def get_metrics(self) -> Dict:
        """Obtener métricas del sistema"""
        return {
            **self.metrics,
            'system_uptime': 'active',
            'total_products': len(self.products),
            'total_users': self.ratings['user_id'].nunique(),
            'total_ratings': len(self.ratings)
        }

# Inicializar FastAPI y el recomendador
app = FastAPI(
    title="ShopAI Recommendation Engine",
    description="Sistema completo de recomendaciones para e-commerce usando IA",
    version="2.0.0"
)

recommender = ShopAIRecommender()

# Modelos de datos
class RecommendationRequest(BaseModel):
    user_id: Optional[int] = None
    product_id: Optional[int] = None
    top_k: int = 5

class ProductResponse(BaseModel):
    product_id: int
    product_name: str
    category: str
    price: float
    similarity_score: Optional[float] = None
    avg_rating: Optional[float] = None
    rating_count: Optional[int] = None
    popularity_score: Optional[float] = None
    recommendation_type: str

class RecommendationResponse(BaseModel):
    recommendations: List[ProductResponse]
    generated_at: str
    total_products_considered: int
    user_id: Optional[int] = None
    product_id: Optional[int] = None

class MetricsResponse(BaseModel):
    metrics: Dict
    system_status: str

# Endpoints
@app.get("/")
async def root():
    return {
        "message": "ShopAI Recommendation Engine v2.0",
        "description": "Sistema completo de recomendaciones con IA",
        "endpoints": {
            "docs": "/docs",
            "health": "/health",
            "metrics": "/metrics",
            "recommend": "/recommend",
            "similar": "/similar/{product_id}",
            "user_recs": "/user/{user_id}/recommendations"
        }
    }

@app.get("/health")
async def health():
    return {"status": "healthy", "timestamp": datetime.now().isoformat()}

@app.get("/metrics", response_model=MetricsResponse)
async def get_metrics():
    return MetricsResponse(
        metrics=recommender.get_metrics(),
        system_status="operational"
    )

@app.post("/recommend", response_model=RecommendationResponse)
async def get_recommendations(request: RecommendationRequest):
    """Endpoint principal para recomendaciones híbridas"""
    try:
        result = recommender.hybrid_recommendation(
            user_id=request.user_id,
            product_id=request.product_id,
            top_k=request.top_k
        )
        
        return RecommendationResponse(
            recommendations=result['recommendations'],
            generated_at=result['generated_at'],
            total_products_considered=result['total_products_considered'],
            user_id=request.user_id,
            product_id=request.product_id
        )
    except Exception as e:
        logger.error(f"Error en recomendación: {str(e)}")
        recommender.metrics['errors'] += 1
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/similar/{product_id}", response_model=RecommendationResponse)
async def get_similar_products(product_id: int, top_k: int = 5):
    """Obtener productos similares semánticamente"""
    try:
        similar_products = recommender.get_similar_products(product_id, top_k)
        
        return RecommendationResponse(
            recommendations=similar_products,
            generated_at=datetime.now().isoformat(),
            total_products_considered=len(similar_products),
            product_id=product_id
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/user/{user_id}/recommendations", response_model=RecommendationResponse)
async def get_user_recommendations(user_id: int, top_k: int = 5):
    """Obtener recomendaciones personalizadas para usuario"""
    try:
        result = recommender.hybrid_recommendation(user_id=user_id, top_k=top_k)
        
        return RecommendationResponse(
            recommendations=result['recommendations'],
            generated_at=result['generated_at'],
            total_products_considered=result['total_products_considered'],
            user_id=user_id
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

# if __name__ == "__main__":
#     logger.info("Iniciando ShopAI Recommendation Engine...")
#     logger.info("API Docs: http://localhost:8000/docs")    
#     uvicorn.run(app, host="0.0.0.0", port=8000)

if __name__ == "__main__":
    logger.info("Iniciando ShopAI Recommendation Engine...")
    
    # Obtener puerto de variable de entorno (para Render/Railway)
    port = int(os.getenv("PORT", 8000))
    
    logger.info(f"API Docs: http://0.0.0.0:{port}/docs")
    logger.info("Sistema desplegado en la nube")
    
    uvicorn.run(app, host="0.0.0.0", port=port)