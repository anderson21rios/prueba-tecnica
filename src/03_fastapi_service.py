from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import List, Optional
import pandas as pd
import numpy as np
import uvicorn
import os
from dotenv import load_dotenv

# Cargar variables de entorno
load_dotenv()

# Reutilizar nuestra clase de recomendaciones
class ProductRecommender:
    def __init__(self):
        print("Inicializando sistema de recomendaciones...")
        self.ratings = pd.read_csv('data/sample_ratings.csv')
        self.products = pd.read_csv('data/sample_products.csv')
        self.products_with_embeddings = self.create_product_embeddings(self.products.copy())
    
    def cosine_similarity_simple(self, vec1, vec2):
        """Calcula similitud coseno manualmente"""
        dot_product = np.dot(vec1, vec2)
        norm_vec1 = np.linalg.norm(vec1)
        norm_vec2 = np.linalg.norm(vec2)
        return dot_product / (norm_vec1 * norm_vec2)
    
    def create_product_embeddings(self, products_df):
        """Crea embeddings simulados para productos"""
        print("Creando embeddings para productos...")
        num_products = len(products_df)
        embedding_dim = 1536
        
        np.random.seed(42)
        simulated_embeddings = np.random.randn(num_products, embedding_dim)
        embeddings_normalized = simulated_embeddings / np.linalg.norm(simulated_embeddings, axis=1, keepdims=True)
        
        products_df['embedding'] = list(embeddings_normalized)
        print(f"Embeddings creados para {num_products} productos")
        return products_df
    
    def find_similar_products(self, target_product_id: int, top_k: int = 5):
        """Encuentra productos similares"""
        target_product = self.products_with_embeddings[
            self.products_with_embeddings['product_id'] == target_product_id
        ]
        
        if len(target_product) == 0:
            return []
            
        target_embedding = target_product['embedding'].values[0]
        target_name = target_product['product_name'].values[0]
        
        similarities = []
        for _, product in self.products_with_embeddings.iterrows():
            if product['product_id'] != target_product_id:
                similarity = self.cosine_similarity_simple(target_embedding, product['embedding'])
                product_info = {
                    'product_id': product['product_id'],
                    'product_name': product['product_name'],
                    'category': product['category'],
                    'price': float(product['price']),
                    'similarity_score': float(similarity)
                }
                similarities.append(product_info)
        
        similarities.sort(key=lambda x: x['similarity_score'], reverse=True)
        return similarities[:top_k]
    
    def recommend_for_user(self, user_id: int, top_k: int = 5):
        """Recomienda productos para un usuario"""
        user_ratings = self.ratings[self.ratings['user_id'] == user_id]
        rated_products = user_ratings['product_id'].tolist()
        
        if not rated_products:
            # Recomendar productos populares para usuarios nuevos
            product_popularity = self.ratings['product_id'].value_counts()
            popular_products = product_popularity.head(top_k).index.tolist()
            
            recommendations = []
            for pid in popular_products:
                product_info = self.products[self.products['product_id'] == pid]
                if len(product_info) > 0:
                    product_data = product_info.iloc[0]
                    recommendations.append({
                        'product_id': pid,
                        'product_name': product_data['product_name'],
                        'category': product_data['category'],
                        'price': float(product_data['price']),
                        'recommendation_type': 'popular',
                        'score': 1.0
                    })
            return recommendations
        
        # Usar el producto mejor calificado como base
        best_rated = user_ratings.loc[user_ratings['rating'].idxmax()]
        base_product_id = best_rated['product_id']
        
        # Encontrar productos similares
        similar_products = self.find_similar_products(base_product_id, top_k * 2)
        
        # Filtrar productos ya rating
        recommendations = [
            {**product, 'recommendation_type': 'content_based', 'score': product['similarity_score']}
            for product in similar_products
            if product['product_id'] not in rated_products
        ][:top_k]
        
        return recommendations

# Inicializar FastAPI
app = FastAPI(
    title="ShopAI Recommendation API",
    description="Sistema de recomendaciones para e-commerce usando embeddings",
    version="1.0.0"
)

# Inicializar el recomendador
recommender = ProductRecommender()

# Modelos Pydantic para las requests/responses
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
    recommendation_type: Optional[str] = None
    score: Optional[float] = None

class RecommendationResponse(BaseModel):
    recommendations: List[ProductResponse]
    user_id: Optional[int] = None
    product_id: Optional[int] = None
    recommendation_type: str

# Endpoints de la API
@app.get("/")
async def root():
    return {
        "message": "ShopAI Recommendation API está funcionando!",
        "endpoints": {
            "health": "/health",
            "similar_products": "/similar-products/{product_id}",
            "user_recommendations": "/recommend/{user_id}",
            "hybrid_recommendation": "/recommend"
        }
    }

@app.get("/health")
async def health_check():
    return {"status": "healthy", "service": "ShopAI Recommendation API"}

@app.get("/similar-products/{product_id}", response_model=RecommendationResponse)
async def get_similar_products(product_id: int, top_k: int = 5):
    """Obtiene productos similares a un producto dado"""
    try:
        similar_products = recommender.find_similar_products(product_id, top_k)
        
        return RecommendationResponse(
            recommendations=similar_products,
            product_id=product_id,
            recommendation_type="similar_products"
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error: {str(e)}")

@app.get("/recommend/{user_id}", response_model=RecommendationResponse)
async def get_user_recommendations(user_id: int, top_k: int = 5):
    """Obtiene recomendaciones personalizadas para un usuario"""
    try:
        recommendations = recommender.recommend_for_user(user_id, top_k)
        
        return RecommendationResponse(
            recommendations=recommendations,
            user_id=user_id,
            recommendation_type="personalized"
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error: {str(e)}")

@app.post("/recommend", response_model=RecommendationResponse)
async def hybrid_recommendation(request: RecommendationRequest):
    """Endpoint flexible para recomendaciones híbridas"""
    try:
        if request.user_id is not None:
            # Recomendación personalizada
            recommendations = recommender.recommend_for_user(request.user_id, request.top_k)
            rec_type = "personalized"
            user_id = request.user_id
            product_id = None
        elif request.product_id is not None:
            # Productos similares
            recommendations = recommender.find_similar_products(request.product_id, request.top_k)
            rec_type = "similar_products"
            user_id = None
            product_id = request.product_id
        else:
            raise HTTPException(status_code=400, detail="Debe proporcionar user_id o product_id")
        
        return RecommendationResponse(
            recommendations=recommendations,
            user_id=user_id,
            product_id=product_id,
            recommendation_type=rec_type
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error: {str(e)}")

@app.get("/products")
async def get_products():
    """Obtiene todos los productos disponibles"""
    products = recommender.products.to_dict('records')
    return {"products": products}

if __name__ == "__main__":
    print("Iniciando servidor FastAPI...")
    print("Documentación disponible en: http://localhost:8000/docs")
    uvicorn.run(app, host="0.0.0.0", port=8000)