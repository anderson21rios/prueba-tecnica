import pandas as pd
import numpy as np
import openai
from sklearn.metrics.pairwise import cosine_similarity
import os
from dotenv import load_dotenv
import time

# Cargar variables de entorno
load_dotenv()

class ProductRecommender:
    def __init__(self):
        # En un caso real, aquí pondríamos nuestra API key de OpenAI
        # openai.api_key = os.getenv('OPENAI_API_KEY')
        print("Inicializando sistema de recomendaciones...")
        
    def create_product_embeddings(self, products_df):
        """
        Crea embeddings para los productos usando sus descripciones
        En este ejemplo, simularemos los embeddings por ahora
        """
        print("Creando embeddings para productos...")
        
        # En un caso real, llamaríamos a la API de OpenAI:
        # embeddings = openai.Embedding.create(
        #     input=product_descriptions,
        #     model="text-embedding-ada-002"
        # )
        
        # Por ahora, simulamos embeddings para demostrar el concepto
        num_products = len(products_df)
        embedding_dim = 1536  # Dimensión típica de embeddings de OpenAI
        
        # Crear embeddings simulados (en realidad serían de OpenAI)
        np.random.seed(42)
        simulated_embeddings = np.random.randn(num_products, embedding_dim)
        
        # Normalizar para hacerlos más realistas
        embeddings_normalized = simulated_embeddings / np.linalg.norm(simulated_embeddings, axis=1, keepdims=True)
        
        # Agregar los embeddings al DataFrame
        products_df['embedding'] = list(embeddings_normalized)
        
        print(f"Embeddings creados para {num_products} productos")
        return products_df
    
    def find_similar_products(self, products_df, target_product_id, top_k=5):
        """
        Encuentra productos similares basado en embeddings
        """
        print(f"Buscando productos similares al producto {target_product_id}...")
        
        # Obtener el embedding del producto objetivo
        target_embedding = products_df[products_df['product_id'] == target_product_id]['embedding'].values[0]
        
        # Calcular similitudes con todos los productos
        similarities = []
        for _, product in products_df.iterrows():
            if product['product_id'] != target_product_id:
                similarity = cosine_similarity(
                    [target_embedding], 
                    [product['embedding']]
                )[0][0]
                similarities.append((product['product_id'], similarity, product['product_name']))
        
        # Ordenar por similitud y tomar los top_k
        similarities.sort(key=lambda x: x[1], reverse=True)
        top_similar = similarities[:top_k]
        
        return top_similar
    
    def recommend_for_user(self, ratings_df, products_df, user_id, top_k=5):
        """
        Recomienda productos para un usuario específico
        """
        print(f"Generando recomendaciones para usuario {user_id}...")
        
        # Obtener productos que el usuario ya ha rating
        user_ratings = ratings_df[ratings_df['user_id'] == user_id]
        rated_products = user_ratings['product_id'].tolist()
        
        if not rated_products:
            print("Usuario sin ratings. Recomendando productos populares...")
            # Recomendar productos más populares
            product_popularity = ratings_df['product_id'].value_counts()
            recommendations = product_popularity.head(top_k).index.tolist()
            return [(pid, 1.0, products_df[products_df['product_id'] == pid]['product_name'].values[0]) 
                   for pid in recommendations]
        
        # Tomar el producto mejor calificado del usuario como base
        best_rated = user_ratings.loc[user_ratings['rating'].idxmax()]
        base_product_id = best_rated['product_id']
        
        print(f"Basado en tu producto favorito: {base_product_id}")
        
        # Encontrar productos similares
        similar_products = self.find_similar_products(products_df, base_product_id, top_k * 2)
        
        # Filtrar productos que el usuario ya ha rating
        recommendations = [product for product in similar_products 
                          if product[0] not in rated_products][:top_k]
        
        return recommendations

def main():
    print("INICIANDO SISTEMA DE RECOMENDACIONES CON OPENAI")
    print("=" * 55)
    
    # Cargar datos
    ratings = pd.read_csv('data/sample_ratings.csv')
    products = pd.read_csv('data/sample_products.csv')
    
    # Inicializar el recomendador
    recommender = ProductRecommender()
    
    # Crear embeddings (simulados por ahora)
    products_with_embeddings = recommender.create_product_embeddings(products)
    
    # Probar el sistema de recomendación
    print("\nDEMOSTRACIÓN DEL SISTEMA")
    print("-" * 30)
    
    # Ejemplo 1: Productos similares
    target_product = 16  # El producto más popular
    similar_products = recommender.find_similar_products(products_with_embeddings, target_product)
    
    print(f"\nProductos similares al '{products[products['product_id'] == target_product]['product_name'].values[0]}':")
    for product_id, similarity, product_name in similar_products:
        print(f"   {product_name} (ID: {product_id}) - Similitud: {similarity:.3f}")
    
    # Ejemplo 2: Recomendaciones para usuario
    test_user_id = 34  # El usuario más activo
    user_recommendations = recommender.recommend_for_user(ratings, products_with_embeddings, test_user_id)
    
    print(f"\nRecomendaciones para Usuario {test_user_id}:")
    for product_id, similarity, product_name in user_recommendations:
        print(f"   {product_name} (ID: {product_id}) - Score: {similarity:.3f}")
    
    # Ejemplo 3: Usuario nuevo
    new_user_id = 99  # Usuario con pocos ratings
    new_user_recommendations = recommender.recommend_for_user(ratings, products_with_embeddings, new_user_id)
    
    print(f"\n Recomendaciones para Usuario Nuevo {new_user_id}:")
    for product_id, similarity, product_name in new_user_recommendations:
        print(f"   {product_name} (ID: {product_id}) - Score: {similarity:.3f}")
    
    print("\n ¡Sistema de recomendaciones funcionando!")
    print(" En un caso real, conectaríamos con la API real de OpenAI")
    print(" Próximo paso: Integración con API real y servicio web")

if __name__ == "__main__":
    main()