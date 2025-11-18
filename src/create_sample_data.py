import pandas as pd
import numpy as np

def create_sample_data():
    """Crea datos de ejemplo similares a los que tendríamos de S3"""
    
    # Crear datos de usuarios y productos
    np.random.seed(42)  # Para resultados consistentes
    
    data = []
    for user_id in range(1, 101):  # 100 usuarios
        for product_id in range(1, 21):  # 20 productos
            # Simular ratings (1-5 estrellas)
            rating = np.random.randint(1, 6)
            
            # Algunos productos no son calificados por todos los usuarios
            if np.random.random() > 0.3:  # 70% de probabilidad de rating
                data.append({
                    'user_id': user_id,
                    'product_id': product_id,
                    'rating': rating,
                    'timestamp': f'2024-01-{np.random.randint(1, 28):02d}'
                })
    
    df = pd.DataFrame(data)
    return df

def create_product_catalog():
    """Crea un catálogo de productos con descripciones"""
    
    products = []
    categories = ['Electrónicos', 'Ropa', 'Hogar', 'Deportes', 'Libros']
    
    for i in range(1, 21):
        category = categories[i % len(categories)]
        products.append({
            'product_id': i,
            'product_name': f'Producto {i}',
            'category': category,
            'description': f'Descripción detallada del producto {i} en categoría {category}',
            'price': round(np.random.uniform(10, 200), 2)
        })
    
    return pd.DataFrame(products)

if __name__ == "__main__":
    # Crear y guardar los datos
    ratings_df = create_sample_data()
    products_df = create_product_catalog()
    
    # Guardar como CSV
    ratings_df.to_csv('data/sample_ratings.csv', index=False)
    products_df.to_csv('data/sample_products.csv', index=False)
    
    print("Datos de ejemplo creados:")
    print(f"   - {len(ratings_df)} ratings de usuarios")
    print(f"   - {len(products_df)} productos en catálogo")
    print("Guardados en: data/sample_ratings.csv y data/sample_products.csv")