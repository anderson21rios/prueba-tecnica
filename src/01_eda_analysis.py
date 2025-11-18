import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os

# Configurar matplotlib para mostrar gráficos
plt.rcParams['figure.figsize'] = (12, 6)
sns.set_style("whitegrid")

def main():
    print("INICIANDO ANÁLISIS EXPLORATORIO DE DATOS")
    print("=" * 50)
    
    # Cargar datos
    print("Cargando datos...")
    ratings = pd.read_csv('data/sample_ratings.csv')
    products = pd.read_csv('data/sample_products.csv')
    
    print(f"Ratings cargados: {len(ratings)} registros")
    print(f"Productos cargados: {len(products)} productos")
    
    # 1. Análisis básico de ratings
    print("\n1. ANÁLISIS DE RATINGS")
    print("-" * 30)
    
    print(f"Rango de fechas: {ratings['timestamp'].min()} to {ratings['timestamp'].max()}")
    print(f"Rating promedio: {ratings['rating'].mean():.2f}")
    print(f"Rating más común: {ratings['rating'].mode().values[0]}")
    
    # Distribución de ratings
    rating_dist = ratings['rating'].value_counts().sort_index()
    print("\nDistribución de ratings:")
    for rating, count in rating_dist.items():
        print(f"  {rating} estrellas: {count} ratings ({count/len(ratings)*100:.1f}%)")
    
    # 2. Análisis de usuarios
    print("\n2. ANÁLISIS DE USUARIOS")
    print("-" * 30)
    
    user_activity = ratings['user_id'].value_counts()
    print(f"Total de usuarios únicos: {ratings['user_id'].nunique()}")
    print(f"Usuario más activo: ID {user_activity.idxmax()} con {user_activity.max()} ratings")
    print(f"Promedio de ratings por usuario: {user_activity.mean():.1f}")
    
    # 3. Análisis de productos
    print("\n3. ANÁLISIS DE PRODUCTOS")
    print("-" * 30)
    
    product_ratings = ratings['product_id'].value_counts()
    print(f"Producto más popular: ID {product_ratings.idxmax()} con {product_ratings.max()} ratings")
    
    # Unir con información de productos
    product_stats = ratings.groupby('product_id').agg({
        'rating': ['count', 'mean', 'std']
    }).round(2)
    product_stats.columns = ['num_ratings', 'avg_rating', 'rating_std']
    product_stats = product_stats.reset_index()
    
    # Combinar con información del catálogo
    product_full = product_stats.merge(products, on='product_id')
    
    print("\nTop 5 productos mejor calificados (mínimo 10 ratings):")
    top_products = product_full[product_full['num_ratings'] >= 10].nlargest(5, 'avg_rating')
    for _, row in top_products.iterrows():
        print(f"  {row['product_name']}: {row['avg_rating']} ({row['num_ratings']} ratings)")
    
    # 4. CREAR GRÁFICOS
    print("\n4. GENERANDO GRÁFICOS...")
    
    # Crear carpeta para gráficos si no existe
    os.makedirs('notebooks/figures', exist_ok=True)
    
    # Gráfico 1: Distribución de ratings
    plt.figure(figsize=(15, 10))
    
    plt.subplot(2, 3, 1)
    ratings['rating'].value_counts().sort_index().plot(kind='bar', color='skyblue')
    plt.title('Distribución de Ratings')
    plt.xlabel('Rating (estrellas)')
    plt.ylabel('Frecuencia')
    
    # Gráfico 2: Ratings por categoría
    plt.subplot(2, 3, 2)
    category_ratings = ratings.merge(products, on='product_id')
    category_ratings.groupby('category')['rating'].mean().sort_values().plot(kind='barh', color='lightgreen')
    plt.title('Rating Promedio por Categoría')
    plt.xlabel('Rating Promedio')
    
    # Gráfico 3: Actividad de usuarios
    plt.subplot(2, 3, 3)
    user_activity.hist(bins=20, color='orange', edgecolor='black', alpha=0.7)
    plt.title('Distribución de Ratings por Usuario')
    plt.xlabel('Número de Ratings')
    plt.ylabel('Cantidad de Usuarios')
    
    # Gráfico 4: Productos más rating
    plt.subplot(2, 3, 4)
    product_ratings.head(10).plot(kind='bar', color='purple', alpha=0.7)
    plt.title('Top 10 Productos Más Rating')
    plt.xlabel('Product ID')
    plt.ylabel('Número de Ratings')
    plt.xticks(rotation=45)
    
    # Gráfico 5: Precios vs Rating
    plt.subplot(2, 3, 5)
    plt.scatter(product_full['price'], product_full['avg_rating'], alpha=0.6)
    plt.title('Precio vs Rating Promedio')
    plt.xlabel('Precio')
    plt.ylabel('Rating Promedio')
    
    # Gráfico 6: Categorías de productos
    plt.subplot(2, 3, 6)
    products['category'].value_counts().plot(kind='pie', autopct='%1.1f%%')
    plt.title('Distribución por Categoría')
    
    plt.tight_layout()
    plt.savefig('notebooks/figures/eda_analysis.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    print("\n RESUMEN DEL ANÁLISIS:")

if __name__ == "__main__":
    main()