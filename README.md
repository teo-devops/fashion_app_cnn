# Fashion AI Manager 👗🤖

> Plataforma integrada de Computer Vision e IA Generativa para la gestión de catálogos de moda.  
> Proyecto Final — Data Mining Lab | MasterData

---

## 🚀 Características

| Módulo | Descripción |
|--------|-------------|
| **AI Image Recognition** | Clasifica prendas (camisetas, pantalones, bolsos…) con una CNN personalizada entrenada en Fashion-MNIST |
| **Semantic Search** | Búsqueda por conceptos ("outfit elegante para una gala") usando embeddings de texto y similitud coseno |
| **AI Copywriting** | Genera descripciones de marketing profesionales de 3 frases para cualquier producto del catálogo |
| **Catalog Dashboard** | Exploración interactiva de metadata: marcas, modelos, materiales y precios |
| **Data Science Sandbox** | Notebook con EDA completo, reducción de dimensionalidad (PCA) y benchmarking de modelos clásicos |

---

## 📂 Estructura del proyecto

```
app_fashion_ai/
├── dataset/
│   ├── fashion-mnist_test.csv          # Datos de píxeles para test
│   └── fashion_mnist_metadata.json     # Metadata enriquecida de productos
├── notebooks/
│   ├── fashion_ai.ipynb                # Entrenamiento y análisis de datos
│   └── fashion_cnn.pth                 # Pesos del modelo PyTorch guardado
├── app.py                              # Aplicación frontend en Streamlit
└── requirements.txt                    # Dependencias Python
```

---

## 🛠️ Requisitos previos

- **Python 3.9+**
- **[Ollama](https://ollama.com)** — necesario para las funcionalidades LLM locales

Una vez instalado Ollama, descarga los modelos necesarios:

```bash
ollama pull llama3
ollama pull nomic-embed-text
```

---

## ⚙️ Instalación

1. Clona el repositorio:

```bash
git clone <your-repo-url>
cd app_fashion_ai
```

2. Instala las dependencias:

```bash
pip install -r requirements.txt
```

---

## 💻 Uso

### Entrenamiento del modelo (opcional)

El proyecto incluye un modelo preentrenado (`fashion_cnn.pth`). Para reproducir el análisis y el proceso de entrenamiento:

```bash
jupyter notebook notebooks/fashion_ai.ipynb
```

### Lanzar el dashboard

```bash
streamlit run app.py
```

---

## 🧠 Metodología

### Computer Vision

- **Dataset:** Fashion-MNIST (60.000 imágenes de entrenamiento, 10.000 de test)
- **Arquitectura CNN:** 2 capas convolucionales → ReLU → Max Pooling → 2 capas fully connected
- **Precisión:** ~90% en datos de validación

### Machine Learning clásico

- **PCA:** Reducción de 784 dimensiones (píxeles) a ~200 componentes conservando el 95% de la varianza
- **Benchmarking:** Comparativa entre SVM (kernel Poly), Random Forest y KNN

### IA Generativa

- **Embeddings:** Metadata textual vectorizada con `nomic-embed-text` para búsqueda por similitud coseno
- **LLM:** Llama 3 con prompting específico por atributos del producto para generación de copy consistente y creativo

---

## 🔧 Tecnologías

| Capa | Tecnología |
|------|------------|
| Frontend | Streamlit |
| Deep Learning | PyTorch |
| IA Generativa | Ollama (Llama 3, nomic-embed-text) |
| Análisis de datos | Pandas, NumPy, Scikit-Learn |
| Visualización | Matplotlib, Seaborn |

---

## 👤 Autor

**Mateo gil martinez**  

