import streamlit as st
import pandas as pd
import json
import ollama
import torch
import torch.nn as nn
import numpy as np
import os

# Configuración de la página
st.set_page_config(page_title="Fashion AI Manager", layout="wide")


# --- 1. ARQUITECTURA DE LA CNN ---
# Debe ser idéntica a la del entrenamiento en el Notebook
class FashionCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv_layer = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2)
        )
        self.fc_layer = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * 7 * 7, 128),
            nn.ReLU(),
            nn.Linear(128, 10)
        )

    def forward(self, x):
        return self.fc_layer(self.conv_layer(x))


# --- 2. FUNCIONES DE CARGA (Con Cache) ---

@st.cache_resource
def load_data():
    # Rutas relativas al proyecto
    pixel_path = "dataset/fashion-mnist_test.csv"
    meta_path = "dataset/fashion_mnist_metadata.json"

    df_pixels = pd.read_csv(pixel_path)
    with open(meta_path, 'r') as f:
        metadata_list = json.load(f)

    label_map = {0: 'T-shirt/top', 1: 'Trouser', 2: 'Pullover', 3: 'Dress', 4: 'Coat',
                 5: 'Sandal', 6: 'Shirt', 7: 'Sneaker', 8: 'Bag', 9: 'Ankle boot'}

    df_meta = pd.DataFrame(metadata_list)
    df_meta['category_name'] = df_pixels['label'].map(label_map)

    # Aplanamos el JSON de metadata
    df_expanded = pd.json_normalize(df_meta['metadata'])
    df_final = pd.concat([df_meta.drop(columns=['metadata']), df_expanded], axis=1)

    # Definimos columnas para la búsqueda semántica
    search_cols = ['category_name', 'brand', 'model', 'materials']
    actual_cols = [c for c in search_cols if c in df_final.columns]
    df_final['text_for_search'] = df_final[actual_cols].fillna('').astype(str).agg(' '.join, axis=1)

    return df_final, df_pixels, label_map


@st.cache_resource
def load_cnn_model():
    model = FashionCNN()
    possible_paths = ["fashion_cnn.pth", "notebooks/fashion_cnn.pth"]
    weights_path = None

    for p in possible_paths:
        if os.path.exists(p):
            weights_path = p
            break

    if weights_path:
        try:
            state_dict = torch.load(weights_path, map_location=torch.device('cpu'))
            model.load_state_dict(state_dict, strict=False)
            model.eval()
            return model, True
        except Exception as e:
            return model, f"Error: {e}"
    return model, False


@st.cache_resource
def get_catalog_embeddings(_df):
    embeddings = []
    msg = st.empty()
    msg.info("Generando base de datos semántica (10,000 productos)... Por favor espera.")
    bar = st.progress(0)


    for i, text in enumerate(_df['text_for_search']):
        try:
            res = ollama.embeddings(model='nomic-embed-text', prompt=text)
            embeddings.append(res['embedding'])
        except:
            embeddings.append([0] * 768)  # Vector nulo si falla

        if i % 500 == 0:
            bar.progress(i / len(_df))

    bar.empty()
    msg.empty()
    return torch.tensor(embeddings)


def get_ollama_description(row):
    prompt = f"""
    Eres un experto en moda. Crea una descripción breve (3 frases) para:
    {row['category_name']} de la marca {row.get('brand', 'N/A')}. 
    Modelo {row.get('model', 'N/A')} fabricado en {row.get('materials', 'materiales diversos')}.
    Responde directamente en ESPAÑOL.
    """
    try:
        res = ollama.generate(model='llama3', prompt=prompt)
        return res.response
    except:
        return "⚠ Error al conectar con el servidor  Ollama."


# --- 3. INICIALIZACIÓN ---
df, df_raw, label_map = load_data()
cnn_model, cnn_status = load_cnn_model()

# --- 4. INTERFAZ ---
st.title("Fashion AI APP")

# Estado en la barra lateral
with st.sidebar:
    st.header(" Configuración")
    if cnn_status is True:
        st.success("CNN: Pesos cargados")
    elif isinstance(cnn_status, str):
        st.error(f"CNN: {cnn_status}")
    else:
        st.warning("CNN: Sin entrenar (Pesos aleatorios)")

    try:
        ollama.list()
        st.success("Ollama: Conectado")
    except:
        st.error("Ollama: No detectado")

tabs = st.tabs(["📋 Catálogo", "✍️ Copywriting IA", "🔍 Buscador Semántico", "👁️ IA Vision"])

with tabs[0]:
    st.subheader("Inventario de Productos")
    st.dataframe(df.drop(columns=['text_for_search']).head(50), use_container_width=True)

with tabs[1]:
    st.subheader("Generador de Descripciones")
    idx = st.number_input("ID del Producto", 0, 9999, 0)
    if st.button("Generar Anuncio"):
        with st.spinner("Ollama está redactando..."):
            text = get_ollama_description(df.iloc[idx])
            st.info(text)

with tabs[2]:
    st.subheader("Búsqueda por Conceptos")
    query = st.text_input("Busca estilo, marca o material", placeholder="Ej: abrigo elegante para noche")
    if query:
        embs = get_catalog_embeddings(df)
        q_res = ollama.embeddings(model='nomic-embed-text', prompt=query)
        q_emb = torch.tensor(q_res['embedding'])
        scores = torch.nn.functional.cosine_similarity(q_emb, embs)
        top_indices = torch.topk(scores, k=5).indices

        for i in top_indices:
            item = df.iloc[i.item()]
            st.write(f"✅ **{item['category_name']}** | {item['brand']} - {item['model']}")

with tabs[3]:
    st.subheader("Reconocimiento de Imagen con CNN")
    vis_idx = st.number_input("ID de imagen (Test Set)", 0, 9999, 42)
    img = df_raw.iloc[vis_idx, 1:].values.reshape(28, 28)

    c1, c2 = st.columns(2)
    with c1:
        st.image(img, caption="Imagen procesada por la CNN", width=250)

    if st.button("Ejecutar Visión Artificial"):
        tensor = torch.FloatTensor(img).view(1, 1, 28, 28) / 255.0
        output = cnn_model(tensor)
        pred = torch.max(output, 1)[1].item()

        with c2:
            st.metric("La IA detectó:", label_map[pred])
            real = label_map[df_raw.iloc[vis_idx]['label']]
            st.write(f"Valor real: **{real}**")

            st.write("---")
            st.write(" **Descripción automática del objeto detectado:**")
            st.write(get_ollama_description(df.iloc[vis_idx]))