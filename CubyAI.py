"""
╔══════════════════════════════════════════════════════════════╗
║          Cuby AI - CLASIFICADOR DE CUBOS RUBIK              ║
║                    Versión Streamlit                         ║
╚══════════════════════════════════════════════════════════════╝
"""
import streamlit as st
import cv2
import numpy as np
import joblib
from skimage.feature import hog
from datetime import datetime
from collections import Counter
import os
from PIL import Image

# ============================================================
# CONFIGURACIÓN DE LA PÁGINA
# ============================================================

st.set_page_config(
    page_title="Cuby AI - Clasificador de Cubos Rubik",
    page_icon="🎲",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ============================================================
# CONFIGURACIÓN DEL MODELO
# ============================================================

CLASSES = ["cubo_cuadrado", "cubo_triangulo", "cubo_poligono"]
IMG_SIZE = (256, 256)

# Parámetros HOG
HOG_ORIENTATIONS = 12
HOG_PIXELS_PER_CELL = (16, 16)
HOG_CELLS_PER_BLOCK = (3, 3)
HOG_BLOCK_NORM = "L2-Hys"

# Información y colores de cada cubo
CLASS_INFO = {
    "cubo_cuadrado": {
        "nombre": "CUBO 3x3",
        "emoji": "🟦",
        "color": "#3B82F6",
        "descripcion": "Cubo Rubik clásico de 3x3x3",
        "caras": "6 caras",
        "piezas": "26 piezas móviles",
        "dificultad": "⭐⭐⭐",
        "inventor": "Ernő Rubik (1974)",
        "tiempo_record": "~3.47 segundos"
    },
    "cubo_triangulo": {
        "nombre": "PIRAMINX",
        "emoji": "🔺",
        "color": "#F59E0B",
        "descripcion": "Puzzle piramidal tipo tetraedro",
        "caras": "4 caras triangulares",
        "piezas": "10 piezas móviles",
        "dificultad": "⭐⭐",
        "inventor": "Uwe Mèffert (1970)",
        "tiempo_record": "~0.91 segundos"
    },
    "cubo_poligono": {
        "nombre": "MEGAMINX",
        "emoji": "⬡",
        "color": "#10B981",
        "descripcion": "Dodecaedro con 12 caras pentagonales",
        "caras": "12 caras pentagonales",
        "piezas": "50 piezas móviles",
        "dificultad": "⭐⭐⭐⭐⭐",
        "inventor": "Uwe Mèffert (1981)",
        "tiempo_record": "~27.81 segundos"
    }
}

# ============================================================
# CSS PERSONALIZADO
# ============================================================

st.markdown("""
<style>
    /* Tema oscuro personalizado */
    .stApp {
        background: linear-gradient(135deg, #1a0a3e 0%, #0f0a2e 50%, #1a0a3e 100%);
    }
    
    /* Título principal con efecto neón */
    .main-title {
        text-align: center;
        color: #00D9FF;
        font-size: 3.5rem;
        font-weight: 900;
        margin-bottom: 0.5rem;
        text-shadow: 
            0 0 10px rgba(0, 217, 255, 0.8),
            0 0 20px rgba(0, 217, 255, 0.6),
            0 0 40px rgba(0, 217, 255, 0.4);
        animation: glow 2s ease-in-out infinite alternate;
    }
    
    @keyframes glow {
        from { text-shadow: 0 0 10px rgba(0, 217, 255, 0.8), 0 0 20px rgba(0, 217, 255, 0.6); }
        to { text-shadow: 0 0 20px rgba(0, 217, 255, 1), 0 0 30px rgba(0, 217, 255, 0.8); }
    }
    
    .subtitle {
        text-align: center;
        color: #A78BFA;
        font-size: 1.3rem;
        margin-bottom: 2rem;
        font-weight: 500;
    }
    
    /* Tarjetas de resultado con efecto 3D */
    .result-card {
        background: linear-gradient(145deg, #1E1B4B 0%, #312E81 100%);
        border: 3px solid;
        border-image: linear-gradient(45deg, #00D9FF, #A78BFA) 1;
        border-radius: 25px;
        padding: 2.5rem;
        text-align: center;
        box-shadow: 
            0 10px 40px rgba(0, 217, 255, 0.3),
            inset 0 1px 0 rgba(255, 255, 255, 0.1);
        margin: 1rem 0;
        transform: perspective(1000px);
        transition: transform 0.3s ease;
    }
    
    .result-card:hover {
        transform: perspective(1000px) translateY(-5px);
    }
    
    .result-emoji {
        font-size: 6rem;
        margin: 1rem 0;
        animation: bounce 2s infinite;
    }
    
    @keyframes bounce {
        0%, 100% { transform: translateY(0); }
        50% { transform: translateY(-10px); }
    }
    
    .result-class {
        font-size: 2.8rem;
        font-weight: 900;
        margin: 0.5rem 0;
        text-transform: uppercase;
        letter-spacing: 2px;
    }
    
    .result-confidence {
        font-size: 3.5rem;
        font-weight: 900;
        background: linear-gradient(90deg, #00D9FF, #A78BFA);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin: 0.5rem 0;
    }
    
    .result-info {
        color: #C4B5FD;
        font-size: 1.1rem;
        margin-top: 1rem;
        line-height: 1.8;
    }
    
    /* Info cards */
    .info-box {
        background: rgba(30, 27, 75, 0.6);
        border: 1px solid rgba(167, 139, 250, 0.3);
        border-radius: 15px;
        padding: 1rem;
        margin: 0.5rem 0;
        backdrop-filter: blur(10px);
    }
    
    /* Métricas */
    .metric-card {
        background: linear-gradient(135deg, #1E1B4B 0%, #2D2A5F 100%);
        border: 2px solid rgba(0, 217, 255, 0.3);
        border-radius: 15px;
        padding: 1.2rem;
        text-align: center;
        transition: all 0.3s;
    }
    
    .metric-card:hover {
        border-color: rgba(0, 217, 255, 0.6);
        box-shadow: 0 5px 20px rgba(0, 217, 255, 0.2);
    }
    
    /* Botones con efecto neón */
    .stButton > button {
        width: 100%;
        border-radius: 15px;
        font-weight: 700;
        font-size: 1.1rem;
        padding: 0.9rem 1.8rem;
        background: linear-gradient(90deg, #00D9FF, #A78BFA);
        border: none;
        color: white;
        transition: all 0.3s;
        text-transform: uppercase;
        letter-spacing: 1px;
    }
    
    .stButton > button:hover {
        box-shadow: 0 0 20px rgba(0, 217, 255, 0.6);
        transform: translateY(-2px);
    }
    
    /* Sidebar con tema gaming */
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #1E1B4B 0%, #0F0A2E 100%);
        border-right: 2px solid rgba(0, 217, 255, 0.3);
    }
    
    /* Progress bars con gradiente */
    .stProgress > div > div > div > div {
        background: linear-gradient(90deg, #00D9FF, #A78BFA);
    }
    
    /* Tabs personalizadas */
    .stTabs [data-baseweb="tab-list"] {
        gap: 8px;
    }
    
    .stTabs [data-baseweb="tab"] {
        background: rgba(30, 27, 75, 0.6);
        border-radius: 10px;
        padding: 10px 20px;
        color: #A78BFA;
        font-weight: 600;
    }
    
    .stTabs [aria-selected="true"] {
        background: linear-gradient(90deg, #00D9FF, #A78BFA);
        color: white;
    }
    
    /* Ocultar elementos de Streamlit */
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    
    /* Animación de entrada */
    .element-container {
        animation: fadeIn 0.5s ease-in;
    }
    
    @keyframes fadeIn {
        from { opacity: 0; transform: translateY(20px); }
        to { opacity: 1; transform: translateY(0); }
    }
</style>
""", unsafe_allow_html=True)

# ============================================================
# FUNCIONES DE CARGA DE MODELO
# ============================================================

@st.cache_resource
def cargar_modelos():
    """Carga los modelos entrenados (solo una vez)"""
    try:
        modelo = joblib.load("modelo_cubos_rubik.pkl")
        scaler = joblib.load("scaler_cubos.pkl")
        pca = joblib.load("pca_cubos.pkl")
        return modelo, scaler, pca, None
    except FileNotFoundError as e:
        return None, None, None, f"Archivo no encontrado: {str(e)}"
    except Exception as e:
        return None, None, None, str(e)

# ============================================================
# FUNCIONES DE PROCESAMIENTO
# ============================================================

def extraer_hog(img):
    """Extrae características HOG de una imagen"""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    features = hog(
        gray,
        orientations=HOG_ORIENTATIONS,
        pixels_per_cell=HOG_PIXELS_PER_CELL,
        cells_per_block=HOG_CELLS_PER_BLOCK,
        block_norm=HOG_BLOCK_NORM,
        visualize=False,
        feature_vector=True
    )
    return features

def clasificar_imagen(img, modelo, scaler, pca):
    """Clasifica una imagen y retorna predicción y probabilidades"""
    # Redimensionar
    img_resized = cv2.resize(img, IMG_SIZE)
    
    # Extraer HOG
    features = extraer_hog(img_resized)
    features = features.reshape(1, -1)
    
    # Normalizar y PCA
    features_scaled = scaler.transform(features)
    features_pca = pca.transform(features_scaled)
    
    # Predecir
    prediction = modelo.predict(features_pca)[0]
    probabilities = modelo.predict_proba(features_pca)[0]
    
    return prediction, probabilities

# ============================================================
# INICIALIZACIÓN DE SESSION STATE
# ============================================================

if 'historial' not in st.session_state:
    st.session_state.historial = []
    
if 'contador' not in st.session_state:
    st.session_state.contador = Counter()

# ============================================================
# HEADER
# ============================================================

st.markdown('<h1 class="main-title">🎲 CUBY AI</h1>', unsafe_allow_html=True)
st.markdown('<p class="subtitle">🎯 Clasificador Inteligente de Cubos Rubik con IA</p>', unsafe_allow_html=True)

# ============================================================
# CARGAR MODELOS
# ============================================================

modelo, scaler, pca, error = cargar_modelos()

if error:
    st.error(f"""
    ❌ **Error al cargar los modelos**
    
    ```
    {error}
    ```
    
    **Archivos requeridos:**
    - `modelo_cubos_rubik.pkl`
    - `scaler_cubos.pkl`
    - `pca_cubos.pkl`
    
    **Solución:**
    1. Verifica que los archivos estén en el mismo directorio
    2. Asegúrate de haber entrenado el modelo primero
    3. Ejecuta: `python entrenar_cubos_rubik.py`
    """)
    st.stop()

# ============================================================
# SIDEBAR - INFORMACIÓN Y ESTADÍSTICAS
# ============================================================

with st.sidebar:
    st.markdown("## 🎮 Panel de Control")
    
    # Estado del modelo
    st.success("✅ Sistema Operativo")
    
    st.markdown("---")
    
    # Estadísticas
    st.markdown("### 📊 Estadísticas")
    
    total = sum(st.session_state.contador.values())
    
    # Métrica principal
    st.markdown(f"""
    <div class="metric-card">
        <h1 style='color: #00D9FF; margin: 0;'>{total}</h1>
        <p style='color: #A78BFA; margin: 0;'>Clasificaciones Totales</p>
    </div>
    """, unsafe_allow_html=True)
    
    st.markdown("#### 🎯 Por Tipo de Cubo:")
    for clase in CLASSES:
        info = CLASS_INFO[clase]
        count = st.session_state.contador.get(clase, 0)
        col1, col2 = st.columns([3, 1])
        with col1:
            st.markdown(f"{info['emoji']} **{info['nombre']}**")
        with col2:
            st.markdown(f"**{count}**")
    
    st.markdown("---")
    
    # Botón limpiar con estilo
    if st.button("🗑️ REINICIAR STATS", use_container_width=True):
        st.session_state.historial = []
        st.session_state.contador = Counter()
        st.success("✅ Estadísticas reiniciadas")
        st.rerun()
    
    st.markdown("---")
    
    # Información del sistema
    st.markdown("### 🤖 Info del Sistema")
    st.markdown("""
    **🎲 Cubos Detectables:**
    - 🟦 Cubo 3x3 (Clásico)
    - 🔺 Piraminx (Triangular)
    - ⬡ Megaminx (Dodecaedro)
    
    **⚙️ Tecnología:**
    - 🧠 SVM + HOG Features
    - 📊 Precisión: ~90%+
    - ⚡ Tiempo: <0.5s
    
    **📦 Modelo:**
    - Orientaciones HOG: 12
    - PCA: 100 componentes
    - Kernel: RBF
    """)
    
    st.markdown("---")
    
    # Créditos
    st.markdown("""
    <div style='text-align: center; color: #A78BFA;'>
        <p><strong>🎓 CUBY AI v1.0</strong></p>
        <p>Desarrollado para IA</p>
        <p>🚀 Powered by Python</p>
    </div>
    """, unsafe_allow_html=True)

# ============================================================
# CONTENIDO PRINCIPAL
# ============================================================

# Crear dos columnas principales
col1, col2 = st.columns([1.5, 1])

with col1:
    st.markdown("### 📸 Captura de Imagen")
    
    # Tabs para diferentes opciones de entrada
    tab1, tab2 = st.tabs(["📷 Cámara Web", "📁 Subir Imagen"])
    
    with tab1:
        st.info("📸 Haz clic en **'Take Photo'** para capturar desde tu cámara")
        img_camera = st.camera_input("Captura tu cubo Rubik")
        
        if img_camera:
            # Convertir a OpenCV format
            image = Image.open(img_camera)
            img_array = np.array(image)
            img_bgr = cv2.cvtColor(img_array, cv2.COLOR_RGB2BGR)
            
            # Mostrar imagen capturada con marco
            st.image(image, caption="🎯 Imagen Capturada", use_column_width=True)
            
            # Botón clasificar
            if st.button("🔍 CLASIFICAR CUBO", key="classify_camera", use_container_width=True):
                with st.spinner("🔄 Analizando cubo..."):
                    prediction, probabilities = clasificar_imagen(img_bgr, modelo, scaler, pca)
                    
                    # Guardar en session state
                    st.session_state.ultima_prediccion = {
                        'clase': CLASSES[prediction],
                        'confianza': probabilities[prediction],
                        'probabilidades': probabilities,
                        'timestamp': datetime.now()
                    }
                    
                    # Actualizar estadísticas
                    st.session_state.contador[CLASSES[prediction]] += 1
                    st.session_state.historial.append(st.session_state.ultima_prediccion)
                    
                    st.success("✅ Clasificación completada!")
                    st.rerun()
    
    with tab2:
        st.info("📂 Arrastra o selecciona una imagen de tu cubo Rubik")
        uploaded_file = st.file_uploader(
            "Selecciona una imagen",
            type=['jpg', 'jpeg', 'png', 'bmp'],
            help="Formatos soportados: JPG, JPEG, PNG, BMP"
        )
        
        if uploaded_file:
            # Leer imagen
            image = Image.open(uploaded_file)
            img_array = np.array(image)
            
            # Convertir RGB a BGR para OpenCV
            if len(img_array.shape) == 2:  # Escala de grises
                img_bgr = cv2.cvtColor(img_array, cv2.COLOR_GRAY2BGR)
            elif img_array.shape[2] == 4:  # RGBA
                img_bgr = cv2.cvtColor(img_array, cv2.COLOR_RGBA2BGR)
            else:  # RGB
                img_bgr = cv2.cvtColor(img_array, cv2.COLOR_RGB2BGR)
            
            # Mostrar imagen cargada
            st.image(image, caption="📁 Imagen Cargada", use_column_width=True)
            
            # Info del archivo
            col_a, col_b, col_c = st.columns(3)
            with col_a:
                st.metric("📏 Ancho", f"{image.width}px")
            with col_b:
                st.metric("📐 Alto", f"{image.height}px")
            with col_c:
                file_size = len(uploaded_file.getvalue()) / 1024  # KB
                st.metric("💾 Tamaño", f"{file_size:.1f}KB")
            
            # Botón clasificar
            if st.button("🔍 CLASIFICAR CUBO", key="classify_upload", use_container_width=True):
                with st.spinner("🔄 Analizando cubo..."):
                    prediction, probabilities = clasificar_imagen(img_bgr, modelo, scaler, pca)
                    
                    st.session_state.ultima_prediccion = {
                        'clase': CLASSES[prediction],
                        'confianza': probabilities[prediction],
                        'probabilidades': probabilities,
                        'timestamp': datetime.now(),
                        'nombre_archivo': uploaded_file.name
                    }
                    
                    st.session_state.contador[CLASSES[prediction]] += 1
                    st.session_state.historial.append(st.session_state.ultima_prediccion)
                    
                    st.success("✅ Clasificación completada!")
                    st.rerun()

with col2:
    st.markdown("### 🎯 Resultado")
    
    # Mostrar último resultado si existe
    if 'ultima_prediccion' in st.session_state:
        pred = st.session_state.ultima_prediccion
        clase = pred['clase']
        confianza = pred['confianza']
        info = CLASS_INFO[clase]
        
        # Tarjeta de resultado con efecto 3D
        st.markdown(f"""
        <div class="result-card">
            <div class="result-emoji">{info['emoji']}</div>
            <div class="result-class" style="color: {info['color']}">{info['nombre']}</div>
            <div class="result-confidence">{confianza*100:.1f}%</div>
            <div class="result-info">
                {info['descripcion']}<br>
                🎨 {info['caras']}<br>
                🧩 {info['piezas']}<br>
                🏆 Dificultad: {info['dificultad']}
            </div>
        </div>
        """, unsafe_allow_html=True)
        
        # Información detallada en cajas
        st.markdown("### 📋 Detalles del Puzzle")
        
        col_info1, col_info2 = st.columns(2)
        
        with col_info1:
            st.markdown(f"""
            <div class="info-box">
                <strong>👨‍🔬 Inventor:</strong><br>
                {info['inventor']}
            </div>
            """, unsafe_allow_html=True)
        
        with col_info2:
            st.markdown(f"""
            <div class="info-box">
                <strong>⏱️ Récord Mundial:</strong><br>
                {info['tiempo_record']}
            </div>
            """, unsafe_allow_html=True)
        
        # Probabilidades con barras mejoradas
        st.markdown("### 📊 Análisis de Probabilidades")
        
        probs = pred['probabilidades']
        
        # Ordenar por probabilidad
        sorted_indices = np.argsort(probs)[::-1]
        
        for idx in sorted_indices:
            clase_nombre = CLASSES[idx]
            info_clase = CLASS_INFO[clase_nombre]
            prob = probs[idx]
            
            col_emoji, col_content = st.columns([0.15, 2])
            
            with col_emoji:
                st.markdown(f"<h2 style='margin: 0;'>{info_clase['emoji']}</h2>", unsafe_allow_html=True)
            
            with col_content:
                st.markdown(f"**{info_clase['nombre']}**")
                st.progress(prob, text=f"{prob*100:.2f}%")
            
            st.markdown("<br>", unsafe_allow_html=True)
        
        # Timestamp y archivo
        timestamp_str = pred['timestamp'].strftime('%H:%M:%S - %d/%m/%Y')
        st.caption(f"🕐 Clasificado: {timestamp_str}")
        
        if 'nombre_archivo' in pred:
            st.caption(f"📄 Archivo: {pred['nombre_archivo']}")
        
    else:
        # Placeholder con instrucciones
        st.markdown("""
        <div class="info-box" style="text-align: center; padding: 2rem;">
            <h2>🎲 ¡Bienvenido a Cuby AI!</h2>
            <p style="color: #A78BFA; font-size: 1.1rem; margin-top: 1rem;">
                👆 Captura o sube una imagen de tu cubo Rubik
            </p>
            <br>
            <p style="color: #C4B5FD;">
                <strong>El sistema identificará:</strong><br><br>
                ✅ Tipo de cubo (3x3, Piraminx, Megaminx)<br>
                📊 Confianza de la predicción<br>
                📋 Información detallada del puzzle<br>
                🏆 Nivel de dificultad<br>
                ⏱️ Récord mundial actual
            </p>
        </div>
        """, unsafe_allow_html=True)
        
        # Tips para mejores resultados
        st.markdown("### 💡 Tips para Mejores Resultados")
        
        st.markdown("""
        <div class="info-box">
            1. 📸 <strong>Buena iluminación:</strong> Usa luz natural o artificial uniforme<br>
            2. 🎯 <strong>Enfoque claro:</strong> Asegúrate que el cubo esté nítido<br>
            3. 📐 <strong>Ángulo frontal:</strong> Captura el cubo de frente<br>
            4. 🖼️ <strong>Fondo simple:</strong> Usa un fondo liso y contrastante<br>
            5. 🔍 <strong>Cubo completo:</strong> Muestra todo el cubo en la imagen
        </div>
        """, unsafe_allow_html=True)

# ============================================================
# HISTORIAL RECIENTE
# ============================================================

if st.session_state.historial:
    st.markdown("---")
    st.markdown("### 📜 Historial de Clasificaciones")
    
    # Mostrar últimas 5 clasificaciones
    num_mostrar = min(5, len(st.session_state.historial))
    
    for i, item in enumerate(reversed(st.session_state.historial[-num_mostrar:])):
        info = CLASS_INFO[item['clase']]
        timestamp = item['timestamp'].strftime('%H:%M:%S')
        
        with st.expander(
            f"{info['emoji']} {info['nombre']} - {item['confianza']*100:.1f}% - 🕐 {timestamp}",
            expanded=(i == 0)  # Expandir solo el primero
        ):
            col1, col2 = st.columns(2)
            
            with col1:
                st.markdown(f"**🎯 Clase:** {info['nombre']}")
                st.markdown(f"**📊 Confianza:** {item['confianza']*100:.2f}%")
                st.markdown(f"**🕐 Hora:** {timestamp}")
                if 'nombre_archivo' in item:
                    st.markdown(f"**📄 Archivo:** {item['nombre_archivo']}")
            
            with col2:
                st.markdown(f"**📋 Descripción:** {info['descripcion']}")
                st.markdown(f"**🧩 Piezas:** {info['piezas']}")
                st.markdown(f"**🏆 Dificultad:** {info['dificultad']}")

# ============================================================
# FOOTER CON INFORMACIÓN ADICIONAL
# ============================================================

st.markdown("---")

# Comparativa de cubos
with st.expander("📊 Comparativa de Cubos Rubik"):
    st.markdown("""
    | Cubo | Caras | Piezas | Dificultad | Récord Mundial |
    |------|-------|--------|------------|----------------|
    | 🟦 **Cubo 3x3** | 6 | 26 | ⭐⭐⭐ | ~3.47s |
    | 🔺 **Piraminx** | 4 | 10 | ⭐⭐ | ~0.91s |
    | ⬡ **Megaminx** | 12 | 50 | ⭐⭐⭐⭐⭐ | ~27.81s |
    
    **Nota:** Los récords mundiales se actualizan constantemente en la WCA (World Cube Association)
    """)

# Información técnica
with st.expander("🔧 Información Técnica del Modelo"):
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.markdown("""
        **📊 Arquitectura:**
        - Modelo: SVM (RBF)
        - Features: HOG
        - Dimensiones: 12 orient.
        """)
    
    with col2:
        st.markdown("""
        **⚙️ Procesamiento:**
        - PCA: 100 comp.
        - Normalización: Std.
        - Tamaño: 256x256px
        """)
    
    with col3:
        st.markdown("""
        **📈 Rendimiento:**
        - Precisión: ~90%+
        - Tiempo: <0.5s
        - Clases: 3
        """)

st.markdown("---")

# Footer final
st.markdown("""
<div style='text-align: center; padding: 2rem;'>
    <h2 style='color: #00D9FF; margin-bottom: 1rem;'>🎲 CUBY AI</h2>
    <p style='color: #A78BFA; font-size: 1.1rem; margin-bottom: 0.5rem;'>
        Clasificador Inteligente de Cubos Rubik
    </p>
    <p style='color: #6B7280;'>
        Desarrollado con ❤️ usando Python + Streamlit + scikit-learn
    </p>
    <p style='color: #6B7280; font-size: 0.9rem;'>
        🧠 Machine Learning | 🎯 Computer Vision | 🚀 IA
    </p>
</div>
""", unsafe_allow_html=True)