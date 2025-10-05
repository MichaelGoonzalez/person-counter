# Instalación del Proyecto Person Counter con Aceleración GPU

## Requisitos Previos

### 1. Instalar CUDA Toolkit
Para usar aceleración GPU con PyTorch, necesitas instalar CUDA:

**Windows:**
- Descargar CUDA Toolkit 12.1 desde: https://developer.nvidia.com/cuda-12-1-0-download-archive
- Instalar siguiendo las instrucciones del instalador
- Verificar instalación: `nvcc --version`

**Linux:**
```bash
# Ubuntu/Debian
wget https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2004/x86_64/cuda-keyring_1.0-1_all.deb
sudo dpkg -i cuda-keyring_1.0-1_all.deb
sudo apt-get update
sudo apt-get -y install cuda
```

### 2. Verificar GPU Compatible
```bash
nvidia-smi
```

## Instalación

### 1. Crear Entorno Virtual
```bash
# Windows
python -m venv venv
venv\Scripts\activate

# Linux/Mac
python -m venv venv
source venv/bin/activate
```

### 2. Instalar Dependencias con GPU

**Opción A: Instalación Automática (Recomendada)**
```bash
pip install -r requirements.txt
```

**Opción B: Instalación Manual con CUDA específica**
```bash
# Instalar PyTorch con CUDA 12.1
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121

# Instalar resto de dependencias
pip install opencv-python>=4.8.0
pip install ultralytics>=8.3.0
pip install numpy>=1.26.0
pip install requests>=2.28.0
pip install matplotlib>=3.7.0
pip install scipy>=1.11.0
pip install psutil>=5.9.0
pip install pyyaml>=6.0
pip install tqdm>=4.65.0
pip install pandas>=2.0.0
pip install seaborn>=0.12.0
pip install thop>=0.1.1
```

### 3. Verificar Instalación GPU
```python
import torch
print(f"CUDA disponible: {torch.cuda.is_available()}")
print(f"Número de GPUs: {torch.cuda.device_count()}")
print(f"GPU actual: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'No disponible'}")
```

## Uso del Proyecto

### Ejecutar con GPU
El proyecto automáticamente detectará y usará GPU si está disponible:

```bash
# Usar video por defecto
python person_counter.py

# Usar video específico
python person_counter.py --video ruta/al/video.mp4

# Usar stream RTSP
python person_counter.py --rtsp rtsp://usuario:password@ip:puerto/stream

# Usar modelo específico
python person_counter.py --model yolov8s.pt
```

### Verificar que GPU se está usando
En la consola deberías ver mensajes como:
- "Using CUDA device: 0"
- Tiempos de procesamiento más rápidos
- Menor uso de CPU

## Troubleshooting

### Si GPU no se detecta:
1. Verificar que CUDA esté instalado: `nvcc --version`
2. Verificar drivers NVIDIA: `nvidia-smi`
3. Reinstalar PyTorch con CUDA:
   ```bash
   pip uninstall torch torchvision
   pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
   ```

### Si hay errores de memoria GPU:
- Usar modelo más pequeño: `yolov8n.pt` en lugar de `yolov8s.pt`
- Reducir resolución del video
- Cerrar otras aplicaciones que usen GPU

### Si el rendimiento es lento:
- Verificar que `torch.cuda.is_available()` retorne `True`
- Comprobar que no hay cuellos de botella en la captura de video
- Considerar usar un modelo YOLO más eficiente
