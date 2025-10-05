# Contador de Personas con RTSP

Sistema de conteo de personas en tiempo real usando YOLO con streams RTSP.

## Características

- Detección de personas con YOLO
- Conteo de entradas y salidas
- Soporte para streams RTSP
- Reconexión automática

## Instalación

### Instalación Básica (CPU)

1. Crear un entorno virtual:
```bash
python -m venv venv
```

2. Activar el entorno virtual:
```bash
# Windows
venv\Scripts\activate

# Linux/Mac
source venv/bin/activate
```

3. Instalar dependencias:
```bash
pip install -r requirements.txt
```

### Instalación con GPU (Recomendada para mejor rendimiento)

Para usar aceleración GPU y obtener mejor rendimiento:

1. **Instalar CUDA Toolkit** (ver [INSTALACION_GPU.md](INSTALACION_GPU.md) para detalles)
2. **Instalar dependencias con GPU**:
```bash
pip install -r requirements.txt
```

3. **Verificar instalación**:
```bash
python verificar_instalacion.py
```

### Verificación de Instalación

Ejecuta el script de verificación para asegurarte de que todo está correctamente instalado:
```bash
python verificar_instalacion.py
```

Este script verificará:
- ✅ Todas las dependencias están instaladas
- ✅ CUDA y GPU están disponibles
- ✅ Modelo YOLO está listo
- ✅ Rendimiento de GPU

## Uso

```bash
python person_counter.py
```

La URL RTSP ya está configurada en el código:
`rtsp://admin:ipservices3715@192.168.148.31:554/channel/101`

## Controles

- **q**: Salir del programa
- **r**: Resetear contadores

## Cómo funciona

1. **Detección**: El sistema usa YOLO para detectar personas en cada frame
2. **Tracking**: Asigna un ID único a cada persona detectada
3. **Líneas virtuales**: 
   - Línea 1 (verde): 1/3 de la altura del frame
   - Línea 2 (roja): 2/3 de la altura del frame
4. **Conteo**:
   - Si una persona cruza de la línea 1 a la línea 2: **ENTRADA**
   - Si una persona cruza de la línea 2 a la línea 1: **SALIDA**

## Configuración

Puedes ajustar los siguientes parámetros en el código:

- `confidence > 0.5`: Umbral de confianza para detecciones
- `distance < 50`: Distancia máxima para considerar la misma persona
- `self.line1_y` y `self.line2_y`: Posición de las líneas virtuales

## Estructura del proyecto

```
person-counter/
├── person_counter.py           # Script principal
├── requirements.txt            # Dependencias
├── README.md                  # Este archivo
└── yolov8n.pt                 # Modelo YOLO (se descarga automáticamente)
```

## Notas importantes

- La URL RTSP está configurada para: `192.168.148.31:554/channel/101`
- El modelo YOLO se descarga automáticamente
- Reconexión automática si se pierde la conexión

## Solución de problemas

- Verifica que la URL RTSP sea correcta
- Confirma que las credenciales sean válidas
- Asegúrate de que la cámara esté encendida y accesible
