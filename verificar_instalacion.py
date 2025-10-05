#!/usr/bin/env python3
"""
Script para verificar que todas las dependencias están instaladas correctamente
y que la GPU está disponible para aceleración.
"""

import sys
import importlib
import subprocess
import platform

def verificar_version_python():
    """Verifica la versión de Python"""
    version = sys.version_info
    print(f"✓ Python {version.major}.{version.minor}.{version.micro}")
    
    if version.major < 3 or (version.major == 3 and version.minor < 8):
        print("⚠️  Advertencia: Se recomienda Python 3.8 o superior")
    else:
        print("✓ Versión de Python compatible")

def verificar_modulo(nombre_modulo, nombre_import=None):
    """Verifica si un módulo está instalado y muestra su versión"""
    if nombre_import is None:
        nombre_import = nombre_modulo
    
    try:
        modulo = importlib.import_module(nombre_import)
        version = getattr(modulo, '__version__', 'Versión desconocida')
        print(f"✓ {nombre_modulo}: {version}")
        return True
    except ImportError:
        print(f"✗ {nombre_modulo}: NO INSTALADO")
        return False

def verificar_cuda():
    """Verifica si CUDA está disponible"""
    try:
        import torch
        print(f"✓ PyTorch: {torch.__version__}")
        
        if torch.cuda.is_available():
            print(f"✓ CUDA disponible: {torch.version.cuda}")
            print(f"✓ Número de GPUs: {torch.cuda.device_count()}")
            
            for i in range(torch.cuda.device_count()):
                nombre_gpu = torch.cuda.get_device_name(i)
                memoria_total = torch.cuda.get_device_properties(i).total_memory / 1024**3
                print(f"  - GPU {i}: {nombre_gpu} ({memoria_total:.1f} GB)")
            
            # Test básico de GPU
            try:
                x = torch.randn(1000, 1000).cuda()
                y = torch.mm(x, x)
                print("✓ Test de operación GPU: EXITOSO")
            except Exception as e:
                print(f"✗ Test de operación GPU: FALLÓ - {e}")
                
            return True
        else:
            print("✗ CUDA no disponible - PyTorch se ejecutará en CPU")
            return False
            
    except ImportError:
        print("✗ PyTorch: NO INSTALADO")
        return False

def verificar_nvidia_smi():
    """Verifica si nvidia-smi está disponible"""
    try:
        resultado = subprocess.run(['nvidia-smi'], 
                                 capture_output=True, 
                                 text=True, 
                                 timeout=10)
        if resultado.returncode == 0:
            print("✓ nvidia-smi disponible")
            # Extraer información básica
            lineas = resultado.stdout.split('\n')
            for linea in lineas:
                if 'Driver Version:' in linea:
                    print(f"  {linea.strip()}")
                    break
            return True
        else:
            print("✗ nvidia-smi no funciona correctamente")
            return False
    except (subprocess.TimeoutExpired, FileNotFoundError):
        print("✗ nvidia-smi no encontrado - Drivers NVIDIA no instalados")
        return False

def verificar_ultralytics():
    """Verifica Ultralytics y descarga modelo si es necesario"""
    try:
        from ultralytics import YOLO
        print("✓ Ultralytics importado correctamente")
        
        # Verificar si el modelo existe
        import os
        modelo_path = "yolov8n.pt"
        if os.path.exists(modelo_path):
            print(f"✓ Modelo {modelo_path} encontrado")
        else:
            print(f"⚠️  Modelo {modelo_path} no encontrado - se descargará automáticamente en el primer uso")
        
        return True
    except ImportError:
        print("✗ Ultralytics: NO INSTALADO")
        return False

def main():
    print("=" * 60)
    print("VERIFICACIÓN DE INSTALACIÓN - PERSON COUNTER")
    print("=" * 60)
    
    # Verificar Python
    verificar_version_python()
    print()
    
    # Verificar módulos básicos
    print("DEPENDENCIAS BÁSICAS:")
    modulos_basicos = [
        ("OpenCV", "cv2"),
        ("NumPy", "numpy"),
        ("Pillow", "PIL"),
        ("Requests", "requests"),
        ("Matplotlib", "matplotlib"),
        ("SciPy", "scipy"),
        ("PyYAML", "yaml"),
        ("TQDM", "tqdm"),
        ("Pandas", "pandas"),
        ("Seaborn", "seaborn"),
    ]
    
    modulos_ok = 0
    for nombre, import_name in modulos_basicos:
        if verificar_modulo(nombre, import_name):
            modulos_ok += 1
    
    print()
    
    # Verificar Ultralytics
    print("YOLO Y DETECCIÓN:")
    ultralytics_ok = verificar_ultralytics()
    print()
    
    # Verificar GPU y CUDA
    print("ACELERACIÓN GPU:")
    nvidia_ok = verificar_nvidia_smi()
    cuda_ok = verificar_cuda()
    print()
    
    # Resumen
    print("=" * 60)
    print("RESUMEN:")
    print(f"Dependencias básicas: {modulos_ok}/{len(modulos_basicos)}")
    print(f"Ultralytics: {'✓' if ultralytics_ok else '✗'}")
    print(f"NVIDIA drivers: {'✓' if nvidia_ok else '✗'}")
    print(f"CUDA/PyTorch GPU: {'✓' if cuda_ok else '✗'}")
    
    if modulos_ok == len(modulos_basicos) and ultralytics_ok:
        if cuda_ok:
            print("\n🎉 ¡INSTALACIÓN COMPLETA! GPU disponible para aceleración.")
        else:
            print("\n✅ Instalación básica completa. Ejecutará en CPU.")
            print("   Para habilitar GPU, instala CUDA y reinstala PyTorch.")
    else:
        print("\n❌ Instalación incompleta. Ejecuta:")
        print("   pip install -r requirements.txt")
    
    print("=" * 60)

if __name__ == "__main__":
    main()
