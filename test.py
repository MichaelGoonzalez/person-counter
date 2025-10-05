import cv2
import numpy as np
from ultralytics import YOLO
import argparse
import os
from collections import defaultdict
import requests
import json
import queue
import threading
import time

class PersonCounter:
    def __init__(self, backend_url="https://selesoluciona.com/dactilar2025/eventos/newconteo"):
        """
        Inicializa el contador de personas para streams RTSP
        """
        # Cargar modelo YOLO
        print("Cargando modelo YOLO...")
        self.model = YOLO('yolov8n.pt', verbose=False)
        
        # Verificar y configurar GPU
        import torch
        if torch.cuda.is_available():
            self.device = 'cuda'
            print(f"✓ Modelo YOLO cargado correctamente (GPU: {torch.cuda.get_device_name(0)})")
        else:
            self.device = 'cpu'
            print("✓ Modelo YOLO cargado correctamente (CPU)")
            print("⚠️  Instala PyTorch con CUDA para usar GPU")
        
        # Configurar backend
        self.backend_url = backend_url
        
        # Crear cola para envíos al backend
        self.backend_queue = queue.Queue()
        
        # Iniciar thread para procesar envíos al backend
        self.backend_thread = threading.Thread(target=self._process_backend_queue, daemon=True)
        self.backend_thread.start()
        
        # URL RTSP configurada
        self.rtsp_url = (0)
        self.source_type = "rtsp"
        
        # Diccionario para almacenar la última línea donde se detectó cada persona
        self.last_line_detection = {}  # {person_id: {"line": 1 o 2, "time": timestamp}}
        
        # Configurar fuente de video RTSP
        self.cap = self._initialize_rtsp_connection()
        
        # Verificar que la fuente de video esté funcionando
        if not self.cap.isOpened():
            raise ValueError("No se pudo abrir la fuente de video")
        
        # Obtener dimensiones del video
        self.frame_width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.frame_height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        
        # Configurar líneas virtuales (verticales)
        self.line1_x = int(self.frame_width * 0.60)  # Primera línea (35% del ancho)
        self.line2_x = int(self.frame_width * 0.65)  # Segunda línea (40% del ancho)
        
        # Contadores
        self.people_entered = 0
        self.people_exited = 0
        
        # Tracking de personas
        self.tracked_people = {}
        self.next_id = 0
        
        # Historial de posiciones para determinar dirección
        self.position_history = defaultdict(list)
        
        # Estados de cruce para cada persona
        self.person_states = {}  # {person_id: "left_of_line1", "between_lines", "right_of_line2"}
        
        # Variables para reconexión RTSP
        self.reconnect_attempts = 0
        self.max_reconnect_attempts = 10
        self.reconnect_delay = 5  # segundos
    
    def _initialize_rtsp_connection(self):
        """Inicializa la conexión RTSP con configuraciones optimizadas"""
        print(f"Conectando a stream RTSP: {self.rtsp_url}")
        
        # Configurar VideoCapture con parámetros optimizados para RTSP
        cap = cv2.VideoCapture()
        
        # Configuraciones para mejorar la estabilidad de RTSP
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)  # Reducir buffer para menor latencia
        cap.set(cv2.CAP_PROP_FPS, 30)  # Establecer FPS objetivo
        
        # Intentar conectar
        if not cap.open(self.rtsp_url):
            raise ValueError(f"No se pudo conectar al stream RTSP: {self.rtsp_url}")
        
        print("✓ Conexión RTSP establecida exitosamente")
        print("✓ Iniciando detección de personas...")
        return cap
    
    def _reconnect_rtsp(self):
        """Reconecta al stream RTSP si se pierde la conexión"""
        if self.reconnect_attempts >= self.max_reconnect_attempts:
            print(f"❌ Máximo de intentos de reconexión alcanzado ({self.max_reconnect_attempts})")
            return False
        
        self.reconnect_attempts += 1
        print(f"🔄 Intentando reconectar... (intento {self.reconnect_attempts}/{self.max_reconnect_attempts})")
        
        # Liberar conexión anterior
        if self.cap:
            self.cap.release()
        
        # Esperar antes de reconectar
        time.sleep(self.reconnect_delay)
        
        try:
            self.cap = self._initialize_rtsp_connection()
            if self.cap.isOpened():
                print("✓ Reconexión exitosa")
                self.reconnect_attempts = 0  # Reset contador
                return True
        except Exception as e:
            print(f"❌ Error en reconexión: {e}")
        
        return False
        
    def draw_lines(self, frame):
        """Dibuja las líneas virtuales en el frame"""
        cv2.line(frame, (self.line1_x, 0), (self.line1_x, self.frame_height), (0, 255, 0), 2)
        cv2.line(frame, (self.line2_x, 0), (self.line2_x, self.frame_height), (0, 0, 255), 2)
        
        # Etiquetas de las líneas
        cv2.putText(frame, "LINEA 1", (self.line1_x - 60, 30), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        cv2.putText(frame, "LINEA 2", (self.line2_x + 10, 30), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
    
    def draw_counters(self, frame):
        """Dibuja los contadores en el frame"""
        # Fondo para los contadores
        cv2.rectangle(frame, (10, 10), (300, 100), (0, 0, 0), -1)
        cv2.rectangle(frame, (10, 10), (300, 100), (255, 255, 255), 2)
        
        # Texto de los contadores
        cv2.putText(frame, f"ENTRADAS: {self.people_entered}", (20, 35), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        cv2.putText(frame, f"SALIDAS: {self.people_exited}", (20, 65), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
        cv2.putText(frame, f"TOTAL: {self.people_entered - self.people_exited}", (20, 90), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)
    
    def calculate_center(self, box):
        """Calcula el centro de un bounding box"""
        x1, y1, x2, y2 = box
        center_x = int((x1 + x2) / 2)
        center_y = int((y1 + y2) / 2)
        return center_x, center_y
    
    def send_to_backend(self, tipo):
        """Agrega datos a la cola para envío al backend"""
        data = {
            "cámara": "camara1",
            "tipo": tipo
        }
        
        # Agregar a la cola (no bloqueante)
        try:
            self.backend_queue.put_nowait(data)
        except queue.Full:
            # Si la cola está llena, ignorar este envío
            pass
    
    def _process_backend_queue(self):
        """Procesa la cola de envíos al backend en un thread separado"""
        while True:
            try:
                # Esperar datos en la cola (con timeout para poder salir)
                data = self.backend_queue.get(timeout=1)
                
                try:
                    response = requests.post(self.backend_url, json=data, timeout=10)
                    print(f"Enviando: {data}")
                    print(f"Respuesta del backend: {response.status_code} - {response.text}")
                except requests.exceptions.RequestException as e:
                    print(f"Error enviando al backend: {e}")
                except Exception as e:
                    print(f"Error inesperado: {e}")
                
                # Marcar tarea como completada
                self.backend_queue.task_done()
                
            except queue.Empty:
                # Timeout - continuar el loop
                continue
            except Exception as e:
                # Cualquier otro error - continuar
                continue
    
    def assign_id(self, center):
        """Asigna un ID a una persona basado en su posición"""
        center_x, center_y = center
        
        # Buscar persona existente cercana
        for person_id, (last_x, last_y) in self.tracked_people.items():
            distance = np.sqrt((center_x - last_x)**2 + (center_y - last_y)**2)
            if distance < 50:  # Umbral de distancia para considerar la misma persona
                self.tracked_people[person_id] = (center_x, center_y)
                return person_id
        
        # Si no se encuentra una persona cercana, crear nueva
        person_id = self.next_id
        self.next_id += 1
        self.tracked_people[person_id] = (center_x, center_y)
        return person_id
    
    def check_crossing(self, person_id, center_x):
        """
        Verifica si una persona cruzó una línea y determina la dirección del cruce
        basado en la secuencia de detección en las líneas
        """
        current_time = time.time()
        
        # Determinar cerca de qué línea está la persona
        near_line = None
        # Margen de detección alrededor de cada línea (en píxeles)
        margin = 10
        
        if abs(center_x - self.line1_x) <= margin:
            near_line = 1
        elif abs(center_x - self.line2_x) <= margin:
            near_line = 2
            
        if near_line is None:
            return
            
        # Si es la primera vez que vemos esta persona en una línea
        if person_id not in self.last_line_detection:
            self.last_line_detection[person_id] = {"line": near_line, "time": current_time}
            return
            
        # Si la persona ya fue detectada en una línea
        last_detection = self.last_line_detection[person_id]
        
        # Solo procesar si la línea actual es diferente a la última detectada
        if near_line != last_detection["line"]:
            # Verificar si ha pasado suficiente tiempo desde la última detección para evitar falsos positivos
            time_diff = current_time - last_detection["time"]
            if time_diff < 0.5:  # Ignorar cambios muy rápidos (menos de 0.5 segundos)
                return
                
            # ENTRADA: Línea 1 (verde) -> Línea 2 (roja)
            if last_detection["line"] == 1 and near_line == 2:
                self.people_entered += 1
                self.send_to_backend("entrada")
                print(f"⮕ Persona {person_id} ENTRÓ (Secuencia: Línea Verde -> Línea Roja)")
                
            # SALIDA: Línea 2 (roja) -> Línea 1 (verde)
            elif last_detection["line"] == 2 and near_line == 1:
                self.people_exited += 1
                self.send_to_backend("salida")
                print(f"⬅ Persona {person_id} SALIÓ (Secuencia: Línea Roja -> Línea Verde)")
            
            # Actualizar última detección
            self.last_line_detection[person_id] = {"line": near_line, "time": current_time}
    
    def run(self):
        """Ejecuta el contador de personas con manejo de reconexión RTSP"""
        
        while True:
            ret, frame = self.cap.read()
            if not ret:
                print("⚠️  Error leyendo frame del stream RTSP")
                
                # Intentar reconectar
                if not self._reconnect_rtsp():
                    print("❌ No se pudo reconectar al stream RTSP. Terminando...")
                    break
                
                continue
            
            try:
                # Detectar personas con YOLO usando GPU
                results = self.model(frame, classes=[0], conf=0.3, device=self.device, verbose=False)  # Solo clase 0 (persona), confianza mínima 0.3
                
                # Contador de detecciones para debug
                detections_count = 0
                
                # Procesar detecciones
                for result in results:
                    try:
                        boxes = result.boxes
                        if boxes is not None:
                            detections_count = len(boxes)
                            for box in boxes:
                                try:
                                    # Obtener coordenadas del bounding box
                                    x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                                    confidence = box.conf[0].cpu().numpy()
                                    
                                    # Solo procesar detecciones con confianza mínima
                                    if confidence > 0.3:
                                        # Calcular centro de la persona
                                        center = self.calculate_center((x1, y1, x2, y2))
                                        center_x, center_y = center
                                        
                                        # Asignar ID a la persona
                                        person_id = self.assign_id(center)
                                        
                                        # Verificar si cruzó alguna línea
                                        self.check_crossing(person_id, center_x)
                                        
                                        # Dibujar bounding box
                                        cv2.rectangle(frame, (int(x1), int(y1)), (int(x2), int(y2)), (255, 0, 0), 2)
                                        
                                        # Dibujar ID y centro
                                        cv2.circle(frame, center, 5, (0, 255, 255), -1)
                                        cv2.putText(frame, f"ID: {person_id} ({confidence:.2f})", (int(x1), int(y1) - 10), 
                                                  cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 0), 2)
                                except Exception as e:
                                    # Error en detección individual - continuar con la siguiente
                                    continue
                    except Exception as e:
                        # Error en procesamiento de resultado - continuar
                        continue
            except Exception as e:
                # Error en detección YOLO - continuar sin procesar este frame
                pass
            
            try:
                # Dibujar líneas y contadores
                self.draw_lines(frame)
                self.draw_counters(frame)
                
                # Mostrar información de debug
                cv2.putText(frame, f"DETECCIONES: {detections_count}", (10, self.frame_height - 30), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
                
                # Mostrar frame
                cv2.imshow('Contador de Personas', frame)
                
                # Manejar teclas
                key = cv2.waitKey(1) & 0xFF
                if key == ord('q'):
                    break
                elif key == ord('r'):
                    self.people_entered = 0
                    self.people_exited = 0
                    self.tracked_people.clear()
                    self.position_history.clear()
                    self.person_states.clear()
            except Exception as e:
                # Error en dibujo o interfaz - continuar
                pass
        
        # Limpiar recursos
        self.cap.release()
        cv2.destroyAllWindows()

def main():
    try:
        print("Iniciando contador de personas...")
        print("Conectando a: rtsp://admin:***@192.168.148.31:554/channel/101")
        
        # Crear contador de personas
        counter = PersonCounter()
        
        # Ejecutar contador
        counter.run()
        
    except KeyboardInterrupt:
        print("Deteniendo...")
    except Exception as e:
        print(f"Error: {e}")

if __name__ == "__main__":
    main()
