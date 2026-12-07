import cv2 as cv
import time
import numpy as np
import mediapipe as mp

# lógica:
# 1. Captura o frame
# 2. Manda pro landmarker 
# 3. detecta posição dos olhos
# 4. faz o mapeamento
# 5. relativa a posição da cabeça
# 6. planejar piscadas

# default config
BaseOptions = mp.tasks.BaseOptions # disponibiliza ferramentas como acesso ao modelo
FaceLandmaker = mp.tasks.vision.FaceLandmarker # a ferramenta para malhas de rosto
FaceLandmakerOptions = mp.tasks.vision.FaceLandmarkerOptions # options of face landmark
VisionRunninMode = mp.tasks.vision.RunningMode # Escolher a forma que a ferramenta vai pegar os frames

options_facelandmaker = FaceLandmakerOptions(
  base_options=BaseOptions(model_asset_path="face_landmarker.task"),
  running_mode=VisionRunninMode.VIDEO,
  num_faces=1,
  output_face_blendshapes=True,
)

capture = cv.VideoCapture(0) # Se passar o numero ele pega a camera

with FaceLandmaker.create_from_options(options_facelandmaker) as landmarker: # cria a malha pelas opções
  while capture.isOpened():
    isFraming, frame_data = capture.read() # retorna o frame e se capturou
    if not isFraming:
      break

    timestamp_ms = int(time.monotonic() * 1000) # gera o timestamp
    invert_frame = cv.flip(frame_data, 1) # flip horizontal
    rgb_invert_frame = cv.cvtColor(invert_frame, cv.COLOR_BGR2RGB) # converter bgr para rgb
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_invert_frame) # formato para um pacote que o mediapipe entenda a imagem

    result = landmarker.detect_for_video(image=mp_image, timestamp_ms=timestamp_ms)

    cv.imshow("window title", invert_frame) # mostra o frame em uma janela

    if cv.waitKey(25) & 0xFF == ord('q'):
      break

capture.release() # release the video capture object
cv.destroyAllWindows()