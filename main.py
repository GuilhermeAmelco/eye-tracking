import cv2 as cv
import numpy as np
import mediapipe as mp 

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

    if isFraming == False:
      print("something happen, the lib cv cant read")
      break
    
    invert_frame = cv.flip(frame_data, 1) # flip horizontal
    

    cv.imshow("window title", invert_frame) # mostra o frame em uma janela

    if cv.waitKey(25) & 0xFF == ord('q'):
      break

capture.release() # release the video capture object
cv.destroyAllWindows()