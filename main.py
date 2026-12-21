import cv2 as cv
import time
import numpy as np
from mediapipe.tasks.python.vision.core.image import Image, ImageFormat
from mediapipe.tasks.python.core.base_options import BaseOptions
from mediapipe.tasks.python.vision.face_landmarker import FaceLandmarker, FaceLandmarkerOptions
from mediapipe.tasks.python.vision.core.vision_task_running_mode import VisionTaskRunningMode as RunningMode

# default config


def main():
  options_facelandmarker = FaceLandmarkerOptions(
    base_options=BaseOptions(model_asset_path="face_landmarker.task"),
    running_mode=RunningMode.VIDEO,
    num_faces=1,
    output_face_blendshapes=True,
  )

  capture = cv.VideoCapture(0) # Se passar o numero ele pega a camera

  with FaceLandmarker.create_from_options(options_facelandmarker) as landmarker: # cria a malha pelas opções
    while capture.isOpened():
      isFraming, frame_data = capture.read() # retorna o frame e se capturou
      if not isFraming:
        break

      timestamp_ms = int(time.monotonic() * 1000) # gera o timestamp
      invert_frame = cv.flip(frame_data, 1) # flip horizontal
      rgb_invert_frame = cv.cvtColor(invert_frame, cv.COLOR_BGR2RGB) # converter bgr para rgb
      mp_image = Image(image_format=ImageFormat.SRGB, data=rgb_invert_frame) # formato para um pacote que o mediapipe entenda a imagem
      height, width = invert_frame.shape[:2]

      result = landmarker.detect_for_video(image=mp_image, timestamp_ms=timestamp_ms)
      for marks in result.face_landmarks:
        x, y = gazeRatio(marks).values()
        nose_x = marks[1].x
        nose_y = marks[1].y
        adjusted_gaze_x = x + (nose_x - 0.5)
        adjusted_gaze_y = y + (nose_y - 0.5)
        cv.circle(invert_frame, (int(adjusted_gaze_x * width), int(adjusted_gaze_y * height)), 4, (0,0,255))
        print(adjusted_gaze_x)
        
        
      cv.imshow("window title", invert_frame) # mostra o frame em uma janela

      if cv.waitKey(25) & 0xFF == ord('q'):
        break

  capture.release() # release the video capture object
  cv.destroyAllWindows()

def gazeRatio(marks) -> dict[str, float]:
  return {
    "x": normalize((marks[468].x, marks[473].x), (marks[33].x, marks[362].x), (marks[133].x, marks[263].x)),
    "y": normalize((marks[468].y, marks[473].y), (marks[159].y, marks[145].y), (marks[386].y, marks[374].y))
  }


def normalize(
  current: tuple[float, float],
  min: tuple[float, float],
  max: tuple[float, float]
) -> float:
  return sum(
    (current[i] - min[i]) / (max[i] - min[i])
    for i in range(2)
  ) / 2

main()