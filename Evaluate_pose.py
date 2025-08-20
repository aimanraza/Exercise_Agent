import cv2
import mediapipe as mp
import numpy as np
from PIL import Image
#import importlib

def extract_pose(file_bytes):

  mp_drawing = mp.solutions.drawing_utils
  mp_drawing_styles = mp.solutions.drawing_styles
  mp_holistic = mp.solutions.holistic
  mp_pose = mp.solutions.pose

  # Specify the image filename
  #file = path #'pose.jpg'


  # Create a MediaPipe `Pose` object
  with mp_pose.Pose(static_image_mode=True,
                  model_complexity=2,
                  enable_segmentation=True) as pose:

      # Read the file in and get dims
      #image = cv2.imread(file)
      image = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)

      # Convert the BGR image to RGB and then process with the `Pose` object.
      results = pose.process(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))

  # Copy the iamge
  annotated_image = image.copy()

  # Draw pose, left and right hands, and face landmarks on the image with drawing specification defaults.
  mp_drawing.draw_landmarks(annotated_image,
                          results.pose_landmarks,
                          mp_pose.POSE_CONNECTIONS,
                          landmark_drawing_spec=mp_drawing_styles.get_default_pose_landmarks_style())

  # Save image with drawing
  filename = "pose_wireframe.png"
  cv2.imwrite(filename, annotated_image)

  # Open image
  display(Image.open(filename))

  # Pickle data as numpy array
  data = np.empty((3, len(mp_holistic.PoseLandmark)))

  landmarks = results.pose_world_landmarks.landmark
  for i in range(len(mp_holistic.PoseLandmark)):
      data[:, i] = (landmarks[i].x, landmarks[i].y, landmarks[i].z)
  return data



# Python3 program for the above approach
import math

# Function to find the angle
# between the two lines
def calculateAngle(x1, y1, z1,
                   x2, y2, z2,
                   x3, y3, z3):

    # Find direction ratio of line AB
    ABx = x1 - x2;
    ABy = y1 - y2;
    ABz = z1 - z2;

    # Find direction ratio of line BC
    BCx = x3 - x2;
    BCy = y3 - y2;
    BCz = z3 - z2;

    # Find the dotProduct
    # of lines AB & BC
    dotProduct = (ABx * BCx +
                  ABy * BCy +
                  ABz * BCz);

    # Find magnitude of
    # line AB and BC
    magnitudeAB = (ABx * ABx +
                   ABy * ABy +
                   ABz * ABz);
    magnitudeBC = (BCx * BCx +
                   BCy * BCy +
                   BCz * BCz);

    # Find the cosine of
    # the angle formed
    # by line AB and BC
    angle = dotProduct;
    angle /= math.sqrt(magnitudeAB *
                       magnitudeBC);

    # Find angle in radian
    angle = (angle * 180) / 3.14;

    # Print angle
    return round(abs(angle), 4)


def pivot(argument):
    switcher = {
        11: 12,
        12: 11,
        13: 11,
        14: 12,
        23: 24,
        24: 23,
        25: 23,
        26: 24,
        27: 29,
        28: 30,
    }

    # get() method of dictionary data type returns
    # value of passed argument if it is present
    # in dictionary otherwise second argument will
    # be assigned as default value of passed argument
    return switcher.get(argument)

def extract_features(result):

  train = result
  image,cord,joints=train.shape
  arr2=np.zeros((image,10,joints))

  for j in range(image):
      for n in range(joints):
        for l,m in enumerate((11,12,13,14,23,24,25,26,27,28)):
          b=pivot(m)
          x1=train[j][0][n]
          y1=train[j][1][n]
          z1=train[j][2][n]
          x2=train[j][0][m]
          y2=train[j][1][m]
          z2=train[j][2][m]
          x3=train[j][0][b]
          y3=train[j][1][b]
          z3=train[j][2][b]

          arr2[j][l][n] = calculateAngle(x1, y1, z1,
                                         x2, y2, z2,
                                         x3, y3, z3);
          #print(arr2[i][j][k][l][0],l,b,m)
          if np.isnan(arr2[j][l][n]):
            arr2[j][l][n]=-1

  arr2=np.concatenate((result,arr2),axis=-2)
  return(arr2)


from tensorflow import keras
import numpy as np
import cv2
import mediapipe as mp
from PIL import Image
import math

def process_image(human_response):

  cor_image_bytes = human_response["image1_bytes"]
  user_image_bytes = human_response["image2_bytes"]

  cor_keypoints = extract_pose(cor_image_bytes)
  user_keypoints = extract_pose(user_image_bytes)

  keypoints = np.stack([cor_keypoints, user_keypoints])
  features = extract_features(keypoints)

  input = features.swapaxes(1,2)
  input = np.expand_dims(input, axis=0)
  model = keras.models.load_model("train2.keras")
  result = np.argmax(model.predict(input))
  if result == 1:
    return("correct posture")
  else:
    return("incorrect posture")


