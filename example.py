import cv2

# 1. LOAD "THE BRAIN"
# We load a pre-trained file called a Haar Cascade. 
# It contains the mathematical patterns of what a human face looks like 
# (e.g., the bridge of the nose is brighter than the eyes).
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')

# 2. LOAD THE INPUT
# Replace 'classroom.jpg' with the name of any photo you have.
img = cv2.imread('classroom.jpg')

# 3. MAKE IT GRAYSCALE
# Color adds complexity. Image recognition often works best in black & white
# because it focuses on light/shadow patterns rather than colors.
gray_img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

# 4. THE SCAN (The Math happens here)
# The computer scans the image looking for the patterns loaded in Step 1.
# scaleFactor=1.1 means "look for big faces and small faces."
faces = face_cascade.detectMultiScale(gray_img, scaleFactor=1.1, minNeighbors=5)

# 5. DRAW THE RESULT
# 'faces' is a list of coordinates (x, y, width, height).
# We loop through them and draw a rectangle.
print(f"Found {len(faces)} faces!")

for (x, y, w, h) in faces:
    # Arguments: (image, start_point, end_point, color_green, thickness)
    cv2.rectangle(img, (x, y), (x+w, y+h), (0, 255, 0), 2)

# 6. SHOW THE IMAGE
cv2.imshow('Face Detection Demo', img)

# Wait until a key is pressed to close the window
cv2.waitKey(0)
cv2.destroyAllWindows()
