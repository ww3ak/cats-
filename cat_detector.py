import cv2
import numpy as p
import matplotlib.pyplot as plt



# load pre trained Haar Cascase XML files for detecting faces and eyes
cat_cascade = cv2.CascadeClassifier('haarcascade_frontalcatface.xml')

#define camera
cap = cv2.VideoCapture(0)
frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

fourcc = cv2.VideoWriter_fourcc(*'mp4v')
out = cv2.VideoWriter('output.mp4', fourcc, 20.0, (frame_width, frame_height))

while True:
    ret, frame = cap.read()


    cat_img = frame.copy()
    cat_rect = cat_cascade.detectMultiScale(cat_img, scaleFactor=1.2, minNeighbors=2)

    for(x,y,w,h) in cat_rect:
        cv2.rectangle(cat_img, (x,y), (x+w, y+h), (255,255,255), 2)


        cv2.imshow('Camera', cat_img)

    if cv2.waitKey(1) == ord('q'):
        break

cap.release()
out.release()
cv2.destroyAllWindows()


# img = cv2.imread('cat.jpg')
# plt.imshow(cv2.cvtColor(img, cv2.COLOR_BAYER_BG2RGB))

# img_copy1 = img.copy()
# cats = detect_cats(img_copy1)
# plt.imshow(cv2.cvtColor(cats, cv2.COLOR_BGR2RGB))
# plt.show()
