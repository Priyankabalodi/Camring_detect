import cv2
import numpy as np

image = cv2.imread("CamRing.jpg")
gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)


_, thresh = cv2.threshold(
    gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU
)


kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
closed = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel)


contours, hierarchy = cv2.findContours(
    closed,
    cv2.RETR_TREE,
    cv2.CHAIN_APPROX_NONE
)


outer_contour = None
inner_contour = None

max_area = 0
inner_area = 0

for cnt in contours:
    area = cv2.contourArea(cnt)
    if area > max_area:
        max_area = area
        outer_contour = cnt

for cnt in contours:
    area = cv2.contourArea(cnt)
    if area < max_area and area > inner_area:
        inner_area = area
        inner_contour = cnt


output = image.copy()

cv2.drawContours(output, [outer_contour], -1, (0, 255, 0), 3)  # Outer edge
cv2.drawContours(output, [inner_contour], -1, (0, 0, 255), 3)  # Inner edge


cv2.imshow("Threshold", thresh)
cv2.imshow("Closed Mask", closed)
cv2.imshow("Full Cam Ring Edges", output)
cv2.waitKey(0)
cv2.destroyAllWindows()