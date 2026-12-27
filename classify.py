"""Train the demonstration decision tree on the included image dataset."""
import argparse
from pathlib import Path

import cv2
import numpy as np
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from skimage.feature import graycomatrix, graycoprops

CLASSES = ("fire", "smoke", "neutral")
EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}
DATA = Path(__file__).resolve().parent / "data"


def features(img):
    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    _, cr, cb = cv2.split(cv2.cvtColor(rgb, cv2.COLOR_RGB2YCrCb))
    s, v = hsv[:, :, 1], hsv[:, :, 2]
    edges = cv2.Canny(s, 50, 150)
    glcm = graycomatrix(gray, distances=[1], angles=[0], levels=256,
                        symmetric=True, normed=True)
    _, binary = cv2.threshold(cr, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    hu = cv2.HuMoments(cv2.moments(binary)).flatten()
    hu = -np.sign(hu) * np.log10(np.abs(hu) + 1e-10)
    return [s.mean(), s.std(), v.mean(), v.std(), cr.mean(), cr.std(), cb.mean(),
            np.count_nonzero(edges) / s.size, graycoprops(glcm, "contrast")[0, 0],
            graycoprops(glcm, "homogeneity")[0, 0], *hu]


def load_dataset(root):
    x, y = [], []
    for label in CLASSES:
        directory = root / label
        if not directory.is_dir():
            raise ValueError(f"Missing class directory: {directory}")
        count = 0
        for path in sorted(directory.iterdir()):
            if path.suffix.lower() not in EXTENSIONS:
                continue
            image = cv2.imread(str(path))
            if image is None:
                print(f"Skipping unreadable image: {path}")
                continue
            x.append(features(image))
            y.append(label)
            count += 1
        print(f"{label}: {count} readable images")
        if count < 5:
            raise ValueError(f"Not enough images in class {label}")
    return np.asarray(x), np.asarray(y)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA)
    parser.add_argument("--image", type=Path, help="Optional local image to classify")
    args = parser.parse_args()
    try:
        x, y = load_dataset(args.data)
        x_train, x_test, y_train, y_test = train_test_split(
            x, y, test_size=0.2, random_state=42, stratify=y
        )
        model = DecisionTreeClassifier(max_depth=4, random_state=42)
        model.fit(x_train, y_train)
        prediction = model.predict(x_test)
        print(classification_report(y_test, prediction, labels=CLASSES, zero_division=0))
        print("Confusion matrix (rows=true, columns=predicted):", CLASSES)
        print(confusion_matrix(y_test, prediction, labels=CLASSES))
        if args.image:
            image = cv2.imread(str(args.image))
            if image is None:
                raise ValueError(f"Cannot read image: {args.image}")
            vector = [features(image)]
            label = model.predict(vector)[0]
            print("Prediction:", label)
            print("Model scores:", dict(zip(model.classes_, model.predict_proba(vector)[0])))
    except ValueError as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
