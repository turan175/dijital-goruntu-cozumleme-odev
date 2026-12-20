import cv2
import tkinter as tk
import numpy as np
from tkinter import filedialog

# Yuz tespit algoritmasini yukle
face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)

# Fotograf secme penceresi
root = tk.Tk()
root.withdraw()

dosya = filedialog.askopenfilename(
    title="Fotograf Sec",
    filetypes=[("Resim Dosyalari", "*.jpg *.jpeg *.png")]
)

if dosya:
    # Fotografi oku
    image = cv2.imdecode(np.fromfile(dosya, dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        print("Fotograf okunamadi!")
    else:
        # Gri tonlamaya cevir
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

        # Yuzleri tespit et
        faces = face_cascade.detectMultiScale(
            gray,
            scaleFactor=1.1,
            minNeighbors=5,
            minSize=(30, 30)
        )

        # Yuzlerin etrafina dikdortgen ciz
        for (x, y, w, h) in faces:
            cv2.rectangle(
                image,
                (x, y),
                (x + w, y + h),
                (0, 255, 0),
                2
            )

        # Yuz sayisini yazdir
        print("Tespit edilen yuz sayisi:", len(faces))

        # Sonucu goster
        cv2.imshow("Yuz Tespit Sistemi", image)

        # Sonucu kaydet
        cv2.imwrite("sonuc.jpg", image)

        cv2.waitKey(0)
        cv2.destroyAllWindows()

else:
    print("Fotograf secilmedi.")
