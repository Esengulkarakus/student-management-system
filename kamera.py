"""
Parmak Arası Mesafe Ölçer (Finger Distance Measurement)
---------------------------------------------------------
İki elin işaret parmağı uçları arasındaki mesafeyi kamera görüntüsünden
piksel cinsinden tespit edip, kalibrasyon ile gerçek dünya birimine (cm/m)
çeviren bir uygulama.

Kullanılan teknolojiler: OpenCV (görüntü işleme), MediaPipe (el takibi)

Kullanım:
  1. Programı çalıştır.
  2. İki elinin işaret parmağını kameraya göster.
  3. Bilinen bir referans uzunluğu (örn. bir cetvel üzerindeki 10 cm) gir,
     ardından ENTER'a bas -> kalibrasyon tamamlanır.
  4. Artık ekranda gerçek zamanlı ölçüm (cm) görünür.
  5. 'r' tuşu ile kalibrasyonu sıfırla, 'q' tuşu ile çık.
"""

import cv2
import numpy as np
import mediapipe as mp

mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils


def find_index_finger_tips(results, img_width, img_height):
    """Tespit edilen ellerin işaret parmağı ucu koordinatlarını döndürür.

    Dönüş: {'Left': (x, y), 'Right': (x, y)} şeklinde bir sözlük.
    """
    coords = {}
    if results.multi_hand_landmarks and results.multi_handedness:
        for hand_landmarks, hand_handedness in zip(
            results.multi_hand_landmarks, results.multi_handedness
        ):
            hand_label = hand_handedness.classification[0].label  # 'Left' veya 'Right'
            index_tip = hand_landmarks.landmark[mp_hands.HandLandmark.INDEX_FINGER_TIP]
            x, y = int(index_tip.x * img_width), int(index_tip.y * img_height)
            coords[hand_label] = (x, y)
    return coords


def main():
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Kamera açılamadı.")
        return

    hands = mp_hands.Hands(
        max_num_hands=2,
        min_detection_confidence=0.7,
        min_tracking_confidence=0.7,
    )

    calibration_mode = True
    cm_per_pixel = 0
    input_text = ""
    unit = "cm"
    set_unit = False

    print("=== Nesne Boyut Ölçer ===")
    print("Referans uzunluğu gir (örnek: 10), sonra ENTER'a bas.")
    print("İsteğe bağlı: Birim seçimi için önce 'm' veya 'cm' yazabilirsin.")
    print("Referans nesneyi iki işaret parmağının arasına (farklı eller) koy.")
    print("'q' ile çık, 'r' ile kalibrasyonu sıfırla.")

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                print("Kamera okunamadı.")
                break

            frame = cv2.flip(frame, 1)
            img_height, img_width, _ = frame.shape

            img_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = hands.process(img_rgb)

            # El iskeletini ekranda çiz (görsel geri bildirim için)
            if results.multi_hand_landmarks:
                for hand_landmarks in results.multi_hand_landmarks:
                    mp_drawing.draw_landmarks(
                        frame, hand_landmarks, mp_hands.HAND_CONNECTIONS
                    )

            coords = find_index_finger_tips(results, img_width, img_height)

            # Parmak uçlarını renkli noktalarla işaretle
            for label, coord in coords.items():
                color = (0, 0, 255) if label == "Left" else (0, 255, 0)
                cv2.circle(frame, coord, 15, color, cv2.FILLED)
                cv2.putText(
                    frame, label, (coord[0] + 10, coord[1] + 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2,
                )

            pixel_distance = 0
            if "Left" in coords and "Right" in coords:
                p1 = np.array(coords["Left"])
                p2 = np.array(coords["Right"])
                pixel_distance = np.linalg.norm(p1 - p2)
                cv2.line(frame, coords["Left"], coords["Right"], (255, 255, 0), 3)

            if calibration_mode:
                cv2.putText(
                    frame, "Referans uzunluk (cm veya m): " + input_text, (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2,
                )
                if pixel_distance > 0:
                    if cm_per_pixel > 0:
                        real_distance_cm = pixel_distance * cm_per_pixel
                        cv2.putText(
                            frame, f"Mesafe: {real_distance_cm:.2f} cm", (10, 70),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2,
                        )
                    else:
                        cv2.putText(
                            frame, f"Piksel mesafe: {int(pixel_distance)}", (10, 70),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2,
                        )
                else:
                    cv2.putText(
                        frame, "Iki elin isaret parmaklarini gosterin!", (10, 110),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2,
                    )
            else:
                if cm_per_pixel > 0 and pixel_distance > 0:
                    real_distance_cm = pixel_distance * cm_per_pixel
                    cv2.putText(
                        frame, f"Olculen Uzunluk: {real_distance_cm:.2f} cm", (10, 50),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 3,
                    )
                else:
                    cv2.putText(
                        frame, "Kalibrasyon yok veya iki el gorunmuyor.", (10, 50),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2,
                    )

            cv2.imshow("Nesne Olcer", frame)

            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            elif key in (ord("\r"), ord("\n")):
                if calibration_mode and input_text != "":
                    try:
                        if not set_unit and input_text.lower() in ("cm", "m"):
                            unit = input_text.lower()
                            print(f"Birim ayarlandı: {unit}")
                            input_text = ""
                            set_unit = True
                            continue

                        ref_value = float(input_text)
                        ref_cm = ref_value * 100 if unit == "m" else ref_value

                        if pixel_distance > 0 and ref_cm > 0:
                            cm_per_pixel = ref_cm / pixel_distance
                            calibration_mode = False
                            print(f"Kalibrasyon tamamlandi: 1 px = {cm_per_pixel:.5f} cm")
                        else:
                            print("Lütfen iki elin işaret parmaklarını gösterip geçerli sayı girin.")
                    except ValueError:
                        print("Geçersiz sayı girdiniz.")
                    input_text = ""
            elif key == ord("r"):
                calibration_mode = True
                cm_per_pixel = 0
                input_text = ""
                unit = "cm"
                set_unit = False
                print("Kalibrasyon sıfırlandı. Yeni referans uzunluğunu girin.")
            elif key == 8:  # Backspace
                input_text = input_text[:-1]
            elif 48 <= key <= 57 or key in (ord("."), ord(",")):
                c = chr(key)
                if c == ",":
                    c = "."
                input_text += c
    finally:
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
