import time
import cv2

from preprocess import preprocess
from detection import detect_objects
from distance import get_frame_distances
from path_handler import analyze_path
from risk_priority import calculate_risk_priority
from risk_alert import alert_user
from query_handler import listen_and_transcribe, extract_intent_entities
from llm_helper import query_llm
from tts import speak


def main():
    # --- OpenCV optimizations / avoid GPU-Webcam conflicts ---
    cv2.ocl.setUseOpenCL(False)
    cv2.setUseOptimized(True)

    # -------- IRuin webcam on index 1 --------
    cap = cv2.VideoCapture(1, cv2.CAP_DSHOW)
    cap.set(cv2.CAP_PROP_FPS, 60)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    if not cap.isOpened():
        print("❌ Could not open IRuin camera at index 1.")
        return

    print("\n✅ IRuin camera running on index 1")
    print("Press 'q' to quit.")
    print("Press 's' to talk to the assistant.\n")

    first_interaction = True
    prev_time = 0

    last_distances = {}
    default_risk_priority = "No critical risks detected"

    while True:
        ret, frame = cap.read()
        if not ret:
            print("❌ Frame grab failed.")
            break

        # -------- Resize for YOLO input --------
        resized_frame = cv2.resize(frame, (640, 640))

        # -------- YOLO inference on GPU --------
        tensor = preprocess(resized_frame)          # -> CUDA FP16 tensor
        results, model = detect_objects(tensor)     # YOLO inference

        detections = []
        frame_width = resized_frame.shape[1]

        # -------- Path analysis (left/center/right) --------
        objects_in_path, path_message = analyze_path(frame_width, results)

        # -------- Distance estimation --------
        distances_list = get_frame_distances(results.boxes, model)
        last_distances = {obj: dist for obj, dist in distances_list if dist is not None}

        # -------- Risk priority + close alert --------
        alert_user(last_distances)                      # speaks warning if too close
        default_risk_priority = calculate_risk_priority(last_distances)

        # -------- Draw boxes + labels + distance --------
        for box, (name, distance_m) in zip(results.boxes, distances_list):
            detections.append(name)
            x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())

            if distance_m is not None:
                text = f"{name} ({distance_m:.2f} m)"
            else:
                text = f"{name} (N/A)"

            cv2.rectangle(resized_frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(resized_frame, text, (x1, y1 - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

        # -------- FPS display --------
        curr_time = time.time()
        fps = 1 / (curr_time - prev_time) if prev_time else 0
        prev_time = curr_time
        cv2.putText(resized_frame, f"FPS: {int(fps)}", (15, 35),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

        # -------- Path & risk overlay --------
        cv2.putText(resized_frame, path_message, (15, 70),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 200, 255), 2)
        cv2.putText(resized_frame, default_risk_priority, (15, 100),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 200, 255), 2)

        # -------- Show window --------
        cv2.imshow("IRuin Vision Assistant", resized_frame)

        key = cv2.waitKey(1) & 0xFF

        if key == ord('q'):
            break

        elif key == ord('s'):
            # -------- Voice interaction using mic --------
            if first_interaction:
                speak("I am your vision assistant. How can I help?")
                first_interaction = False
            else:
                speak("How can I help?")

            raw_text, intent_from_stt, entities_from_stt = listen_and_transcribe()

            if raw_text:
                # Ensure intent/entities exist even if STT returned None
                if not intent_from_stt or not entities_from_stt:
                    intent, entities = extract_intent_entities(raw_text)
                else:
                    intent, entities = intent_from_stt, entities_from_stt

                reply = query_llm(
                    raw_text,
                    intent,
                    entities,
                    path_data=objects_in_path,
                    last_distances=last_distances,
                    risk_priority=default_risk_priority,
                    detections=detections
                )

                print("Assistant:", reply)
                speak(reply)
            else:
                speak("I could not hear you clearly. Please try again.")

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
