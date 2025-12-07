import argparse
import os

from nlp_agent import NLPAAgent
from cv_processor import ImageClassifier
from automation import AutomationManager

def run_interactive():
    print("=== AI Image Classification Assistant ===")
    print("Type 'help' for instructions, 'exit' to quit.\n")

    nlp = NLPAAgent()
    classifier = ImageClassifier()
    automation = AutomationManager()

    while True:
        user_input = input(">>> ")
        command = nlp.parse(user_input)

        if command.task == "exit":
            print("Goodbye!")
            break

        if command.task == "help":
            print(nlp.help_text())
            continue

        if command.task == "classify":
            if not command.image_path:
                print("Please provide an image path, e.g., 'classify ../data/input/cat.jpg'")
                continue

            image_path = command.image_path
            if not os.path.exists(image_path):
                print(f"Image not found: {image_path}")
                continue

            print(f"[INFO] Classifying image: {image_path} ...")
            label, confidence = classifier.classify_image(image_path)
            print(f"Prediction: {label} (confidence: {confidence:.3f})")

            automation.log_result(image_path, label, confidence)

def run_once(task: str, image_path: str):
    classifier = ImageClassifier()
    automation = AutomationManager()

    if task != "classify":
        print("Only 'classify' is supported in non-interactive mode.")
        return

    if not os.path.exists(image_path):
        print(f"Image not found: {image_path}")
        return

    print(f"[INFO] Classifying image: {image_path} ...")
    label, confidence = classifier.classify_image(image_path)
    print(f"Prediction: {label} (confidence: {confidence:.3f})")
    automation.log_result(image_path, label, confidence)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="AI Image Classification Assistant")
    parser.add_argument("--task", choices=["classify"], help="Task to perform")
    parser.add_argument("--image", help="Path to the image file")
    args = parser.parse_args()

    if args.task and args.image:
        run_once(args.task, args.image)
    else:
        run_interactive()
