import aiml
import wikipedia
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import word_tokenize
import pyttsx3
import torch
import torch.nn as nn
import torchvision.transforms as transforms
import json
from PIL import Image
from io import BytesIO
from tkinter import Tk, filedialog
from nltk.sem import Expression
from nltk.inference import ResolutionProver


nltk.download('punkt')
nltk.download('wordnet')
nltk.download('omw-1.4')

# Text-to-speech engine setup
engine = pyttsx3.init()
engine.setProperty('rate', 175)
speech_enabled = False

# Tokenisation and lemmatisation for input processing
lemmatizer = WordNetLemmatizer()

read_expr = Expression.fromstring
kb = []

# Load logical rules from file
with open("kb.txt", "r") as file:
    for line in file:
        line = line.strip()
        if line:
            kb.append(read_expr(line))

def lemmatise_tokeniser(text):
    tokens = word_tokenize(text.lower())
    return [lemmatizer.lemmatize(token) for token in tokens]

# Load Q/A pairs from CSV
qa_df = pd.read_csv("qa.csv")
questions = qa_df['Q'].astype(str).tolist()
answers = qa_df['A'].astype(str).tolist()

# Generate TF-IDF matrix from lemmatised question set
vectorizer = TfidfVectorizer(tokenizer=lemmatise_tokeniser, token_pattern=None)
question_vectors = vectorizer.fit_transform(questions)

# Load AIML-based pattern rules
kern = aiml.Kernel()
kern.setTextEncoding(None)
kern.bootstrap(learnFiles="bot.xml")

# Load label map and determine number of output classes
with open("landmarks/model/landmark_label_map.json", "r") as f:
    label_map = json.load(f)
    idx_to_class = {v: k for k, v in label_map.items()}
    num_classes = len(label_map)

# Load landmark classifier model
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = nn.Sequential(
    nn.Conv2d(3, 32, kernel_size=3, stride=1, padding=1),
    nn.ReLU(),
    nn.MaxPool2d(2, 2),
    nn.Conv2d(32, 64, kernel_size=3, stride=1, padding=1),
    nn.ReLU(),
    nn.MaxPool2d(2, 2),
    nn.Conv2d(64, 128, kernel_size=3, stride=1, padding=1),
    nn.ReLU(),
    nn.MaxPool2d(2, 2),
    nn.Flatten(),
    nn.Linear(128 * 16 * 16, 128),
    nn.ReLU(),
    nn.Dropout(0.5),
    nn.Linear(128, num_classes)
)
model.load_state_dict(torch.load("landmarks/model/landmark_classifier.pt", map_location=device))
model.to(device)
model.eval()

transform = transforms.Compose([
    transforms.Resize((128, 128)),
    transforms.ToTensor(),
    transforms.Normalize([0.5], [0.5])
])

def classify_image_from_file():
    try:
        root = Tk()
        root.withdraw()
        file_path = filedialog.askopenfilename(
            title="Select an Image",
            filetypes=[("Image Files", "*.jpg *.jpeg *.png")]
        )
        if not file_path:
            return "No file selected."

        image = Image.open(file_path).convert('RGB')
        image_tensor = transform(image).unsqueeze(0).to(device)
        with torch.no_grad():
            output = model(image_tensor)
            _, predicted = torch.max(output, 1)
            label = idx_to_class[predicted.item()]
        return f"This image appears to show: {label.replace('_', ' ')}"
    except Exception as e:
        return f"There was an error processing the image: {e}"

def find_best_match(user_query):
    user_vec = vectorizer.transform([user_query])
    similarities = cosine_similarity(user_vec, question_vectors).flatten()
    best_idx = similarities.argmax()
    if similarities[best_idx] > 0.5:
        return answers[best_idx]
    return "Sorry, I couldn't find a good match. Try rewording that."

def speak(text):
    if speech_enabled:
        engine.say(text)
        engine.runAndWait()

print("Welcome to this chatbot. Please feel free to ask questions!")
print("Type 'ENABLE SPEECH' or 'DISABLE SPEECH' to toggle voice output.")

# Main chatbot loop
while True:
    try:
        userInput = input("> ").strip()
    except (KeyboardInterrupt, EOFError):
        print("Bye!")
        speak("Bye!")
        break

    userInputUpper = userInput.upper()

    if userInputUpper == "ENABLE SPEECH":
        speech_enabled = True
        print("Speech enabled.")
        continue
    elif userInputUpper == "DISABLE SPEECH":
        speech_enabled = False
        print("Speech disabled.")
        continue

    # Trigger for image recognition
    if "WHAT IS IN THIS IMAGE" in userInputUpper or "WHAT'S THIS IMAGE" in userInputUpper:
        result = classify_image_from_file()
        print(result)
        speak(result)
        continue

    # Handle logical input
    if userInputUpper.startswith("I KNOW THAT") and " IS " in userInputUpper:
        try:
            fact = userInputUpper.replace("I KNOW THAT", "").strip().replace(" IS ", "(") + ")"
            expr = read_expr(fact.lower())
            # Check contradiction
            prover = ResolutionProver()
            contradiction = any(prover.prove(read_expr("-" + str(expr)), kb=kb[:]))
            if contradiction:
                response = "That contradicts what I already know."
            else:
                kb.append(expr)
                response = f"OK, I will remember that {fact.lower().replace('(', ' is ').replace(')', '')}."
        except:
            response = "I couldn't process that fact. Make sure it's in the format 'I know that X is Y'."
        print(response)
        speak(response)
        continue

    if userInputUpper.startswith("CHECK THAT") and " IS " in userInputUpper:
        try:
            check = userInputUpper.replace("CHECK THAT", "").strip().replace(" IS ", "(") + ")"
            expr = read_expr(check.lower())
            prover = ResolutionProver()
            if prover.prove(expr, kb=kb):
                result = "Correct."
            elif prover.prove(read_expr("-" + str(expr)), kb=kb):
                result = "Incorrect."
            else:
                result = "I don't know."
        except:
            result = "I couldn't understand that check statement."
        print(result)
        speak(result)
        continue

    answer = kern.respond(userInputUpper)

    if answer.startswith('#'):
        params = answer[1:].split('$')
        cmd = int(params[0])

        if cmd == 0:
            print(params[1])
            speak(params[1])
            break
        elif cmd == 1:
            try:
                summary = wikipedia.summary(params[1], sentences=3, auto_suggest=True)
                print(summary)
                speak(summary)
            except:
                error_msg = "Sorry, I do not know that. Be more specific!"
                print(error_msg)
                speak(error_msg)
        elif cmd == 99:
            response = find_best_match(userInputUpper)
            print(response)
            speak(response)
    else:
        print(answer)
        speak(answer)