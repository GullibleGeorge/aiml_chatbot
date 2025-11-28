# AIML Chatbot

A hybrid chatbot combining rule-based AIML, TF–IDF semantic retrieval, logical reasoning, text-to-speech, and image-based landmark classification using PyTorch.

This project demonstrates multiple AI techniques working together in a single interface, including:

- Pattern-matching dialogue using AIML
- Question–answer matching via TF–IDF and cosine similarity
- Logical inference using NLTK’s Resolution Prover
- Image recognition through a CNN landmark classifier
- Optional speech output via text-to-speech

This project was coursework assigned to me during my BSc Computer Science degree. Final Year, Artificial Intelligence and Machine Learning module.

The PyTorch CNN model `landmark_classifier.pt` has been left out of the repository due to size complications.

---

## Features
### AIML Engine

Includes a complete AIML rule base (`bot.xml`) for greetings, capital city queries, conversational responses, and custom command signals.

### Semantic Q/A Retrieval

Loads a CSV of questions/answers and uses:

- Tokenisation & lemmatisation
- TF–IDF vectorisation
- Cosine similarity thresholding

to find the closest match.

### Logic Reasoning

The bot can accept logical facts and verify queries:

- “I know that France is Europe”
- “Check that Canada is NorthAmerica”

Facts are stored in `kb.txt` and processed with NLTK semantics.

### Image Classification

A PyTorch CNN model (`landmark_classifier.pt`) recognises landmarks from user-selected images via a GUI file picker.

### Speech Output

Users can toggle text-to-speech:

```
ENABLE SPEECH
DISABLE SPEECH
```

---

## Installation
1. Clone the repository
```
git clone https://github.com/GullibleGeorge/aiml_chatbot.git
cd aiml_chatbot
```

2. Install Python dependencies
```
pip install -r requirements.txt
```

3. Run the chatbot
```
python src/bot.py
```

---

## File Overview
| File                  | Purpose                                   |
| --------------------- | ----------------------------------------- |
|bot.py                 |Main chatbot logic                         |
|bot.xml                |AIML patterns and templates                |
|kb.txt                 |Knowledge base for logical inference       |
|qa.csv                 |Question/answer pairs for semantic matching|
|landmark_classifier.pt |Trained CNN weights                        |
|landmark_label_map.json|Class index-to-label map                   |

---

## Example Commands
|User Input                   |Result                           |
|-----------------------------|---------------------------------|
|Hello                        |Bot responds with greeting       |
|What is the capital of France|AIML or Wikipedia fallback       |
|What's this image            |Opens image picker and classifies|
|I know that Tokyo is Japan   |Adds logical fact                |
|Check that France is Europe  |Performs resolution inference    |


## Licence

This project is released under the MIT Licence.
See the LICENSE file for full details.