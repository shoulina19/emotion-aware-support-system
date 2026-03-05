
# Emotion-Aware Support System

An NLP-based system that detects emotions from text and generates empathetic responses.

---

## Overview

The Emotion-Aware Support System analyzes user text to detect emotional tone using a transformer-based model. Based on the detected emotion, the system generates a supportive response.

Pipeline:

1. User enters text
2. Emotion classification model analyzes the input
3. Primary emotion is identified
4. System generates an empathetic response

Applications include:

- Mental health support tools
- Emotion-aware chat assistants
- Human–AI interaction systems
- Conversational AI

---

## Features

- Emotion detection using a transformer model
- Multi-emotion probability prediction
- Primary emotion identification
- Rule-based empathetic response generation
- Interactive command-line interface
- Modular project structure

---

## Model Used

Hugging Face model:

bhadresh-savani/distilbert-base-uncased-emotion

Detectable emotions include:

- joy
- sadness
- anger
- fear
- love
- surprise

---

## Project Structure

emotion-aware-support-system

│
├── src  
│   ├── inference.py  
│   ├── train_model.py  
│   ├── load_data.py  
│   ├── prepare_dataset.py  
│   ├── analyze_labels.py  
│   └── quick_test.py  
│
├── data  
├── models  
├── notebooks  
├── venv  
└── .gitignore  

Note: Large folders such as data, models, and venv are excluded from GitHub.

---

## Example Interaction

Enter text: I feel really sad today

Predicted emotions:
sadness -> 0.999  
joy -> 0.000  
anger -> 0.000  

Empathetic response:  
That must be difficult to carry.

---

## Technologies Used

- Python
- PyTorch
- HuggingFace Transformers
- Natural Language Processing (NLP)

---

## Future Improvements

- Conversation memory
- Mixed emotion reasoning
- Web interface
- LLM integration

---

## Author

Shoulina  
GitHub: https://github.com/shoulina19
