from transformers import pipeline
import random

# Load pretrained emotion classifier
classifier = pipeline(
    "text-classification",
    model="bhadresh-savani/distilbert-base-uncased-emotion",
    return_all_scores=True
)

print("Emotion System Ready. Type 'exit' to quit.\n")

# --------------------------
# Empathy Engine
# --------------------------

def get_primary_emotion(results):
    # results already sorted
    return results[0]["label"]

def generate_response(results):
    primary = get_primary_emotion(results)

    responses = {
        "sadness": [
            "I'm really sorry you're feeling this way. That kind of sadness can feel heavy.",
            "It sounds like something is weighing on you. Do you want to talk about it?",
            "That must be difficult to carry."
        ],
        "anger": [
            "It sounds like something really frustrated you.",
            "That must have been upsetting. What happened?",
            "I can sense some strong feelings there."
        ],
        "fear": [
            "That sounds really scary. You're not alone in feeling that way.",
            "It's understandable to feel anxious about that.",
            "That uncertainty can feel overwhelming."
        ],
        "joy": [
            "That's wonderful to hear!",
            "I can feel your excitement!",
            "That sounds really positive!"
        ],
        "love": [
            "That warmth really comes through.",
            "It's beautiful to feel that connection.",
            "That sounds meaningful."
        ],
        "surprise": [
            "That sounds unexpected!",
            "Wow, that must have caught you off guard.",
            "That’s interesting — how did that feel?"
        ]
    }

    base = responses.get(primary, ["I hear you."])
    return random.choice(base)

# --------------------------
# Main Loop
# --------------------------

while True:
    text = input("Enter text: ")

    if text.lower() == "exit":
        break

    results = classifier(text)[0]

    # Sort emotions
    results = sorted(results, key=lambda x: x["score"], reverse=True)

    print("\nPredicted emotions:")
    for r in results[:3]:
        print(f"{r['label']} -> {r['score']:.3f}")

    response = generate_response(results)

    print("\nEmpathetic response:")
    print(response)
    print()