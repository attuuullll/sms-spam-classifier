import joblib

artifact = joblib.load(
    "models/spam_classifier.joblib"
)

model = artifact["model"]
threshold = artifact["threshold"]


def predict_spam(message):

    if not isinstance(message, str) or not message.strip():
        raise ValueError("Please enter a valid message.")

    probability = model.predict_proba([message])[0, 1]

    prediction = (
        "SPAM"
        if probability >= threshold
        else "HAM"
    )

    return {
        "message": message,
        "prediction": prediction,
        "spam_probability": round(
            float(probability), 4
        ),
        "threshold": threshold
    }


if __name__ == "__main__":

    message = input("Enter an SMS message: ")

    result = predict_spam(message)

    print("\nPrediction:", result["prediction"])
    print(
        "Spam Probability:",
        f'{result["spam_probability"] * 100:.2f}%'
    )