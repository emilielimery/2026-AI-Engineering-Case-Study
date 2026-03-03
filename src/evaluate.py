import json
from rag import generate_answer

def evaluate():
    with open("data/eval_questions_small.json") as f:
        data = json.load(f)

    correct = 0

    for item in data:
        answer, _ = generate_answer(item["question"])

        present = [k for k in item["expected_keywords"] if k.lower() in answer.lower()]
        coverage = len(present) / len(item["expected_keywords"])

        if coverage >= 0.66:  # au moins ~2/3 des mots-clés trouvés
            correct += 1
        else:
            missing = [k for k in item["expected_keywords"] if k not in present]
            print(f"[FAIL] Q: {item['question']}")
            print(f"      Answer: {answer}")
            print(f"      Present: {present}")
            print(f"      Missing: {missing}\n")

    accuracy = correct / len(data)
    print(f"Accuracy: {accuracy:.2f}")



if __name__ == "__main__":
    evaluate()