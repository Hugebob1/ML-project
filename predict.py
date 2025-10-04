import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
load_dir = "checkpoints/purchases_distilmbert"  # path

tok = AutoTokenizer.from_pretrained(load_dir)
model = AutoModelForSequenceClassification.from_pretrained(load_dir).to(device)
id2label = model.config.id2label

def predict_one(text: str):
    model.eval()
    with torch.no_grad():
        enc = tok(text, truncation=True, padding=True, return_tensors="pt").to(device)
        probs = torch.softmax(model(**enc).logits, dim=-1)[0]
        idx = int(probs.argmax().item())
        return id2label[idx], float(probs[idx].item())

def predict_many(text: str, k: int):
    model.eval()
    with torch.no_grad():
        enc = tok(text, truncation=True, padding=True, return_tensors="pt").to(device)
        probs = torch.softmax(model(**enc).logits, dim=-1)[0]
        vals, idx_s = probs.topk(k)
        return [(id2label[int(i)], float(v)) for v, i in zip(vals, idx_s)]

if __name__ == "__main__":
    while True:
        s = input(">>> ").strip()
        if s=="stop": break
        # lab, conf = predict_one(s)
        # print(f"{lab} ({conf:.1%})")
        predictions = predict_many(s, 3)
        for lab, conf in predictions:
            print(f"{lab} ({conf:.1%})")