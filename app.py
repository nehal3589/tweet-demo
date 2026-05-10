from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from pydantic import BaseModel

import os
import torch
import torch.nn as nn
import numpy as np

from transformers import AutoTokenizer, AutoModel
from lime.lime_text import LimeTextExplainer


# =========================
# FastAPI Setup
# =========================

app = FastAPI()

app.mount("/static", StaticFiles(directory="static"), name="static")


class TweetRequest(BaseModel):
    text: str


@app.get("/")
def home():
    return FileResponse("static/index.html")


# =========================
# Model Setup
# =========================

MODEL_DIR = "model"
MODEL_NAME = "CAMeL-Lab/bert-base-arabic-camelbert-mix"
MAX_LENGTH = 128

device = "cuda" if torch.cuda.is_available() else "cpu"

tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR)


class MultiLabelCAMeLBERT(nn.Module):
    def __init__(self, model_name: str, dropout: float = 0.1):
        super().__init__()

        self.encoder = AutoModel.from_pretrained(model_name)
        hidden = self.encoder.config.hidden_size

        self.drop = nn.Dropout(dropout)
        self.classifier = nn.Linear(hidden + 1, 3)

        self.emoji_boost = nn.Parameter(
            torch.tensor(0.75, dtype=torch.float32)
        )

    def forward(
        self,
        input_ids=None,
        attention_mask=None,
        token_type_ids=None,
        emoji_flag=None
    ):
        out = self.encoder(
            input_ids=input_ids,
            attention_mask=attention_mask,
            token_type_ids=token_type_ids if token_type_ids is not None else None,
        )

        if getattr(out, "pooler_output", None) is not None:
            pooled = out.pooler_output
        else:
            pooled = out.last_hidden_state[:, 0, :]

        pooled = self.drop(pooled)

        if emoji_flag is None:
            emoji_flag = torch.zeros(
                pooled.size(0),
                device=pooled.device,
                dtype=pooled.dtype
            )
        else:
            emoji_flag = emoji_flag.to(pooled.dtype)

        x = torch.cat([pooled, emoji_flag.unsqueeze(1)], dim=1)

        logits = self.classifier(x)

        logits[:, 1] = logits[:, 1] + self.emoji_boost * emoji_flag

        return {"logits": logits}


model = MultiLabelCAMeLBERT(MODEL_NAME).to(device)

model.load_state_dict(
    torch.load(
        os.path.join(MODEL_DIR, "pytorch_model.bin"),
        map_location=device
    )
)

model.eval()


# =========================
# Labels / Tasks
# =========================

tasks = {
    0: ["Egyptian", "Saudi"],
    1: ["Not Hate", "Hate"],
    2: ["Political", "Religious"]
}

task_names = {
    0: "Dialect",
    1: "Hate",
    2: "Topic"
}


# =========================
# Emoji Feature
# =========================

HATE_EMOJIS = set([
    '💦', '🐖', '🐷', '🐽', '👞', '🐕', '🐶', '💩',
    '🐄', '🐮', '🐑', '🐏', '👎', '😡', '🤬',
    '👺', '👿', '😠'
])


def get_emoji_flag(text):
    return 1 if any(e in text for e in HATE_EMOJIS) else 0


# =========================
# Prediction Functions
# =========================

def predict_raw(text):
    model.eval()

    enc = tokenizer(
        text,
        return_tensors="pt",
        truncation=True,
        max_length=MAX_LENGTH
    ).to(device)

    eflag = torch.tensor(
        [float(get_emoji_flag(text))],
        device=device
    )

    with torch.no_grad():
        out = model(**enc, emoji_flag=eflag)

    probs = torch.sigmoid(out["logits"]).squeeze(0).cpu().numpy()

    return {
        "Dialect": {
            "Prediction": "Saudi" if probs[0] >= 0.5 else "Egyptian",
            "Egyptian": float(1 - probs[0]),
            "Saudi": float(probs[0])
        },
        "Hate": {
            "Prediction": "Hate" if probs[1] >= 0.5 else "Not Hate",
            "Not Hate": float(1 - probs[1]),
            "Hate": float(probs[1])
        },
        "Topic": {
            "Prediction": "Religious" if probs[2] >= 0.5 else "Political",
            "Political": float(1 - probs[2]),
            "Religious": float(probs[2])
        },
        "emoji_flag": int(get_emoji_flag(text))
    }


def predict_proba_label(label_index):
    def classifier_fn(texts):
        model.eval()
        outputs = []

        for text in texts:
            enc = tokenizer(
                text,
                return_tensors="pt",
                truncation=True,
                max_length=MAX_LENGTH
            ).to(device)

            eflag = torch.tensor(
                [float(get_emoji_flag(text))],
                device=device
            )

            with torch.no_grad():
                out = model(**enc, emoji_flag=eflag)

            probs = torch.sigmoid(out["logits"]).squeeze(0).cpu().numpy()

            p = probs[label_index]
            outputs.append([1 - p, p])

        return np.array(outputs)

    return classifier_fn


# =========================
# LIME Explanation
# =========================

def explain_text(text, pred):
    explanations = {}

    selected_classes = {
        0: 1 if pred["Dialect"]["Prediction"] == "Saudi" else 0,
        1: 1 if pred["Hate"]["Prediction"] == "Hate" else 0,
        2: 1 if pred["Topic"]["Prediction"] == "Religious" else 0
    }

    for label_index, class_pair in tasks.items():
        class_id = selected_classes[label_index]

        explainer = LimeTextExplainer(
            class_names=class_pair,
            split_expression=r"\s+",
            random_state=42
        )

        exp = explainer.explain_instance(
            text_instance=text,
            classifier_fn=predict_proba_label(label_index),
            labels=[class_id],
            num_features=5
        )

        explanations[task_names[label_index]] = [
            {
                "word": feature,
                "weight": float(weight)
            }
            for feature, weight in exp.as_list(label=class_id)
        ]

    return explanations


# =========================
# API Route
# =========================

@app.post("/predict")
def predict(request: TweetRequest):
    text = request.text.strip()

    if not text:
        return {
            "error": "Empty text"
        }

    pred = predict_raw(text)
    explanations = explain_text(text, pred)

    return {
        "predictions": pred,
        "explanations": explanations
    }