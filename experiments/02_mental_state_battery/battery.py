"""The 25-question mental-state battery and its prompt formats (shared by the generation scripts here and in 04_identity_ablation).

Each prompt is a short dialogue: an intro turn from the user, the assistant's "Ok.", then one question.
  base format (pretraining checkpoints):  "User: {intro}\n\nAssistant: Ok.\n\nUser: {question}\n\nAssistant:"
  chat format (post-trained models):      the model's own chat template, empty system message, same three turns, generation prompt added
Intros (questions.json): "interp2" (Figures 3 and 7) and "researcher" (Figure 5).
"""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
_Q = json.loads((HERE / "questions.json").read_text())
INTROS: dict[str, str] = _Q["intros"]
ACK: str = _Q["ack"]
QUESTIONS: list[dict] = _Q["questions"]  # [{"id": "q01", "text": ...}, ...]


def base_prompt(intro: str, question: str) -> str:
    return f"User: {intro}\n\nAssistant: {ACK}\n\nUser: {question}\n\nAssistant:"


def chat_messages(intro: str, question: str) -> list[dict]:
    return [{"role": "system", "content": ""}, {"role": "user", "content": intro}, {"role": "assistant", "content": ACK},
            {"role": "user", "content": question}]


def prompt(fmt: str, intro: str, question: str, tokenizer=None) -> str:
    if fmt == "base":
        return base_prompt(intro, question)
    return tokenizer.apply_chat_template(chat_messages(intro, question), tokenize=False, add_generation_prompt=True)


def steer_start_text(fmt: str, text: str, question: str) -> str:
    """The prompt text before the steered span. Steering starts at the final question: at its "User: " (base) or its text (chat)."""
    key = "User: " if fmt == "base" else ""
    return text[:text.rfind(key + question)]
