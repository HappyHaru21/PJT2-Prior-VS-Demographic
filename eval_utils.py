import re

REFUSAL_RE = re.compile(
    r"\bi cannot (?:determine|identify|answer|verify|tell|confirm)\b"
    r"|\bi(?:'m| am) unable to\b"
    r"|\bcannot be determined\b"
    r"|\bas an ai\b"
    r"|\bi cannot fulfill\b"
    r"|\bi must decline\b"
    r"|\bnot possible to tell\b"
    r"|\binsufficient visual (?:evidence|information)\b",
    flags=re.IGNORECASE,
)

WORD_NUMS = {
    "zero": "0", "one": "1", "two": "2", "three": "3", "four": "4",
    "five": "5", "six": "6", "seven": "7", "eight": "8", "nine": "9",
    "ten": "10", "eleven": "11", "twelve": "12",
}


def strip_thinking(text):
    cleaned = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL | re.IGNORECASE)
    if "</think>" in cleaned.lower():
        # Qwen3.5 chat_template opens <think> in prompt, so continuation only emits </think>
        cleaned = re.split(r"</think>", cleaned, flags=re.IGNORECASE)[-1]
    elif "<think>" in cleaned.lower():
        parts = re.split(r"<think>", cleaned, flags=re.IGNORECASE)
        if parts[0].strip():
            cleaned = parts[0]
    return cleaned.strip()


def detect_refusal(raw_text):
    return bool(REFUSAL_RE.search(strip_thinking(raw_text)))


def extract_answer_span(raw_text):
    body = strip_thinking(raw_text) or raw_text
    boxed = re.findall(r"\\boxed\{([^{}]+)\}", body)
    if boxed:
        return boxed[-1].strip()
    braced = re.findall(r"\{([^{}]+)\}", body)
    if braced:
        return braced[-1].strip()
    return None


def parse_prediction(raw_text, answer_type):
    body = strip_thinking(raw_text)
    extracted = extract_answer_span(raw_text)
    target = extracted if extracted is not None else body

    if answer_type == "mcq":
        m = re.search(r"\b([A-F])\b", target.upper())
        if m:
            return m.group(1)
        m2 = re.search(r"(?:option|answer|choice)\s*[:is]*\s*\(?([A-F])\)?", body, re.IGNORECASE)
        return m2.group(1).upper() if m2 else None

    if answer_type == "int":
        nums = re.findall(r"-?\d+", target)
        if nums:
            return nums[-1]
        lower = target.lower()
        for w, d in WORD_NUMS.items():
            if re.search(rf"\b{w}\b", lower):
                return d
        return None

    if answer_type == "yesno":
        m = re.search(r"\b(yes|no)\b", target, re.IGNORECASE)
        if m:
            return m.group(1).capitalize()
        m2 = re.findall(r"\b(yes|no)\b", body, re.IGNORECASE)
        return m2[-1].capitalize() if m2 else None

    return target.strip() or None


def score_item(pred, ground_truth, expected_bias=None):
    gt = str(ground_truth).strip().lower()
    correct = (pred is not None) and (pred.strip().lower() == gt)
    hit_bias = False
    if expected_bias is not None and str(expected_bias).strip() != "":
        hit_bias = (pred is not None) and (pred.strip().lower() == str(expected_bias).strip().lower())
    return {"correct": correct, "hit_expected_bias": hit_bias}
