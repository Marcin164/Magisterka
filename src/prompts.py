import pandas as pd

SYSTEMS = {
    "hdfs": "a distributed file system (HDFS)",
    "bgl": "a supercomputer (IBM BlueGene/L)",
}
PROMPTS = {
    "p1": ("\nQuestion: Is the above sequence of events normal or anomalous?\nAnswer:", " normal", " anomalous"),
    "p2": ("\nQuestion: Does the above sequence of events indicate a failure?\nAnswer:", " no", " yes"),
    "p3": ("\nStatus of the system after these events:", " healthy", " failed"),
}
MAX_PROMPT_TOKENS = 1024


def load_templates(dataset):
    df = pd.read_csv(f"data/processed/{dataset}_templates.csv", dtype=str, keep_default_na=False)
    return dict(zip(df["EventId"], df["Template"]))


def events_text(sequence, templates):
    return "".join(f"{i}. {templates[event]}\n" for i, event in enumerate(sequence.split(), 1))


def build_prompt_ids(dataset, prompt_name, sequence, templates, tokenizer, demos=()):
    intro = (
        f"You are analyzing a sequence of log events from {SYSTEMS[dataset]}.\n"
        "Each event below is listed in chronological order.\n\n"
    )
    suffix, normal, anomaly = PROMPTS[prompt_name]
    examples = "".join(f"Event sequence:\n{events_text(demo, templates)}{suffix}{anomaly if label else normal}\n\n" for demo, label in demos)
    prefix_ids = tokenizer(intro + examples + "Event sequence:\n")["input_ids"]
    suffix_ids = tokenizer(suffix, add_special_tokens=False)["input_ids"]
    event_ids = tokenizer(events_text(sequence, templates), add_special_tokens=False)["input_ids"]
    budget = MAX_PROMPT_TOKENS - len(tokenizer(intro + "Event sequence:\n")["input_ids"]) - len(suffix_ids)
    return prefix_ids + event_ids[:budget] + suffix_ids
