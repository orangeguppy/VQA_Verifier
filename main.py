from __future__ import annotations

import argparse
import json
from pathlib import Path

from tqdm import tqdm
from dataset import MultiViewImageDataset
from model import DEFAULT_INSTRUCTIONS, VQAModel
from utils import vlm_output_utils
import os
from dotenv import load_dotenv

load_dotenv()
OPENAI_KEY = os.getenv("OPENAI_KEY")

SYMPTOM_QUESTION_SPECS = {
    "bells_phenomenon": {
        "label": "Bell's phenomenon",
        "q1": (
            "Is there visible evidence of Bell's phenomenon, where the eye rolls upward or "
            "the white of the eye becomes more visible during attempted eye closure?"
        ),
        "short_name": "Bell's phenomenon",
    },
    "loss_of_forehead_wrinkle": {
        "label": "Loss of Forehead Wrinkle",
        "q1": "Is there reduced forehead wrinkling on one side compared with the other?",
        "short_name": "reduced forehead wrinkling",
    },
    "ptosis": {
        "label": "Ptosis",
        "q1": "Is there visible drooping of the eyelid on one side suggesting ptosis?",
        "short_name": "ptosis",
    },
    "loss_of_nasolabial_fold": {
        "label": "Loss of Nasolabial Fold",
        "q1": "Is there flattening or reduced visibility of the nasolabial fold on one side of the face?",
        "short_name": "loss of the nasolabial fold",
    },
    "mouth_droop": {
        "label": "Mouth Droop",
        "q1": "Is there visible drooping of the mouth corner on one side compared with the other?",
        "short_name": "mouth droop",
    }
}

def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root-dir", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--model", default=None)
    parser.add_argument("--instructions", default=DEFAULT_INSTRUCTIONS)
    parser.add_argument("--output-dir", type=Path, default=Path(__file__).resolve().parent / "outputs")
    parser.add_argument("--num-samples", type=int, default=None)
    return parser.parse_args()

def build_question_set(symptom_label, q1_question, short_name):
    # Q1 question varies because the description is different for each symptom
    return {
        "q1_presence": (
            f"{q1_question} "
            'Return exactly two lines in this format:\nanswer: yes|no|insufficient evidence to answer\nregion: <concise anatomical region used to determine your answer, eyes or mouth or forehead only; use "insufficient evidence to answer" if there is insufficient evidence to determine your answer>'
        ),
        "q2_laterality": (
            f"Which side of the image most strongly shows {short_name}? "
            'Return exactly two lines in this format:\nanswer: left|right|insufficient evidence to answer\nregion: <concise anatomical region used to determine your answer, eyes or mouth or forehead only; use "insufficient evidence to answer" if there is insufficient evidence to determine your answer>'
        ),
        "q3_grid_cell": (
            f"Identify the single grid cell where {short_name} is most evident. "
            'Return exactly two lines in this format:\nanswer: 1|2|3|4|insufficient evidence to answer\nregion: <concise anatomical region used to determine your answer, eyes or mouth or forehead only; use "insufficient evidence to answer" if there is insufficient evidence to determine your answer>'
        ),
        "q4_initial_knowledge": (
            f"Which facial region should be examined to determine {symptom_label}? "
            'Answer with only one of: eyes, mouth, forehead. Do not add explanation.'
        ),
    }

def main():
    args = parse_args()

    # ======
    # Init dataset
    # ======
    dataset = MultiViewImageDataset(root_dir=args.root_dir)
    # Cannot have negative number of samples
    if args.num_samples is not None and args.num_samples <= 0:
        raise ValueError(f"--num-samples must be positive, got {args.num_samples}")
    symptom_items = list(SYMPTOM_QUESTION_SPECS.items())
    total_samples = len(dataset) if args.num_samples is None else min(args.num_samples, len(dataset))

    # ======
    # Init model
    # ======
    model = VQAModel(model=args.model, instructions=args.instructions, api_key=OPENAI_KEY)

    # ======
    # Configure output dirs
    # ======
    args.output_dir.mkdir(parents=True, exist_ok=True)
    result_path = args.output_dir / "all_symptoms_answers.json"
    aggregated_results = {} # save results and aggregate

    # ======
    # Iterate the dataset
    # ======
    for idx in tqdm(range(total_samples)):
        sample_name = dataset.sample_names[idx]
        view_results = {}
        
        for view_name in dataset.VIEW_NAMES:
            # For each curated view for this image sample, run the same set of questions
            image_path = dataset.get_view_path(idx, view_name) # get the actual file path for that sample's view

            symptom_results = {}
            for symptom_key, spec in symptom_items:
                questions = build_question_set(symptom_label=spec["label"], q1_question=spec["q1"], short_name=spec["short_name"])
                answers = model.predict_questions(image_path=image_path, questions=questions)

                answers = {
                    question_key: vlm_output_utils.normalize_answer(question_key, answer_text)
                    for question_key, answer_text in answers.items()
                }

                symptom_results[symptom_key] = {
                    "label": spec["label"],
                    "questions": questions,
                    "answers": answers,
                }

            view_results[view_name] = {
                "image_path": str(image_path),
                "symptoms": symptom_results,
            }

        sample_result = {
            "views": view_results,
        }
        aggregated_results[sample_name] = sample_result
        result_path.write_text(json.dumps(aggregated_results, indent=2), encoding="utf-8")

        print(json.dumps({sample_name: sample_result}, indent=2))
        print(f"Processed sample {idx + 1}/{total_samples}: {sample_name}")

    print(f"Saved results to {result_path}")

if __name__ == "__main__":
    main()