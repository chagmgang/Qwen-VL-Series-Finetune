import argparse
import pandas as pd
import logging
from collections import defaultdict
import numpy as np
from pathlib import Path
import json
import os
from tqdm import tqdm
from PIL import Image

"""CPU-only client for an already running vLLM OpenAI-compatible server."""

import base64
import io
import re
from pathlib import Path

from openai import OpenAI
from PIL import Image


        
BENCH_DATASETS = {
    # cls
    "cls_aid": ("cls_AID.json", "cls"),
    "cls_METER_ML": ("cls_METER_ML.json", "cls"),
    "cls_NWPU_RESISC45": ("cls_NWPU_RESISC45.json", "cls"),
    "cls_SIRI": ("cls_SIRI_WHU.json", "cls"),
    "cls_WHU_RS19": ("cls_WHU_RS19.json", "cls"),
    # rsvqa
    "vqa_HR-comp": ("RSVQA_HR-comp_RSVQA.json", "vqa"),
    "vqa_HR-pre": ("RSVQA_HR-presence_RSVQA.json", "vqa"),
    "vqa_LR-comp": ("RSVQA_LR-comp_RSVQA.json", "vqa"),
    "vqa_LR-pre": ("RSVQA_LR-presence_RSVQA.json", "vqa"),
    "vqa_LR-rural": ("RSVQA_LR-rural_urban_RSVQA.json", "vqa"),
    # vg
    "rs_vg": ("VG_DOIR_RSVG_test.json", "bbox"),
    # LHRS-Bench
    "lhrs_bench": ("LHRS-Bench.json", "lhrsbench"),
}

LHRS_TYPE_MAP = {
    "1": "identity",
    "2": "color",
    "3": "orientation",
    "4": "shape",
    "5": "quantity",
    "6": "area",
    "7": "distance",
    "8": "resolution",
    "9": "modality",
    "10": "location",
    "11": "reasoning",
}




class VLLMClientLM:
    bbox_normalize_bound = 1000
    cls_prefix = {
        "Qwen/Qwen3-VL-2B-Instruct": "Choose exactly one class from the provided list. Return only the class name, without explanation.",
        "Qwen/Qwen3-VL-8B-Instruct": "Choose exactly one class from the provided list. Return only the class name, without explanation.",
        "KevinCha/Qwen3-VL-2B-Instruct-SFT": "{CLS}",
        "KevinCha/Qwen3-VL-2B-Instruct-SFT-CoT": "{CLS}",
        "KevinCha/Qwen3-VL-2B-Instruct-PRETRAIN1a-SFT": "{CLS}",
        "KevinCha/Qwen3-VL-2B-Instruct-PRETRAINo-SFT": "{CLS}",
        "KevinCha/Qwen3-VL-2B-Instruct-PRETRAIN1a-SFT-CoT": "{CLS}",
        "KevinCha/Qwen3-VL-2B-Instruct-PRETRAINo-SFT-CoT": "{CLS}",
        "KevinCha/Qwen3-VL-2B-Instruct-PRETRAINo-max-step-SFT": "{CLS}",
        "KevinCha/Qwen3-VL-2B-Instruct-PRETRAINo-max-step-SFT-CoT": "{CLS}",
        "KevinCha/Qwen3-VL-8B-Instruct-PRETRAINa-SFT": "{CLS}",
        "KevinCha/Qwen3-VL-8B-Instruct-PRETRAINo-SFT": "{CLS}",
    }
    vqa_prefix = {
        "Qwen/Qwen3-VL-2B-Instruct": "Answer the following question about the remote sensing image.",
        "Qwen/Qwen3-VL-8B-Instruct": "Answer the following question about the remote sensing image.",
        "KevinCha/Qwen3-VL-2B-Instruct-SFT": "{VQA}",
        "KevinCha/Qwen3-VL-2B-Instruct-SFT-CoT": "{VQA}",
        "KevinCha/Qwen3-VL-2B-Instruct-PRETRAIN1a-SFT": "{VQA}",
        "KevinCha/Qwen3-VL-2B-Instruct-PRETRAINo-SFT": "{VQA}",
        "KevinCha/Qwen3-VL-2B-Instruct-PRETRAIN1a-SFT-CoT": "{VQA}",
        "KevinCha/Qwen3-VL-2B-Instruct-PRETRAINo-SFT-CoT": "{VQA}",
        "KevinCha/Qwen3-VL-2B-Instruct-PRETRAINo-max-step-SFT": "{VQA}",
        "KevinCha/Qwen3-VL-2B-Instruct-PRETRAINo-max-step-SFT-CoT": "{VQA}",
        "KevinCha/Qwen3-VL-8B-Instruct-PRETRAINa-SFT": "{VQA}",
        "KevinCha/Qwen3-VL-8B-Instruct-PRETRAINo-SFT": "{VQA}",
    }
    vqa_suffix = {
        "Qwen/Qwen3-VL-2B-Instruct": "Return only the final answer as a word, number, or short phrase. For yes/no questions, answer only yes or no. For counting questions, answer only with digits. If answer options are provided, follow the requested answer format. Do not include reasoning, explanations, or introductory text.",
        "Qwen/Qwen3-VL-8B-Instruct": "Return only the final answer as a word, number, or short phrase. For yes/no questions, answer only yes or no. For counting questions, answer only with digits. If answer options are provided, follow the requested answer format. Do not include reasoning, explanations, or introductory text.",
        "KevinCha/Qwen3-VL-2B-Instruct-SFT": "",
        "KevinCha/Qwen3-VL-2B-Instruct-SFT-CoT": "",
        "KevinCha/Qwen3-VL-2B-Instruct-PRETRAIN1a-SFT": "",
        "KevinCha/Qwen3-VL-2B-Instruct-PRETRAINo-SFT": "",
        "KevinCha/Qwen3-VL-2B-Instruct-PRETRAIN1a-SFT-CoT": "",
        "KevinCha/Qwen3-VL-2B-Instruct-PRETRAINo-SFT-CoT": "",
        "KevinCha/Qwen3-VL-2B-Instruct-PRETRAINo-max-step-SFT": "",
        "KevinCha/Qwen3-VL-2B-Instruct-PRETRAINo-max-step-SFT-CoT": "",
        "KevinCha/Qwen3-VL-8B-Instruct-PRETRAINa-SFT": "",
        "KevinCha/Qwen3-VL-8B-Instruct-PRETRAINo-SFT": "",
    }
    vg_prefix = {
        "Qwen/Qwen3-VL-2B-Instruct": 'Locate every object that matches the description "',
        "Qwen/Qwen3-VL-8B-Instruct": 'Locate every object that matches the description "',
        "KevinCha/Qwen3-VL-2B-Instruct-SFT": "{VG}",
        "KevinCha/Qwen3-VL-2B-Instruct-SFT-CoT": "{VG}",
        "KevinCha/Qwen3-VL-2B-Instruct-PRETRAIN1a-SFT": "{VG}",
        "KevinCha/Qwen3-VL-2B-Instruct-PRETRAINo-SFT": "{VG}",
        "KevinCha/Qwen3-VL-2B-Instruct-PRETRAIN1a-SFT-CoT": "{VG}",
        "KevinCha/Qwen3-VL-2B-Instruct-PRETRAINo-SFT-CoT": "{VG}",
        "KevinCha/Qwen3-VL-2B-Instruct-PRETRAINo-max-step-SFT": "{VG}",
        "KevinCha/Qwen3-VL-2B-Instruct-PRETRAINo-max-step-SFT-CoT": "{VG}",
        "KevinCha/Qwen3-VL-8B-Instruct-PRETRAINa-SFT": "{VG}",
        "KevinCha/Qwen3-VL-8B-Instruct-PRETRAINo-SFT": "{VG}",
    }
    vg_suffix = {
        "Qwen/Qwen3-VL-2B-Instruct": '" in the image. Report bbox coordinates in JSON format.',
        "Qwen/Qwen3-VL-8B-Instruct": '" in the image. Report bbox coordinates in JSON format.',
        "KevinCha/Qwen3-VL-2B-Instruct-SFT": "",
        "KevinCha/Qwen3-VL-2B-Instruct-SFT-CoT": "",
        "KevinCha/Qwen3-VL-2B-Instruct-PRETRAIN1a-SFT": "",
        "KevinCha/Qwen3-VL-2B-Instruct-PRETRAINo-SFT": "",
        "KevinCha/Qwen3-VL-2B-Instruct-PRETRAIN1a-SFT-CoT": "",
        "KevinCha/Qwen3-VL-2B-Instruct-PRETRAINo-SFT-CoT": "",
        "KevinCha/Qwen3-VL-2B-Instruct-PRETRAINo-max-step-SFT": "",
        "KevinCha/Qwen3-VL-2B-Instruct-PRETRAINo-max-step-SFT-CoT": "",
        "KevinCha/Qwen3-VL-8B-Instruct-PRETRAINa-SFT": "",
        "KevinCha/Qwen3-VL-8B-Instruct-PRETRAINo-SFT": "",
    }
    lhrs_prefix = {
        "Qwen/Qwen3-VL-2B-Instruct": "Answer the multiple-choice question about the remote sensing image.",
        "Qwen/Qwen3-VL-8B-Instruct": "Answer the multiple-choice question about the remote sensing image.",
        "KevinCha/Qwen3-VL-2B-Instruct-SFT": "",
        "KevinCha/Qwen3-VL-2B-Instruct-SFT-CoT": "",
        "KevinCha/Qwen3-VL-2B-Instruct-PRETRAIN1a-SFT": "",
        "KevinCha/Qwen3-VL-2B-Instruct-PRETRAINo-SFT": "",
        "KevinCha/Qwen3-VL-2B-Instruct-PRETRAIN1a-SFT-CoT": "",
        "KevinCha/Qwen3-VL-2B-Instruct-PRETRAINo-SFT-CoT": "",
        "KevinCha/Qwen3-VL-2B-Instruct-PRETRAINo-max-step-SFT": "",
        "KevinCha/Qwen3-VL-2B-Instruct-PRETRAINo-max-step-SFT-CoT": "",
        "KevinCha/Qwen3-VL-8B-Instruct-PRETRAINa-SFT": "",
        "KevinCha/Qwen3-VL-8B-Instruct-PRETRAINo-SFT": "",
    }
    lhrs_suffix = {
        "Qwen/Qwen3-VL-2B-Instruct": 'Choose exactly one of the listed options. Return only its uppercase letter, such as A, B, C, or D. Do not include reasoning, explanations, option text, or punctuation.',
        "Qwen/Qwen3-VL-8B-Instruct": 'Choose exactly one of the listed options. Return only its uppercase letter, such as A, B, C, or D. Do not include reasoning, explanations, option text, or punctuation.',
        "KevinCha/Qwen3-VL-2B-Instruct-SFT": "",
        "KevinCha/Qwen3-VL-2B-Instruct-SFT-CoT": "",
        "KevinCha/Qwen3-VL-2B-Instruct-PRETRAIN1a-SFT": "",
        "KevinCha/Qwen3-VL-2B-Instruct-PRETRAINo-SFT": "",
        "KevinCha/Qwen3-VL-2B-Instruct-PRETRAIN1a-SFT-CoT": "",
        "KevinCha/Qwen3-VL-2B-Instruct-PRETRAINo-SFT-CoT": "",
        "KevinCha/Qwen3-VL-2B-Instruct-PRETRAINo-max-step-SFT": "",
        "KevinCha/Qwen3-VL-2B-Instruct-PRETRAINo-max-step-SFT-CoT": "",
        "KevinCha/Qwen3-VL-8B-Instruct-PRETRAINa-SFT": "",
        "KevinCha/Qwen3-VL-8B-Instruct-PRETRAINo-SFT": "",
    }
        

    def __init__(
        self,
        model_path="Qwen/Qwen3-VL-2B-Instruct",
        base_url="http://localhost:8000/v1",
        api_key="EMPTY",
        temperature=1.0,
        top_p=1.0,
        do_sample=False,
        max_new_tokens=1024,
        timeout=120.0,
        max_retries=2,
    ):
        self.model_path = model_path
        self.temperature = temperature if do_sample else 0.0
        self.top_p = top_p
        self.max_new_tokens = max_new_tokens
        self.client = OpenAI(
            base_url=base_url.rstrip("/") + "/",
            api_key=api_key,
            timeout=timeout,
            max_retries=max_retries,
        )

    @staticmethod
    def _image_url(image_file):
        # Send image bytes, so client and server need not share a filesystem.
        with Image.open(Path(image_file)) as image:
            buffer = io.BytesIO()
            image.convert("RGB").save(buffer, format="PNG")
        encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
        return f"data:image/png;base64,{encoded}"

    def _generate_one(self, prompt, image_file):
        response = self.client.chat.completions.create(
            model=self.model_path,
            messages=[
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "image_url",
                            "image_url": {"url": self._image_url(image_file)},
                        },
                        {"type": "text", "text": prompt},
                    ],
                }
            ],
            temperature=self.temperature,
            top_p=self.top_p,
            max_tokens=self.max_new_tokens,
        )
        if not response.choices or not (response.choices[0].message.content or "").strip():
            raise RuntimeError("vLLM returned no text for the evaluation request")
        return response.choices[0].message.content

    def generate(self, prompt, image_files):
        prompts = prompt if isinstance(prompt, list) else [prompt]
        images = image_files if isinstance(image_files, list) else [image_files]
        if len(prompts) != len(images):
            raise ValueError("Each prompt must have exactly one image")
        return [self._generate_one(text, image) for text, image in zip(prompts, images)]

    @staticmethod
    def extract_bbox(text):
        number = r"\d+(?:\.\d+)?"
        # Accept the Qwen3 JSON/list format, including [[...]] and bbox_2d,
        # as well as the older <box>(x1,y1),(x2,y2)</box> format.
        patterns = [
            rf"\[\s*({number})\s*,\s*({number})\s*,\s*({number})\s*,\s*({number})\s*\]",
            rf"\(\s*({number})\s*,\s*({number})\s*\)\s*,\s*\(\s*({number})\s*,\s*({number})\s*\)",
        ]
        for pattern in patterns:
            coords = re.findall(pattern, text)
            if coords:
                return [list(map(float, box)) for box in coords]
        # The metric counts unparseable responses as misses when given None.
        return None

Image.MAX_IMAGE_PIXELS = None
logger = logging.getLogger("RSEval")

def eval_results_lhrsbench(result_json_file, save_metric_json):
    with open(result_json_file, "r") as f:
        result_lines = f.readlines()

    ret = {}
    final_dict = defaultdict(list)
    type_level_score = defaultdict(list)
    for img_i, line in enumerate(result_lines):
        result_dict = json.loads(line)
        raw_prediction = str(result_dict["pred"])
        prediction = raw_prediction

        if "<reasoning>" in prediction:
            try:
                prediction = prediction.split("<reasoning>")[1].split("</reasoning>")[1]
            except:
                prediction = prediction

        if "<answer>" in prediction:
            try:
                prediction = prediction.split("<answer>")[1].split("</answer>")[0]
            except:
                prediction = prediction

        answer = str(result_dict["answer"])

        if "." in prediction:
            prediction = prediction.split(".")[0]

        prediction = prediction.replace(" ", "").replace(".", "").lower()
        answer = answer.replace(" ", "").replace(".", "").lower()

        types = result_dict["type"]
        for type in types:
            type_level_score[type].append(prediction in answer)

        final_dict["score"].append(prediction in answer)
        final_dict["filename"].append(str(os.path.basename(result_dict["filename"])))
        final_dict["size"].append(str(result_dict["size"]))
        final_dict["query"].append(str(result_dict["query"]))
        final_dict["answer"].append(str(result_dict["answer"]))
        final_dict["prediction"].append(str(prediction))
        final_dict["raw_prediction"].append(str(result_dict["pred"]))
        final_dict["type"].append(result_dict["type"])

    for type in type_level_score:
        type_level_score[type] = sum(type_level_score[type]) / len(
            type_level_score[type]
        )

    avg_score = sum(final_dict["score"]) / len(final_dict["score"])
    perf_dict = {"accuracy": avg_score}
    for type in type_level_score:
        perf_dict[f"accuracy_{LHRS_TYPE_MAP[type]}"] = type_level_score[type]

    ret.update(perf_dict)
    ret.update(final_dict)

    ret = pd.DataFrame({x: ret[x] for x in ret})
    ret.to_json(save_metric_json, orient="records", indent=4)

    logger.info(f"accuracy: {avg_score}")
    print(f"accuracy: {avg_score}")
    for type in type_level_score:
        logger.info(f"accuracy_{LHRS_TYPE_MAP[type]}: {type_level_score[type]}")
        print(f"accuracy_{LHRS_TYPE_MAP[type]}: {type_level_score[type]}")
    return perf_dict

def eval_results_vqa(result_json_file, save_metric_json):

    with open(result_json_file, "r") as f:
        result_lines = f.readlines()

    ret = {}
    final_dict = defaultdict(list)

    for img_i, line in enumerate(result_lines):
        result_dict = json.loads(line)
        raw_prediction = str(result_dict["pred"])
        answer = str(result_dict["answer"])

        prediction = raw_prediction
        if "<reasoning>" in prediction:
            try:
                prediction = prediction.split("<reasoning>")[1].split("</reasoning>")[1]
            except:
                prediction = prediction

        if "<answer>" in prediction:
            try:
                prediction = prediction.split("<answer>")[1].split("</answer>")[0]
            except:
                prediction = prediction

        prediction = prediction.replace(" ", "")
        answer = answer.replace(" ", "")

        while " " in prediction:
            prediction = prediction.replace(" ", "")

        if "." in prediction:
            prediction = prediction.split(".")[0]

        if "," in prediction:
            prediction = prediction.split(",")[0]

        while " " in answer:
            answer = answer.replace(" ", "")

        prediction = prediction.strip().lower()
        answer = answer.strip().lower()

        final_dict["score"].append(prediction in answer)

        final_dict["filename"].append(str(os.path.basename(result_dict["filename"])))
        final_dict["size"].append(str(result_dict["size"]))
        final_dict["query"].append(str(result_dict["query"]))
        final_dict["answer"].append(str(result_dict["answer"]))
        final_dict["prediction"].append(str(prediction))
        final_dict["raw_prediction"].append(str(result_dict["pred"]))

    avg_score = sum(final_dict["score"]) / len(final_dict["score"])
    perf_dict = {
        "accuracy": avg_score,
    }
    ret.update(perf_dict)
    ret.update(final_dict)

    ret = pd.DataFrame({x: ret[x] for x in ret})
    ret.to_json(save_metric_json, orient="records", indent=4)
    logger.info(f"accuracy: {avg_score}")
    print(f"accuracy: {avg_score}")
    return perf_dict

def eval_results_bbox(
    client, result_json_file, save_metric_json, iou_threshold=0.5
):
    def extract_answer_bbox(answer):
        pattern = r"\[(\d+),\s*(\d+),\s*(\d+),\s*(\d+)\]"
        matches = re.findall(pattern, answer)

        coords = [[float(x) for x in match] for match in matches]
        return coords

    def intersection_geo(box1, box2):
        x_min1, y_min1, x_max1, y_max1 = box1
        x_min2, y_min2, x_max2, y_max2 = box2

        x_min_int = max(x_min1, x_min2)
        y_min_int = max(y_min1, y_min2)
        x_max_int = min(x_max1, x_max2)
        y_max_int = min(y_max1, y_max2)

        return x_min_int, y_min_int, x_max_int, y_max_int

    def calculate_area(box):
        x_min1, y_min1, x_max1, y_max1 = box
        area_box1 = (x_max1 - x_min1) * (y_max1 - y_min1)
        return area_box1

    def calculate_iou(box1, box2):
        x_min1, y_min1, x_max1, y_max1 = box1
        x_min2, y_min2, x_max2, y_max2 = box2
        x_min_int, y_min_int, x_max_int, y_max_int = intersection_geo(box1, box2)

        if x_min_int >= x_max_int or y_min_int >= y_max_int:
            return 0.0

        area_int = (x_max_int - x_min_int) * (y_max_int - y_min_int)

        area_box1 = (x_max1 - x_min1) * (y_max1 - y_min1)
        area_box2 = (x_max2 - x_min2) * (y_max2 - y_min2)
        iou = area_int / (area_box1 + area_box2 - area_int)
        return iou

    with open(result_json_file, "r") as f:
        result_lines = f.readlines()

    AREA_LEVEL = (32**2, 96**2, float("inf"))
    LEVEL_NAME = ("S", "M", "L")
    level_count = np.zeros(len(AREA_LEVEL))
    level_hit_count = np.zeros(len(AREA_LEVEL))

    ret = {}
    final_dict = defaultdict(list)
    for img_i, line in enumerate(result_lines):
        result_dict = json.loads(line)
        h, w = result_dict["size"]

        raw_prediction = str(result_dict["pred"]).strip()

        prediction = raw_prediction
        if "<reasoning>" in prediction:
            try:
                prediction = prediction.split("<reasoning>")[1].split("</reasoning>")[1]
            except:
                prediction = prediction

        if "<answer>" in prediction:    
            try:
                prediction = prediction.split("<answer>")[1].split("</answer>")[0]
            except:
                prediction = prediction

        answer_bbox = extract_answer_bbox(str(result_dict["answer"]))
        pred_bbox_ori = client.extract_bbox(prediction)

        l = 0

        if answer_bbox is not None and pred_bbox_ori is not None:

            for answer, pred in zip(answer_bbox, pred_bbox_ori):
                while calculate_area(answer) > AREA_LEVEL[l]:
                    l += 1
                level_count[l] += 1

                if answer and pred and len(pred) > 0 and len(answer) > 0:
                    pred_bbox = [
                        float(pred[0] * w / client.bbox_normalize_bound),
                        float(pred[1] * h / client.bbox_normalize_bound),
                        float(pred[2] * w / client.bbox_normalize_bound),
                        float(pred[3] * h / client.bbox_normalize_bound),
                    ]
                    iou = calculate_iou(answer, pred_bbox)

                    if img_i % 100 == 0:
                        logger.info(
                            f"[{img_i}/{len(result_lines)}] answer_bbox:{answer}, pred_bbox:{pred_bbox}, iou:{iou}"
                        )

                    if iou >= iou_threshold:
                        level_hit_count[l] += 1
                else:
                    pred = None

                final_dict["filename"].append(
                    str(os.path.basename(result_dict["filename"]))
                )
                final_dict["size"].append(str(result_dict["size"]))
                final_dict["query"].append(str(result_dict["query"]))
                final_dict["answer"].append(str(result_dict["answer"]))
                final_dict["pred"].append(str(result_dict["pred"]))
                final_dict["answer_bbox"].append(str(answer))
                final_dict["pred_bbox"].append(str(pred))
                final_dict["pred_bbox_ori"].append(str(pred_bbox_ori))
                final_dict["iou"].append(iou)
        else:
            for answer in answer_bbox:
                while calculate_area(answer) > AREA_LEVEL[l]:
                    l += 1
                level_count[l] += 1

                final_dict["filename"].append(
                    str(os.path.basename(result_dict["filename"]))
                )
                final_dict["size"].append(str(result_dict["size"]))
                final_dict["query"].append(str(result_dict["query"]))
                final_dict["answer"].append(str(result_dict["answer"]))
                final_dict["pred"].append(str(result_dict["pred"]))
                final_dict["answer_bbox"].append(str(answer))
                final_dict["pred_bbox"].append(str(pred_bbox_ori))
                final_dict["pred_bbox_ori"].append(str(pred_bbox_ori))
                final_dict["iou"].append(0)

    precision = np.sum(level_hit_count) / sum(level_count)
    perf_dict = {"precision": precision}
    ret.update({"precision": precision})
    level_precision = level_hit_count / level_count
    for i, name in enumerate(LEVEL_NAME):
        ret.update({f"precision_{name}_{level_count[i]}": level_precision[i]})
    ret.update(final_dict)

    ret = pd.DataFrame({x: ret[x] for x in ret})
    ret.to_json(save_metric_json, orient="records", indent=4)

    logger.info(f"precision: {precision}")
    print(f"precision: {precision}")
    for i, name in enumerate(LEVEL_NAME):
        logger.info(f"precision_{name}: {level_precision[i]}")
        print(f"precision_{name}: {level_precision[i]}")
    return perf_dict

def conv_qa(conversations, task_type, client):
    values = [conversation["value"] for conversation in conversations]
    query = values[0]
    answer = values[1]

    classification_prefix = getattr(client, "cls_prefix", None)[client.model_path]
    vqa_prefix = getattr(client, "vqa_prefix", None)[client.model_path]
    vqa_suffix = getattr(client, "vqa_suffix", None)[client.model_path]
    vg_prefix = getattr(client, "vg_prefix", None)[client.model_path]
    vg_suffix = getattr(client, "vg_suffix", None)[client.model_path]
    lhrs_prefix = getattr(client, "lhrs_prefix", None)[client.model_path]
    lhrs_suffix = getattr(client, "lhrs_suffix", None)[client.model_path]

    if "cls" in task_type:
        query = classification_prefix + " " + query
    elif "vqa" in task_type:
        query = vqa_prefix + " " + query + " " + vqa_suffix
    elif "bbox" in task_type:
        query = vg_prefix + " " + query + " " + vg_suffix
    elif 'lhrsbench' is task_type:
        query = lhrs_prefix + " " + query + " " + lhrs_suffix

    query = query.replace('<image>\n', '')

    return query, answer

def extract_filename(anns, anns_json_path):

    fn = anns["image"]
    if "image_path" not in anns.keys():
        json_pathlib_obj = Path(anns_json_path)
        fn_full = json_pathlib_obj.parent / json_pathlib_obj.stem / fn
    elif Path(anns["image_path"]).is_absolute():
        fn_full = Path(anns["image_path"]) / fn
    else:
        dataset_base = Path(anns_json_path).parent
        fn_full = dataset_base / anns["image_path"] / fn

    return fn_full

def infer_single(
    client,
    anns,
    task_type,
    data_root,
    anns_json_path,
):
    query, answer = conv_qa(anns['conversations'], task_type, client)
    image_path = extract_filename(anns, anns_json_path)

    response = client._generate_one(query, image_path)
    
    if 'size' not in anns.keys():
        image = Image.open(image_path).convert("RGB")
        anns["size"] = image.size
        image.close()

    result_dict = {
        'filename': str(image_path),
        'size': anns['size'],
        'query': query,
        'answer': answer,
        'pred': response,
    }

    if "type" in anns.keys():
        result_dict["type"] = anns["type"]
    
    return result_dict

def infer_model(
    client,
    anns_json_path,
    task_type,
    data_root,
    save_json,
):
    with open(anns_json_path, 'r') as f:
        anns_dict = json.load(f)

    final_results = list()
    for idx, anns in tqdm(enumerate(anns_dict), total=len(anns_dict)):
        result_dict = infer_single(client, anns, task_type, data_root, anns_json_path)
        final_results.append(json.dumps(result_dict))

    with open(save_json, 'w') as f:
        f.write('\n'.join(final_results))

def eval_task(
    client,
    task_index,
    data_root,
    output_dir,
):
    anns_json, task_type = BENCH_DATASETS[task_index]
    anns_json_path = os.path.join(data_root, anns_json)

    test_name = Path(anns_json_path).stem
    model_name = client.model_path
    model_name = model_name.replace('/', '_')

    save_json = Path(output_dir) / f"{test_name}_{model_name}_eval.jsonl"
    save_metric_json = Path(output_dir) / f"{test_name}_{model_name}_eval.json"

    infer_model(
        client,
        anns_json_path,
        task_type,
        data_root,
        save_json,
    )

    if task_type == "bbox":
        return eval_results_bbox(client, save_json, save_metric_json)
    elif task_type in ("cls", "vqa"):
        return eval_results_vqa(save_json, save_metric_json)
    elif task_type == "lhrsbench":
        return eval_results_lhrsbench(save_json, save_metric_json)

if __name__ == '__main__':

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--data_root",
        type=str,
        default="data",
    )
    parser.add_argument("--vllm_url", type=str)
    parser.add_argument("--output_dir", type=str, default="output")
    parser.add_argument("--model_path", type=str, default="")
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--top_p", type=float, default=1.0)
    parser.add_argument("--beam_size", type=int, default=1)
    parser.add_argument("--do_sample", type=bool, default=False)
    parser.add_argument("--use_cache", type=bool, default=True)
    parser.add_argument("--dtype", type=str, default="float16")
    parser.add_argument("--max_new_tokens", type=int, default=4096)
    parser.add_argument("--force_inference", type=bool, default=False)
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="limit the number of data to evaluate",
    )
    parser.add_argument("--reasoning_config", type=str, default=None)
    args = parser.parse_args()

    client = VLLMClientLM(
        model_path=args.model_path,
        base_url=args.vllm_url,
        temperature=args.temperature,
        top_p=args.top_p,
        do_sample=args.do_sample,
        max_new_tokens=args.max_new_tokens,
    )
    
    output_dir = args.output_dir
    os.makedirs(output_dir, exist_ok=True)
    
    for task_index in BENCH_DATASETS.keys():
        print(args.model_path, BENCH_DATASETS[task_index])
        eval_task(
            client, 
            task_index, 
            args.data_root,
            output_dir,
        )
