from typing import Optional, List
import os
import re

import editdistance
from huggingface_hub import hf_hub_download
from llama_cpp import Llama


class TaggerLlama(Llama):
    REPO_ID = "driveposter999/llama-tagger-7b"
    FILENAME = "llama-tagger.gguf"
    TAGS_FILE_NAME = "tags.txt"

    def __init__(
        self,
        model_path: Optional[str] = None,
        repo_id: Optional[str] = None,
        filename: Optional[str] = None,
        **kwargs,
    ):
        if model_path is None:
            model_path = self.download_model(repo_id, filename)
        kwargs.setdefault("verbose", False)
        super().__init__(model_path, **kwargs)
        self.tag_list = self.load_tags()
        self._closest_cache = {}

    @classmethod
    def download_model(cls, repo_id: Optional[str] = None, filename: Optional[str] = None) -> str:
        """Download the GGUF from the Hugging Face Hub (cached in ~/.cache/huggingface)."""
        return hf_hub_download(repo_id or cls.REPO_ID, filename or cls.FILENAME)

    def load_tags(self):
        tags_file = os.path.join(os.path.dirname(os.path.abspath(__file__)), self.TAGS_FILE_NAME)
        try:
            with open(tags_file, "r") as f:
                return [line.strip() for line in f]
        except IOError as e:
            print(f"Error loading tag dictionary: {e}")
            return []

    def preprocess_tag(self, tag):
        tag = tag.lower()
        match = re.match(r"^([^()]*\([^()]*\))\s*.*$", tag)
        return match.group(1) if match else tag

    def find_closest_tag(self, tag, threshold, tag_list):
        if tag in self._closest_cache:
            return self._closest_cache[tag]
        closest_tag = min(tag_list, key=lambda x: editdistance.eval(tag, x))
        result = closest_tag if editdistance.eval(tag, closest_tag) <= threshold else None
        self._closest_cache[tag] = result
        return result

    def correct_tags(self, tags, tag_list, preprocess=True):
        if preprocess:
            tags = (self.preprocess_tag(x) for x in tags)
        corrected_tags = set()
        for tag in tags:
            if not tag:
                continue
            threshold = max(1, len(tag) - 10)
            closest_tag = self.find_closest_tag(tag, threshold, tag_list)
            if closest_tag:
                corrected_tags.add(closest_tag)
        return sorted(corrected_tags)

    def predict_tags(
        self,
        prompt: str,
        max_tokens: int = 128,
        temperature: float = 0.8,
        top_p: float = 0.95,
        stop: Optional[List[str]] = None,
        repeat_penalty: float = 1.1,
        top_k: int = 40,
        **kwargs,
    ):
        prompt = f"### Caption: {prompt}\n### Tags: "
        output = self.create_completion(
            prompt=prompt,
            max_tokens=max_tokens,
            temperature=temperature,
            top_p=top_p,
            stop=stop if stop is not None else ["\n", "### Tags:"],
            repeat_penalty=repeat_penalty,
            top_k=top_k,
            **kwargs,
        )
        raw_preds = output["choices"][0]["text"]
        pred_tags = [x.strip() for x in raw_preds.split(",")]
        return self.correct_tags(pred_tags, self.tag_list)
