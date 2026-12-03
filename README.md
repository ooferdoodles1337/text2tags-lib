# text2tags

Text2tags is a Python library that uses a finetune of Llama-7b and llama cpp to predict Danbooru tags from natural text.

## Installation
Use the package manager [pip]. Installing a prebuilt `llama-cpp-python` wheel avoids a long compile:
```
# CPU (Linux / Windows / Colab)
pip install text2tags-lib --extra-index-url https://abetlen.github.io/llama-cpp-python/whl/cpu
# Apple Silicon (Metal)
pip install text2tags-lib --extra-index-url https://abetlen.github.io/llama-cpp-python/whl/metal
```
The model (`driveposter999/llama-tagger-7b`, 4.08 GB GGUF) is downloaded from the Hugging Face Hub on first use and cached in `~/.cache/huggingface`.

## Usage

```python
from text2tags import TaggerLlama

model = TaggerLlama()

tags = model.predict_tags("Minato Aqua from hololive with pink and blue twintails in a blue maid outfit")

print(', '.join(tags))
```

## Demos

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ooferdoodles1337/text2tags-lib/blob/master/examples/text2tags_colab.ipynb)
[![Spaces](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Spaces-blue)](https://huggingface.co/spaces/driveposter999/text2tags-demo)

## Other links
- [Training Code and Data Analysis](https://github.com/ooferdoodles1337/Text2Tags)
- [Blog](https://medium.com/@pantaisuyasri/extracting-danbooru-tags-from-text-9b820478a7d8)

## License

[MIT](https://choosealicense.com/licenses/mit/)
