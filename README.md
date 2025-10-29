# DeepMIR HW2

## Installation
please use `Python 3.10.18`, and install the dependencies by `pip install -r requirements.txt`, note that due to enviroment constraint, this requirement list can only run for task 1 (`p1` folder) and evaluation and analysis code in `p2`. For music generation model and Audio Flamingo 3 inference, please clone the offical repository of Audio Flamingo 3, MusicGen, MuseControlLite, and Coco-Mulla, then create other enviroments following the instructions.

## Guide
All the inference code of task 1 (retrival) is in `p1`, you can run `python -m p1.inference` to inference all models, or use `python -m p1.{embedding_name}` to inference each model seperately. An additional file `p1/analyze.py` can be used to perform some basic analysis on the results.
All the inference code of task 2 (generation) is in `p2`, for Audio Flamingo 3 inference, you can run `python -m p2.af3_inference`, the generated text prompts will store in `audio-flamingo3` by default. After generated the text prompt, you can run `python -m p2.{gen_model_name}_inference` to inference each generation models. For evaluation, you can run `p2/evaluation.py`, and `p2/analyze.py` for evaluation and analysis.