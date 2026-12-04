# MeetIntel — Automated Action Item and Decision Extraction from Meeting Transcripts Using NLP

MeetIntel is a Python/Streamlit application that turns speaker-labeled meeting transcripts (`.txt`) into **meeting summaries, action items, owners, deadlines, decisions/proposals, and open questions**, with supporting transcript evidence. It uses a local **Qwen2.5 7B** model through **Ollama** for meeting-level extraction and summarization. Separately, we compare three approaches to **AMI dialogue classification**: TF-IDF + Logistic Regression, fine-tuned DistilBERT, and few-shot Qwen2.5.

## Team information — fill in before submitting

| Name | Student ID |
| --- | --- |
| **Jai Venkat Rayapureddy** | 
| **Shaik  Ameer Pasha** | 700782176
| **Srinivas Reddy Pittu** | 700777009


**Course:** [Natural Language Processing / CS 5760]  
**Instructor:** [I Hua Tsai]  
**Institution:** [University of Central Missouri]  



## Features

- Upload or paste a speaker-labeled transcript; use the included synthetic sample for a demo.
- Generate a summary and structured actions, decisions, owners, deadlines, dependencies and open questions.
- Inspect evidence turns and export the results as JSON/CSV.
- View all three models' measured AMI classification metrics and confusion matrices in **Model evaluation**.
- Run the experiment and preprocessing scripts to reproduce/model-check the results.

## Requirements and launch (macOS / Linux)

Python 3.10+ is recommended. Install Ollama separately and make `qwen2.5:7b` available locally.

```bash
# From the repository root
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
ollama pull qwen2.5:7b
python -m streamlit run app.py
```

A running Ollama service is required for new meeting analyses, **not** for viewing saved AMI metrics or the sample preview. On macOS, you can instead activate your existing `meetintel` Conda environment.

### Transcript format

```text
Alex: I will send the API documentation by Friday.
Sam: We agreed to deploy the PostgreSQL database.
Alex: Who will coordinate the QA sign-off?
```

Open **Meeting analyzer** to upload a `.txt` file; select **Model evaluation** to view the saved benchmark results. Meeting-output extraction and the 3-class AMI classification benchmark are different tasks, so their scores should not be conflated.

## Model comparison — AMI held-out test (212 examples)

All models use the same labels (`action`, `decision`, `other`) and the same 212-example held-out AMI test CSV.

| Model | Accuracy | Macro-precision | Macro-recall | Macro-F1 |
| --- | ---: | ---: | ---: | ---: |
| TF-IDF + Logistic Regression | 67.45% | 69.06% | 68.56% | 68.20% |
| Fine-tuned DistilBERT | **77.36%** | **77.86%** | **78.88%** | **77.22%** |
| Qwen2.5 7B (3 examples per class) | 63.21% | 64.36% | 65.71% | 63.24% |

Qwen2.5 zero-shot achieved **47.36% test macro-F1**; few-shot prompting increased test macro-F1 to **63.24%**. Training-set examples were used for the few-shot prompt. Prompt refinement followed inspection of the original test result, so the revised result should be described as an iterative prompt experiment rather than a fully untouched test evaluation.

The table measures **dialogue classification**, not the correctness of complete meeting-level action extraction. For full extraction scores, human-verified reference annotations are needed.

## Reproduce the experiments

The repository includes the prepared AMI CSV splits in `data/benchmarks/ami_classification/` and the saved metrics in `results/`. Recompute models or predictions using:

```bash
python scripts/train_ami_lr.py
python scripts/train_ami_distilbert.py --epochs 3 --batch-size 4
python scripts/evaluate_qwen_ami.py --input data/benchmarks/ami_classification/test.csv --model qwen2.5:7b
python scripts/evaluate_qwen_ami_fewshot.py --split test --model qwen2.5:7b
```

**Important:** Fine-tuned DistilBERT model weights (`models/ami_distilbert/model.safetensors`, about 255 MB) are deliberately excluded from GitHub. Re-training requires downloading the DistilBERT base model and compute resources. Ollama Qwen weights are also **not** committed. The small saved metrics JSON files load without trained weights.

## Datasets and processing

- **AMI**: the `Jvachier/meeting-notes-extractive-v1` AMI-based configuration provides the three-class **summary-linked** experiment. The data-preparation and train/test scripts are in `scripts/`. Classification scores should not be presented as full structured extraction accuracy.
- **QMSum**: large real-world meeting corpus used for transcript preprocessing and weak-supervision experiments. `scripts/prepare_qmsum.py` converts source JSON into speaker-labeled transcripts. The raw corpus and generated `data/processed/` files are not included; obtain the dataset from its official distributor and follow its usage terms.
- **Zarn Meeting-to-Actions**: optional structured action/decision reference benchmark and scripts under `scripts/` and `data/benchmarks/zarn/`. Its meetings are generated; it should not be described as a naturally recorded meeting corpus.

Check dataset terms and attribution before redistributing any derived examples. Only small prepared benchmark/demo files are included here.

## Repository layout

```text
app.py                        Streamlit entry point
src/                          Qwen extraction, preprocessing, UI, AMI helpers
scripts/                      Data preparation, training, benchmarking, inference
results/                      Measured AMI classifier and Qwen metric reports
data/benchmarks/               Prepared AMI split and small reference samples
data/examples/                 Synthetic demo transcripts and results
models/                       Not committed; recreated by training
annotation_app.py             Optional annotation interface
requirements.txt              Python dependencies
tests/                         Offline unit tests
```

## Testing

```bash
python -m pytest -q
```
