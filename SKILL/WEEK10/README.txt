EXPERIMENT 10 - BERT vs DistilGPT-2 vs Flan-T5
================================================

WHAT THIS PROJECT DOES
This FastAPI web application compares three Transformer model families:
1. BERT (encoder) - predicts a missing word using [MASK].
2. DistilGPT-2 (decoder) - continues text by predicting the next tokens.
3. Flan-T5 (encoder-decoder) - reads an instruction/question and generates an answer.

PROJECT FILES
-------------
app.py                 Python backend and model execution
static/index.html      Web page
requirements.txt       Python dependencies

REQUIREMENTS
------------
- Python 3.10, 3.11, or 3.12
- VS Code
- Internet connection for installing packages and downloading models
- Recommended: at least 8 GB RAM. CPU execution works but can be slow.
- The first run downloads model files and may take time.

RUN IN VS CODE (WINDOWS)
------------------------
1. Extract the ZIP file.
2. Open VS Code.
3. Select File > Open Folder and choose the extracted Experiment_10_VSCode folder.
4. Open Terminal > New Terminal.
5. Check Python:
       python --version
   Use Python 3.10-3.12.

6. Create a virtual environment:
       python -m venv .venv

7. Activate it in PowerShell:
       .venv\Scripts\Activate.ps1

   If PowerShell blocks activation, run this command in that terminal:
       Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
   Then activate again:
       .venv\Scripts\Activate.ps1

   For Command Prompt (cmd), use:
       .venv\Scripts\activate.bat

8. Upgrade pip:
       python -m pip install --upgrade pip

9. Install the libraries:
       pip install -r requirements.txt

   NOTE: PyTorch is a large download. Keep the terminal open until installation
   finishes. If installation fails, install PyTorch using the instructions at:
       https://pytorch.org/get-started/locally/
   Then run:
       pip install -r requirements.txt

10. Start the web server:
       uvicorn app:app --reload

11. Wait until the terminal says the models are ready and Uvicorn is running.
    The first start downloads BERT, DistilGPT-2, and Flan-T5 model files.

12. Open this address in your browser:
       http://127.0.0.1:8000

13. Enter the inputs and click "Ask the models".

USEFUL LINKS
------------
Main web page:       http://127.0.0.1:8000
Golden test:         http://127.0.0.1:8000/golden
FastAPI API docs:    http://127.0.0.1:8000/docs

TO STOP THE SERVER
------------------
Click the VS Code terminal and press Ctrl + C.

COMMON PROBLEMS
---------------
1. 'uvicorn' is not recognized:
   Activate .venv and run:
       python -m uvicorn app:app --reload

2. 'No module named ...':
   Make sure .venv is activated, then run:
       pip install -r requirements.txt

3. Model download is taking a long time:
   This is normal on the first run. Keep an active internet connection.
   Later runs reuse the downloaded model files.

4. Port 8000 is already in use:
       python -m uvicorn app:app --reload --port 8001
   Then open http://127.0.0.1:8001

5. BERT output looks different from a complete answer:
   BERT is a masked-word prediction model. It returns likely replacements
   for [MASK], not a full generated answer.

EXPERIMENT PROCEDURE
--------------------
- Use a sentence with [MASK] for BERT.
- Use a question or sentence for DistilGPT-2 and Flan-T5.
- Optionally provide context.
- Compare each model's output and response time.
- Open /golden to run the five predefined DSA questions.

NOTE
----
The model answers can vary and are not guaranteed to match the expected answer.
The golden test uses a simple first-word matching score, as in the experiment.
