@echo off
rem ----------------------------------------------------------------------------------
rem Evaluation queue (run after the training runs have finished):
rem   1. perplexity of the base model, every CPT run, the SFT models and Instruct
rem   2. the 60 judged prompts + the FLORES chrF set
rem   3. answers from base, Instruct, SFT only, CPT + SFT
rem   4. automatic metrics (chrF, language match, code-switching, stop rate)
rem   5. Gemini judge, only if GEMINI_API_KEY is set in this terminal
rem Every step skips work that is already done, so it is safe to start again.
rem ----------------------------------------------------------------------------------
python eval_ppl.py --with-sft || goto :fail
if not exist data\eval\eval_prompts.jsonl (
  python make_eval_set.py || goto :fail
)
python generate.py || goto :fail
python metrics.py || goto :fail

if "%GEMINI_API_KEY%"=="" (
  echo.
  echo GEMINI_API_KEY is not set, so the judge step was skipped. Set it and run:  python judge.py
) else (
  python judge.py || goto :fail
  python judge.py --export-human 20
)
echo.
echo Done. Open analysis.ipynb and run all cells.
exit /b 0

:fail
echo.
echo A step failed. Read the error above, fix it, then start run_eval.bat again.
exit /b 1
