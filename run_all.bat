@echo off
rem ----------------------------------------------------------------------------------
rem Overnight training queue (replaces run_cpt_all.bat):
rem   1-3. Q1 ablations: CPT at 100/0, 75/25, 50/50 Urdu/English
rem   4.   main CPT run at 75/25
rem   5.   SFT on the untouched base model          (Q2: "direct SFT")
rem   6.   SFT on the main CPT model                (Q2: "CPT then SFT", the final model)
rem Works from cmd or PowerShell:   run_all.bat
rem
rem Safe to start again after a crash or a closed window: finished runs are skipped and an
rem interrupted run continues from its last checkpoint. Needs data\cpt and data\sft.
rem
rem Times at the measured ~1,700 tokens/s: ablations ~50 min each, main ~3.3 h,
rem each SFT run ~1-1.5 h. Edit the numbers if the speed changes.
rem ----------------------------------------------------------------------------------
set ABL=5000000
set MAIN_M=20
set EXTRA=

if not exist data\sft\train.jsonl (
  echo data\sft\train.jsonl not found: run prepare_sft.py first.
  exit /b 1
)

python train_cpt.py --urdu-frac 1.00 --tokens %ABL% --no-merge --resume %EXTRA% || goto :fail
python train_cpt.py --urdu-frac 0.75 --tokens %ABL% --no-merge --resume %EXTRA% || goto :fail
python train_cpt.py --urdu-frac 0.50 --tokens %ABL% --no-merge --resume %EXTRA% || goto :fail
python train_cpt.py --urdu-frac 0.75 --tokens %MAIN_M%000000 --resume %EXTRA% || goto :fail

python train_sft.py --model Qwen/Qwen2.5-0.5B --out runs\sft_base --resume || goto :fail
python train_sft.py --model runs\cpt_u75_%MAIN_M%M\merged --out runs\sft_cpt --resume || goto :fail

echo.
echo All runs finished. Read runs\sft_base\samples.txt and runs\sft_cpt\samples.txt first.
exit /b 0

:fail
echo.
echo A run failed, so the later runs were not started. Read the error above, fix it,
echo then start run_all.bat again: finished runs are skipped, the failed one resumes.
exit /b 1
