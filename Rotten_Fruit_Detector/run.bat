@echo off
echo Checking dependencies...
python -m pip install -r requirements.txt

if not exist fruit_model.h5 (
    echo Training CNN model on dataset...
    python train.py
    if errorlevel 1 (
        pause
        exit /b 1
    )
)

echo Starting Streamlit Web App...
python -m streamlit run app.py
pause
