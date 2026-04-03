@echo off
echo Setting up Stock Analyzer...

echo ===================================
echo Setting up Virtual Environment...
echo ===================================
if not exist "venv" (
    echo Creating virtual environment...
    python -m venv venv
)

echo Activating virtual environment...
call venv\Scripts\activate

echo ===================================
echo Installing Backend Dependencies...
echo ===================================
cd backend
pip install -r requirements.txt
echo Starting Flask Backend...
start "Flask Backend" cmd /k "cd ..\ && call venv\Scripts\activate && cd backend && python app.py"
cd ..

echo ===================================
echo Installing Frontend Dependencies...
echo ===================================
cd frontend
pip install -r requirements.txt
echo Starting Streamlit Frontend...
start "Streamlit Frontend" cmd /k "cd ..\ && call venv\Scripts\activate && cd frontend && streamlit run app.py"
cd ..

echo ===================================
echo Services Started in New Terminals!
echo Backend is running on port 5000.
echo Frontend should automatically open in your browser.
echo ===================================
pause
