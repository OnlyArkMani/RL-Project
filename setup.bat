@echo off
echo ========================================
echo Frozen Lake RL Project Setup
echo ========================================
echo.

REM Check if Python is installed
python --version >nul 2>&1
if errorlevel 1 (
    echo ERROR: Python is not installed or not in PATH
    echo Please install Python 3.8 or higher
    pause
    exit /b 1
)

echo Python found!
python --version
echo.

REM Create virtual environment
echo Creating virtual environment...
python -m venv venv
if errorlevel 1 (
    echo ERROR: Failed to create virtual environment
    pause
    exit /b 1
)
echo Virtual environment created successfully!
echo.

REM Activate virtual environment
echo Activating virtual environment...
call venv\Scripts\activate.bat
if errorlevel 1 (
    echo ERROR: Failed to activate virtual environment
    pause
    exit /b 1
)
echo.

REM Upgrade pip
echo Upgrading pip...
python -m pip install --upgrade pip
echo.

REM Install requirements
echo Installing required packages...
pip install -r requirements.txt
if errorlevel 1 (
    echo ERROR: Failed to install requirements
    pause
    exit /b 1
)
echo.

REM Create necessary directories
echo Creating project directories...
if not exist "models" mkdir models
if not exist "results" mkdir results
echo.

echo ========================================
echo Setup Complete!
echo ========================================
echo.
echo To use the project:
echo 1. Activate the virtual environment: venv\Scripts\activate
echo 2. Train the agent: python train_agent.py
echo 3. Evaluate results: python evaluate_agent.py --compare
echo.
echo Press any key to exit...
pause >nul