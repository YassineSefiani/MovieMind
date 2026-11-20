
@echo off
title MovieMind - Launcher
color 0B

echo ========================================
echo          MOVIEMIND - LAUNCHER
echo ========================================
echo.

cd /d "%~dp0"

if not exist "manage.py" (
    echo [ERREUR] manage.py introuvable.
    echo Verifie que ce fichier est dans le dossier principal du projet.
    pause
    exit /b 1
)

echo [1/3] Activation de l'environnement virtuel...

if exist ".venv\Scripts\activate.bat" (
    call ".venv\Scripts\activate.bat"
) else if exist "venv\Scripts\activate.bat" (
    call "venv\Scripts\activate.bat"
) else (
    echo [ERREUR] Environnement virtuel introuvable.
    pause
    exit /b 1
)

echo.
echo [2/3] Verification de la base de donnees...
python manage.py migrate

if errorlevel 1 (
    echo [ERREUR] Migration impossible.
    pause
    exit /b 1
)

echo.
echo [3/3] Demarrage de MovieMind...
echo.
echo Application disponible sur :
echo http://127.0.0.1:8000
echo.
echo Pour arreter le serveur, appuie sur CTRL+C.
echo ========================================

start "" http://127.0.0.1:8000

python manage.py runserver 127.0.0.1:8000

echo.
echo MovieMind est arrete.
pause
