@echo off
setlocal
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
  echo Creation de l'environnement local...
  python -m venv .venv
  if errorlevel 1 goto echec
)
".venv\Scripts\python.exe" -c "import streamlit, matplotlib, pandas, sklearn" >nul 2>&1
if errorlevel 1 (
  echo Premiere installation - connexion Internet necessaire...
  ".venv\Scripts\python.exe" -m pip install -r requirements.txt
  if errorlevel 1 goto echec
)
".venv\Scripts\python.exe" -m streamlit run app.py --server.address=127.0.0.1
if errorlevel 1 goto echec
exit /b 0
:echec
echo Verifiez que Python 3.12 ou 3.13 est installe et que la commande python fonctionne.
echo Sans installation, ouvrez Demo_hors_ligne.html dans votre navigateur.
pause
exit /b 1
