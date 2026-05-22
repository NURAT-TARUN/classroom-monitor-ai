@echo off
cd /d "d:\Anti Gravity workspace\New folder"
echo Installing dependencies...
venv\Scripts\pip.exe install --upgrade pip setuptools wheel
venv\Scripts\pip.exe install -r requirements.txt
echo Installation complete!
pause
